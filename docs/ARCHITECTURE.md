# LolaServe 系统架构与软件设计规格说明书

> 本文档既是 `LolaServe` 工程实现的唯一权威设计蓝图（Single Source of Truth），也直接对应《软件设计》课程论文 **2.1 项目需求定义和分析** 与 **2.2 系统概要设计** 的核心素材。

---

## 1. 背景与 vLLM 核心机制速通

在开始写代码前，先用一句话概括 **vLLM / SGLang 到底在解决什么问题**：
> **把操作系统里的“虚拟内存分页（Paging）”和“进程抢占调度（Scheduling）”搬到大语言模型推理中，消除显存碎片与算力空转。**

### 1.1 传统 LLM 推理的三大瓶颈 vs LolaServe 解法

| 传统推理痛点 | 根因分析 | vLLM / SGLang 工业界解法 | LolaServe 对应模块（C++17 / Python） |
| :--- | :--- | :--- | :--- |
| **显存碎片高达 60%+** | 每个请求按 `max_seq_len` 预分配连续 KV-Cache 显存，实际生成长度远小于上限 | **PagedAttention**：将物理显存切分为固定大小 Block（如 16 Token/块），按需动态分配，通过逻辑页表映射 | `cpp_core`: `BlockManager` + `PhysicalBlockPool` + `BlockTable` |
| **共享前缀重复计算** | 多轮对话或同 System Prompt 请求反复对相同前缀做 Prefill，TTFT（首字延迟）极高 | **RadixAttention / APC**：用压缩前缀树缓存历史 KV 物理块，新请求最长前缀匹配直接复用（Zero-Copy + CoW） | `cpp_core`: `RadixPrefixCache`（RadixTree + RefCount + LRU） |
| **GPU 算力严重空转** | **Static Batching** 必须等整批最慢请求生成 `<EOS>` 才能接收新请求 | **Continuous Batching**：按单步（Iteration-Level）动态组批，完成即释放，新请求随时插队，显存不足时触发抢占 | `cpp_core`: `Scheduler` + `ISchedulingPolicy` + `IPreemptionPolicy` |
| **Python GIL 并发瓶颈** | 高频调度、树检索和页表操作若全用纯 Python 实现开销过高 | **C++/Python 混合架构**：底层引擎用 C++17，经 `pybind11` 释放 GIL 暴露给 Python 控制面 | `cpp_core/bindings` (`_lolaserve_core`) + `python/lolaserve` |

---

## 2. 项目需求定义和分析（对应论文 2.1）

### 2.1 功能性需求（Functional Requirements）

1. **FR-1 OpenAI 兼容流式推理服务**：提供 `/v1/chat/completions` 与 `/v1/completions` 接口，支持 Server-Sent Events (SSE) 逐 Token 流式返回及非流式返回。
2. **FR-2 分页 KV-Cache 内存池管理**：支持按可配置 `block_size` 动态分配/回收物理块、引用计数共享与写时复制（Copy-on-Write），实时统计物理块利用率与内存碎片率。
3. **FR-3 前缀缓存复用（Prefix Caching）**：支持开启/关闭 RadixTree 前缀缓存，自动命中公共 Prompt 前缀物理块；显存紧张时仅淘汰 `ref_count == 0` 的叶子节点（LRU）。
4. **FR-4 可插拔批处理与抢占调度**：支持运行期切换 `Static Batching`、`Continuous Batching (FCFS)`、`Continuous Batching (SJF/Priority)` 调度策略，以及 `Recompute`（重计算）或 `Swap`（换出到 CPU 内存）抢占策略。
5. **FR-5 双模式执行后端与一键对照压测**：
   - 支持 **Roofline 硬件仿真后端**（无 GPU 环境亦可精准复现百级并发与显存抢占）；
   - 支持 **PyTorch 真实分页推理后端**（在本地 RTX 4090D 24GB 上运行 `Qwen2.5-0.5B/1.5B-Instruct`，由 C++ 块表真实索引 GPU KV-Cache 张量池）；
   - 提供 Web 控制台实时可视化物理块热力图、流式对话演示、以及自动化对照压测与结果持久化。

### 2.2 非功能性需求（Non-Functional Requirements）

- **NFR-1 低延迟与高吞吐**：在多并发不等长请求场景下，Continuous Batching 相对 Static Batching 系统总吞吐提升 ≥ 1.8x；长共享前缀场景下开启 RadixPrefixCache 后平均 TTFT 降低 ≥ 40%。
- **NFR-2 内存安全与低碎片**：KV-Cache 内部碎片率控制在 `block_size / avg_seq_len`（通常 < 4%）；C++ 核心库在 Ubuntu 下通过 AddressSanitizer (ASan) 与 UBSan 零内存泄漏检测。
- **NFR-3 高可扩展性**：调度策略、抢占策略、执行后端与监控观测器完全通过抽象接口解耦，支持后续 v2.0 无缝接入 Triton/CUDA PagedAttention 自定义算子。
- **NFR-4 跨平台与可复现**：支持 Windows/Ubuntu 跨平台开发与 GitHub Actions 自动化编译测试。

---

## 3. 体系架构设计（对应论文 2.2.1）

`LolaServe` 采用经典的**四层混合分层 + 插件化适配器架构**，清晰隔离控制面、跨语言桥接层、C++ 高性能核心运行时与底层模型执行器：

```mermaid
flowchart TB
    subgraph L1["1. 展示与交互层 (Web Console / Clients)"]
        UI1["KV-Cache 物理块实时热力图"]
        UI2["流式对话 & Prefix 命中演示台"]
        UI3["对照压测实验室 (Static vs Continuous)"]
        CLI["OpenAI SDK / 压测脚本"]
    end

    subgraph L2["2. Python 控制面与网关层 (FastAPI + AsyncIO)"]
        API["REST & SSE 网关 (/v1/chat/completions)"]
        WS["WebSocket 实时指标广播 (/ws/metrics)"]
        ENG["AsyncLLMEngine 异步步进循环"]
        BENCH["BenchmarkRunner 对照实验控制器"]
        DB[("SQLite / SQLAlchemy\n请求/压测/时序快照")]
    end

    subgraph L3["3. 跨语言桥接层 (pybind11)"]
        BIND["_lolaserve_core 扩展模块\n(py::gil_scoped_release)"]
    end

    subgraph L4["4. C++17 核心运行时与双模式执行层"]
        SCHED["Scheduler 迭代调度器\n(Strategy: Static / Continuous / SJF)"]
        BM["BlockManager 分页物理块内存池\n(Object Pool + CoW + RefCount)"]
        RADIX["RadixPrefixCache 基数树前缀缓存\n(Longest Prefix Match + LRU)"]
        OBS["IEngineObserver 观测总线"]
        RUNNER["IModelRunner 执行器适配器 (Adapter)"]
        SIM["SimulatedRooflineRunner\n(CPU/CI 硬件性能模型仿真)"]
        GPU["PyTorchPagedRunner\n(RTX 4090D 真模型 + GPU KV池)"]
    end

    UI1 & UI2 & UI3 <--> API & WS
    CLI --> API
    API & BENCH --> ENG
    ENG --> DB
    ENG --> WS
    ENG <--> BIND
    BIND <--> SCHED
    SCHED --> BM
    SCHED --> RADIX
    RADIX --> BM
    SCHED --> OBS
    ENG --> RUNNER
    RUNNER --> SIM
    RUNNER --> GPU
```

---

## 4. 核心 UML 建模（对应论文 2.1 & 2.2）

### 4.1 核心类图（体现 5 大设计模式）

```mermaid
classDiagram
    class RequestState {
        <<enumeration>>
        WAITING
        RUNNING_PREFILL
        RUNNING_DECODE
        SWAPPED
        FINISHED
        ABORTED
    }

    class SequenceRequest {
        +uint64_t request_id
        +vector~int32_t~ prompt_tokens
        +vector~int32_t~ output_tokens
        +int32_t max_new_tokens
        +int32_t computed_tokens
        +int32_t cached_prefix_tokens
        +RequestState state
        +vector~int32_t~ block_table
        +transition_to(new_state)
        +total_tokens() int32_t
        +num_required_blocks(block_size) int32_t
    }

    class PhysicalBlock {
        +int32_t block_id
        +int32_t ref_count
        +bool is_gpu
        +uint64_t last_access_step
        +vector~int32_t~ token_ids
    }

    class BlockManager {
        -int32_t num_gpu_blocks_
        -int32_t num_cpu_blocks_
        -int32_t block_size_
        -vector~PhysicalBlock~ gpu_blocks_
        -queue~int32_t~ free_gpu_blocks_
        +allocate_block() int32_t
        +free_block(block_id) void
        +incref(block_id) void
        +fork_or_cow(block_id) int32_t
        +swap_out(block_table) vector~int32_t~
        +swap_in(cpu_blocks) vector~int32_t~
        +get_block_states_snapshot() vector~BlockVisualState~
    }

    class RadixPrefixCache {
        -RadixNode* root_
        -BlockManager& block_manager_
        +match_prefix(tokens) PrefixMatchResult
        +insert(tokens, block_table, step) void
        +evict(num_blocks_needed) int32_t
        +hit_rate() double
    }

    class ISchedulingPolicy {
        <<interface>>
        +schedule(waiting, running, swapped, bm, radix, cfg) ScheduleOutput
    }
    class StaticBatchPolicy
    class ContinuousFCFSPolicy
    class ContinuousSJFPolicy

    class IPreemptionPolicy {
        <<interface>>
        +preempt(victim, bm) PreemptionAction
    }
    class RecomputePreemption
    class SwapPreemption

    class IEngineObserver {
        <<interface>>
        +on_step_scheduled(step_id, output, stats) void
        +on_request_finished(req) void
    }

    class Scheduler {
        -BlockManager block_manager_
        -RadixPrefixCache radix_cache_
        -unique_ptr~ISchedulingPolicy~ policy_
        -unique_ptr~IPreemptionPolicy~ preemption_
        -vector~IEngineObserver*~ observers_
        +add_request(req) void
        +step() ScheduleOutput
        +update_after_step(generated_tokens) void
    }

    class IModelRunner {
        <<interface>>
        +execute_step(schedule_output) StepExecutionResult
        +get_kv_memory_stats() dict
    }
    class SimulatedRooflineRunner
    class PyTorchPagedRunner

    SequenceRequest --> RequestState
    Scheduler *-- BlockManager
    Scheduler *-- RadixPrefixCache
    RadixPrefixCache --> BlockManager
    BlockManager *-- PhysicalBlock
    Scheduler o-- ISchedulingPolicy
    Scheduler o-- IPreemptionPolicy
    Scheduler o-- IEngineObserver
    ISchedulingPolicy <|.. StaticBatchPolicy
    ISchedulingPolicy <|.. ContinuousFCFSPolicy
    ISchedulingPolicy <|.. ContinuousSJFPolicy
    IPreemptionPolicy <|.. RecomputePreemption
    IPreemptionPolicy <|.. SwapPreemption
    IModelRunner <|.. SimulatedRooflineRunner
    IModelRunner <|.. PyTorchPagedRunner
```

### 4.2 请求生命周期状态机图（State Pattern）

```mermaid
stateDiagram-v2
    [*] --> WAITING : 客户端提交推理请求
    WAITING --> RUNNING_PREFILL : 调度器分配 KV 物理块\n(命中 RadixCache 则跳过已缓存块)
    RUNNING_PREFILL --> RUNNING_DECODE : Prefill 计算完成，输出首个 Token (TTFT)
    RUNNING_DECODE --> RUNNING_DECODE : 逐 Token 步进，跨页边界按需申请新 Block
    RUNNING_DECODE --> WAITING : 显存不足触发 Recompute 抢占\n(释放物理块，回退等待队列)
    RUNNING_DECODE --> SWAPPED : 显存不足触发 Swap 抢占\n(KV 块换出至 CPU 内存)
    SWAPPED --> RUNNING_DECODE : GPU 物理块充足，Swap-In 恢复运行
    RUNNING_DECODE --> FINISHED : 生成 EOS 或达到 max_new_tokens\n(归还/缓存物理块至 RadixCache)
    WAITING --> ABORTED : 客户端主动取消/超时
    RUNNING_DECODE --> ABORTED : 客户端断开连接
    FINISHED --> [*]
    ABORTED --> [*]
```

### 4.3 逐 Token 迭代调度时序图（Iteration-Level Execution）

```mermaid
sequenceDiagram
    participant Client as 客户端 / Web台
    participant API as FastAPI SSE 网关
    participant Engine as AsyncLLMEngine (Python)
    participant Sched as Scheduler (C++17)
    participant Radix as RadixPrefixCache (C++)
    participant BM as BlockManager (C++)
    participant Runner as IModelRunner (4090D / Sim)

    Client->>API: POST /v1/chat/completions (stream=true)
    API->>Engine: add_request(prompt_tokens, params)
    Engine->>Sched: add_request() [via pybind11]
    loop 每个推理 Step (Iteration-Level)
        Engine->>Sched: step() [释放 GIL]
        Sched->>Radix: match_prefix(waiting_req.prompt_tokens)
        Radix-->>Sched: cached_block_ids + matched_len
        Sched->>BM: allocate_blocks(remaining_tokens)
        alt GPU 物理块不足
            Sched->>Radix: evict(needed_blocks) [淘汰 ref_count==0 叶子]
            opt 淘汰后仍不足
                Sched->>BM: preempt(victim_req) [Recompute / Swap]
            end
        end
        Sched-->>Engine: ScheduleOutput(prefill_batch, decode_batch, block_tables)
        Engine->>Runner: execute_step(ScheduleOutput)
        Runner-->>Engine: next_tokens + step_latency_ms
        Engine->>Sched: update_after_step(next_tokens)
        Sched->>Radix: insert_completed_blocks()
        Engine-->>API: yield SSE Token chunk
        API-->>Client: data: {"delta": {"content": "..."}}
    end
```

---

## 5. 设计模式应用总览（对应论文 2.2.4 其他设计）

| 设计模式 | 落地模块 | 解决的核心工程问题 |
| :--- | :--- | :--- |
| **对象池 / 享元模式 (Object Pool & Flyweight)** | `BlockManager` + `PhysicalBlock` | 预先切分固定大小物理块池，避免高频 `malloc/cudaMalloc` 与碎片；相同前缀块通过引用计数（`ref_count`）跨请求零拷贝共享，修改时触发 Copy-on-Write。 |
| **状态模式 (State Pattern)** | `SequenceRequest` + `RequestState` | 严格约束推理请求在等待、预填充、解码、换出、完成间的合法状态转换与资源清理，杜绝悬空物理块泄漏。 |
| **策略模式 (Strategy Pattern)** | `ISchedulingPolicy` & `IPreemptionPolicy` | 将“静态批处理 / 连续批处理 FCFS / 短作业优先 SJF”及“重计算 / 换出抢占”完全解耦，支持运行时动态切换以进行严格对照实验。 |
| **适配器模式 (Adapter Pattern)** | `IModelRunner` → `SimulatedRooflineRunner` / `PyTorchPagedRunner` | 屏蔽底层硬件与框架差异：CI 与无卡环境运行 Roofline 仿真，4090D 环境无缝切换 PyTorch 真实 GPU 分页推理，v2.0 可直接扩展 Triton/CUDA Kernel 后端。 |
| **观察者模式 (Observer Pattern)** | `IEngineObserver` | C++ 核心引擎在每步调度后发出事件，解耦 SQLite 日志落盘、WebSocket 前端热力图推送与压测指标统计，避免核心调度路径被 I/O 阻塞。 |

---

## 6. 核心算法设计规约（对应论文 2.3 前置设计）

1. **算法 1：分页 KV-Cache 块表分配与写时复制（Paged Block Allocation & CoW）**
   - 物理显存池化为 $N$ 个固定容量 $B$（默认 `block_size = 16`）的物理块；
   - 请求逻辑位置 $i$ 对应的物理块号为 $\text{BlockTable}[\lfloor i / B \rfloor]$，块内偏移为 $i \bmod B$；
   - 当共享物理块（$\text{ref\_count} > 1$）需要追加新 Token 时，分配新物理块、触发 CoW 拷贝指令并将原块引用计数减 1，时间复杂度 $O(1)$。
2. **算法 2：RadixTree 最长前缀匹配与 LRU 淘汰算法**
   - 以“完整物理块（长度为 $B$ 的 Token 序列）”为树边粒度构建压缩基数树；
   - **匹配**：自根节点向下匹配，单次时间复杂度 $O(L / B)$（$L$ 为 Prompt 长度），命中块全部 `incref` 锁定防淘汰；
   - **驱逐**：维护小顶堆 / LRU 链表仅追踪 `ref_count == 0` 的叶子节点，当空闲物理块不足时按最久未使用顺序回收块并剪枝，保证正在运行请求的 KV 块绝不会被误删。
3. **算法 3：Continuous Batching 迭代级调度与抢占算法**
   - 每步优先检查 `Running` 队列是否有足够块继续 Decode 1 个 Token；若不足，先调用 `RadixPrefixCache::evict()`，仍不足则按抢占策略挂起最新进入的请求（LIFO 避免饥饿）；
   - 随后在 `max_num_seqs` 与 `max_num_batched_tokens` 预算约束下，依次尝试恢复 `Swapped` 队列并接纳 `Waiting` 队列请求进入 Prefill。

---

## 7. 数据库设计（对应论文 2.2.2）

系统使用 SQLite（通过 SQLAlchemy 2.0 异步 ORM 抽象，可一键无缝切换 PostgreSQL）持久化实验配置、请求指标与时序监控数据。

### 7.1 实体关系图（ER Diagram）

```mermaid
erDiagram
    MODEL_PROFILES ||--o{ BENCHMARK_RUNS : "configures"
    MODEL_PROFILES ||--o{ INFERENCE_REQUESTS : "serves"
    BENCHMARK_RUNS ||--o{ INFERENCE_REQUESTS : "contains"
    BENCHMARK_RUNS ||--o{ ENGINE_METRICS_SNAPSHOTS : "records"

    MODEL_PROFILES {
        int id PK
        string name UK "如 Qwen2.5-1.5B-Instruct / Sim-Llama3-8B"
        string runner_type "pytorch_paged | simulated_roofline"
        int num_layers
        int num_kv_heads
        int head_dim
        int block_size "默认 16"
        int num_gpu_blocks
        datetime created_at
    }

    BENCHMARK_RUNS {
        int id PK
        int model_profile_id FK
        string name "实验名称"
        string scheduling_policy "static | continuous_fcfs | continuous_sjf"
        string preemption_policy "recompute | swap"
        bool enable_prefix_cache
        int total_requests
        float throughput_tok_s "系统总吞吐 tokens/s"
        float avg_ttft_ms "平均首字延迟"
        float p99_tpot_ms "P99 每Token生成延迟"
        float peak_kv_utilization "峰值KV块利用率"
        float prefix_cache_hit_rate "前缀缓存命中率"
        string status "running | completed | failed"
        datetime started_at
        datetime finished_at
    }

    INFERENCE_REQUESTS {
        int id PK
        string request_uid UK
        int model_profile_id FK
        int benchmark_run_id FK "可为空(在线对话请求)"
        int prompt_tokens
        int cached_prefix_tokens
        int generated_tokens
        float ttft_ms
        float tpot_ms
        float total_latency_ms
        int preemption_count
        string final_state "FINISHED | ABORTED"
        datetime created_at
    }

    ENGINE_METRICS_SNAPSHOTS {
        int id PK
        int benchmark_run_id FK "可为空(实时监控)"
        int step_id
        int running_reqs
        int waiting_reqs
        int swapped_reqs
        int gpu_blocks_used
        int gpu_blocks_total
        int shared_prefix_blocks
        float step_throughput_tok_s
        datetime recorded_at
    }
```

---

## 8. 下一步实施清单

- **Step 2（下一阶段）**：在 `cpp_core/` 中逐一实现并讲解 `types.hpp` → `block_manager` → `radix_cache` → `scheduler` → `GoogleTest` 单元测试 → `pybind11` 绑定。
- **Step 3**：实现 `python/lolaserve/` 下的 `SimulatedRooflineRunner`、`PyTorchPagedRunner`（4090D 真模型）、SQLAlchemy 数据层与 FastAPI 流式接口。
- **Step 4**：构建 Web 实时透视台、运行 4090D 对照压测实验、配置 GitHub Actions CI/CD 与 Docker。
