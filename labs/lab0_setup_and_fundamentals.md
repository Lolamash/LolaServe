# Lab 0：大模型推理引擎全景、KV-Cache 数学与 C++17 工具链速成

> **学习目标**：在写第一行代码前，先建立完整的“推理引擎世界观”，会手算 KV-Cache 显存与 Roofline 瓶颈，并看懂本项目的构建系统与测试流程。  
> **预计耗时**：2–3 小时（无需修改源码）

---

## 一、大语言模型推理到底在干什么？（面试必问基础）

### 1.1 自回归生成的两阶段：Prefill vs Decode
Transformer Decoder-only 模型（GPT / LLaMA / Qwen）生成文本时分为两个截然不同的阶段：

```text
输入 Prompt: ["请", "解释", "分页", "注意力"] (长度 L = 4)

阶段 1：Prefill（预填充）—— 并行吞掉全部 Prompt，吐出第 1 个新 Token
  输入形状: [batch, L=4]  -->  一次大矩阵乘法 (GEMM)  -->  产出 K_0..3, V_0..3 + 第 1 个输出 Token "它"
  性能瓶颈: Compute-Bound（算力受限，GPU Tensor Core 吃满）
  衡量指标: TTFT (Time To First Token，首字延迟)

阶段 2：Decode（解码）—— 每次只喂 1 个刚生成的新 Token，逐字吐完
  Step 2 输入: ["它"]  -->  读取历史 KV(0..3) + 计算 K_4, V_4  -->  产出 "借"
  Step 3 输入: ["借"]  -->  读取历史 KV(0..4) + 计算 K_5, V_5  -->  产出 "鉴"
  性能瓶颈: Memory-Bandwidth-Bound（显存带宽受限！每次算 1 个 Token 却要把整套模型权重 + 历史 KV 全从显存搬一遍）
  衡量指标: TPOT (Time Per Output Token，每字耗时)
```

### 1.2 动手算一道大厂面试必考题：KV-Cache 显存公式

假设模型参数为：
- 层数 $N_{\text{layers}}$
- KV 注意力头数 $N_{\text{kv\_heads}}$（采用 GQA 分组查询注意力时远小于 Query 头数）
- 单头维度 $D_{\text{head}}$
- 精度字节数 $S_{\text{dtype}}$（FP16 / BF16 为 **2 字节**）

那么**单个 Token** 的 KV-Cache（包含 Key 和 Value 两个张量，所以乘以 `2`）占用的显存为：

$$\text{Bytes per Token} = 2 \times N_{\text{layers}} \times N_{\text{kv\_heads}} \times D_{\text{head}} \times S_{\text{dtype}}$$

**现场代入你的真机模型 `Qwen3-1.7B` 算一遍：**
- $N_{\text{layers}} = 28$，$N_{\text{kv\_heads}} = 8$，$D_{\text{head}} = 128$，BF16 ($S = 2$ bytes)
- 单 Token 大小：$2 \times 28 \times 8 \times 128 \times 2 = 114{,}688\text{ B} = 112\text{ KB/token}$
- 1 个物理块（`block_size = 16`）：$112\text{ KB} \times 16 = 1.75\text{ MB/block}$
- 预分配 `128` 块物理块池：$128 \times 1.75\text{ MB} = 224\text{ MB}$

再算一个 **LLaMA-3-8B / Qwen2.5-7B** 在高并发（比如 64 并发 × 4096 上下文）时的显存：往往轻松飙到 **十几个 GB**，直接成为单卡并发上限的头号瓶颈！

### 1.3 传统朴素服务的三大痛点（也就是你即将手写的三大模块）
1. **显存碎片（→ Lab 1 `BlockManager`）**：传统做法按 `max_seq_len` 预先分配连续大数组，实际输出短时浪费 60%+ 显存。解法：学操作系统虚拟内存分页，切分成 `block_size = 16` 的固定物理块按需分配，并用块表映射。
2. **公共前缀重复算（→ Lab 2 `RadixPrefixCache`）**：多轮对话、System Prompt 每次重算 Prefill。解法：把已算完的满物理块挂进前缀树，下次命中直接复用显存块，跳过 Prefill 计算。
3. **静态批处理气泡（→ Lab 3 `Scheduler`）**：一批 8 条请求里 7 条生成 10 个字就完了，却要干等第 8 条生成 200 个字。解法：每个 Token 步进重新组批（Continuous Batching），谁结束谁立刻腾出槽位给新请求。

---

## 二、为什么是 C++17 + pybind11 + Python 混合架构？

很多初学者会疑惑：既然 PyTorch 是 Python 的，为什么 vLLM / SGLang / TensorRT-LLM 核心都要写 C++？

- **Python 的强项**：异步网络服务（FastAPI / SSE / WebSocket）、ORM 落库、调用 PyTorch / HuggingFace 生态。
- **Python 的软肋**：每个 Decode Step 只有几毫秒，如果在循环里用纯 Python 维护上万个物理块对象、前缀树哈希查找和三队列调度，对象分配开销 + **GIL（全局解释器锁）**会直接把调度耗时拉成瓶颈。
- **LolaServe 的分工**：
  - `cpp_core/`（**控制面**）：纯 C++17 管理元数据账本（块号、引用计数、前缀树、调度计划），零依赖 GPU，可以在 CPU 上用 **AddressSanitizer (ASan)** 把内存泄漏和越界查得干干净净。
  - `python/lolaserve/`（**服务面 & 数据面**）：用 `pybind11` 在零拷贝/释放 GIL 下调用 C++，然后由 `PyTorchPagedRunner` 按照 C++ 下发的块表和拷贝指令操作真实 RTX 4090D 显存。

---

## 三、C++17 & CMake 核心语法速查（给基础薄弱同学的 5 分钟补课）

在进入 Lab 1 前，先认识本项目反复出现的 6 个 C++17 惯用法：

| 写法 | 什么意思 | 在本项目里的作用 |
| :--- | :--- | :--- |
| `std::int32_t` / `std::uint64_t` | 固定位宽整数 | 跨平台和 `pybind11` 绑定不踩 `int`/`long` 位宽坑 |
| `enum class RequestState : std::uint8_t` | 强类型枚举 | 不会隐式转成 `int`，防止状态和块号混传 |
| `std::vector<T>` / `std::deque<T>` | 动态数组 / 双端队列 | `deque` 支持 $O(1)$ 头尾弹出（空闲块池、调度队列） |
| `std::unique_ptr<RadixNode>` | 独占智能指针 | 离开作用域或从 `map` 里 `erase` 时自动 `delete`，杜绝内存泄漏 |
| `std::shared_ptr<SequenceRequest>` | 引用计数智能指针 | 请求对象同时被队列和 `active_index_` 引用，最后一人释放时自动销毁 |
| `noexcept` / `const` / `std::move` | 不抛异常 / 只读 / 移动语义 | 避免无谓深拷贝，提升性能并让编译器做严格检查 |

---

## 四、Lab 0 动手任务：跑通工具链与基线检查

在 Ubuntu 环境下进入仓库目录，确认当前处于 `labs` 分支：

```bash
git branch            # 应该看到 * labs
./scripts/check_lab.sh 0
```

`check_lab.sh 0` 会完成以下验证：
1. 使用 CMake + Ninja + **ASan/UBSan** 编译全部 `labs` 挖空骨架（验证骨架代码在 `-Wall -Wextra -Wpedantic` 下 **零警告编译通过**）。
2. 运行测试并展示当前各关待完成状态（此时 Lab 1–3 用例会抛出 `TODO(Lab X)`，这是完全正常的起点！）。

### 阅读导览清单（写 Lab 1 前请花 15 分钟通读以下头文件）
1. `cpp_core/include/lolaserve/types.hpp`（重点看 `RequestState`、`PhysicalBlock`、`SequenceRequest`）
2. `cpp_core/include/lolaserve/block_manager.hpp`（看懂所有公开方法的契约注释）
3. `cpp_core/tests/test_block_manager.cpp`（学会“测试驱动学习”：先看测试怎么调你的函数，再动手写！）

---

## 五、Lab 0 自检思考题（面试热身）
1. 为什么 Decode 阶段加大 Batch Size 能显著提高 GPU 吞吐量，却几乎不会成倍增加单步延迟？
   - *提示*：Decode 是显存带宽受限，Batch=1 和 Batch=16 都要把整套模型权重从 HBM 读一次，加大 Batch 相当于把“搬一次权重”的成本摊薄到多条请求上（提高算术强度 Arithmetic Intensity）。
2. 如果 `Qwen2.5-7B` 有 28 层、4 个 KV Head、Head Dim 128、BF16 精度，单卡剩余 8 GB 显存全用来放 KV-Cache，最多能存多少个 Token？
   - *自己算完再核对*：单 Token = `2 * 28 * 4 * 128 * 2 = 57,344 B = 56 KB`，`8 GB / 56 KB ≈ 149,796 tokens`（约 9,362 个 `block_size=16` 的物理块）。

准备好了吗？打开 **[Lab 1 讲义](lab1_paged_kv_block_manager.md)**，开始写你的第一行 C++17 推理内核代码！
