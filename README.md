# LolaServe

> **LolaServe** —— 面向大语言模型服务的轻量级分页 KV-Cache 内存管理与连续批处理推理引擎（C++17 Core + `pybind11` + Python FastAPI + 实时可视化透视台）。

## 项目亮点

- **C++17 核心调度与内存引擎**：参考 vLLM / SGLang 工业级架构，手写 **Paged KV-Cache 物理块内存池（含引用计数与 Copy-on-Write）**、**RadixTree 前缀缓存复用与 LRU 淘汰**、**Continuous Batching（逐 Token 连续批处理与抢占调度）**。
- **Python / C++ 混合架构**：通过 `pybind11` 将 C++ 调度/内存内核封装为 Python 原生模块（支持释放 GIL），兼顾底层极致性能与上层 AI 生态扩展性。
- **双模式执行后端（Adapter Pattern）**：
  - `SimulatedRooflineRunner`：基于 Roofline 模型的高精度延迟/显存仿真后端，支持无 GPU 环境（Windows / GitHub Actions CI）进行百级并发压测与机理验证。
  - `PyTorchPagedRunner`：支持在本地 **RTX 4090D (24GB)** 上真实挂载开源小模型（如 `Qwen2.5-0.5B/1.5B-Instruct`），通过真实 GPU 分页 KV-Cache 张量池完成流式推理。
- **全链路可视化与数据持久化**：SQLite/SQLAlchemy 持久化请求与压测记录，配套 Web 透视大盘实时展示 KV-Cache 物理块分配热力图、前缀命中率与吞吐/TTFT 对比曲线。

## 文档导航

- 📐 [系统架构、UML 与数据库设计文档](docs/ARCHITECTURE.md)
- 🐧 [Windows ↔ Ubuntu 双系统无缝交接与编译指南](docs/UBUNTU_HANDOFF.md)

## 项目结构

```text
.
├── CMakeLists.txt              # C++17 核心库、pybind11 扩展与 GoogleTest 构建配置
├── pyproject.toml              # Python 依赖与工程配置
├── docs/                       # 架构设计、UML、数据库与双系统交接文档
├── cpp_core/                   # C++17 核心引擎（BlockManager / RadixCache / Scheduler）
│   ├── include/lolaserve/
│   ├── src/
│   ├── bindings/
│   └── tests/
├── python/lolaserve/           # Python 控制面（AsyncEngine / Runners / DB / FastAPI）
├── frontend/                   # Web 实时透视大盘
├── scripts/                    # Ubuntu 初始化、编译测试与压测脚本
└── .github/workflows/          # GitHub Actions CI/CD 流水线
```

## 开发阶段路线图

- [x] **Step 1**：项目骨架、架构与 UML 设计文档、双系统交接指南
- [ ] **Step 2**：C++17 核心引擎（BlockManager / RadixPrefixCache / Scheduler）与 GoogleTest 单测
- [ ] **Step 3**：`pybind11` 桥接、双模式执行后端（Roofline 仿真 + 4090D PyTorch 真模型）、FastAPI 与数据库
- [ ] **Step 4**：Web 可视化透视台、自动对照压测实验、GitHub Actions CI/CD 与 Docker
- [ ] **Step 5**：课程论文整理与 v2.0 深度演进（Triton/CUDA Kernel、Chunked Prefill、Nsight Profiling）
