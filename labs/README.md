# LolaServe-Edu：从零手写大模型推理引擎实战课程

欢迎来到 **LolaServe 教学实验分支（`labs`）**！

这套课程参照 CMU 15-445（BusTub）与 Stanford CS336 的实验设计方式，把 LolaServe 拆解为 **6 关循序渐进的动手实验（Lab 0 ～ Lab 5）+ 1 关简历加分进阶（Lab 6）**。你将在 `labs` 分支上亲手补全每一行核心算法代码，用真实工业级单元测试（GoogleTest + AddressSanitizer + Pytest）逐关验收，最终在自己的 **RTX 4090D** 上跑起自己亲手写出来的大模型推理引擎。

---

## 1. 分支与学习工作流（Git 最佳实践）

本仓库采用双分支结构，既保证简历主页完整可运行，又方便你逐行手写刷关：

- **`main` 分支（只读参考答案）**：完整可运行、GitHub Actions CI 全绿的工程实现。**不要在 `main` 上做作业。**
- **`labs` 分支（当前分支，作业骨架）**：所有核心函数体已挖空并留好 `TODO(Lab X)` 分步提示，但保持完整头文件、测试套件与零警告编译。

### 推荐日常节奏（每关只需 4 步）
1. **读讲义**：打开对应 `labs/labX_*.md`，先吃透原理图、C++/Python 前置语法和核心不变量。
2. **写代码**：打开讲义指定的源码文件，搜索 `TODO(Lab X)`，逐个函数手写实现。
3. **跑评测**：在 Ubuntu 下执行本地一键判题脚本：
   ```bash
   ./scripts/check_lab.sh 1   # 只跑 Lab 1 对应的单元测试 + ASan 内存泄漏检测
   ```
4. **复盘 & 提交**：每通过一关就做一次 Git 提交记录自己的进度：
   ```bash
   git add -p
   git commit -m "Complete Lab 1: BlockManager & Paged KV-Cache"
   ```

### 卡住时如何“优雅偷看答案”（而不破坏自己的修改）
```bash
# 查看 main 分支里某个文件的完整参考实现（只看，不覆盖当前文件）
git show main:cpp_core/src/block_manager.cpp

# 对比你当前写的代码和参考答案之间的差异
git diff main -- cpp_core/src/block_manager.cpp
```

> **学习铁律**：卡住超过 20 分钟时，先重读讲义里的「核心不变量」和「常见坑」；如果仍没头绪，把你的报错或思路直接发给我做 Code Review，**不要直接整文件复制 `main`**——能讲清每一行为什么这么写，面试官追问三层才不会被问倒。

---

## 2. 课程大纲与 AI Infra 面试考点映射

| 关卡 | 主题 | 你要手写的文件 | 验收标准 | 对应大厂 AI Infra 面试高频考点 |
| :--- | :--- | :--- | :--- | :--- |
| **[Lab 0](lab0_setup_and_fundamentals.md)** | 推理引擎全景、KV-Cache 数学与 C++17/CMake/Git 速成 | 无需写代码（阅读 + 跑通工具链） | 理解 Prefill/Decode、手算显存、能跑 `./scripts/check_lab.sh 0` | Prefill vs Decode 瓶颈、KV-Cache 显存公式、Roofline 模型、为什么用 C++ + Python |
| **[Lab 1](lab1_paged_kv_block_manager.md)** | 请求状态机 & 分页 KV-Cache 内存池（PagedAttention 控制面） | `types.hpp`、`block_manager.cpp` | GoogleTest **#1–#7** 全绿 + ASan 零泄漏 | 显存内部碎片 60%+ 根因、逻辑块表映射、四态防泄漏、Copy-on-Write、Swap 事务回滚 |
| **[Lab 2](lab2_radix_prefix_cache.md)** | 块粒度基数树前缀缓存（SGLang RadixAttention） | `radix_cache.cpp` | GoogleTest **#8–#10** 全绿 + ASan 零泄漏 | 前缀复用原理、为什么至少留 1 Token 进 Prefill、为什么只能淘汰 `ref==0` 叶子节点 |
| **[Lab 3](lab3_continuous_batching_scheduler.md)** | 迭代级连续批处理调度器与抢占策略（Orca / vLLM） | `scheduler.cpp` | GoogleTest **#11–#14** 全绿（14/14 通关！） | Static vs Continuous 气泡消除、三队列调度顺序、LIFO 抢占、Recompute vs Swap 权衡 |
| **[Lab 4](lab4_pybind_and_async_engine.md)** | pybind11 GIL 释放与异步流式引擎 | `pybind_module.cpp`、`async_engine.py` | Release 扩展加载 + Pytest 2/2 全绿 + 压测曲线达标 | Python GIL 阻塞机制、`call_guard`、异步事件唤醒、`asyncio.to_thread`、UTF-8 流式乱码 |
| **[Lab 5](lab5_gpu_paged_runner.md)** | RTX 4090D 真机 GPU 分页 KV 执行器 | `pytorch_paged_runner.py` | 4090D 实机跑通 `Qwen3-1.7B`，前缀命中率 > 90% | 6 维物理块张量布局、GQA 维度、Gather/Scatter 拷贝开销、为何生产级需要融合算子 |
| **[Lab 6](lab6_extension_roadmap.md)** | *(选修/简历差异化)* Chunked Prefill & Triton PagedAttention 算子 | 自主扩展设计 | 压低 P99 TPOT / 消除 Gather-Scatter 拷贝 | vLLM v1 Chunked Prefill 预算切分、FlashDecoding / Triton SRAM 分块归约 |

---

## 3. 给你的建议进度表（2～3 周吃透）

- **第 1–2 天**：完成 **Lab 0**（补齐 C++17 / CMake / Roofline / KV-Cache 公式基础）
- **第 3–5 天**：完成 **Lab 1**（重点突破：指针/引用、`std::deque`、引用计数、CoW、ASan 调试）
- **第 6–7 天**：完成 **Lab 2**（重点突破：`std::unique_ptr` 所有权树、DFS 递归与安全删除）
- **第 8–10 天**：完成 **Lab 3**（重点突破：三阶段调度主循环、策略模式、真实并发抢占 Bug 复盘）
- **第 11–12 天**：完成 **Lab 4**（重点突破：pybind11、GIL、`asyncio` 并发与 UTF-8 字节流）
- **第 13–14 天**：完成 **Lab 5**（在 RTX 4090D 上点亮自己亲手写的推理引擎！）
- **第 3 周起**：按 **Lab 6** 挑选 1 个进阶特性写进简历，并做一次模拟 AI Infra 技术面试。
