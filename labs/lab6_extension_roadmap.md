# Lab 6（进阶选修 / 简历差异化）：Chunked Prefill 与 Triton PagedAttention 算子路线图

> **定位**：当你已经独立通关 Lab 1–5 并且能流畅讲清整套引擎后，可以任选下面 1～2 个进阶方向继续往 LolaServe v2.0 演进。**随便做透其中 1 个，简历在 AI Infra 实习筛选里就会直接拉开差距。**

---

## 方向 A（工程回报最高，约 3–5 天）：实现 Chunked Prefill（vLLM v1 / Sarathi-Serve 核心）

### 为什么面试官必问 Chunked Prefill？
在 Lab 3 的对照实验里，你已经观察到一个经典现象：
- 开启 Continuous Batching 后，虽然吞吐提升 70.4%，但 **P99 TPOT 从 4.53 ms 恶化到了 10.33 ms**；
- 根因：如果某条新请求带着 4096 Token 的超长 Prompt 进 Prefill，整批正在 Decode 的用户都要干等它一次算完 4096 Token，造成明显卡顿（Prefill-Decode Interference）。

### 改造蓝图（仅需改 `Scheduler::step()` + `commit_step_outputs()`）
1. 在 `SchedulerConfig` 新增 `chunked_prefill_size`（例如 `256`）和开关 `enable_chunked_prefill`；
2. 在 `Phase 3` 准入等待请求时，不再因为 `uncached_tokens > token_budget` 就直接放弃准入，而是只切出 `chunk = min(uncached_tokens, token_budget, chunked_prefill_size)` 个 Token 放进 `info.input_tokens`；
3. 在 `commit_step_outputs` 中，只有当 `req->computed_tokens == req->total_tokens()`（全部 Prefill 块都算完）时，才真正把采样出的第 1 个 Token 塞进 `output_tokens` 并转入 `RUNNING_DECODE`；否则继续停留在 `RUNNING_PREFILL` 等待下一轮继续吃下一块！
4. **量化验收（写进简历的数据）**：构造混合负载（1 条 2048-Token 长 Prompt + 8 条短 Decode 请求），在压测实验室对比开启前后的 **P99 TPOT 降幅**（通常可压低 50%–70%）。

---

## 方向 B（硬核算子加分，约 1 周）：用 OpenAI Triton 手写简易 PagedAttention Decode 算子

### 为什么要写它？
你在 Lab 5 的 `PyTorchPagedRunner` 里用 `_gather_past_kv` 把离散物理块搬成连续张量再调 `model()`——面试官一定会顺势追问：“*为什么不直接在物理块上算 Attention？*”  
如果你能掏出自己用 Triton 写的 80 行 `paged_attention_decode_kernel`，并拿 PyTorch 基准做过数值精度误差（`< 1e-3`）和 `Nsight Systems` / CUDA Event 耗时对比，含金量极高！

### 最小可落地步骤
1. 先写一个独立的 `python/lolaserve/kernels/triton_paged_attn.py`：
   - 输入：`q [batch, num_q_heads, head_dim]`、`k_cache / v_cache [num_blocks, num_kv_heads, block_size, head_dim]`、`block_tables [batch, max_blocks]`、`context_lens [batch]`；
   - 每个 Triton Program 负责 `(batch_idx, q_head_idx)`，映射 GQA 头 `kv_head_idx = q_head_idx // (num_q_heads // num_kv_heads)`；
   - 按 `block_idx` 循环遍历物理块表，用 **Online Softmax（FlashAttention 递推公式 `m_i, l_i, acc`）** 在片上 SRAM 累加注意力输出，全程零显存 Gather！
2. 写一份 `python/tests/test_triton_paged_attn.py`：
   - 与 PyTorch 标准 Gather + `scaled_dot_product_attention` 对比数值精度（`torch.allclose(..., atol=1e-2, rtol=1e-2)`）；
   - 在你的 RTX 4090D 上测试 `batch=16, seq_len=1024/2048/4096` 下的微秒级延迟加速比。

---

## 方向 C（系统与性能剖析）：CUDA Graph + Nsight Systems 火焰图分析
- 使用 `nsys profile -o lolaserve_4090d python -m lolaserve.cli ...` 抓取 RTX 4090D 真机推理时间线；
- 在报告里识别出 CPU Python 调度空泡（Kernel Launch Overhead）、Gather/Scatter 显存拷贝占比和真实 GEMM 计算占比——面试时直接讲你用 `nsys` 定位瓶颈的过程，极其受面试官欢迎！

---

## 简历项目写法参考（等你通关 Lab 1–5 后可用）

> **LolaServe — 轻量级大语言模型推理调度与分页 KV-Cache 引擎（C++17 / pybind11 / PyTorch / CUDA）**
> - **架构设计**：设计“C++17 核心调度引擎 + pybind11（GIL 释放）+ FastAPI 异步控制面 + 真实 GPU 分页执行器”四层架构，参考 vLLM 与 SGLang 独立实现 Paged KV-Cache、块粒度 RadixTree 前缀缓存及迭代级连续批处理。
> - **内存与缓存优化**：基于四态互斥不变量实现 O(1) 物理块分配、Copy-on-Write 与 GPU↔CPU 事务性 Swap，并实现支持安全叶子级联 LRU 淘汰的块粒度 RadixPrefixCache；通过 GoogleTest + ASan/UBSan 全量 14 项测试零内存泄漏验证。
> - **实测性能**：标准 24 并发混合负载下，较静态批处理实现 **2.28× 吞吐提升** 与 **82.1% TTFT 降幅**（前缀命中率 67.13%）；在本地 RTX 4090D (24 GB) 上部署 `Qwen3-1.7B`，实现真实 6 维 GPU 物理块张量池与 UTF-8 增量防乱码流式输出，多轮对话前缀命中率 **95.7%**，首字延迟 **11.59 ms**。
