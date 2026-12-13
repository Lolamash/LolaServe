# Lab 4：pybind11 跨语言桥接（GIL 释放）与异步流式控制面

> **核心对标**：vLLM `AsyncLLMEngine` + C++ 扩展绑定工程实践  
> **要手写的文件**：
> 1. `cpp_core/bindings/pybind_module.cpp`（暴露 `Scheduler` 与核心结构体，显式释放 GIL）
> 2. `python/lolaserve/engine/async_engine.py`（核心异步步进流程 + 多字节 UTF-8 流式防乱码缓冲）  
> **前置要求**：已通关 Lab 1–3（14/14 C++ 单测全绿）  
> **验收命令**：`./scripts/check_lab.sh 4`（Release 编译 `_lolaserve_core.so` + 断言 `USING_CPP_CORE == True` + Pytest 2/2 全绿！）

---

## 一、核心原理：为什么混合架构必须关心 GIL、事件循环与 UTF-8？

### 1.1 Python GIL 与 `py::call_guard<py::gil_scoped_release>()`
CPython 同一时刻只允许一个线程执行 Python 字节码（GIL 锁）。  
当你用 `pybind11` 把 C++ 的 `Scheduler::step()` 暴露给 Python 时：
- **默认行为**：C++ 执行期间**一直霸占着 GIL**！此时 FastAPI 所在的事件循环线程、WebSocket 心跳、其他后台线程全部卡死。
- **正确做法**：对纯 C++ 计算密集且不触碰任何 `py::object` 的方法，加上 `py::call_guard<py::gil_scoped_release>()`：
  ```cpp
  .def("step", &Scheduler::step, py::call_guard<py::gil_scoped_release>())
  ```
  pybind11 会在进入 C++ 函数前自动释放 GIL，函数返回（或抛异常）时通过 RAII 自动重新获取 GIL。

### 1.2 `AsyncLLMEngine` 的高并发异步设计
```text
客户端 A (SSE) ──┐
客户端 B (SSE) ──┼──> generate_stream(): 投递请求 + 建独立 asyncio.Queue + wakeup.set()
WebSocket 监控 ──┘                           │
                                             ▼
                        单一后台协程 _engine_loop() (按需唤醒，空载 0% CPU):
                        1. async with self._lock:
                        2.   sched_out = self.scheduler.step()            # C++ 调度
                        3.   exec_res = await asyncio.to_thread(...)      # 模型前向丢后台线程，不阻塞事件循环！
                        4.   commit_res = self.scheduler.commit_step_outputs(...)
                        5.   逐请求更新 TTFT/TPOT + UTF-8 安全切片 + 写入各自 Queue
                        6. await self._broadcast_ws(payload)              # 锁外广播监控
```

### 1.3 真实线上高频 Bug：中文 BPE 流式输出为什么会出现 ``（`U+FFFD`）？
在 Qwen3 / LLaMA-3 等 Byte-Level BPE 词表中，一个 UTF-8 占 3 字节的生僻汉字或 Emoji 可能被拆成 **2 个或 3 个 Token**！
- 如果每吐出 1 个 Token 就单独 `decode([tok_id])`，第 1 个半截字节无法构成合法 UTF-8，tokenizer 就会吐出替代字符 **`\ufffd`（）**，前端立刻乱码！
- **解法（增量前缀缓冲）**：
  1. 维护每个请求的完整已生成 ID 列表 `st.generated_token_ids` 和已发给前端的文本 `st.emitted_text`；
  2. 每次全量解码 `full_text = self.runner.decode(st.generated_token_ids)`；
  3. 如果 `is_done` 或 `not full_text.endswith("\ufffd")`：说明当前 UTF-8 字节已闭合！切片出新增部分 `text_piece = full_text[len(st.emitted_text):]`，并更新 `st.emitted_text = full_text`；
  4. 否则（末尾还是未闭合的 `\ufffd`）：本步 `text_piece = ""`，等下一个 Token 拼齐后再一次性推出完整汉字！

---

## 二、分步实现任务清单

### Task 4.1：`cpp_core/bindings/pybind_module.cpp`
我们保留了全部枚举和大部分只读数据结构绑定，你需要补全最核心的 3 块绑定：
1. `SchedulerConfig`（可读写的 5 个配置字段：`max_num_seqs`、`max_num_batched_tokens`、`enable_prefix_cache`、`scheduling_policy`、`preemption_policy`）。
2. `ScheduleOutput`（只读字段 `step_id`、`prefill_seqs`、`decode_seqs`、`cow_ops`、`blocks_to_swap_out`、`blocks_to_swap_in`、`num_preempted`、`total_batched_tokens` 及方法 `is_empty`）。
3. `Scheduler` 类绑定：
   - 构造函数 `(num_gpu_blocks, num_cpu_blocks, block_size, config=SchedulerConfig{})`；
   - `add_request`、`abort_request`、`has_unfinished_requests`、`current_step`、`get_metrics`、`get_block_states_snapshot`；
   - **`step` 和 `commit_step_outputs` 必须挂载 `py::call_guard<py::gil_scoped_release>()`**！

### Task 4.2：`python/lolaserve/engine/async_engine.py`
你需要补全以下 2 个方法（都在 `_engine_loop` 附近标有 `TODO(Lab 4)`）：
1. `_decode_stream_piece(self, st: _ActiveRequestStream, tok_id: int, is_done: bool) -> str`：
   - 实现 1.3 节的 UTF-8 增量安全流式缓冲（当 `self.runner.runner_type == "pytorch_paged"` 时使用全量增量缓冲检查 `\ufffd`，仿真模式直接调 `decode_token(tok_id)`）。
2. `_run_single_step(self)`：
   - 在 `_lock` 保护下完成：`scheduler.step()` → 若 `is_empty()` 轻睡返回 → `await asyncio.to_thread(self.runner.execute_step, sched_out)` → `scheduler.commit_step_outputs(exec_res.generated_tokens)` → 更新每条流的 TTFT / TPOT 遥测、推入 `TokenChunk`、结束时异步持久化落库 → 记录 `_recent_step_history` 并返回 `payload` 供锁外广播。

---

## 三、运行本关评测

```bash
./scripts/check_lab.sh 4
```

`check_lab.sh 4` 会自动完成：
1. Release 模式编译原生 C++17 扩展 `_lolaserve_core.so`（不带 ASan，避免和 Python 解释器 `LD_PRELOAD` 冲突）；
2. 断言 `from lolaserve.core_bridge import USING_CPP_CORE; assert USING_CPP_CORE`（确认真正加载了你编译的 C++ 核心而不是 Python fallback）；
3. 运行 `pytest -v` 验证 FastAPI `/v1/chat/completions` 流式接口、前缀缓存命中、SQLite 落库以及三组对照压测增益（Continuous > Static 且 Radix 命中率 > 35%）。

通关后你就可以启动浏览器看自己写的引擎跑出 4 色热力图和压测柱状图了：
```bash
uvicorn lolaserve.api.app:app --host 0.0.0.0 --port 8000
```

---

## 四、AI Infra 面试真题复盘
1. **Q：为什么不把 ASan 编译进 Python C++ 扩展（`.so`），而是把 C++ ASan 测试和 Release pybind11 构建拆成两套？**
   - *要点*：ASan 运行时库必须在进程启动最早期加载（`LD_PRELOAD=libasan.so`），直接被普通 `python` 进程 `dlopen` 加载会报初始化顺序错误；工程上通常用纯 C++ GoogleTest 跑 ASan/UBSan，用 Release 无插桩构建 Python 扩展。
2. **Q：FastAPI 事件循环里直接同步调 `model.forward()`（GPU 前向）会有什么后果？怎么避免？**
   - *要点*：会彻底阻塞单线程 `asyncio` 事件循环，导致其他并发客户端连接超时、WebSocket 监控断线、健康检查 `/api/health` 无响应。必须用 `asyncio.to_thread` 放进工作线程（PyTorch 底层 CUDA/C++ 算子会释放 GIL）或拆到独立 Worker 进程。
3. **Q：SSE 流式接口传输中文时出现 `` 乱码怎么定位与修复？**
   - *要点*：Byte-level BPE 把单个多字节 UTF-8 字符切到了相邻两个 Token；在流式输出层维护已生成 `token_ids` 累加缓冲，检查解码结果末尾是否含 `U+FFFD`，未闭合则暂缓推送等待下一个 Token。

通关后进入最后一关主线 **[Lab 5：RTX 4090D 真机 GPU 分页执行器](lab5_gpu_paged_runner.md)**！
