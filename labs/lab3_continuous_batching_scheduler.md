# Lab 3：迭代级连续批处理调度器与抢占策略（Orca / vLLM Scheduler）

> **核心对标**：Orca (OSDI '22) & vLLM `Scheduler`  
> **要手写的文件**：`cpp_core/src/scheduler.cpp`（策略类 + 核心三阶段 `step()` + `commit_step_outputs()`）  
> **前置要求**：已通关 Lab 1 & Lab 2  
> **验收命令**：`./scripts/check_lab.sh 3`（通过 GoogleTest **#11–#14**，至此全部 **14/14** C++ 测试全绿！）

---

## 一、核心原理：三队列与三阶段迭代调度

### 1.1 Static Batching vs Continuous Batching 的本质区别
```text
Static Batching（按请求组批，气泡严重）：
  Req A (短, 2 tokens): [P][D][D][...干等...][...干等...]
  Req B (长, 5 tokens): [P][D][D][D][D][D]
  Req C (新到达):        [......被迫等待整批结束......][P][D]   --> 总步数拉长、TTFT 暴涨

Continuous Batching（逐 Token 迭代组批，零气泡）：
  Req A (短, 2 tokens): [P][D][D] ✓ 立刻退出释放槽位！
  Req B (长, 5 tokens): [P][D][D][D][D][D]
  Req C (新到达):                 [P][D] ✓ 马上插队进同一批！   --> 吞吐翻倍、TTFT 骤降
```

在我们的 `Scheduler` 中，策略差异通过**策略模式（Strategy Pattern）**完全解耦到 `ISchedulingPolicy`：
- `StaticBatchPolicy::can_admit_waiting(running, swapped)`：仅当 `running == 0 && swapped == 0` 才准入新请求；
- `ContinuousFCFSPolicy::can_admit_waiting(running, swapped)`：只要 `swapped == 0`（没有被换出的老请求在排队），每步都允许新请求插队；
- `ContinuousSJFPolicy::pick_next_waiting_index(waiting)`：在等待队列中选 `total_tokens() + max_new_tokens` 最小的短作业优先准入，缓解队头阻塞（Head-of-Line Blocking）。

### 1.2 单步 `Scheduler::step()` 的严格三阶段顺序
为什么一定要按 **Phase 1 (Decode) → Phase 2 (Swap-In) → Phase 3 (Prefill)** 的顺序调度？
1. **Phase 1（优先推进正在解码的 `running_`）**：已经生成了一半的请求如果长期得不到槽位会堆积显存、拖垮所有人的尾延迟。为每条 `running_` 请求调用 `block_manager_.allocate_decode_slot()` 预留 1 个槽位。
2. **Phase 2（如果本步没发生抢占，再恢复 `swapped_` 换出请求）**：被换出到 CPU 的请求比刚到达的 `waiting_` 请求更老，必须优先在有 `+1` 块余量（留给紧接着的 1 个 decode 槽位）时 `swap_in` 回来。
3. **Phase 3（如果本步没发生抢占且策略允许，才准入 `waiting_` 做 Prefill）**：依次匹配 `RadixPrefixCache`、检查 `token_budget` 和显存，成功则转入 `RUNNING_PREFILL`！

### 1.3 经典工程踩坑复盘：紧显存下的 LIFO 抢占陷阱（真实 CI 报错案例！）
假设 GPU 只有 **3 块**物理内存（`block_size = 4`），两条请求 `req 1`（老）和 `req 2`（新）同时运行，各占 1 块：
- 某步两者同时跨块边界，都需要第 2 块，但空闲池只剩 **1 块**：
  1. 先出队的 `req 1` 抢到了最后 1 块，顺利进入 `next_running`；
  2. 接着出队的 `req 2` 申请失败，此时 `running_` **已经空了**！
- **❌ 错误做法**：去踢 `next_running.back()`（把先到达且已分配好槽位的 `req 1` 踢掉！）——这既违背了 FCFS 优先级，又会导致 `req 1` 的块表已经改过而难以干净回滚！
- **✅ 正确做法（LIFO 保护老请求）**：
  - 如果 `running_` 非空 → 抢占 `running_.back()`（队尾最年轻、尚未步进的请求）；
  - 如果 `running_` 已空但 `next_running` 非空 → 说明 `req` **自己**就是最年轻的请求，且它的 `allocate_decode_slot` 失败时没有改过块表，直接抢占 **`req` 自身**！
  - 如果 `running_` 和 `next_running` 都空 → 单条请求自身就超过了整个 GPU 显存上限，安全调用 `finish_request(req, RequestState::ABORTED)`。

---

## 二、分步实现任务清单（`cpp_core/src/scheduler.cpp`）

### Task 3.1：两个抢占策略与 SJF 选取策略
1. `RecomputePreemptionPolicy::preempt(...)`：
   - 调用 `bm.free_sequence(victim)` 释放其全部 GPU/CPU 块；
   - 重置 `computed_tokens = 0, cached_prefix_tokens = 0`，`++victim.preemption_count`；
   - `victim.transition_to(RequestState::WAITING)`，插回 **`waiting.push_front(...)`**（插队首，保证被抢占的老请求下次最先重算！）。
2. `SwapPreemptionPolicy::preempt(...)`：
   - 优先调用 `bm.swap_out(victim, swap_out_mappings, current_step)`；
   - 成功则 `++victim.preemption_count`，`victim.transition_to(RequestState::SWAPPED)`，`swapped.push_back(...)`；
   - **平滑降级**：若 CPU 交换池也不够，构造临时 `RecomputePreemptionPolicy` 回退为重算！
3. `ContinuousSJFPolicy::pick_next_waiting_index(waiting)`：
   - 遍历 `waiting`，返回 `total_tokens() + max_new_tokens` 最小者的下标。

### Task 3.2：辅助函数 `ensure_gpu_blocks(needed)`
- 如果 `block_manager_.can_allocate_gpu(needed)` 直接返回 `true`；
- 否则算出缺口 `deficit = needed - block_manager_.num_free_gpu_blocks()`，调用 `radix_cache_.evict(deficit)` 回收冷前缀缓存，再重新检查 `can_allocate_gpu(needed)`。

### Task 3.3：三阶段主循环 `Scheduler::step()`
1. `++current_step_`，初始化 `ScheduleOutput out` 和 `token_budget = config_.max_num_batched_tokens`。
2. **Phase 1（Decode + 淘汰 + LIFO 抢占）**：
   - 循环弹出 `running_.front()`，取 `token_to_decode = req->output_tokens.back()`；
   - 调 `allocate_decode_slot`；若失败，先循环尝试 `radix_cache_.evict(1)`，仍不够则按 1.3 节的三分支 LIFO 逻辑抢占或中止；
   - 分配成功则构造 `ScheduledSeqInfo`（`is_prefill = false`, `input_tokens = {token_to_decode}`），加入 `out.decode_seqs` 与 `next_running`，扣减 `token_budget -= 1`。
   - 结束后 `running_ = std::move(next_running)`。
3. **Phase 2（Swap-In）**：
   - 条件：`out.num_preempted == 0 && !swapped_.empty() && running_.size() < max_num_seqs && token_budget > 0`。
   - 检查 `ensure_gpu_blocks(needed_blocks + 1)` → `swap_in` → `transition_to(RUNNING_DECODE)` → `allocate_decode_slot` → 填入 `out.decode_seqs` 并加入 `running_`。
4. **Phase 3（Prefill 准入）**：
   - 条件：`out.num_preempted == 0 && scheduling_policy_->can_admit_waiting(running_.size(), swapped_.size())`。
   - 循环按 `pick_next_waiting_index(waiting_)` 选出候选 `req`：
     - 拼接 `all_tokens = concat_all_tokens(*req)`（支持 Recompute 重算恢复已生成 Token！）；
     - 若开启 `enable_prefix_cache`，调 `radix_cache_.match_prefix(all_tokens, current_step_, true)`；
     - **关键回滚检查 #1**：如果 `uncached_tokens > token_budget && out.total_batched_tokens > 0`，必须把刚才 `match_prefix` 锁定（`incref`）的所有 `matched_block_ids` 逐个 `free_gpu_block` 回滚再 `break`！
     - **关键回滚检查 #2**：把 `req->gpu_block_table = match.matched_block_ids` 后调 `allocate_blocks_for_sequence`；若失败，同样逐个 `free_gpu_block` 回滚并清空 `gpu_block_table` 再 `break`！
     - 全部成功则从 `waiting_` 移除，更新 `cached_prefix_tokens / computed_tokens`，`transition_to(RUNNING_PREFILL)`，只把**未命中后缀切片** `all_tokens[matched_tokens .. end)` 塞进 `info.input_tokens`，压入 `out.prefill_seqs` 和 `running_`。
5. 通知所有已注册的 `observers_` 调用 `obs->on_step_scheduled(out, get_metrics())`。

### Task 3.4：步进提交 `Scheduler::commit_step_outputs(generated_tokens)`
1. 遍历 `running_` 中每条请求，在 `generated_tokens` 中找到本步新采样出的 `next_tok`：
   - 若原状态为 `RUNNING_PREFILL`：`computed_tokens = req->total_tokens()`，再 `output_tokens.push_back(next_tok)`；
   - 若原状态为 `RUNNING_DECODE`：`computed_tokens += 1`，再 `output_tokens.push_back(next_tok)`；
2. 若开启前缀缓存，立刻调用 `radix_cache_.insert_request_blocks(*req, current_step_)`，让刚填满的块马上能被同批次后面的新请求共享！
3. 检查终结条件：`hit_eos || hit_max`：
   - 结束 → 记录到 `result.finished_request_ids` 并调用 `finish_request(req, RequestState::FINISHED)`；
   - 未结束 → 若原状态为 `RUNNING_PREFILL` 则 `transition_to(RUNNING_DECODE)`，放回 `still_running`。

---

## 三、运行本关评测

```bash
./scripts/check_lab.sh 3
```

看到 **14/14 GoogleTest 全绿 + ASan 零泄漏** 时，你已经从零亲手写完了整个 C++17 大模型推理调度内核！

---

## 四、AI Infra 面试真题复盘
1. **Q：为什么 Continuous Batching 开启后吞吐涨了，但 P99 TPOT 反而可能比 Static Batching 更高？怎么解决？**
   - *要点*：新请求在 Decode 中途插入执行大长度 Prefill，会短暂阻塞同批次正在 Decode 的请求（你在表 4-2 里亲眼见过：Static 4.53 ms → Continuous 10.33 ms）。解法有两个：一是开 **Prefix Cache** 省去大量 Prefill 计算（实测拉回 5.71 ms）；二是引入 **Chunked Prefill**（Lab 6 主题）把长 Prefill 切块与 Decode 混批！
2. **Q：Recompute 抢占和 Swap 抢占各自适合什么场景？为什么现在很多系统（如 vLLM v1）更倾向 Recompute？**
   - *要点*：当 PCIe 带宽有限且单次重算 Prefill 在高算力 GPU（如 H100/4090D）上很快时，算一次 Prefill 的耗时往往比走 PCIe 来回搬运几十 MB KV-Cache 更短；而当输入极长且已生成很长序列、CPU 内存充裕时，Swap 可以保留历史进度。
3. **Q：为什么 Phase 3 放弃准入（因为超出 `token_budget` 或块不足）时，必须手动回滚 `match_prefix` 返回的 `matched_block_ids`？**
   - *要点*：`match_prefix` 命中时会立即 `incref_gpu_block` 锁住物理块防止淘汰；如果不回滚 `free_gpu_block`，这些块的 `ref_count` 会永久多 1，导致永远无法被 LRU 淘汰（隐蔽的逻辑内存泄漏！）。

通关后进入 **[Lab 4：pybind11 GIL 释放与异步流式引擎](lab4_pybind_and_async_engine.md)**！
