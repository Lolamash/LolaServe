# Lab 1：请求状态机与分页 KV-Cache 内存池（PagedAttention 控制面）

> **核心对标**：vLLM (SOSP '23) — `BlockSpaceManager`  
> **要手写的文件**：
> 1. `cpp_core/include/lolaserve/types.hpp`（`is_valid_transition`）
> 2. `cpp_core/src/block_manager.cpp`（11 个核心内存池函数）  
> **验收命令**：`./scripts/check_lab.sh 1`（通过全部 **7 项** GoogleTest + ASan 零泄漏）

---

## 一、核心原理与不变量（写代码前必须刻进脑子）

### 1.1 请求 6 态合法转移图（State Pattern）
一条推理请求 `SequenceRequest` 从提交到结束只能按下面合法有向边迁移；任何非法跳转（例如从 `FINISHED` 回到 `RUNNING_DECODE`）必须抛出 `std::logic_error`：

```text
                alloc/prefill                 first token
  [WAITING] ───────────────────> [RUNNING_PREFILL] ───────────> [RUNNING_DECODE] <──┐ (自环: 逐Token解码)
     │  ▲                              │   │                      │   │   │   └─────┘
     │  └──── Recompute抢占 ───────────┘   │ (max_new=1)          │   │   └── Swap-Out ──> [SWAPPED]
     │  └──── Recompute抢占 ───────────────┼──────────────────────┘   │                        │  │
     │                                     ▼                          ▼          Swap-In       │  │
     │                                 [FINISHED] <───────────────────┘    (回到RUNNING_DECODE)┘  │
     ▼                                                                                            ▼
  [ABORTED] <─────────────────────────────────────────────────────────────────────────────────────┘
  (WAITING / RUNNING_PREFILL / RUNNING_DECODE / SWAPPED 均可转至 ABORTED；FINISHED/ABORTED 不可转出)
```

### 1.2 GPU 物理块的“四态防泄漏不变量”（最核心设计！）
`BlockManager` 启动时预分配 `gpu_blocks_[0 .. N-1]`，每个物理块有两个核心状态字段：`ref_count` 和 `is_cached`。它们严格划定 4 种互斥状态：

| 视觉状态 (`BlockVisualState`) | 判定条件 | 是否在 `free_gpu_blocks_` 中 | 含义 |
| :--- | :--- | :---: | :--- |
| `FREE`（灰） | `ref_count == 0 && !is_cached` | **是** | 空闲，可被 `allocate_gpu_block` 弹出 |
| `ALLOCATED_EXCLUSIVE`（蓝） | `ref_count == 1` | 否 | 仅 1 条活跃请求使用 |
| `ALLOCATED_SHARED`（绿） | `ref_count > 1` | 否 | 多条活跃请求零拷贝共享同一块 |
| `CACHED_EVICTABLE`（橙） | `ref_count == 0 && is_cached` | **否！** | 请求已释放但留在 RadixPrefixCache 中待复活，必须等 LRU 调 `release_cached_block` 才归还空闲队列 |

**为什么必须有第 4 种状态 `CACHED_EVICTABLE`？**
- 如果一条请求结束调用 `free_gpu_block(id)` 时，该块被前缀树缓存了（`is_cached == true`）：
  - `ref_count` 减到 `0`，但**绝不能立刻放回 `free_gpu_blocks_`**，否则下一条不相关的请求就会把它覆写，前缀树里的指针就变成脏数据了！
  - 它停留在 `CACHED_EVICTABLE` 状态，等待两条出路：
    1. **复活**：下一条有相同前缀的请求命中树，调用 `incref_gpu_block(id)`，`ref_count` 从 `0 → 1`，重新变成活跃块！
    2. **淘汰**：显存不够时，`RadixPrefixCache::evict()` 调用 `release_cached_block(id)`（强制断言 `ref_count == 0`），把 `is_cached = false`、清空 `token_ids`，放回 `free_gpu_blocks_`。

### 1.3 Copy-on-Write（写时复制）的精确触发时机
当请求处于 Decode 阶段，需要往逻辑页表末尾块 `tail_id = req.gpu_block_table.back()` 追加 1 个新 Token 时，有 3 种情况：
1. **表空 或 尾块已满**（`tail_blk.token_ids.size() >= block_size_`）：申请 1 个新块，写入该 Token，追加到 `gpu_block_table`。
2. **尾块未满，但 `tail_blk.ref_count > 1 || tail_blk.is_cached`**：
   - **绝不能原地修改！** 否则会污染共享该块的其他请求或前缀缓存！
   - 申请新块 `dst_id`（若失败直接返回 `false`，绝不改任何旧状态）；
   - 复制 `tail_blk.token_ids` 到 `dst_blk` 并 `push_back(token_to_store)`；
   - 往 `cow_ops` 追加指令 `CopyOnWriteOp{tail_id, dst_id}`（告诉数据面 GPU 去拷贝真实张量）；
   - 把 `req.gpu_block_table.back()` 改为 `dst_id`，然后调用 `free_gpu_block(tail_id)` 归还对旧块的引用。
3. **尾块未满，且 `ref_count == 1 && !is_cached`**：独享块，直接原地 `push_back(token_to_store)`，零拷贝！

---

## 二、分步实现任务清单

### Task 1.1：`is_valid_transition()`（`cpp_core/include/lolaserve/types.hpp`）
- 对照上面的 6 态转移图实现 `is_valid_transition(from, to)`。
- 注意自环：`from == to` 仅在 `RUNNING_DECODE` 时合法。
- 注意终态：`FINISHED` 和 `ABORTED` 不能转到任何状态（包括自己）。

### Task 1.2：基础块池生命周期（`cpp_core/src/block_manager.cpp`）
依次实现以下 5 个原语，严格维护四态不变量与防御性异常检查：
1. `allocate_gpu_block(current_step)`：空闲队列空返回 `kInvalidBlockId`；否则弹出队头，置 `ref_count = 1, is_cached = false, last_access_step = current_step`，清空 `token_ids`。
2. `incref_gpu_block(block_id, current_step)`：先 `validate_gpu_block_id`；如果块处于 `FREE` 态（`ref_count == 0 && !is_cached`）抛 `std::logic_error`；否则 `++ref_count` 并更新 `last_access_step`。
3. `free_gpu_block(block_id)`：先校验 ID；如果 `ref_count <= 0` 抛 `std::logic_error`（防双释放）；`--ref_count`；**仅当 `ref_count == 0 && !is_cached` 时**清空 `token_ids` 并放回 `free_gpu_blocks_`。
4. `release_cached_block(block_id)`：校验 ID；若 `!is_cached` 或 `ref_count > 0` 抛 `std::logic_error`；置 `is_cached = false`，清空 `token_ids`，放回 `free_gpu_blocks_`。
5. `free_sequence(req)`：依次释放 `req.gpu_block_table` 和 `req.cpu_block_table` 中全部块，并清空两张表。

### Task 1.3：Prompt 分配、Decode CoW 与 Fork
1. `allocate_for_prompt(req, current_step)`：
   - 计算总共需要 `total_blocks_needed = SequenceRequest::blocks_needed_for(req.prompt_len(), block_size_)`；
   - 扣除 `req.gpu_block_table` 里已经由前缀缓存匹配好的块数 `already_matched`；
   - **事务性检查**：先用 `can_allocate_gpu(extra_needed)` 判断，不够直接返回 `false`（绝不能分配一半失败后泄漏！）；
   - 够的话循环分配并切片写入 `prompt_tokens[start .. end)`。
2. `allocate_decode_slot(req, token_to_store, cow_ops, current_step)`：
   - 严格按 1.3 节的 3 种情况实现。
   - **特别注意**：此函数**不要**修改 `req.output_tokens`！原因：外层 `Scheduler::step()` 在分配失败触发抢占时依赖 `req` 元数据未被污染。
3. `fork_blocks(src, dst, current_step)`：
   - 检查 `dst` 块表必须为空（否则抛 `std::logic_error`）；
   - 遍历 `src.gpu_block_table`，对每块调用 `incref_gpu_block` 并拷贝块号到 `dst.gpu_block_table`（零显存拷贝！）。

### Task 1.4：GPU ↔ CPU Swap 与实时监控快照
1. `swap_out(req, mappings, current_step)` 与 `swap_in(req, mappings, current_step)`：
   - **事务回滚安全**：先检查目标池剩余块数（`can_allocate_cpu(needed)` / `can_allocate_gpu(needed)`），不够立刻返回 `false`，不改任何表、不产任何映射！
   - 足够时逐块分配目标块、拷贝 `token_ids`、记录 `SwapMapping{src_id, dst_id}`，全部成功后统一释放源块并清空源块表。
2. `get_memory_stats()` 与 `get_block_states_snapshot()`：
   - 遍历 `gpu_blocks_`，按 1.2 节的四态表准确分类统计，供 Web 控制台 4 色热力图实时展示。

---

## 三、常见坑提醒（写完若测试挂了先查这 4 条）
1. **符号转换警告**：`std::vector::size()` 返回无符号 `std::size_t`，`BlockId` 是有符号 `std::int32_t`，做下标或比较前用 `static_cast<std::size_t>(id)`，避免 `-Wall -Wextra` 报 signed/unsigned mismatch。
2. **CoW 忘减旧块引用**：触发 CoW 把 `req.gpu_block_table.back()` 换成 `dst_id` 后，别忘了 `free_gpu_block(tail_id)`，否则旧块永远多一个泄漏引用！
3. **`swap_in` 失败不能丢 CPU 块**：测试 #6（`SwapOutAndSwapInWithRollbackSafety`）专门把 GPU 塞满来测试 `swap_in` 失败后 `cpu_block_table` 是否完好无损。
4. **`is_cached` 块也能被 `incref`**：当块处于 `CACHED_EVICTABLE`（`ref_count == 0 && is_cached == true`）时，`incref_gpu_block` 是**合法的**（这正是前缀命中复活）！只有 `ref_count == 0 && !is_cached` 才是 `FREE` 块不能 `incref`。

---

## 四、运行本关评测

```bash
./scripts/check_lab.sh 1
```

全部 7 项测试输出 `Passed` 且 ASan 零报错即通关 Lab 1！

---

## 五、AI Infra 面试真题复盘（通关后试着脱稿回答）
1. **Q：PagedAttention 为什么能消除外部碎片和大部分内部碎片？还有没有内部碎片？**
   - *要点*：物理块固定大小（如 16 Token），不同请求的逻辑连续块可以映射到任意离散物理块，因此彻底消除外部碎片；内部碎片仅可能发生在每条序列的**最后 1 块**，最大浪费不超过 `block_size - 1` 个 Token（平均浪费约半块，远小于静态预留的 60%+）。
2. **Q：Parallel Sampling / Beam Search 场景下多条输出共享同一个 Prompt，vLLM 怎么省显存？写入分叉时怎么办？**
   - *要点*：就是你刚实现的 `fork_blocks`（逻辑页表指向同一批物理块、`ref_count++`、零显存拷贝）+ `allocate_decode_slot` 里的 Copy-on-Write（当尾块 `ref_count > 1` 且需要写入不同新 Token 时，分配新物理块、拷贝旧块张量、更新当前序列页表并递减旧块引用）。
3. **Q：你的 `BlockManager` 怎么保证高并发下不会出现 Double Free 或把正在用的前缀缓存误淘汰？**
   - *要点*：四态互斥不变量 + `free_gpu_block` 对 `ref_count <= 0` 抛异常 + `ref_count == 0 && is_cached` 停留在 `CACHED_EVICTABLE` 不回空闲队列 + `release_cached_block` 强制断言 `ref_count == 0`。

通关后进入 **[Lab 2：基数树前缀缓存](lab2_radix_prefix_cache.md)**！
