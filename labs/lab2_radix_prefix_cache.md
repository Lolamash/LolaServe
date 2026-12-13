# Lab 2：块粒度基数树前缀缓存（SGLang RadixAttention 原理）

> **核心对标**：SGLang (NeurIPS '24) RadixAttention & vLLM Automatic Prefix Caching (APC)  
> **要手写的文件**：`cpp_core/src/radix_cache.cpp`（4 个核心函数）  
> **前置要求**：已通关 Lab 1（本关直接调用你在 Lab 1 写的 `BlockManager`）  
> **验收命令**：`./scripts/check_lab.sh 2`（通过 GoogleTest **#8–#10** + ASan 零泄漏）

---

## 一、核心原理与数据结构

### 1.1 为什么用“块粒度”而不是“单 Token 粒度”前缀树？
如果按单 Token 建树，当两条请求在第 19 个 Token 分叉时，你必须把已经写满 16～31 的 GPU 物理块从中间劈开，破坏分页对齐。  
LolaServe 采用**块粒度基数树（Block-Granularity Radix Tree）**：
- 每条边（`RadixNode::key`）是**长度恰好等于 `block_size` 的完整 Token 序列**（`std::vector<TokenId>`）；
- 每个节点恰好对应一个**已填满且不可变**的 GPU 物理块 `block_id`；
- 子节点表是 `std::unordered_map<std::vector<TokenId>, std::unique_ptr<RadixNode>, BlockKeyHash>`，单次前缀匹配复杂度仅 $O(L / B)$！

```text
                       [Root] (空根，不对应物理块)
                          │
              key = SysPrompt[0..15]
                          ▼
               [Node P0: Block #0, ref=1, step=28]
                          │
              key = SysPrompt[16..31]
                          ▼
               [Node P1: Block #1, ref=1, step=28]
                 ╱              │               ╲
     UserQ1[32..47]       UserQ2[32..47]    UserQ3[32..47]
           ▼                    ▼                 ▼
  [Block #4, ref=0,      [Block #7, ref=1,   [Block #9, ref=0,
   step=12] ← LRU Victim  step=28] (活跃锁定)  step=21] (较新暂留)
```

### 1.2 两个极易踩坑的关键规则

#### 规则 A：`leave_last_token_for_prefill = true`（为什么必须留至少 1 个 Token？）
假设 `block_size = 4`，Prompt 长度正好是 `8`（整除块大小！），且这两块都在缓存树里。
- 如果两块全都命中跳过 Prefill，那么送进模型前向计算的新 Token 数量就是 **0**——模型连一步 forward 都不跑，就**产不出最后一个位置用来采样第 1 个输出字的 Logits**！
- 所以 vLLM / SGLang 都有一条铁律：当 `leave_last_token_for_prefill == true` 时，最多只能匹配 `prompt_len - 1` 个 Token，即：
  ```cpp
  max_blocks = (prompt_len - 1) / block_size;
  ```
  当 `prompt_len = 8, block_size = 4` 时，`max_blocks = 7 / 4 = 1`，只命中第 1 块（4 Token），留最后 4 个 Token 进入 Prefill 算出正确的输出分布！

#### 规则 B：为什么 LRU 淘汰只能砍 `children.empty() && ref_count == 0` 的叶子节点？
- **为什么不能砍中间节点（非叶子）？** 如果砍掉 `P1` 却留着子节点 `Block #4`，前缀树就断成孤儿了，而且自回归注意力里 `Block #4` 的 KV 依赖前面 `P0 + P1` 的上下文，没了祖先 `Block #4` 根本没法复用！
- **为什么必须 `ref_count == 0`？** 正在运行的请求 `UserQ2` 持有 `Block #7`（`ref_count == 1`），砍了它正在解码的显存就全毁了！
- **级联淘汰（Cascading Eviction）是怎么自动发生的？**
  - 在 `while (evicted < num_blocks_needed)` 循环里，每一轮都重新收集当前所有满足 `node != root && node->children.empty() && ref_count == 0` 的叶子节点；
  - 砍掉 `P1` 的所有冷叶子后，下一轮循环里 `P1` 自己就变成了 `children.empty()` 的叶子！如果此时 `P1` 的 `ref_count` 也是 `0`，它就会自然被级联回收！

---

## 二、C++17 语法补课：`std::unique_ptr` 与 `erase` 悬空陷阱

在 `evict()` 里有一处非常经典的 C++ 内存安全坑（开启 ASan 立刻会抓到！）：
```cpp
// ❌ 危险写法（Use-After-Free！ASan 会直接报错！）
parent->children.erase(victim->key);  // erase 销毁了 unique_ptr<RadixNode>，而参数 victim->key 是引用！
```
为什么会 UAF？因为 `victim` 是被 `parent->children` 里的 `std::unique_ptr` 托管的；`unordered_map::erase` 在销毁节点的同时，如果传入的是节点内部字段的引用 `victim->key`，在析构顺序下可能出现悬空读！  
**✅ 安全写法**：先拷贝出 `victim_bid`、`parent` 和 `const std::vector<TokenId> victim_key = victim->key;`，再释放物理块并 `parent->children.erase(victim_key);`！

---

## 三、分步实现任务清单（`cpp_core/src/radix_cache.cpp`）

### Task 2.1：`match_prefix(prompt_tokens, current_step, leave_last_token_for_prefill)`
1. 累加统计 `total_queried_tokens_ += prompt_len`。
2. 如果 `prompt_len < block_size`，直接返回空 `PrefixMatchResult`。
3. 按规则 A 计算 `max_blocks`。
4. 预分配 1 个 `std::vector<TokenId> slice(block_size)`，在 `for (blk_idx = 0; blk_idx < max_blocks; ++blk_idx)` 中反复复用（避免每块都 `new`）：
   - 切片拷贝第 `blk_idx` 块的 Token 到 `slice`；
   - 在 `curr->children` 中查找 `slice`，找不到立刻 `break`；
   - 找到则更新 `next->last_access_step = current_step`，调用 `block_manager_.incref_gpu_block(next->block_id, current_step)` **锁定该物理块**，记录 `matched_block_ids` 和 `matched_tokens += block_size`，推进 `curr = next`。
5. 累加 `total_hit_tokens_ += result.matched_tokens`，返回结果。

### Task 2.2：`insert_request_blocks(req, current_step)`
1. 从 `curr = root_.get()` 开始遍历 `req.gpu_block_table`：
2. 查 `blk = block_manager_.get_gpu_block(bid)`；**只缓存满块**——一旦 `blk.token_ids.size() != block_size` 立刻 `break`！
3. 查找 `curr->children.find(blk.token_ids)`：
   - **已存在（并发去重保护！）**：不要覆盖旧节点，只刷新 `it->second->last_access_step = current_step`，推进 `curr`。（当前重复块不标记 `is_cached`，请求结束时会自动归还空闲池，零泄漏！）
   - **不存在**：调用 `block_manager_.mark_block_cached(bid, current_step)`，创建 `std::make_unique<RadixNode>()` 填好 `key / block_id / parent / last_access_step`，插入 `curr->children`，递增 `num_cached_blocks_` 和 `newly_inserted`。

### Task 2.3：`collect_evictable_leaves(node, leaves)` 与 `evict(num_blocks_needed)`
1. `collect_evictable_leaves`：递归 DFS，遇到 `node != root_.get() && node->children.empty()` 时，检查 `block_manager_.get_gpu_block(node->block_id).ref_count == 0`，满足则加入 `leaves`。
2. `evict(num_blocks_needed)`：
   - 循环直到 `evicted >= num_blocks_needed`：
   - 收集所有可淘汰叶子 `candidates`，若空则 `break`；
   - 选 `last_access_step` 最小的 `victim`；
   - **先拷贝出 `victim_bid`、`parent`、`victim_key`**；
   - 调用 `block_manager_.release_cached_block(victim_bid)`，再 `parent->children.erase(victim_key)`，`--num_cached_blocks_; ++evicted;`。

---

## 四、运行本关评测

```bash
./scripts/check_lab.sh 2
```

GoogleTest **#8、#9、#10** 全部绿色通过且 ASan 零报错即通关 Lab 2！

---

## 五、AI Infra 面试真题复盘
1. **Q：为什么 Prefix Caching 命中后，即使整个 Prompt 全部命中缓存，也必须保留最后至少 1 个 Token 做 Prefill？**
   - *要点*：产生下一步采样所需的 logits（模型前向必须至少输入 1 个 token，否则拿不到 `logits[:, -1, :]`）。
2. **Q：并发请求 A 和 B 在冷启动时同时带有相同 System Prompt，还没插入树就都算出了一份 KV，插入树时怎么防止内存泄漏？**
   - *要点*：先插入的 A 成为树中的规范节点并设 `is_cached = true`；后插入的 B 发现 `children` 已存在相同 key，只刷新时间戳、**不把 B 的块标为 `is_cached`**，B 结束时其重复物理块自动回空闲池。
3. **Q：RadixTree 淘汰为什么不能像普通 Redis 那样用单链表 O(1) 淘汰全局最旧块？**
   - *要点*：前缀树存在祖先-后代拓扑依赖，且活跃请求正在读取某些分支。必须先淘汰无子节点且 `ref_count == 0` 的冷叶子，再逐级向上级联释放父节点（生产级如 SGLang 用优先队列/最小堆维护叶子集合把查找降到 $O(\log N)$）。

通关后进入 **[Lab 3：迭代级连续批处理调度器](lab3_continuous_batching_scheduler.md)**！
