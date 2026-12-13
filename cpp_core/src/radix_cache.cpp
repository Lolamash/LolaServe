#include "lolaserve/radix_cache.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace lolaserve {

RadixPrefixCache::RadixPrefixCache(BlockManager& block_manager)
    : block_manager_(block_manager), root_(std::make_unique<RadixNode>()) {}

PrefixMatchResult RadixPrefixCache::match_prefix(const std::vector<TokenId>& prompt_tokens,
                                                 std::uint64_t current_step,
                                                 bool leave_last_token_for_prefill) {
    // =========================================================================
    // TODO(Lab 2.1): 块粒度最长前缀匹配（复杂度 O(L / B)）
    //
    // 步骤（详见 labs/lab2_radix_prefix_cache.md §3 Task 2.1）：
    //   1. total_queried_tokens_ += prompt_len；若 prompt_len < block_size 直接返回空 result。
    //   2. 边界规则：
    //      max_matchable_tokens = leave_last_token_for_prefill ? (prompt_len - 1) : prompt_len;
    //      max_blocks = max_matchable_tokens / block_size;
    //   3. 预分配可复用的 slice(block_size)，从 curr = root_.get() 开始逐块查 curr->children：
    //      - 找不到立刻 break；
    //      - 找到则刷新 next->last_access_step = current_step；
    //      - 调 block_manager_.incref_gpu_block(next->block_id, current_step) 锁定物理块；
    //      - 将 next->block_id 记入 result.matched_block_ids，matched_tokens += block_size；
    //      - curr = next。
    //   4. 累加 total_hit_tokens_ += result.matched_tokens，返回 result。
    // =========================================================================
    (void)prompt_tokens;
    (void)current_step;
    (void)leave_last_token_for_prefill;
    throw std::runtime_error("TODO(Lab 2.1): implement RadixPrefixCache::match_prefix");
}

std::int32_t RadixPrefixCache::insert_request_blocks(const SequenceRequest& req,
                                                     std::uint64_t current_step) {
    // =========================================================================
    // TODO(Lab 2.2): 将请求已填满的物理块路径插入前缀树（含并发重复块去重）
    //
    // 步骤：
    //   1. 从 curr = root_.get() 开始遍历 req.gpu_block_table 中的每个 bid：
    //   2. 取 blk = block_manager_.get_gpu_block(bid)；
    //      只缓存满块：若 blk.token_ids.size() != block_size，立刻 break！
    //   3. 在 curr->children 中查找 blk.token_ids：
    //      - 已存在：不要覆盖原节点、不要对 bid 设 is_cached！只需刷新原节点的
    //        last_access_step = current_step 并推进 curr；
    //      - 不存在：调 block_manager_.mark_block_cached(bid, current_step)，
    //        创建 std::make_unique<RadixNode>() 填入 key / block_id / parent / last_access_step，
    //        emplace 进 curr->children，推进 curr，递增 num_cached_blocks_ 与 newly_inserted。
    //   4. 返回 newly_inserted。
    // =========================================================================
    (void)req;
    (void)current_step;
    throw std::runtime_error("TODO(Lab 2.2): implement RadixPrefixCache::insert_request_blocks");
}

void RadixPrefixCache::collect_evictable_leaves(RadixNode* node,
                                                std::vector<RadixNode*>& leaves) const {
    // =========================================================================
    // TODO(Lab 2.3): DFS 递归收集所有可安全淘汰的冷叶子节点
    //
    // 判定条件：
    //   - node != nullptr
    //   - 若 node != root_.get() && node->children.empty()：
    //       检查 block_manager_.get_gpu_block(node->block_id).ref_count == 0，
    //       满足则 leaves.push_back(node)，然后 return。
    //   - 否则递归遍历 node->children 中的所有子节点。
    // =========================================================================
    (void)node;
    (void)leaves;
    throw std::runtime_error("TODO(Lab 2.3): implement RadixPrefixCache::collect_evictable_leaves");
}

std::int32_t RadixPrefixCache::evict(std::int32_t num_blocks_needed) {
    // =========================================================================
    // TODO(Lab 2.3): 安全叶子 LRU 淘汰（支持父节点自动级联回收）
    //
    // 步骤：
    //   1. while (evicted < num_blocks_needed)：
    //      - 收集 candidates；若为空则 break。
    //      - 在 candidates 中找出 last_access_step 最小的 victim。
    //      - ⚠️ 防 UAF 关键：先按值拷贝出 victim_bid、parent、victim_key！
    //      - 调 block_manager_.release_cached_block(victim_bid) 归还物理块。
    //      - 调 parent->children.erase(victim_key) 释放树节点（父节点变叶子后
    //        会在下一轮循环中被自然级联淘汰）。
    //      - --num_cached_blocks_; ++evicted;
    //   2. 返回实际淘汰块数 evicted。
    // =========================================================================
    (void)num_blocks_needed;
    throw std::runtime_error("TODO(Lab 2.3): implement RadixPrefixCache::evict");
}

}  // namespace lolaserve
