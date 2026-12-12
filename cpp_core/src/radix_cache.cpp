#include "lolaserve/radix_cache.hpp"

#include <algorithm>
#include <limits>

namespace lolaserve {

RadixPrefixCache::RadixPrefixCache(BlockManager& block_manager)
    : block_manager_(block_manager), root_(std::make_unique<RadixNode>()) {}

PrefixMatchResult RadixPrefixCache::match_prefix(const std::vector<TokenId>& prompt_tokens,
                                                 std::uint64_t current_step,
                                                 bool leave_last_token_for_prefill) {
    PrefixMatchResult result;
    const std::int32_t prompt_len = static_cast<std::int32_t>(prompt_tokens.size());
    const std::int32_t block_size = block_manager_.block_size();
    total_queried_tokens_ += static_cast<std::uint64_t>(prompt_len);

    if (prompt_len < block_size) {
        return result;
    }

    const std::int32_t max_matchable_tokens =
        leave_last_token_for_prefill ? (prompt_len - 1) : prompt_len;
    const std::int32_t max_blocks = max_matchable_tokens / block_size;

    RadixNode* curr = root_.get();
    std::vector<TokenId> slice(static_cast<std::size_t>(block_size));

    for (std::int32_t blk_idx = 0; blk_idx < max_blocks; ++blk_idx) {
        const std::int32_t start = blk_idx * block_size;
        std::copy(prompt_tokens.begin() + start,
                  prompt_tokens.begin() + start + block_size,
                  slice.begin());

        auto it = curr->children.find(slice);
        if (it == curr->children.end()) {
            break;
        }

        RadixNode* next = it->second.get();
        next->last_access_step = current_step;
        block_manager_.incref_gpu_block(next->block_id, current_step);
        result.matched_block_ids.push_back(next->block_id);
        result.matched_tokens += block_size;
        curr = next;
    }

    total_hit_tokens_ += static_cast<std::uint64_t>(result.matched_tokens);
    return result;
}

std::int32_t RadixPrefixCache::insert_request_blocks(const SequenceRequest& req,
                                                     std::uint64_t current_step) {
    const std::int32_t block_size = block_manager_.block_size();
    RadixNode* curr = root_.get();
    std::int32_t newly_inserted = 0;

    for (const BlockId bid : req.gpu_block_table) {
        const PhysicalBlock& blk = block_manager_.get_gpu_block(bid);
        // Only cache full, immutable blocks.
        if (static_cast<std::int32_t>(blk.token_ids.size()) != block_size) {
            break;
        }

        auto it = curr->children.find(blk.token_ids);
        if (it != curr->children.end()) {
            // Canonical cached block already exists in tree; refresh LRU timestamp.
            it->second->last_access_step = current_step;
            curr = it->second.get();
        } else {
            block_manager_.mark_block_cached(bid, current_step);
            auto node = std::make_unique<RadixNode>();
            node->key = blk.token_ids;
            node->block_id = bid;
            node->parent = curr;
            node->last_access_step = current_step;

            RadixNode* raw_ptr = node.get();
            curr->children.emplace(node->key, std::move(node));
            curr = raw_ptr;
            ++num_cached_blocks_;
            ++newly_inserted;
        }
    }
    return newly_inserted;
}

void RadixPrefixCache::collect_evictable_leaves(RadixNode* node,
                                                std::vector<RadixNode*>& leaves) const {
    if (node == nullptr) {
        return;
    }
    if (node != root_.get() && node->children.empty()) {
        if (block_manager_.get_gpu_block(node->block_id).ref_count == 0) {
            leaves.push_back(node);
        }
        return;
    }
    for (const auto& kv : node->children) {
        collect_evictable_leaves(kv.second.get(), leaves);
    }
}

std::int32_t RadixPrefixCache::evict(std::int32_t num_blocks_needed) {
    std::int32_t evicted = 0;
    while (evicted < num_blocks_needed) {
        std::vector<RadixNode*> candidates;
        collect_evictable_leaves(root_.get(), candidates);
        if (candidates.empty()) {
            break;
        }

        // Pick Least Recently Used (minimum last_access_step) leaf node.
        RadixNode* victim = candidates.front();
        for (RadixNode* cand : candidates) {
            if (cand->last_access_step < victim->last_access_step) {
                victim = cand;
            }
        }

        const BlockId victim_bid = victim->block_id;
        RadixNode* parent = victim->parent;
        const std::vector<TokenId> victim_key = victim->key;

        block_manager_.release_cached_block(victim_bid);
        parent->children.erase(victim_key);
        --num_cached_blocks_;
        ++evicted;
    }
    return evicted;
}

}  // namespace lolaserve
