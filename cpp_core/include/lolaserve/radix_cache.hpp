#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include "lolaserve/block_manager.hpp"
#include "lolaserve/types.hpp"

namespace lolaserve {

struct PrefixMatchResult {
    std::vector<BlockId> matched_block_ids;
    std::int32_t matched_tokens = 0;
};

struct BlockKeyHash {
    std::size_t operator()(const std::vector<TokenId>& key) const noexcept {
        std::size_t seed = key.size();
        for (const TokenId tok : key) {
            seed ^= std::hash<TokenId>{}(tok) + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
        }
        return seed;
    }
};

/**
 * @brief Block-granularity Radix Prefix Cache (inspired by SGLang RadixAttention & vLLM APC).
 *
 * Indexes full immutable KV-Cache physical blocks (size == block_size) in a prefix tree.
 * - Longest prefix match runs in O(prompt_len / block_size) and increments ref_count on hits.
 * - LRU eviction only reclaims leaf nodes whose physical block has ref_count == 0,
 *   cascading upward as parents become unreferenced leaves.
 */
class RadixPrefixCache {
public:
    explicit RadixPrefixCache(BlockManager& block_manager);

    RadixPrefixCache(const RadixPrefixCache&) = delete;
    RadixPrefixCache& operator=(const RadixPrefixCache&) = delete;

    /**
     * @brief Matches the longest cached prefix of `prompt_tokens` and locks matched blocks.
     *
     * @param prompt_tokens                Full prompt token sequence.
     * @param current_step                 Current scheduler step for LRU timestamp refresh.
     * @param leave_last_token_for_prefill When true (default, matching vLLM), leaves at least
     *                                     1 token uncached so the model computes final logits.
     */
    PrefixMatchResult match_prefix(const std::vector<TokenId>& prompt_tokens,
                                   std::uint64_t current_step,
                                   bool leave_last_token_for_prefill = true);

    /**
     * @brief Inserts all full KV blocks of `req` into the prefix tree and marks them cached.
     * @return Number of newly cached physical blocks added to the tree.
     */
    std::int32_t insert_request_blocks(const SequenceRequest& req, std::uint64_t current_step);

    /**
     * @brief Evicts up to `num_blocks_needed` LRU leaf nodes with ref_count == 0.
     * @return Actual number of physical blocks evicted back to BlockManager's free pool.
     */
    std::int32_t evict(std::int32_t num_blocks_needed);

    // --- Telemetry ---
    std::int32_t num_cached_blocks() const noexcept { return num_cached_blocks_; }
    std::uint64_t total_queried_tokens() const noexcept { return total_queried_tokens_; }
    std::uint64_t total_hit_tokens() const noexcept { return total_hit_tokens_; }
    double hit_rate() const noexcept {
        if (total_queried_tokens_ == 0) {
            return 0.0;
        }
        return static_cast<double>(total_hit_tokens_) /
               static_cast<double>(total_queried_tokens_);
    }

private:
    struct RadixNode {
        std::vector<TokenId> key;
        BlockId block_id = kInvalidBlockId;
        RadixNode* parent = nullptr;
        std::uint64_t last_access_step = 0;
        std::unordered_map<std::vector<TokenId>, std::unique_ptr<RadixNode>, BlockKeyHash> children;
    };

    void collect_evictable_leaves(RadixNode* node, std::vector<RadixNode*>& leaves) const;

    BlockManager& block_manager_;
    std::unique_ptr<RadixNode> root_;
    std::int32_t num_cached_blocks_ = 0;
    std::uint64_t total_queried_tokens_ = 0;
    std::uint64_t total_hit_tokens_ = 0;
};

}  // namespace lolaserve
