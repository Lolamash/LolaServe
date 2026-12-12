#include <gtest/gtest.h>

#include <vector>

#include "lolaserve/block_manager.hpp"
#include "lolaserve/radix_cache.hpp"
#include "lolaserve/types.hpp"

namespace lolaserve {
namespace {

TEST(RadixPrefixCacheTest, InsertAndLongestPrefixMatch) {
    BlockManager bm(/*num_gpu_blocks=*/10, /*num_cpu_blocks=*/0, /*block_size=*/4);
    RadixPrefixCache cache(bm);

    // Request 1: 9 tokens -> 2 full blocks ([1,2,3,4], [5,6,7,8]) + 1 partial block ([9])
    SequenceRequest req1;
    req1.request_id = 1;
    req1.prompt_tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    ASSERT_TRUE(bm.allocate_for_prompt(req1, /*step=*/1));

    const std::int32_t inserted = cache.insert_request_blocks(req1, /*step=*/1);
    EXPECT_EQ(inserted, 2);  // Partial 3rd block must NOT be cached
    EXPECT_EQ(cache.num_cached_blocks(), 2);

    // Finish req1 -> its first 2 blocks stay warm in RadixCache (CACHED_EVICTABLE), 3rd returns to free pool
    bm.free_sequence(req1);
    EXPECT_EQ(bm.num_free_gpu_blocks(), 8);

    // Request 2 shares first 8 tokens, diverges at token 9 -> matches 2 blocks (8 tokens)!
    const std::vector<TokenId> prompt2 = {1, 2, 3, 4, 5, 6, 7, 8, 99, 100};
    const PrefixMatchResult match = cache.match_prefix(prompt2, /*step=*/2);
    EXPECT_EQ(match.matched_tokens, 8);
    ASSERT_EQ(match.matched_block_ids.size(), 2u);
    EXPECT_EQ(bm.get_gpu_block(match.matched_block_ids[0]).ref_count, 1);
    EXPECT_EQ(bm.get_gpu_block(match.matched_block_ids[1]).ref_count, 1);

    // Release matched blocks
    for (const BlockId bid : match.matched_block_ids) {
        bm.free_gpu_block(bid);
    }
}

TEST(RadixPrefixCacheTest, LeavesLastTokenForPrefillWhenExactMultiple) {
    BlockManager bm(/*num_gpu_blocks=*/6, /*num_cpu_blocks=*/0, /*block_size=*/4);
    RadixPrefixCache cache(bm);

    SequenceRequest req1;
    req1.request_id = 1;
    req1.prompt_tokens = {1, 2, 3, 4, 5, 6, 7, 8};  // exact multiple of 4 (2 full blocks)
    ASSERT_TRUE(bm.allocate_for_prompt(req1, 1));
    EXPECT_EQ(cache.insert_request_blocks(req1, 1), 2);
    bm.free_sequence(req1);

    // Identical 8-token prompt: leaves last block uncached so model computes logits for token 8!
    const PrefixMatchResult match = cache.match_prefix(req1.prompt_tokens, 2, true);
    EXPECT_EQ(match.matched_tokens, 4);
    EXPECT_EQ(match.matched_block_ids.size(), 1u);
    bm.free_gpu_block(match.matched_block_ids[0]);
}

TEST(RadixPrefixCacheTest, LruEvictionProtectsActiveBlocksAndCascades) {
    BlockManager bm(/*num_gpu_blocks=*/6, /*num_cpu_blocks=*/0, /*block_size=*/4);
    RadixPrefixCache cache(bm);

    // Branch A (older, step=1): [1,2,3,4] -> [5,6,7,8]
    SequenceRequest reqA;
    reqA.request_id = 1;
    reqA.prompt_tokens = {1, 2, 3, 4, 5, 6, 7, 8};
    ASSERT_TRUE(bm.allocate_for_prompt(reqA, 1));
    cache.insert_request_blocks(reqA, 1);
    bm.free_sequence(reqA);

    // Branch B (newer, step=5): [1,2,3,4] -> [10,11,12,13]
    SequenceRequest reqB;
    reqB.request_id = 2;
    reqB.prompt_tokens = {1, 2, 3, 4, 10, 11, 12, 13};
    ASSERT_TRUE(bm.allocate_for_prompt(reqB, 5));
    cache.insert_request_blocks(reqB, 5);
    // Notice: reqB is STILL ACTIVE (ref_count == 1 on its leaf)!

    // Cached blocks in tree: shared root-child [1,2,3,4], Branch A leaf [5,6,7,8], Branch B leaf [10..13]
    EXPECT_EQ(cache.num_cached_blocks(), 3);

    // Request eviction of 2 blocks: only Branch A leaf is evictable (Branch B leaf is active, root-child has child B)
    const std::int32_t evicted1 = cache.evict(2);
    EXPECT_EQ(evicted1, 1);
    EXPECT_EQ(cache.num_cached_blocks(), 2);

    // Now finish reqB -> both Branch B leaf and shared parent can cascade-evict!
    bm.free_sequence(reqB);
    const std::int32_t evicted2 = cache.evict(2);
    EXPECT_EQ(evicted2, 2);
    EXPECT_EQ(cache.num_cached_blocks(), 0);
    EXPECT_EQ(bm.num_free_gpu_blocks(), 6);
}

}  // namespace
}  // namespace lolaserve
