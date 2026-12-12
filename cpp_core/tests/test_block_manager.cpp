#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "lolaserve/block_manager.hpp"
#include "lolaserve/types.hpp"

namespace lolaserve {
namespace {

TEST(SequenceRequestStateTest, LegalAndIllegalTransitions) {
    SequenceRequest req;
    EXPECT_EQ(req.state, RequestState::WAITING);

    req.transition_to(RequestState::RUNNING_PREFILL);
    req.transition_to(RequestState::RUNNING_DECODE);
    req.transition_to(RequestState::RUNNING_DECODE);  // self-loop allowed
    req.transition_to(RequestState::SWAPPED);
    req.transition_to(RequestState::RUNNING_DECODE);
    req.transition_to(RequestState::FINISHED);

    // Terminal state cannot transition further
    EXPECT_THROW(req.transition_to(RequestState::WAITING), std::logic_error);
    EXPECT_THROW(req.transition_to(RequestState::RUNNING_DECODE), std::logic_error);

    SequenceRequest req2;
    EXPECT_THROW(req2.transition_to(RequestState::SWAPPED), std::logic_error);
}

TEST(BlockManagerTest, BasicAllocationExhaustionAndFree) {
    BlockManager bm(/*num_gpu_blocks=*/3, /*num_cpu_blocks=*/2, /*block_size=*/4);

    EXPECT_EQ(bm.num_free_gpu_blocks(), 3);
    const BlockId b0 = bm.allocate_gpu_block(1);
    const BlockId b1 = bm.allocate_gpu_block(1);
    const BlockId b2 = bm.allocate_gpu_block(1);
    EXPECT_EQ(b0, 0);
    EXPECT_EQ(b1, 1);
    EXPECT_EQ(b2, 2);
    EXPECT_EQ(bm.num_free_gpu_blocks(), 0);

    // Pool exhausted
    EXPECT_EQ(bm.allocate_gpu_block(2), kInvalidBlockId);

    // Free and reallocate
    bm.free_gpu_block(b1);
    EXPECT_EQ(bm.num_free_gpu_blocks(), 1);
    EXPECT_EQ(bm.allocate_gpu_block(3), b1);

    // Double free must throw
    bm.free_gpu_block(b0);
    EXPECT_THROW(bm.free_gpu_block(b0), std::logic_error);
}

TEST(BlockManagerTest, PromptAllocationAndAppendAcrossBoundaries) {
    BlockManager bm(/*num_gpu_blocks=*/4, /*num_cpu_blocks=*/0, /*block_size=*/4);

    SequenceRequest req;
    req.request_id = 1;
    req.prompt_tokens = {10, 11, 12, 13, 14};  // 5 tokens -> needs 2 blocks (4 + 1)

    ASSERT_TRUE(bm.allocate_for_prompt(req, /*step=*/1));
    EXPECT_EQ(req.gpu_block_table.size(), 2u);
    EXPECT_EQ(bm.num_free_gpu_blocks(), 2);
    EXPECT_EQ(bm.get_gpu_block(req.gpu_block_table[0]).token_ids,
              (std::vector<TokenId>{10, 11, 12, 13}));
    EXPECT_EQ(bm.get_gpu_block(req.gpu_block_table[1]).token_ids, (std::vector<TokenId>{14}));

    // Append 3 tokens -> fills block 1 completely (no new block yet)
    std::vector<CopyOnWriteOp> cow_ops;
    ASSERT_TRUE(bm.append_token_slot(req, 15, cow_ops, 2));
    ASSERT_TRUE(bm.append_token_slot(req, 16, cow_ops, 3));
    ASSERT_TRUE(bm.append_token_slot(req, 17, cow_ops, 4));
    EXPECT_TRUE(cow_ops.empty());
    EXPECT_EQ(req.gpu_block_table.size(), 2u);
    EXPECT_EQ(bm.num_free_gpu_blocks(), 2);

    // Next token crosses block boundary -> allocates block 2
    ASSERT_TRUE(bm.append_token_slot(req, 18, cow_ops, 5));
    EXPECT_EQ(req.gpu_block_table.size(), 3u);
    EXPECT_EQ(bm.num_free_gpu_blocks(), 1);
    EXPECT_EQ(bm.get_gpu_block(req.gpu_block_table[2]).token_ids, (std::vector<TokenId>{18}));

    bm.free_sequence(req);
    EXPECT_EQ(bm.num_free_gpu_blocks(), 4);
    EXPECT_TRUE(req.gpu_block_table.empty());
}

TEST(BlockManagerTest, ForkAndCopyOnWrite) {
    BlockManager bm(/*num_gpu_blocks=*/4, /*num_cpu_blocks=*/0, /*block_size=*/4);

    SequenceRequest parent;
    parent.request_id = 10;
    parent.prompt_tokens = {1, 2, 3, 4, 5, 6};  // Block 0: [1,2,3,4], Block 1: [5,6] (partial)
    ASSERT_TRUE(bm.allocate_for_prompt(parent, 1));

    SequenceRequest child;
    child.request_id = 11;
    child.prompt_tokens = parent.prompt_tokens;
    bm.fork_blocks(parent, child, 1);

    // Zero-copy sharing: both point to same blocks, ref_count == 2
    EXPECT_EQ(parent.gpu_block_table, child.gpu_block_table);
    EXPECT_EQ(bm.get_gpu_block(0).ref_count, 2);
    EXPECT_EQ(bm.get_gpu_block(1).ref_count, 2);
    EXPECT_EQ(bm.num_free_gpu_blocks(), 2);

    // Child writes to shared partial tail block -> must trigger CoW!
    std::vector<CopyOnWriteOp> cow_ops;
    ASSERT_TRUE(bm.append_token_slot(child, 99, cow_ops, 2));

    ASSERT_EQ(cow_ops.size(), 1u);
    EXPECT_EQ(cow_ops[0].src_block_id, 1);
    EXPECT_EQ(cow_ops[0].dst_block_id, 2);

    // Block 0 stays shared (ref_count == 2); Block 1 now exclusive to parent; Block 2 exclusive to child
    EXPECT_EQ(bm.get_gpu_block(0).ref_count, 2);
    EXPECT_EQ(bm.get_gpu_block(1).ref_count, 1);
    EXPECT_EQ(bm.get_gpu_block(2).ref_count, 1);
    EXPECT_EQ(bm.get_gpu_block(1).token_ids, (std::vector<TokenId>{5, 6}));
    EXPECT_EQ(bm.get_gpu_block(2).token_ids, (std::vector<TokenId>{5, 6, 99}));

    // Parent now owns Block 1 exclusively -> writing to it does NOT trigger CoW
    cow_ops.clear();
    ASSERT_TRUE(bm.append_token_slot(parent, 77, cow_ops, 3));
    EXPECT_TRUE(cow_ops.empty());
    EXPECT_EQ(bm.get_gpu_block(1).token_ids, (std::vector<TokenId>{5, 6, 77}));

    bm.free_sequence(parent);
    bm.free_sequence(child);
    EXPECT_EQ(bm.num_free_gpu_blocks(), 4);
}

TEST(BlockManagerTest, CachedEvictableBlockLifecycle) {
    BlockManager bm(/*num_gpu_blocks=*/3, /*num_cpu_blocks=*/0, /*block_size=*/4);

    const BlockId b0 = bm.allocate_gpu_block(1);
    bm.mark_block_cached(b0, 1);

    // Active sequence frees b0 -> stays warm (CACHED_EVICTABLE), NOT in free_gpu_blocks_
    bm.free_gpu_block(b0);
    EXPECT_EQ(bm.num_free_gpu_blocks(), 2);
    EXPECT_EQ(bm.get_gpu_block(b0).ref_count, 0);
    EXPECT_TRUE(bm.get_gpu_block(b0).is_cached);

    auto stats = bm.get_memory_stats();
    EXPECT_EQ(stats.cached_evictable_blocks, 1);
    EXPECT_EQ(stats.active_gpu_blocks, 0);

    // Prefix cache hit revives b0 via incref
    bm.incref_gpu_block(b0, 2);
    EXPECT_EQ(bm.get_gpu_block(b0).ref_count, 1);
    EXPECT_THROW(bm.release_cached_block(b0), std::logic_error);  // Cannot evict while active!

    // Free again, then RadixPrefixCache evicts it -> back to free pool
    bm.free_gpu_block(b0);
    bm.release_cached_block(b0);
    EXPECT_EQ(bm.num_free_gpu_blocks(), 3);
    EXPECT_FALSE(bm.get_gpu_block(b0).is_cached);
}

TEST(BlockManagerTest, SwapOutAndSwapInWithRollbackSafety) {
    BlockManager bm(/*num_gpu_blocks=*/3, /*num_cpu_blocks=*/2, /*block_size=*/4);

    SequenceRequest req;
    req.request_id = 20;
    req.prompt_tokens = {1, 2, 3, 4, 5, 6, 7, 8};  // 2 blocks
    ASSERT_TRUE(bm.allocate_for_prompt(req, 1));
    EXPECT_EQ(bm.num_free_gpu_blocks(), 1);
    EXPECT_EQ(bm.num_free_cpu_blocks(), 2);

    // Swap out GPU -> CPU
    std::vector<SwapMapping> out_maps;
    ASSERT_TRUE(bm.swap_out(req, out_maps, 2));
    EXPECT_EQ(out_maps.size(), 2u);
    EXPECT_TRUE(req.gpu_block_table.empty());
    EXPECT_EQ(req.cpu_block_table.size(), 2u);
    EXPECT_EQ(bm.num_free_gpu_blocks(), 3);
    EXPECT_EQ(bm.num_free_cpu_blocks(), 0);

    // Occupy 2 GPU blocks -> only 1 GPU block free, so swap_in (needs 2) must fail cleanly
    const BlockId blocker1 = bm.allocate_gpu_block(3);
    const BlockId blocker2 = bm.allocate_gpu_block(3);
    std::vector<SwapMapping> in_maps;
    EXPECT_FALSE(bm.swap_in(req, in_maps, 4));
    EXPECT_TRUE(in_maps.empty());
    EXPECT_EQ(req.cpu_block_table.size(), 2u);

    // Free one blocker -> now 2 GPU blocks free -> swap_in succeeds and preserves tokens
    bm.free_gpu_block(blocker2);
    ASSERT_TRUE(bm.swap_in(req, in_maps, 5));
    EXPECT_EQ(in_maps.size(), 2u);
    EXPECT_TRUE(req.cpu_block_table.empty());
    EXPECT_EQ(req.gpu_block_table.size(), 2u);
    EXPECT_EQ(bm.get_gpu_block(req.gpu_block_table[0]).token_ids,
              (std::vector<TokenId>{1, 2, 3, 4}));
    EXPECT_EQ(bm.get_gpu_block(req.gpu_block_table[1]).token_ids,
              (std::vector<TokenId>{5, 6, 7, 8}));

    bm.free_gpu_block(blocker1);
    bm.free_sequence(req);
    EXPECT_EQ(bm.num_free_gpu_blocks(), 3);
    EXPECT_EQ(bm.num_free_cpu_blocks(), 2);
}

TEST(BlockManagerTest, SnapshotReflectsAllFourVisualStates) {
    BlockManager bm(/*num_gpu_blocks=*/4, /*num_cpu_blocks=*/0, /*block_size=*/4);

    // Block 0: ALLOCATED_SHARED (ref_count == 2)
    const BlockId b0 = bm.allocate_gpu_block(1);
    bm.incref_gpu_block(b0, 1);

    // Block 1: ALLOCATED_EXCLUSIVE (ref_count == 1)
    const BlockId b1 = bm.allocate_gpu_block(1);

    // Block 2: CACHED_EVICTABLE (ref_count == 0, is_cached == true)
    const BlockId b2 = bm.allocate_gpu_block(1);
    bm.mark_block_cached(b2, 1);
    bm.free_gpu_block(b2);

    // Block 3: FREE
    const auto snaps = bm.get_block_states_snapshot();
    ASSERT_EQ(snaps.size(), 4u);
    EXPECT_EQ(snaps[0].visual_state, BlockVisualState::ALLOCATED_SHARED);
    EXPECT_EQ(snaps[1].visual_state, BlockVisualState::ALLOCATED_EXCLUSIVE);
    EXPECT_EQ(snaps[2].visual_state, BlockVisualState::CACHED_EVICTABLE);
    EXPECT_EQ(snaps[3].visual_state, BlockVisualState::FREE);

    bm.free_gpu_block(b0);
    bm.free_gpu_block(b0);
    bm.free_gpu_block(b1);
    bm.release_cached_block(b2);
    EXPECT_EQ(bm.num_free_gpu_blocks(), 4);
}

}  // namespace
}  // namespace lolaserve
