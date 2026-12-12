#pragma once

#include <cstdint>
#include <deque>
#include <vector>

#include "lolaserve/types.hpp"

namespace lolaserve {

/**
 * @brief Paged KV-Cache physical block pool manager (Object Pool & Flyweight Pattern).
 *
 * Mirrors vLLM's BlockSpaceManager: manages fixed-size GPU and CPU KV-Cache physical
 * blocks, tracks reference counts for prefix/beam sharing, emits Copy-on-Write (CoW)
 * operations before mutating shared blocks, and coordinates GPU<->CPU Swap mappings.
 *
 * Key invariant for every GPU block:
 *   - FREE:                ref_count == 0 && !is_cached (lives in free_gpu_blocks_)
 *   - ALLOCATED_EXCLUSIVE: ref_count == 1
 *   - ALLOCATED_SHARED:    ref_count >  1
 *   - CACHED_EVICTABLE:    ref_count == 0 &&  is_cached (held by RadixPrefixCache)
 */
class BlockManager {
public:
    BlockManager(std::int32_t num_gpu_blocks,
                 std::int32_t num_cpu_blocks,
                 std::int32_t block_size);

    // Non-copyable, movable
    BlockManager(const BlockManager&) = delete;
    BlockManager& operator=(const BlockManager&) = delete;
    BlockManager(BlockManager&&) noexcept = default;
    BlockManager& operator=(BlockManager&&) noexcept = default;

    // --- Basic capacity queries ---
    std::int32_t num_gpu_blocks() const noexcept { return num_gpu_blocks_; }
    std::int32_t num_cpu_blocks() const noexcept { return num_cpu_blocks_; }
    std::int32_t block_size() const noexcept { return block_size_; }
    std::int32_t num_free_gpu_blocks() const noexcept {
        return static_cast<std::int32_t>(free_gpu_blocks_.size());
    }
    std::int32_t num_free_cpu_blocks() const noexcept {
        return static_cast<std::int32_t>(free_cpu_blocks_.size());
    }
    bool can_allocate_gpu(std::int32_t num_blocks) const noexcept {
        return num_blocks >= 0 && num_free_gpu_blocks() >= num_blocks;
    }
    bool can_allocate_cpu(std::int32_t num_blocks) const noexcept {
        return num_blocks >= 0 && num_free_cpu_blocks() >= num_blocks;
    }

    // --- Single GPU block primitives ---
    /// Allocates one GPU block with ref_count = 1. Returns kInvalidBlockId if exhausted.
    BlockId allocate_gpu_block(std::uint64_t current_step = 0);

    /// Increments ref_count of a GPU block (used for prefix sharing / fork).
    void incref_gpu_block(BlockId block_id, std::uint64_t current_step = 0);

    /// Decrements ref_count of a GPU block. Returns it to free pool only if !is_cached.
    void free_gpu_block(BlockId block_id);

    // --- Prefix cache coordination primitives (used by RadixPrefixCache in Step 2.2) ---
    /// Marks a GPU block as indexed by RadixPrefixCache (prevents automatic return to free pool).
    void mark_block_cached(BlockId block_id, std::uint64_t current_step = 0);

    /// Called by RadixPrefixCache when evicting an unreferenced (ref_count == 0) cached block.
    void release_cached_block(BlockId block_id);

    // --- Sequence-level allocation & Copy-on-Write ---
    /**
     * @brief Allocates GPU blocks for a sequence's initial tokens (beyond any matched prefix).
     *
     * Expects `req.gpu_block_table` to already hold any prefix-matched blocks (whose ref_counts
     * have already been incremented). Allocates the remaining required blocks and records
     * token IDs into newly allocated blocks.
     *
     * @return true on success; false if free GPU blocks are insufficient (transactional: no leak).
     */
    bool allocate_for_prompt(SequenceRequest& req, std::uint64_t current_step = 0);

    /**
     * @brief Ensures GPU KV-Cache slot capacity for storing 1 decode token (`token_to_store`).
     *
     * Does NOT modify `req.output_tokens` (used by Scheduler when preparing a decode step
     * for the previously generated token). Handles block-boundary allocation and CoW.
     */
    bool allocate_decode_slot(SequenceRequest& req,
                              TokenId token_to_store,
                              std::vector<CopyOnWriteOp>& cow_ops,
                              std::uint64_t current_step = 0);

    /**
     * @brief Convenience wrapper: allocates slot AND appends `new_token` to `req.output_tokens`.
     */
    bool append_token_slot(SequenceRequest& req,
                           TokenId new_token,
                           std::vector<CopyOnWriteOp>& cow_ops,
                           std::uint64_t current_step = 0);

    /**
     * @brief Forks a sequence's block table via Zero-Copy reference sharing.
     *
     * Increments ref_count on every block in `src.gpu_block_table` and copies the mapping
     * to `dst.gpu_block_table`. Subsequent writes to the shared tail block trigger CoW.
     */
    void fork_blocks(const SequenceRequest& src,
                     SequenceRequest& dst,
                     std::uint64_t current_step = 0);

    /// Frees all GPU blocks (and any CPU blocks) currently referenced by `req`.
    void free_sequence(SequenceRequest& req);

    // --- Swap preemption primitives (GPU <-> CPU) ---
    /// Moves `req`'s GPU blocks to CPU blocks. Returns false without modifying state if CPU full.
    bool swap_out(SequenceRequest& req,
                  std::vector<SwapMapping>& mappings,
                  std::uint64_t current_step = 0);

    /// Restores `req`'s CPU blocks back to GPU blocks. Returns false without modifying state if GPU full.
    bool swap_in(SequenceRequest& req,
                 std::vector<SwapMapping>& mappings,
                 std::uint64_t current_step = 0);

    // --- Inspection & Visualization telemetry ---
    const PhysicalBlock& get_gpu_block(BlockId block_id) const;
    const PhysicalBlock& get_cpu_block(BlockId block_id) const;
    BlockMemoryStats get_memory_stats() const noexcept;
    std::vector<BlockSnapshot> get_block_states_snapshot() const;

private:
    BlockId allocate_cpu_block(std::uint64_t current_step);
    void free_cpu_block(BlockId block_id);
    void validate_gpu_block_id(BlockId block_id) const;
    void validate_cpu_block_id(BlockId block_id) const;

    std::int32_t num_gpu_blocks_;
    std::int32_t num_cpu_blocks_;
    std::int32_t block_size_;

    std::vector<PhysicalBlock> gpu_blocks_;
    std::deque<BlockId> free_gpu_blocks_;

    std::vector<PhysicalBlock> cpu_blocks_;
    std::deque<BlockId> free_cpu_blocks_;
};

}  // namespace lolaserve
