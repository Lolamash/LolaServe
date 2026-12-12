#include "lolaserve/block_manager.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace lolaserve {

BlockManager::BlockManager(std::int32_t num_gpu_blocks,
                           std::int32_t num_cpu_blocks,
                           std::int32_t block_size)
    : num_gpu_blocks_(num_gpu_blocks),
      num_cpu_blocks_(num_cpu_blocks),
      block_size_(block_size) {
    if (num_gpu_blocks_ <= 0) {
        throw std::invalid_argument("num_gpu_blocks must be > 0");
    }
    if (num_cpu_blocks_ < 0) {
        throw std::invalid_argument("num_cpu_blocks must be >= 0");
    }
    if (block_size_ <= 0) {
        throw std::invalid_argument("block_size must be > 0");
    }

    gpu_blocks_.resize(static_cast<std::size_t>(num_gpu_blocks_));
    for (std::int32_t i = 0; i < num_gpu_blocks_; ++i) {
        gpu_blocks_[static_cast<std::size_t>(i)].block_id = i;
        gpu_blocks_[static_cast<std::size_t>(i)].is_gpu = true;
        gpu_blocks_[static_cast<std::size_t>(i)].token_ids.reserve(
            static_cast<std::size_t>(block_size_));
        free_gpu_blocks_.push_back(i);
    }

    cpu_blocks_.resize(static_cast<std::size_t>(num_cpu_blocks_));
    for (std::int32_t i = 0; i < num_cpu_blocks_; ++i) {
        cpu_blocks_[static_cast<std::size_t>(i)].block_id = i;
        cpu_blocks_[static_cast<std::size_t>(i)].is_gpu = false;
        cpu_blocks_[static_cast<std::size_t>(i)].token_ids.reserve(
            static_cast<std::size_t>(block_size_));
        free_cpu_blocks_.push_back(i);
    }
}

void BlockManager::validate_gpu_block_id(BlockId block_id) const {
    if (block_id < 0 || block_id >= num_gpu_blocks_) {
        throw std::out_of_range("Invalid GPU block_id: " + std::to_string(block_id));
    }
}

void BlockManager::validate_cpu_block_id(BlockId block_id) const {
    if (block_id < 0 || block_id >= num_cpu_blocks_) {
        throw std::out_of_range("Invalid CPU block_id: " + std::to_string(block_id));
    }
}

BlockId BlockManager::allocate_gpu_block(std::uint64_t current_step) {
    if (free_gpu_blocks_.empty()) {
        return kInvalidBlockId;
    }
    const BlockId id = free_gpu_blocks_.front();
    free_gpu_blocks_.pop_front();

    PhysicalBlock& blk = gpu_blocks_[static_cast<std::size_t>(id)];
    blk.ref_count = 1;
    blk.is_cached = false;
    blk.last_access_step = current_step;
    blk.token_ids.clear();
    return id;
}

void BlockManager::incref_gpu_block(BlockId block_id, std::uint64_t current_step) {
    validate_gpu_block_id(block_id);
    PhysicalBlock& blk = gpu_blocks_[static_cast<std::size_t>(block_id)];
    if (blk.ref_count == 0 && !blk.is_cached) {
        throw std::logic_error("Cannot incref a FREE GPU block: " + std::to_string(block_id));
    }
    ++blk.ref_count;
    blk.last_access_step = current_step;
}

void BlockManager::free_gpu_block(BlockId block_id) {
    validate_gpu_block_id(block_id);
    PhysicalBlock& blk = gpu_blocks_[static_cast<std::size_t>(block_id)];
    if (blk.ref_count <= 0) {
        throw std::logic_error("Double free detected on GPU block: " + std::to_string(block_id));
    }
    --blk.ref_count;
    // Return to free pool immediately only if not held warm by RadixPrefixCache.
    if (blk.ref_count == 0 && !blk.is_cached) {
        blk.token_ids.clear();
        free_gpu_blocks_.push_back(block_id);
    }
}

void BlockManager::mark_block_cached(BlockId block_id, std::uint64_t current_step) {
    validate_gpu_block_id(block_id);
    PhysicalBlock& blk = gpu_blocks_[static_cast<std::size_t>(block_id)];
    if (blk.ref_count == 0 && !blk.is_cached) {
        throw std::logic_error("Cannot mark a FREE GPU block as cached: " +
                               std::to_string(block_id));
    }
    blk.is_cached = true;
    blk.last_access_step = current_step;
}

void BlockManager::release_cached_block(BlockId block_id) {
    validate_gpu_block_id(block_id);
    PhysicalBlock& blk = gpu_blocks_[static_cast<std::size_t>(block_id)];
    if (!blk.is_cached) {
        throw std::logic_error("GPU block is not marked cached: " + std::to_string(block_id));
    }
    if (blk.ref_count > 0) {
        throw std::logic_error("Cannot evict GPU block with active ref_count > 0: " +
                               std::to_string(block_id));
    }
    blk.is_cached = false;
    blk.token_ids.clear();
    free_gpu_blocks_.push_back(block_id);
}

bool BlockManager::allocate_for_prompt(SequenceRequest& req, std::uint64_t current_step) {
    const std::int32_t total_blocks_needed =
        SequenceRequest::blocks_needed_for(req.prompt_len(), block_size_);
    const std::int32_t already_matched = static_cast<std::int32_t>(req.gpu_block_table.size());
    if (already_matched >= total_blocks_needed) {
        return true;
    }

    const std::int32_t extra_needed = total_blocks_needed - already_matched;
    if (!can_allocate_gpu(extra_needed)) {
        return false;
    }

    req.gpu_block_table.reserve(static_cast<std::size_t>(total_blocks_needed));
    for (std::int32_t blk_idx = already_matched; blk_idx < total_blocks_needed; ++blk_idx) {
        const BlockId id = allocate_gpu_block(current_step);
        PhysicalBlock& blk = gpu_blocks_[static_cast<std::size_t>(id)];

        const std::int32_t start = blk_idx * block_size_;
        const std::int32_t end = std::min(start + block_size_, req.prompt_len());
        blk.token_ids.assign(req.prompt_tokens.begin() + start, req.prompt_tokens.begin() + end);

        req.gpu_block_table.push_back(id);
    }
    return true;
}

bool BlockManager::allocate_decode_slot(SequenceRequest& req,
                                        TokenId token_to_store,
                                        std::vector<CopyOnWriteOp>& cow_ops,
                                        std::uint64_t current_step) {
    // Case 1: No blocks yet, or the tail physical block is already full -> allocate new block.
    if (req.gpu_block_table.empty() ||
        static_cast<std::int32_t>(
            gpu_blocks_[static_cast<std::size_t>(req.gpu_block_table.back())].token_ids.size()) >=
            block_size_) {
        const BlockId new_id = allocate_gpu_block(current_step);
        if (new_id == kInvalidBlockId) {
            return false;
        }
        gpu_blocks_[static_cast<std::size_t>(new_id)].token_ids.push_back(token_to_store);
        req.gpu_block_table.push_back(new_id);
        return true;
    }

    // Case 2: Tail block still has free slot(s).
    const BlockId tail_id = req.gpu_block_table.back();
    PhysicalBlock& tail_blk = gpu_blocks_[static_cast<std::size_t>(tail_id)];

    // Subcase 2a: Shared or cached -> trigger Copy-on-Write before mutating!
    if (tail_blk.ref_count > 1 || tail_blk.is_cached) {
        const BlockId dst_id = allocate_gpu_block(current_step);
        if (dst_id == kInvalidBlockId) {
            return false;
        }
        PhysicalBlock& dst_blk = gpu_blocks_[static_cast<std::size_t>(dst_id)];
        dst_blk.token_ids = tail_blk.token_ids;
        dst_blk.token_ids.push_back(token_to_store);

        cow_ops.push_back(CopyOnWriteOp{tail_id, dst_id});
        req.gpu_block_table.back() = dst_id;
        free_gpu_block(tail_id);
        return true;
    }

    // Subcase 2b: Exclusively owned and uncached -> write in-place with zero copy.
    tail_blk.token_ids.push_back(token_to_store);
    tail_blk.last_access_step = current_step;
    return true;
}

bool BlockManager::append_token_slot(SequenceRequest& req,
                                     TokenId new_token,
                                     std::vector<CopyOnWriteOp>& cow_ops,
                                     std::uint64_t current_step) {
    if (!allocate_decode_slot(req, new_token, cow_ops, current_step)) {
        return false;
    }
    req.output_tokens.push_back(new_token);
    return true;
}

void BlockManager::fork_blocks(const SequenceRequest& src,
                               SequenceRequest& dst,
                               std::uint64_t current_step) {
    if (!dst.gpu_block_table.empty() || !dst.cpu_block_table.empty()) {
        throw std::logic_error("Target sequence for fork_blocks must have empty block tables");
    }
    dst.gpu_block_table.reserve(src.gpu_block_table.size());
    for (const BlockId id : src.gpu_block_table) {
        incref_gpu_block(id, current_step);
        dst.gpu_block_table.push_back(id);
    }
}

void BlockManager::free_sequence(SequenceRequest& req) {
    for (const BlockId id : req.gpu_block_table) {
        free_gpu_block(id);
    }
    req.gpu_block_table.clear();

    for (const BlockId id : req.cpu_block_table) {
        free_cpu_block(id);
    }
    req.cpu_block_table.clear();
}

BlockId BlockManager::allocate_cpu_block(std::uint64_t current_step) {
    if (free_cpu_blocks_.empty()) {
        return kInvalidBlockId;
    }
    const BlockId id = free_cpu_blocks_.front();
    free_cpu_blocks_.pop_front();

    PhysicalBlock& blk = cpu_blocks_[static_cast<std::size_t>(id)];
    blk.ref_count = 1;
    blk.is_cached = false;
    blk.last_access_step = current_step;
    blk.token_ids.clear();
    return id;
}

void BlockManager::free_cpu_block(BlockId block_id) {
    validate_cpu_block_id(block_id);
    PhysicalBlock& blk = cpu_blocks_[static_cast<std::size_t>(block_id)];
    if (blk.ref_count <= 0) {
        throw std::logic_error("Double free detected on CPU block: " + std::to_string(block_id));
    }
    --blk.ref_count;
    if (blk.ref_count == 0) {
        blk.token_ids.clear();
        free_cpu_blocks_.push_back(block_id);
    }
}

bool BlockManager::swap_out(SequenceRequest& req,
                            std::vector<SwapMapping>& mappings,
                            std::uint64_t current_step) {
    const std::int32_t needed = static_cast<std::int32_t>(req.gpu_block_table.size());
    if (needed == 0) {
        return true;
    }
    if (!can_allocate_cpu(needed)) {
        return false;
    }

    req.cpu_block_table.reserve(static_cast<std::size_t>(needed));
    for (const BlockId gpu_id : req.gpu_block_table) {
        const BlockId cpu_id = allocate_cpu_block(current_step);
        cpu_blocks_[static_cast<std::size_t>(cpu_id)].token_ids =
            gpu_blocks_[static_cast<std::size_t>(gpu_id)].token_ids;
        req.cpu_block_table.push_back(cpu_id);
        mappings.push_back(SwapMapping{gpu_id, cpu_id});
    }

    for (const BlockId gpu_id : req.gpu_block_table) {
        free_gpu_block(gpu_id);
    }
    req.gpu_block_table.clear();
    return true;
}

bool BlockManager::swap_in(SequenceRequest& req,
                           std::vector<SwapMapping>& mappings,
                           std::uint64_t current_step) {
    const std::int32_t needed = static_cast<std::int32_t>(req.cpu_block_table.size());
    if (needed == 0) {
        return true;
    }
    if (!can_allocate_gpu(needed)) {
        return false;
    }

    req.gpu_block_table.reserve(static_cast<std::size_t>(needed));
    for (const BlockId cpu_id : req.cpu_block_table) {
        const BlockId gpu_id = allocate_gpu_block(current_step);
        gpu_blocks_[static_cast<std::size_t>(gpu_id)].token_ids =
            cpu_blocks_[static_cast<std::size_t>(cpu_id)].token_ids;
        req.gpu_block_table.push_back(gpu_id);
        mappings.push_back(SwapMapping{cpu_id, gpu_id});
    }

    for (const BlockId cpu_id : req.cpu_block_table) {
        free_cpu_block(cpu_id);
    }
    req.cpu_block_table.clear();
    return true;
}

const PhysicalBlock& BlockManager::get_gpu_block(BlockId block_id) const {
    validate_gpu_block_id(block_id);
    return gpu_blocks_[static_cast<std::size_t>(block_id)];
}

const PhysicalBlock& BlockManager::get_cpu_block(BlockId block_id) const {
    validate_cpu_block_id(block_id);
    return cpu_blocks_[static_cast<std::size_t>(block_id)];
}

BlockMemoryStats BlockManager::get_memory_stats() const noexcept {
    BlockMemoryStats stats;
    stats.num_gpu_blocks = num_gpu_blocks_;
    stats.num_cpu_blocks = num_cpu_blocks_;
    stats.block_size = block_size_;
    stats.free_gpu_blocks = num_free_gpu_blocks();
    stats.free_cpu_blocks = num_free_cpu_blocks();

    for (const PhysicalBlock& blk : gpu_blocks_) {
        if (blk.ref_count > 0) {
            ++stats.active_gpu_blocks;
            if (blk.ref_count > 1) {
                ++stats.shared_gpu_blocks;
            }
        } else if (blk.is_cached) {
            ++stats.cached_evictable_blocks;
        }
    }
    stats.gpu_utilization =
        static_cast<double>(stats.active_gpu_blocks) / static_cast<double>(num_gpu_blocks_);
    return stats;
}

std::vector<BlockSnapshot> BlockManager::get_block_states_snapshot() const {
    std::vector<BlockSnapshot> snapshots;
    snapshots.reserve(static_cast<std::size_t>(num_gpu_blocks_));

    for (const PhysicalBlock& blk : gpu_blocks_) {
        BlockSnapshot snap;
        snap.block_id = blk.block_id;
        snap.ref_count = blk.ref_count;
        snap.num_tokens = static_cast<std::int32_t>(blk.token_ids.size());

        if (blk.ref_count > 1) {
            snap.visual_state = BlockVisualState::ALLOCATED_SHARED;
        } else if (blk.ref_count == 1) {
            snap.visual_state = BlockVisualState::ALLOCATED_EXCLUSIVE;
        } else if (blk.is_cached) {
            snap.visual_state = BlockVisualState::CACHED_EVICTABLE;
        } else {
            snap.visual_state = BlockVisualState::FREE;
        }
        snapshots.push_back(snap);
    }
    return snapshots;
}

}  // namespace lolaserve
