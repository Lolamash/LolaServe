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
    // =========================================================================
    // TODO(Lab 1.2): 从 free_gpu_blocks_ 队头分配一块 GPU 物理块
    //
    // 步骤：
    //   1. 若 free_gpu_blocks_.empty()，返回 kInvalidBlockId。
    //   2. 弹出队头 id（front() + pop_front()）。
    //   3. 初始化对应 PhysicalBlock：
    //      ref_count = 1, is_cached = false, last_access_step = current_step,
    //      token_ids.clear()。
    //   4. 返回 id。
    // =========================================================================
    (void)current_step;
    throw std::runtime_error("TODO(Lab 1.2): implement BlockManager::allocate_gpu_block");
}

void BlockManager::incref_gpu_block(BlockId block_id, std::uint64_t current_step) {
    // =========================================================================
    // TODO(Lab 1.2): 增加 GPU 物理块引用计数（支持共享与 CACHED_EVICTABLE 复活）
    //
    // 步骤：
    //   1. 调用 validate_gpu_block_id(block_id)。
    //   2. 若 blk.ref_count == 0 && !blk.is_cached（FREE 态），抛 std::logic_error。
    //      注意：ref_count == 0 && is_cached（CACHED_EVICTABLE）是合法的！
    //   3. ++blk.ref_count; blk.last_access_step = current_step;
    // =========================================================================
    (void)block_id;
    (void)current_step;
    throw std::runtime_error("TODO(Lab 1.2): implement BlockManager::incref_gpu_block");
}

void BlockManager::free_gpu_block(BlockId block_id) {
    // =========================================================================
    // TODO(Lab 1.2): 递减 GPU 物理块引用计数并维护“四态防泄漏不变量”
    //
    // 步骤：
    //   1. 调用 validate_gpu_block_id(block_id)。
    //   2. 若 blk.ref_count <= 0，抛出 std::logic_error（防 Double Free）。
    //   3. --blk.ref_count。
    //   4. 仅当 blk.ref_count == 0 && !blk.is_cached 时：
    //      清空 blk.token_ids 并将 block_id 放回 free_gpu_blocks_ 队尾。
    //      （若 is_cached == true，则停留在 CACHED_EVICTABLE 等待复用或淘汰！）
    // =========================================================================
    (void)block_id;
    throw std::runtime_error("TODO(Lab 1.2): implement BlockManager::free_gpu_block");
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
    // =========================================================================
    // TODO(Lab 1.2): 淘汰一块 CACHED_EVICTABLE 物理块回空闲池（供 RadixPrefixCache 调用）
    //
    // 步骤：
    //   1. 调用 validate_gpu_block_id(block_id)。
    //   2. 强制断言：若 !blk.is_cached 或 blk.ref_count > 0，抛 std::logic_error。
    //   3. blk.is_cached = false; blk.token_ids.clear();
    //   4. 将 block_id 放回 free_gpu_blocks_。
    // =========================================================================
    (void)block_id;
    throw std::runtime_error("TODO(Lab 1.2): implement BlockManager::release_cached_block");
}

bool BlockManager::allocate_for_prompt(SequenceRequest& req, std::uint64_t current_step) {
    // =========================================================================
    // TODO(Lab 1.3): 为 Prompt 事务性分配未命中前缀的剩余物理块
    //
    // 步骤：
    //   1. total_blocks_needed = SequenceRequest::blocks_needed_for(req.prompt_len(), block_size_)
    //   2. already_matched = req.gpu_block_table.size()（前缀缓存已匹配的块数）
    //      若 already_matched >= total_blocks_needed，直接返回 true。
    //   3. extra_needed = total_blocks_needed - already_matched
    //      事务检查：若 !can_allocate_gpu(extra_needed)，立刻返回 false（不产生任何副作用）。
    //   4. 循环 blk_idx = already_matched .. total_blocks_needed - 1：
    //      - 分配新块 id = allocate_gpu_block(current_step)
    //      - 计算切片 [start, end)，将 prompt_tokens 切片写入 blk.token_ids
    //      - req.gpu_block_table.push_back(id)
    //   5. 返回 true。
    // =========================================================================
    (void)req;
    (void)current_step;
    throw std::runtime_error("TODO(Lab 1.3): implement BlockManager::allocate_for_prompt");
}

bool BlockManager::allocate_decode_slot(SequenceRequest& req,
                                        TokenId token_to_store,
                                        std::vector<CopyOnWriteOp>& cow_ops,
                                        std::uint64_t current_step) {
    // =========================================================================
    // TODO(Lab 1.3): 为 Decode 步进预留 1 个 Token 槽位（含 Copy-on-Write）
    // 注意：此函数只操作物理块账本，切勿修改 req.output_tokens！
    //
    // 3 种情况：
    //   Case 1：req.gpu_block_table 为空，或尾块 token_ids.size() >= block_size_（已满）
    //     -> 调 allocate_gpu_block(current_step)，失败返 false；
    //     -> 写入 token_to_store，追加块号到 gpu_block_table，返 true。
    //
    //   Case 2a：尾块未满，但 tail_blk.ref_count > 1 || tail_blk.is_cached（共享或已缓存）
    //     -> 触发 Copy-on-Write！
    //     -> 申请 dst_id = allocate_gpu_block(current_step)，失败返 false（不改旧块）；
    //     -> 拷贝 tail_blk.token_ids 到 dst_blk 并追加 token_to_store；
    //     -> cow_ops.push_back(CopyOnWriteOp{tail_id, dst_id})；
    //     -> req.gpu_block_table.back() = dst_id;
    //     -> free_gpu_block(tail_id); 返回 true。
    //
    //   Case 2b：尾块未满且独享未缓存（ref_count == 1 && !is_cached）
    //     -> 原地 tail_blk.token_ids.push_back(token_to_store);
    //     -> 更新 tail_blk.last_access_step = current_step; 返回 true。
    // =========================================================================
    (void)req;
    (void)token_to_store;
    (void)cow_ops;
    (void)current_step;
    throw std::runtime_error("TODO(Lab 1.3): implement BlockManager::allocate_decode_slot");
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
    // =========================================================================
    // TODO(Lab 1.3): 零拷贝 Fork 块表（享元模式，供 Parallel Sampling / Beam Search）
    //
    // 步骤：
    //   1. 若 !dst.gpu_block_table.empty() || !dst.cpu_block_table.empty()，抛 std::logic_error。
    //   2. 遍历 src.gpu_block_table 中的每个 id：
    //      - incref_gpu_block(id, current_step)
    //      - dst.gpu_block_table.push_back(id)
    // =========================================================================
    (void)src;
    (void)dst;
    (void)current_step;
    throw std::runtime_error("TODO(Lab 1.3): implement BlockManager::fork_blocks");
}

void BlockManager::free_sequence(SequenceRequest& req) {
    // =========================================================================
    // TODO(Lab 1.2): 释放一条序列持有的全部 GPU 与 CPU 物理块并清空块表
    // =========================================================================
    (void)req;
    throw std::runtime_error("TODO(Lab 1.2): implement BlockManager::free_sequence");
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
    // =========================================================================
    // TODO(Lab 1.4): 事务性 GPU -> CPU Swap-Out
    //
    // 步骤：
    //   1. needed = req.gpu_block_table.size()；若为 0 直接返回 true。
    //   2. 事务检查：若 !can_allocate_cpu(needed)，直接返回 false（不改任何状态）。
    //   3. 逐块 allocate_cpu_block(current_step)，拷贝 token_ids，
    //      写入 req.cpu_block_table 和 mappings.push_back(SwapMapping{gpu_id, cpu_id})。
    //   4. 全部成功后，遍历释放原 req.gpu_block_table 中所有 GPU 块并清空之。
    //   5. 返回 true。
    // =========================================================================
    (void)req;
    (void)mappings;
    (void)current_step;
    throw std::runtime_error("TODO(Lab 1.4): implement BlockManager::swap_out");
}

bool BlockManager::swap_in(SequenceRequest& req,
                           std::vector<SwapMapping>& mappings,
                           std::uint64_t current_step) {
    // =========================================================================
    // TODO(Lab 1.4): 事务性 CPU -> GPU Swap-In（GPU 不足时必须保证 CPU 块表完好无损！）
    //
    // 步骤与 swap_out 对称：
    //   1. needed = req.cpu_block_table.size()；若为 0 直接返回 true。
    //   2. 事务检查：若 !can_allocate_gpu(needed)，直接返回 false。
    //   3. 逐块 allocate_gpu_block(current_step)，拷贝 token_ids，
    //      写入 req.gpu_block_table 和 mappings.push_back(SwapMapping{cpu_id, gpu_id})。
    //   4. 释放原 cpu_block_table 中所有 CPU 块并清空之，返回 true。
    // =========================================================================
    (void)req;
    (void)mappings;
    (void)current_step;
    throw std::runtime_error("TODO(Lab 1.4): implement BlockManager::swap_in");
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
    // =========================================================================
    // TODO(Lab 1.4): 汇总四态内存统计指标（active / shared / cached_evictable / utilization）
    // 提示：遍历 gpu_blocks_：
    //   - ref_count > 0  -> ++active_gpu_blocks（若 ref_count > 1 同时 ++shared_gpu_blocks）
    //   - else if is_cached -> ++cached_evictable_blocks
    //   - gpu_utilization = active_gpu_blocks / double(num_gpu_blocks_)
    // =========================================================================
    BlockMemoryStats stats;
    stats.num_gpu_blocks = num_gpu_blocks_;
    stats.num_cpu_blocks = num_cpu_blocks_;
    stats.block_size = block_size_;
    stats.free_gpu_blocks = num_free_gpu_blocks();
    stats.free_cpu_blocks = num_free_cpu_blocks();
    return stats;
}

std::vector<BlockSnapshot> BlockManager::get_block_states_snapshot() const {
    // =========================================================================
    // TODO(Lab 1.4): 生成所有 GPU 物理块的 4 色热力图快照
    // 映射规则：
    //   ref_count > 1   -> BlockVisualState::ALLOCATED_SHARED
    //   ref_count == 1  -> BlockVisualState::ALLOCATED_EXCLUSIVE
    //   is_cached       -> BlockVisualState::CACHED_EVICTABLE
    //   else            -> BlockVisualState::FREE
    // =========================================================================
    throw std::runtime_error("TODO(Lab 1.4): implement BlockManager::get_block_states_snapshot");
}

}  // namespace lolaserve
