#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace lolaserve {

using RequestId = std::uint64_t;
using BlockId = std::int32_t;
using TokenId = std::int32_t;

constexpr BlockId kInvalidBlockId = -1;

/// Lifecycle state of an inference request (State Pattern).
enum class RequestState : std::uint8_t {
    WAITING = 0,
    RUNNING_PREFILL = 1,
    RUNNING_DECODE = 2,
    SWAPPED = 3,
    FINISHED = 4,
    ABORTED = 5
};

inline const char* to_string(RequestState state) noexcept {
    switch (state) {
        case RequestState::WAITING:
            return "WAITING";
        case RequestState::RUNNING_PREFILL:
            return "RUNNING_PREFILL";
        case RequestState::RUNNING_DECODE:
            return "RUNNING_DECODE";
        case RequestState::SWAPPED:
            return "SWAPPED";
        case RequestState::FINISHED:
            return "FINISHED";
        case RequestState::ABORTED:
            return "ABORTED";
    }
    return "UNKNOWN";
}

/// Validates legal state transitions matching docs/ARCHITECTURE.md Section 4.2.
inline bool is_valid_transition(RequestState from, RequestState to) noexcept {
    if (from == to) {
        return from == RequestState::RUNNING_DECODE;
    }
    switch (from) {
        case RequestState::WAITING:
            return to == RequestState::RUNNING_PREFILL || to == RequestState::ABORTED;
        case RequestState::RUNNING_PREFILL:
            return to == RequestState::RUNNING_DECODE || to == RequestState::WAITING ||
                   to == RequestState::FINISHED || to == RequestState::ABORTED;
        case RequestState::RUNNING_DECODE:
            return to == RequestState::WAITING || to == RequestState::SWAPPED ||
                   to == RequestState::FINISHED || to == RequestState::ABORTED;
        case RequestState::SWAPPED:
            return to == RequestState::RUNNING_DECODE || to == RequestState::ABORTED;
        case RequestState::FINISHED:
        case RequestState::ABORTED:
            return false;
    }
    return false;
}

/// Visual state of a single physical GPU KV-Cache block (used by Web Console heatmap).
enum class BlockVisualState : std::uint8_t {
    FREE = 0,                 // ref_count == 0 && !is_cached
    ALLOCATED_EXCLUSIVE = 1,  // ref_count == 1
    ALLOCATED_SHARED = 2,     // ref_count > 1 (shared across active requests)
    CACHED_EVICTABLE = 3      // ref_count == 0 && is_cached (warm in RadixPrefixCache)
};

/// Metadata for a single fixed-size physical KV-Cache block (Object Pool & Flyweight).
struct PhysicalBlock {
    BlockId block_id = kInvalidBlockId;
    bool is_gpu = true;
    std::int32_t ref_count = 0;
    bool is_cached = false;
    std::uint64_t last_access_step = 0;
    std::vector<TokenId> token_ids;
};

/// Lightweight snapshot of one physical GPU block for real-time visualization.
struct BlockSnapshot {
    BlockId block_id = kInvalidBlockId;
    BlockVisualState visual_state = BlockVisualState::FREE;
    std::int32_t ref_count = 0;
    std::int32_t num_tokens = 0;
};

/// Summary metrics for KV-Cache memory pool usage.
struct BlockMemoryStats {
    std::int32_t num_gpu_blocks = 0;
    std::int32_t num_cpu_blocks = 0;
    std::int32_t block_size = 0;
    std::int32_t free_gpu_blocks = 0;
    std::int32_t active_gpu_blocks = 0;   // ref_count > 0
    std::int32_t shared_gpu_blocks = 0;   // ref_count > 1
    std::int32_t cached_evictable_blocks = 0;  // ref_count == 0 && is_cached
    std::int32_t free_cpu_blocks = 0;
    double gpu_utilization = 0.0;  // active_gpu_blocks / num_gpu_blocks
};

/// Instruction emitted by BlockManager when a shared block must be copied before writing.
struct CopyOnWriteOp {
    BlockId src_block_id = kInvalidBlockId;
    BlockId dst_block_id = kInvalidBlockId;
};

/// Instruction emitted by BlockManager for GPU <-> CPU KV-Cache swap preemption.
struct SwapMapping {
    BlockId src_block_id = kInvalidBlockId;
    BlockId dst_block_id = kInvalidBlockId;
};

/// Represents one inference request tracked by the Scheduler and BlockManager.
struct SequenceRequest {
    RequestId request_id = 0;
    std::vector<TokenId> prompt_tokens;
    std::vector<TokenId> output_tokens;
    std::int32_t max_new_tokens = 64;
    std::int32_t eos_token_id = -1;

    // Progress & cache telemetry
    std::int32_t computed_tokens = 0;
    std::int32_t cached_prefix_tokens = 0;
    std::int32_t preemption_count = 0;
    std::uint64_t arrival_step = 0;

    // State & logical-to-physical KV-Cache block mapping
    RequestState state = RequestState::WAITING;
    std::vector<BlockId> gpu_block_table;
    std::vector<BlockId> cpu_block_table;

    std::int32_t prompt_len() const noexcept {
        return static_cast<std::int32_t>(prompt_tokens.size());
    }

    std::int32_t output_len() const noexcept {
        return static_cast<std::int32_t>(output_tokens.size());
    }

    std::int32_t total_tokens() const noexcept {
        return prompt_len() + output_len();
    }

    /// Number of physical KV blocks required to store `num_tokens` tokens.
    static std::int32_t blocks_needed_for(std::int32_t num_tokens,
                                          std::int32_t block_size) noexcept {
        if (num_tokens <= 0 || block_size <= 0) {
            return 0;
        }
        return (num_tokens + block_size - 1) / block_size;
    }

    std::int32_t num_required_blocks(std::int32_t block_size) const noexcept {
        return blocks_needed_for(total_tokens(), block_size);
    }

    bool is_finished() const noexcept {
        return state == RequestState::FINISHED || state == RequestState::ABORTED;
    }

    /// Enforces legal State Pattern transitions.
    void transition_to(RequestState new_state) {
        if (!is_valid_transition(state, new_state)) {
            throw std::logic_error(std::string("Invalid RequestState transition from ") +
                                   to_string(state) + " to " + to_string(new_state));
        }
        state = new_state;
    }
};

}  // namespace lolaserve
