#pragma once

#include <cstdint>
#include <deque>
#include <memory>
#include <unordered_map>
#include <vector>

#include "lolaserve/block_manager.hpp"
#include "lolaserve/observer.hpp"
#include "lolaserve/radix_cache.hpp"
#include "lolaserve/types.hpp"

namespace lolaserve {

enum class SchedulingPolicyType : std::uint8_t {
    STATIC = 0,
    CONTINUOUS_FCFS = 1,
    CONTINUOUS_SJF = 2
};

enum class PreemptionPolicyType : std::uint8_t {
    RECOMPUTE = 0,
    SWAP = 1
};

struct SchedulerConfig {
    std::int32_t max_num_seqs = 16;
    std::int32_t max_num_batched_tokens = 2048;
    bool enable_prefix_cache = true;
    SchedulingPolicyType scheduling_policy = SchedulingPolicyType::CONTINUOUS_FCFS;
    PreemptionPolicyType preemption_policy = PreemptionPolicyType::RECOMPUTE;
};

struct ScheduledSeqInfo {
    RequestId request_id = 0;
    bool is_prefill = false;
    std::int32_t num_computed_tokens = 0;
    std::int32_t num_tokens_to_compute = 0;
    std::int32_t cached_prefix_tokens = 0;
    std::vector<TokenId> input_tokens;
    std::vector<BlockId> block_table;
};

struct ScheduleOutput {
    std::uint64_t step_id = 0;
    std::vector<ScheduledSeqInfo> prefill_seqs;
    std::vector<ScheduledSeqInfo> decode_seqs;
    std::vector<CopyOnWriteOp> cow_ops;
    std::vector<SwapMapping> blocks_to_swap_out;
    std::vector<SwapMapping> blocks_to_swap_in;
    std::int32_t num_preempted = 0;
    std::int32_t total_batched_tokens = 0;

    bool is_empty() const noexcept {
        return prefill_seqs.empty() && decode_seqs.empty();
    }
};

struct StepCommitResult {
    std::vector<RequestId> finished_request_ids;
};

/// Strategy interface for preemption when GPU KV-Cache blocks are exhausted.
class IPreemptionPolicy {
public:
    virtual ~IPreemptionPolicy() = default;
    virtual void preempt(SequenceRequest& victim,
                         BlockManager& bm,
                         std::deque<std::shared_ptr<SequenceRequest>>& waiting,
                         std::deque<std::shared_ptr<SequenceRequest>>& swapped,
                         std::shared_ptr<SequenceRequest> victim_ptr,
                         std::vector<SwapMapping>& swap_out_mappings,
                         std::uint64_t current_step) = 0;
};

class RecomputePreemptionPolicy final : public IPreemptionPolicy {
public:
    void preempt(SequenceRequest& victim,
                 BlockManager& bm,
                 std::deque<std::shared_ptr<SequenceRequest>>& waiting,
                 std::deque<std::shared_ptr<SequenceRequest>>& swapped,
                 std::shared_ptr<SequenceRequest> victim_ptr,
                 std::vector<SwapMapping>& swap_out_mappings,
                 std::uint64_t current_step) override;
};

class SwapPreemptionPolicy final : public IPreemptionPolicy {
public:
    void preempt(SequenceRequest& victim,
                 BlockManager& bm,
                 std::deque<std::shared_ptr<SequenceRequest>>& waiting,
                 std::deque<std::shared_ptr<SequenceRequest>>& swapped,
                 std::shared_ptr<SequenceRequest> victim_ptr,
                 std::vector<SwapMapping>& swap_out_mappings,
                 std::uint64_t current_step) override;
};

/// Strategy interface for selecting waiting requests and deciding admission rules.
class ISchedulingPolicy {
public:
    virtual ~ISchedulingPolicy() = default;
    virtual bool can_admit_waiting(std::size_t running_count,
                                   std::size_t swapped_count) const noexcept = 0;
    virtual std::size_t pick_next_waiting_index(
        const std::deque<std::shared_ptr<SequenceRequest>>& waiting) const noexcept = 0;
};

class StaticBatchPolicy final : public ISchedulingPolicy {
public:
    bool can_admit_waiting(std::size_t running_count,
                           std::size_t swapped_count) const noexcept override {
        return running_count == 0 && swapped_count == 0;
    }
    std::size_t pick_next_waiting_index(
        const std::deque<std::shared_ptr<SequenceRequest>>& /*waiting*/) const noexcept override {
        return 0;
    }
};

class ContinuousFCFSPolicy final : public ISchedulingPolicy {
public:
    bool can_admit_waiting(std::size_t /*running_count*/,
                           std::size_t swapped_count) const noexcept override {
        return swapped_count == 0;
    }
    std::size_t pick_next_waiting_index(
        const std::deque<std::shared_ptr<SequenceRequest>>& /*waiting*/) const noexcept override {
        return 0;
    }
};

class ContinuousSJFPolicy final : public ISchedulingPolicy {
public:
    bool can_admit_waiting(std::size_t /*running_count*/,
                           std::size_t swapped_count) const noexcept override {
        return swapped_count == 0;
    }
    std::size_t pick_next_waiting_index(
        const std::deque<std::shared_ptr<SequenceRequest>>& waiting) const noexcept override;
};

/**
 * @brief Iteration-level LLM Request Scheduler integrating BlockManager, RadixPrefixCache,
 *        Strategy Pattern (Scheduling & Preemption), and Observer Pattern.
 */
class Scheduler {
public:
    Scheduler(std::int32_t num_gpu_blocks,
              std::int32_t num_cpu_blocks,
              std::int32_t block_size,
              SchedulerConfig config = {});

    void add_observer(IEngineObserver* observer);
    void remove_observer(IEngineObserver* observer);

    /// Submits a new request into the waiting queue.
    void add_request(SequenceRequest req);

    /// Cancels an active/waiting/swapped request and releases its resources.
    bool abort_request(RequestId request_id);

    /// Schedules one iteration step (Decode + Swap-In + Prefill) and reserves KV blocks.
    ScheduleOutput step();

    /**
     * @brief Commits newly sampled tokens produced by the ModelRunner for the last step.
     *
     * Maps request_id -> generated_token_id. Transitions PREFILL->DECODE, checks EOS and
     * max_new_tokens, inserts full blocks into RadixPrefixCache, and frees finished sequences.
     */
    StepCommitResult commit_step_outputs(
        const std::unordered_map<RequestId, TokenId>& generated_tokens);

    // --- Runtime inspection ---
    bool has_unfinished_requests() const noexcept {
        return !waiting_.empty() || !running_.empty() || !swapped_.empty();
    }
    std::uint64_t current_step() const noexcept { return current_step_; }
    const SchedulerConfig& config() const noexcept { return config_; }
    const BlockManager& block_manager() const noexcept { return block_manager_; }
    const RadixPrefixCache& radix_cache() const noexcept { return radix_cache_; }

    SchedulerMetrics get_metrics() const noexcept;
    std::vector<BlockSnapshot> get_block_states_snapshot() const {
        return block_manager_.get_block_states_snapshot();
    }

private:
    bool ensure_gpu_blocks(std::int32_t needed);
    bool allocate_blocks_for_sequence(SequenceRequest& req,
                                      const std::vector<TokenId>& all_tokens,
                                      std::uint64_t current_step);
    void finish_request(const std::shared_ptr<SequenceRequest>& req, RequestState terminal_state);

    BlockManager block_manager_;
    RadixPrefixCache radix_cache_;
    SchedulerConfig config_;
    std::unique_ptr<ISchedulingPolicy> scheduling_policy_;
    std::unique_ptr<IPreemptionPolicy> preemption_policy_;

    std::deque<std::shared_ptr<SequenceRequest>> waiting_;
    std::deque<std::shared_ptr<SequenceRequest>> running_;
    std::deque<std::shared_ptr<SequenceRequest>> swapped_;
    std::unordered_map<RequestId, std::shared_ptr<SequenceRequest>> active_index_;

    std::vector<IEngineObserver*> observers_;
    std::uint64_t current_step_ = 0;
    std::int32_t finished_count_ = 0;
    std::int32_t total_preemptions_ = 0;
};

}  // namespace lolaserve
