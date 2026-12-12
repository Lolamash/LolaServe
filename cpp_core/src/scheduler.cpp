#include "lolaserve/scheduler.hpp"

#include <algorithm>
#include <stdexcept>

namespace lolaserve {

namespace {

std::vector<TokenId> concat_all_tokens(const SequenceRequest& req) {
    std::vector<TokenId> all;
    all.reserve(req.prompt_tokens.size() + req.output_tokens.size());
    all.insert(all.end(), req.prompt_tokens.begin(), req.prompt_tokens.end());
    all.insert(all.end(), req.output_tokens.begin(), req.output_tokens.end());
    return all;
}

std::unique_ptr<ISchedulingPolicy> make_scheduling_policy(SchedulingPolicyType type) {
    switch (type) {
        case SchedulingPolicyType::STATIC:
            return std::make_unique<StaticBatchPolicy>();
        case SchedulingPolicyType::CONTINUOUS_FCFS:
            return std::make_unique<ContinuousFCFSPolicy>();
        case SchedulingPolicyType::CONTINUOUS_SJF:
            return std::make_unique<ContinuousSJFPolicy>();
    }
    return std::make_unique<ContinuousFCFSPolicy>();
}

std::unique_ptr<IPreemptionPolicy> make_preemption_policy(PreemptionPolicyType type) {
    switch (type) {
        case PreemptionPolicyType::RECOMPUTE:
            return std::make_unique<RecomputePreemptionPolicy>();
        case PreemptionPolicyType::SWAP:
            return std::make_unique<SwapPreemptionPolicy>();
    }
    return std::make_unique<RecomputePreemptionPolicy>();
}

}  // namespace

void RecomputePreemptionPolicy::preempt(
    SequenceRequest& victim,
    BlockManager& bm,
    std::deque<std::shared_ptr<SequenceRequest>>& waiting,
    std::deque<std::shared_ptr<SequenceRequest>>& /*swapped*/,
    std::shared_ptr<SequenceRequest> victim_ptr,
    std::vector<SwapMapping>& /*swap_out_mappings*/,
    std::uint64_t /*current_step*/) {
    bm.free_sequence(victim);
    victim.computed_tokens = 0;
    victim.cached_prefix_tokens = 0;
    ++victim.preemption_count;
    victim.transition_to(RequestState::WAITING);
    waiting.push_front(std::move(victim_ptr));
}

void SwapPreemptionPolicy::preempt(
    SequenceRequest& victim,
    BlockManager& bm,
    std::deque<std::shared_ptr<SequenceRequest>>& waiting,
    std::deque<std::shared_ptr<SequenceRequest>>& swapped,
    std::shared_ptr<SequenceRequest> victim_ptr,
    std::vector<SwapMapping>& swap_out_mappings,
    std::uint64_t current_step) {
    if (bm.swap_out(victim, swap_out_mappings, current_step)) {
        ++victim.preemption_count;
        victim.transition_to(RequestState::SWAPPED);
        swapped.push_back(std::move(victim_ptr));
        return;
    }
    // Graceful fallback to recompute if CPU swap pool is full.
    RecomputePreemptionPolicy fallback;
    fallback.preempt(victim, bm, waiting, swapped, std::move(victim_ptr), swap_out_mappings,
                     current_step);
}

std::size_t ContinuousSJFPolicy::pick_next_waiting_index(
    const std::deque<std::shared_ptr<SequenceRequest>>& waiting) const noexcept {
    std::size_t best_idx = 0;
    std::int32_t best_cost = waiting[0]->total_tokens() + waiting[0]->max_new_tokens;
    for (std::size_t i = 1; i < waiting.size(); ++i) {
        const std::int32_t cost = waiting[i]->total_tokens() + waiting[i]->max_new_tokens;
        if (cost < best_cost) {
            best_cost = cost;
            best_idx = i;
        }
    }
    return best_idx;
}

Scheduler::Scheduler(std::int32_t num_gpu_blocks,
                     std::int32_t num_cpu_blocks,
                     std::int32_t block_size,
                     SchedulerConfig config)
    : block_manager_(num_gpu_blocks, num_cpu_blocks, block_size),
      radix_cache_(block_manager_),
      config_(config),
      scheduling_policy_(make_scheduling_policy(config.scheduling_policy)),
      preemption_policy_(make_preemption_policy(config.preemption_policy)) {}

void Scheduler::add_observer(IEngineObserver* observer) {
    if (observer != nullptr) {
        observers_.push_back(observer);
    }
}

void Scheduler::remove_observer(IEngineObserver* observer) {
    observers_.erase(std::remove(observers_.begin(), observers_.end(), observer), observers_.end());
}

void Scheduler::add_request(SequenceRequest req) {
    if (req.prompt_tokens.empty()) {
        throw std::invalid_argument("SequenceRequest prompt_tokens cannot be empty");
    }
    if (active_index_.count(req.request_id) > 0) {
        throw std::invalid_argument("Duplicate request_id submitted to Scheduler");
    }
    req.state = RequestState::WAITING;
    req.arrival_step = current_step_;
    auto ptr = std::make_shared<SequenceRequest>(std::move(req));
    active_index_[ptr->request_id] = ptr;
    waiting_.push_back(std::move(ptr));
}

bool Scheduler::abort_request(RequestId request_id) {
    auto it = active_index_.find(request_id);
    if (it == active_index_.end()) {
        return false;
    }
    std::shared_ptr<SequenceRequest> req = it->second;

    auto erase_from = [request_id](std::deque<std::shared_ptr<SequenceRequest>>& q) {
        q.erase(std::remove_if(q.begin(), q.end(),
                               [request_id](const std::shared_ptr<SequenceRequest>& p) {
                                   return p->request_id == request_id;
                               }),
                q.end());
    };
    erase_from(waiting_);
    erase_from(running_);
    erase_from(swapped_);

    finish_request(req, RequestState::ABORTED);
    return true;
}

bool Scheduler::ensure_gpu_blocks(std::int32_t needed) {
    if (block_manager_.can_allocate_gpu(needed)) {
        return true;
    }
    const std::int32_t deficit = needed - block_manager_.num_free_gpu_blocks();
    if (deficit > 0) {
        radix_cache_.evict(deficit);
    }
    return block_manager_.can_allocate_gpu(needed);
}

bool Scheduler::allocate_blocks_for_sequence(SequenceRequest& req,
                                              const std::vector<TokenId>& all_tokens,
                                              std::uint64_t current_step) {
    const std::int32_t block_size = block_manager_.block_size();
    const std::int32_t total_len = static_cast<std::int32_t>(all_tokens.size());
    const std::int32_t total_blocks_needed =
        SequenceRequest::blocks_needed_for(total_len, block_size);
    const std::int32_t already_matched = static_cast<std::int32_t>(req.gpu_block_table.size());
    const std::int32_t extra_needed = total_blocks_needed - already_matched;

    if (extra_needed <= 0) {
        return true;
    }
    if (!ensure_gpu_blocks(extra_needed)) {
        return false;
    }

    // Populate newly allocated blocks with corresponding slices of `all_tokens`.
    // Temporarily delegate via BlockManager::allocate_gpu_block & block_manager_ helpers.
    // Note: if req has no output tokens yet, allocate_for_prompt fills prompt slices directly.
    if (req.output_tokens.empty()) {
        return block_manager_.allocate_for_prompt(req, current_step);
    }

    // Recompute path after preemption: prompt_tokens + previously generated output_tokens.
    SequenceRequest temp;
    temp.prompt_tokens = all_tokens;
    temp.gpu_block_table = req.gpu_block_table;
    if (!block_manager_.allocate_for_prompt(temp, current_step)) {
        return false;
    }
    req.gpu_block_table = std::move(temp.gpu_block_table);
    return true;
}

ScheduleOutput Scheduler::step() {
    ++current_step_;
    ScheduleOutput out;
    out.step_id = current_step_;

    std::int32_t token_budget = config_.max_num_batched_tokens;

    // ------------------------------------------------------------------
    // Phase 1: Advance currently RUNNING_DECODE sequences by 1 token slot
    // ------------------------------------------------------------------
    std::deque<std::shared_ptr<SequenceRequest>> next_running;
    while (!running_.empty()) {
        auto req = running_.front();
        running_.pop_front();

        // Decode step stores KV for the last generated token.
        const TokenId token_to_decode = req->output_tokens.back();

        // Try allocating decode slot (may need 0 blocks, 1 new block, or 1 CoW block).
        bool allocated = block_manager_.allocate_decode_slot(*req, token_to_decode, out.cow_ops,
                                                             current_step_);
        while (!allocated) {
            // First try evicting unreferenced RadixPrefixCache blocks.
            if (radix_cache_.evict(1) > 0) {
                allocated = block_manager_.allocate_decode_slot(*req, token_to_decode, out.cow_ops,
                                                                current_step_);
                continue;
            }

            // Still out of GPU blocks -> preempt the newest running sequence (LIFO).
            std::shared_ptr<SequenceRequest> victim;
            bool victim_already_stepped = false;
            if (!running_.empty()) {
                victim = running_.back();
                running_.pop_back();
            } else if (!next_running.empty()) {
                victim = next_running.back();
                next_running.pop_back();
                victim_already_stepped = true;
                // Remove its ScheduledSeqInfo from out.decode_seqs as well
                if (!out.decode_seqs.empty() &&
                    out.decode_seqs.back().request_id == victim->request_id) {
                    out.total_batched_tokens -= out.decode_seqs.back().num_tokens_to_compute;
                    token_budget += out.decode_seqs.back().num_tokens_to_compute;
                    out.decode_seqs.pop_back();
                }
            } else {
                // Single sequence exceeds total GPU memory capacity -> gracefully abort.
                finish_request(req, RequestState::ABORTED);
                break;
            }

            if (victim_already_stepped) {
                // Victim already mutated its speculative decode slot this step -> use Recompute.
                RecomputePreemptionPolicy recompute_fallback;
                recompute_fallback.preempt(*victim, block_manager_, waiting_, swapped_, victim,
                                           out.blocks_to_swap_out, current_step_);
            } else {
                preemption_policy_->preempt(*victim, block_manager_, waiting_, swapped_, victim,
                                            out.blocks_to_swap_out, current_step_);
            }
            ++out.num_preempted;
            ++total_preemptions_;

            allocated = block_manager_.allocate_decode_slot(*req, token_to_decode, out.cow_ops,
                                                            current_step_);
        }

        if (!allocated) {
            continue;
        }

        ScheduledSeqInfo info;
        info.request_id = req->request_id;
        info.is_prefill = false;
        info.num_computed_tokens = req->computed_tokens;
        info.num_tokens_to_compute = 1;
        info.cached_prefix_tokens = req->cached_prefix_tokens;
        info.input_tokens = {token_to_decode};
        info.block_table = req->gpu_block_table;

        out.decode_seqs.push_back(std::move(info));
        out.total_batched_tokens += 1;
        token_budget -= 1;
        next_running.push_back(std::move(req));
    }
    running_ = std::move(next_running);

    // ------------------------------------------------------------------
    // Phase 2: Try Swap-In if swapped queue is non-empty and no preemption occurred
    // ------------------------------------------------------------------
    while (out.num_preempted == 0 && !swapped_.empty() &&
           static_cast<std::int32_t>(running_.size()) < config_.max_num_seqs && token_budget > 0) {
        auto req = swapped_.front();
        const std::int32_t needed_blocks = static_cast<std::int32_t>(req->cpu_block_table.size());
        if (!ensure_gpu_blocks(needed_blocks)) {
            break;
        }
        if (!block_manager_.swap_in(*req, out.blocks_to_swap_in, current_step_)) {
            break;
        }
        swapped_.pop_front();
        req->transition_to(RequestState::RUNNING_DECODE);

        const TokenId token_to_decode = req->output_tokens.back();
        if (!block_manager_.allocate_decode_slot(*req, token_to_decode, out.cow_ops,
                                                 current_step_)) {
            // Put back to swapped if we couldn't fit the extra slot after swap-in.
            block_manager_.swap_out(*req, out.blocks_to_swap_out, current_step_);
            req->transition_to(RequestState::SWAPPED);
            swapped_.push_front(std::move(req));
            break;
        }

        ScheduledSeqInfo info;
        info.request_id = req->request_id;
        info.is_prefill = false;
        info.num_computed_tokens = req->computed_tokens;
        info.num_tokens_to_compute = 1;
        info.cached_prefix_tokens = req->cached_prefix_tokens;
        info.input_tokens = {token_to_decode};
        info.block_table = req->gpu_block_table;

        out.decode_seqs.push_back(std::move(info));
        out.total_batched_tokens += 1;
        token_budget -= 1;
        running_.push_back(std::move(req));
    }

    // ------------------------------------------------------------------
    // Phase 3: Admit WAITING requests for Prefill (subject to ISchedulingPolicy)
    // ------------------------------------------------------------------
    if (out.num_preempted == 0 &&
        scheduling_policy_->can_admit_waiting(running_.size(), swapped_.size())) {
        while (!waiting_.empty() &&
               static_cast<std::int32_t>(running_.size()) < config_.max_num_seqs &&
               token_budget > 0) {
            const std::size_t pick_idx = scheduling_policy_->pick_next_waiting_index(waiting_);
            auto req = waiting_[pick_idx];

            const std::vector<TokenId> all_tokens = concat_all_tokens(*req);
            const std::int32_t total_len = static_cast<std::int32_t>(all_tokens.size());

            // Check prefix cache hit first (if enabled)
            PrefixMatchResult match;
            if (config_.enable_prefix_cache) {
                match = radix_cache_.match_prefix(all_tokens, current_step_,
                                                  /*leave_last_token_for_prefill=*/true);
            }

            const std::int32_t uncached_tokens = total_len - match.matched_tokens;
            // Enforce token budget (allow a single oversized request when batch is otherwise empty)
            if (uncached_tokens > token_budget && out.total_batched_tokens > 0) {
                // Roll back matched block refcounts before deferring
                for (const BlockId bid : match.matched_block_ids) {
                    block_manager_.free_gpu_block(bid);
                }
                break;
            }

            req->gpu_block_table = match.matched_block_ids;
            if (!allocate_blocks_for_sequence(*req, all_tokens, current_step_)) {
                // Roll back matched block refcounts cleanly
                for (const BlockId bid : match.matched_block_ids) {
                    block_manager_.free_gpu_block(bid);
                }
                req->gpu_block_table.clear();
                break;
            }

            // Admission succeeded!
            waiting_.erase(waiting_.begin() + static_cast<std::ptrdiff_t>(pick_idx));
            req->cached_prefix_tokens = match.matched_tokens;
            req->computed_tokens = match.matched_tokens;
            req->transition_to(RequestState::RUNNING_PREFILL);

            ScheduledSeqInfo info;
            info.request_id = req->request_id;
            info.is_prefill = true;
            info.num_computed_tokens = match.matched_tokens;
            info.num_tokens_to_compute = uncached_tokens;
            info.cached_prefix_tokens = match.matched_tokens;
            info.input_tokens.assign(all_tokens.begin() + match.matched_tokens, all_tokens.end());
            info.block_table = req->gpu_block_table;

            out.prefill_seqs.push_back(std::move(info));
            out.total_batched_tokens += uncached_tokens;
            token_budget -= uncached_tokens;
            running_.push_back(std::move(req));
        }
    }

    // Notify registered observers
    if (!observers_.empty()) {
        const SchedulerMetrics metrics = get_metrics();
        for (IEngineObserver* obs : observers_) {
            obs->on_step_scheduled(out, metrics);
        }
    }

    return out;
}

StepCommitResult Scheduler::commit_step_outputs(
    const std::unordered_map<RequestId, TokenId>& generated_tokens) {
    StepCommitResult result;
    std::deque<std::shared_ptr<SequenceRequest>> still_running;

    while (!running_.empty()) {
        auto req = running_.front();
        running_.pop_front();

        auto it = generated_tokens.find(req->request_id);
        if (it == generated_tokens.end()) {
            // Request was not executed in this step (should not happen normally)
            still_running.push_back(std::move(req));
            continue;
        }

        const TokenId next_tok = it->second;
        if (req->state == RequestState::RUNNING_PREFILL) {
            req->computed_tokens = req->total_tokens();
            req->output_tokens.push_back(next_tok);
        } else {
            req->computed_tokens += 1;
            req->output_tokens.push_back(next_tok);
        }

        // Insert newly completed full KV blocks into RadixPrefixCache for immediate reuse.
        if (config_.enable_prefix_cache) {
            radix_cache_.insert_request_blocks(*req, current_step_);
        }

        const bool hit_eos = (req->eos_token_id >= 0 && next_tok == req->eos_token_id);
        const bool hit_max = (req->output_len() >= req->max_new_tokens);

        if (hit_eos || hit_max) {
            result.finished_request_ids.push_back(req->request_id);
            finish_request(req, RequestState::FINISHED);
        } else {
            if (req->state == RequestState::RUNNING_PREFILL) {
                req->transition_to(RequestState::RUNNING_DECODE);
            }
            still_running.push_back(std::move(req));
        }
    }

    running_ = std::move(still_running);
    return result;
}

void Scheduler::finish_request(const std::shared_ptr<SequenceRequest>& req,
                               RequestState terminal_state) {
    if (config_.enable_prefix_cache && terminal_state == RequestState::FINISHED) {
        radix_cache_.insert_request_blocks(*req, current_step_);
    }
    block_manager_.free_sequence(*req);
    req->transition_to(terminal_state);
    active_index_.erase(req->request_id);
    ++finished_count_;

    for (IEngineObserver* obs : observers_) {
        obs->on_request_finished(*req);
    }
}

SchedulerMetrics Scheduler::get_metrics() const noexcept {
    SchedulerMetrics m;
    m.step_id = current_step_;
    m.running_reqs = static_cast<std::int32_t>(running_.size());
    m.waiting_reqs = static_cast<std::int32_t>(waiting_.size());
    m.swapped_reqs = static_cast<std::int32_t>(swapped_.size());
    m.finished_reqs = finished_count_;
    m.total_preemptions = total_preemptions_;
    m.memory_stats = block_manager_.get_memory_stats();
    m.prefix_cache_hit_rate = radix_cache_.hit_rate();
    m.cached_prefix_blocks = radix_cache_.num_cached_blocks();
    return m;
}

}  // namespace lolaserve
