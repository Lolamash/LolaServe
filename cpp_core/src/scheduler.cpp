#include "lolaserve/scheduler.hpp"

#include <algorithm>
#include <stdexcept>

namespace lolaserve {

namespace {

[[maybe_unused]] std::vector<TokenId> concat_all_tokens(const SequenceRequest& req) {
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
    // =========================================================================
    // TODO(Lab 3.1): 实现重算抢占策略（RecomputePreemptionPolicy）
    //
    // 步骤：
    //   1. bm.free_sequence(victim) 释放所有物理块。
    //   2. 重置 victim.computed_tokens = 0, victim.cached_prefix_tokens = 0。
    //   3. ++victim.preemption_count; victim.transition_to(RequestState::WAITING);
    //   4. waiting.push_front(std::move(victim_ptr));（插回队首优先重算！）
    // =========================================================================
    (void)victim;
    (void)bm;
    (void)waiting;
    (void)victim_ptr;
    throw std::runtime_error("TODO(Lab 3.1): implement RecomputePreemptionPolicy::preempt");
}

void SwapPreemptionPolicy::preempt(
    SequenceRequest& victim,
    BlockManager& bm,
    std::deque<std::shared_ptr<SequenceRequest>>& waiting,
    std::deque<std::shared_ptr<SequenceRequest>>& swapped,
    std::shared_ptr<SequenceRequest> victim_ptr,
    std::vector<SwapMapping>& swap_out_mappings,
    std::uint64_t current_step) {
    // =========================================================================
    // TODO(Lab 3.1): 实现换出抢占策略（SwapPreemptionPolicy，带平滑降级）
    //
    // 步骤：
    //   1. 尝试 bm.swap_out(victim, swap_out_mappings, current_step)：
    //      若成功 -> ++victim.preemption_count;
    //                victim.transition_to(RequestState::SWAPPED);
    //                swapped.push_back(std::move(victim_ptr));
    //                return;
    //   2. 若 CPU 交换池不足 -> 构造 RecomputePreemptionPolicy fallback 并委托降级重算。
    // =========================================================================
    (void)victim;
    (void)bm;
    (void)waiting;
    (void)swapped;
    (void)victim_ptr;
    (void)swap_out_mappings;
    (void)current_step;
    throw std::runtime_error("TODO(Lab 3.1): implement SwapPreemptionPolicy::preempt");
}

std::size_t ContinuousSJFPolicy::pick_next_waiting_index(
    const std::deque<std::shared_ptr<SequenceRequest>>& waiting) const noexcept {
    // =========================================================================
    // TODO(Lab 3.1): 最短作业优先（SJF）选取策略
    // 遍历 waiting，返回 (total_tokens() + max_new_tokens) 最小的下标。
    // =========================================================================
    (void)waiting;
    return 0;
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
    // =========================================================================
    // TODO(Lab 3.2): 确保至少有 needed 块空闲 GPU 块（不足时自动触发 Radix LRU 淘汰）
    //
    // 步骤：
    //   1. 若 block_manager_.can_allocate_gpu(needed) 返回 true。
    //   2. deficit = needed - block_manager_.num_free_gpu_blocks();
    //      若 deficit > 0，调 radix_cache_.evict(deficit)。
    //   3. 返回 block_manager_.can_allocate_gpu(needed)。
    // =========================================================================
    (void)needed;
    throw std::runtime_error("TODO(Lab 3.2): implement Scheduler::ensure_gpu_blocks");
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
    // =========================================================================
    // TODO(Lab 3.3): 实现三阶段迭代级连续批处理调度主循环
    // 详见 labs/lab3_continuous_batching_scheduler.md §1.2, §1.3 & Task 3.3
    //
    // 整体骨架：
    //   ++current_step_;
    //   ScheduleOutput out; out.step_id = current_step_;
    //   std::int32_t token_budget = config_.max_num_batched_tokens;
    //
    //   Phase 1 (Decode):
    //     遍历 running_ -> 调 allocate_decode_slot；
    //     若失败：先循环 radix_cache_.evict(1)；仍不足按 LIFO 三分支抢占：
    //       - !running_.empty()       -> 抢占 running_.back()
    //       - else if !next_running.empty() -> 抢占 req 自身并 break（关键防误踢老请求！）
    //       - else                    -> finish_request(req, ABORTED) 并 break
    //     成功则记录 ScheduledSeqInfo 到 out.decode_seqs 并加入 next_running。
    //
    //   Phase 2 (Swap-In):
    //     当 out.num_preempted == 0 && !swapped_.empty() && running_.size() < max_num_seqs
    //     && token_budget > 0 时，在 ensure_gpu_blocks(needed + 1) 余量下换入并预留 decode 槽。
    //
    //   Phase 3 (Prefill Admission):
    //     当 out.num_preempted == 0 && scheduling_policy_->can_admit_waiting(...) 时，
    //     循环按 pick_next_waiting_index 选取候选请求：
    //       1) concat_all_tokens(*req)
    //       2) 若开启前缀缓存，radix_cache_.match_prefix(all_tokens, current_step_, true)
    //       3) 检查 token_budget 与 allocate_blocks_for_sequence；
    //          ⚠️ 任一失败必须把 match.matched_block_ids 逐个 free_gpu_block 回滚再 break！
    //       4) 准入成功：从 waiting_ 移除、transition_to(RUNNING_PREFILL)、
    //          切片未命中后缀到 info.input_tokens、加入 out.prefill_seqs 和 running_。
    //
    //   Observer 通知：
    //     若 !observers_.empty()，通知每个 obs->on_step_scheduled(out, get_metrics())。
    // =========================================================================
    throw std::runtime_error("TODO(Lab 3.3): implement Scheduler::step");
}

StepCommitResult Scheduler::commit_step_outputs(
    const std::unordered_map<RequestId, TokenId>& generated_tokens) {
    // =========================================================================
    // TODO(Lab 3.4): 提交本步采样输出、插入 RadixPrefixCache 并终结已完成请求
    //
    // 步骤：
    //   1. 遍历 running_ 中的每个 req：
    //      - 在 generated_tokens 中查找 req->request_id；找不到直接放回 still_running。
    //      - 若 req->state == RUNNING_PREFILL：computed_tokens = req->total_tokens();
    //        否则：computed_tokens += 1;
    //      - req->output_tokens.push_back(next_tok);
    //      - 若 config_.enable_prefix_cache，调 radix_cache_.insert_request_blocks(*req, current_step_)。
    //      - 判断 hit_eos || hit_max：
    //        * 满足 -> 记录 finished_request_ids，调 finish_request(req, FINISHED)
    //        * 未满足 -> 若原为 RUNNING_PREFILL 则 transition_to(RUNNING_DECODE)，加入 still_running
    //   2. running_ = std::move(still_running); 返回 result。
    // =========================================================================
    (void)generated_tokens;
    throw std::runtime_error("TODO(Lab 3.4): implement Scheduler::commit_step_outputs");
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
