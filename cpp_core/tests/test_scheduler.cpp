#include <gtest/gtest.h>

#include <unordered_map>
#include <vector>

#include "lolaserve/observer.hpp"
#include "lolaserve/scheduler.hpp"

namespace lolaserve {
namespace {

class CountingObserver final : public IEngineObserver {
public:
    void on_step_scheduled(const ScheduleOutput& /*output*/,
                           const SchedulerMetrics& /*metrics*/) override {
        ++steps_observed;
    }
    void on_request_finished(const SequenceRequest& /*req*/) override {
        ++requests_finished;
    }

    int steps_observed = 0;
    int requests_finished = 0;
};

SequenceRequest make_req(RequestId id, std::vector<TokenId> prompt, std::int32_t max_new) {
    SequenceRequest req;
    req.request_id = id;
    req.prompt_tokens = std::move(prompt);
    req.max_new_tokens = max_new;
    req.eos_token_id = 9999;
    return req;
}

TEST(SchedulerTest, ContinuousBatchingBeatsStaticBatchingInSteps) {
    auto run_workload = [](SchedulingPolicyType policy) -> std::uint64_t {
        SchedulerConfig cfg;
        cfg.max_num_seqs = 2;
        cfg.enable_prefix_cache = false;
        cfg.scheduling_policy = policy;

        Scheduler sched(/*gpu_blocks=*/32, /*cpu_blocks=*/8, /*block_size=*/4, cfg);
        // Req 1: short (2 decode tokens), Req 2: long straggler (10 decode tokens), Req 3: short (2 decode tokens)
        sched.add_request(make_req(1, {1, 2, 3, 4}, 2));
        sched.add_request(make_req(2, {5, 6, 7, 8}, 10));
        sched.add_request(make_req(3, {9, 10, 11, 12}, 2));

        TokenId next_tok = 100;
        while (sched.has_unfinished_requests()) {
            const ScheduleOutput out = sched.step();
            std::unordered_map<RequestId, TokenId> gen;
            for (const auto& s : out.prefill_seqs) {
                gen[s.request_id] = next_tok++;
            }
            for (const auto& s : out.decode_seqs) {
                gen[s.request_id] = next_tok++;
            }
            sched.commit_step_outputs(gen);
        }
        return sched.current_step();
    };

    const std::uint64_t static_steps = run_workload(SchedulingPolicyType::STATIC);
    const std::uint64_t continuous_steps = run_workload(SchedulingPolicyType::CONTINUOUS_FCFS);

    // Static must wait all 10 steps for Req 2 before admitting Req 3 (10 + 2 = 12 steps).
    // Continuous admits Req 3 as soon as Req 1 finishes at step 2 -> finishes everything in 10 steps!
    EXPECT_EQ(static_steps, 12u);
    EXPECT_EQ(continuous_steps, 10u);
    EXPECT_LT(continuous_steps, static_steps);
}

TEST(SchedulerTest, PrefixCacheReducesPrefillComputeTokens) {
    SchedulerConfig cfg;
    cfg.max_num_seqs = 4;
    cfg.enable_prefix_cache = true;
    cfg.scheduling_policy = SchedulingPolicyType::CONTINUOUS_FCFS;

    Scheduler sched(/*gpu_blocks=*/32, /*cpu_blocks=*/0, /*block_size=*/4, cfg);
    CountingObserver obs;
    sched.add_observer(&obs);

    // Shared 8-token system prompt + unique user suffix
    const std::vector<TokenId> sys = {10, 20, 30, 40, 50, 60, 70, 80};
    auto p1 = sys;
    p1.push_back(101);
    auto p2 = sys;
    p2.push_back(202);

    sched.add_request(make_req(1, p1, 1));
    const ScheduleOutput out1 = sched.step();
    ASSERT_EQ(out1.prefill_seqs.size(), 1u);
    EXPECT_EQ(out1.prefill_seqs[0].cached_prefix_tokens, 0);
    EXPECT_EQ(out1.prefill_seqs[0].num_tokens_to_compute, 9);
    sched.commit_step_outputs({{1, 500}});

    // Second request arrives with same 8-token system prompt -> hits RadixPrefixCache!
    sched.add_request(make_req(2, p2, 1));
    const ScheduleOutput out2 = sched.step();
    ASSERT_EQ(out2.prefill_seqs.size(), 1u);
    EXPECT_EQ(out2.prefill_seqs[0].cached_prefix_tokens, 8);
    EXPECT_EQ(out2.prefill_seqs[0].num_tokens_to_compute, 1);  // Only computes the 1 uncached token!
    sched.commit_step_outputs({{2, 501}});

    EXPECT_EQ(obs.steps_observed, 2);
    EXPECT_EQ(obs.requests_finished, 2);
    EXPECT_GT(sched.get_metrics().prefix_cache_hit_rate, 0.4);
}

TEST(SchedulerTest, SwapPreemptionHandlesTightGpuMemoryCleanly) {
    SchedulerConfig cfg;
    cfg.max_num_seqs = 4;
    cfg.enable_prefix_cache = false;
    cfg.scheduling_policy = SchedulingPolicyType::CONTINUOUS_FCFS;
    cfg.preemption_policy = PreemptionPolicyType::SWAP;

    // Tight GPU pool: only 3 blocks (12 tokens total) while 2 concurrent requests need 2 blocks each
    Scheduler sched(/*gpu_blocks=*/3, /*cpu_blocks=*/8, /*block_size=*/4, cfg);
    sched.add_request(make_req(1, {1, 2, 3, 4}, 4));  // grows from 1 block to 2 blocks
    sched.add_request(make_req(2, {5, 6, 7, 8}, 4));  // grows from 1 block to 2 blocks

    bool saw_swap_out = false;
    bool saw_swap_in = false;
    TokenId next_tok = 200;
    int safety_guard = 0;

    while (sched.has_unfinished_requests() && safety_guard++ < 50) {
        const ScheduleOutput out = sched.step();
        if (!out.blocks_to_swap_out.empty()) {
            saw_swap_out = true;
        }
        if (!out.blocks_to_swap_in.empty()) {
            saw_swap_in = true;
        }
        std::unordered_map<RequestId, TokenId> gen;
        for (const auto& s : out.prefill_seqs) {
            gen[s.request_id] = next_tok++;
        }
        for (const auto& s : out.decode_seqs) {
            gen[s.request_id] = next_tok++;
        }
        sched.commit_step_outputs(gen);
    }

    EXPECT_FALSE(sched.has_unfinished_requests());
    EXPECT_TRUE(saw_swap_out);
    EXPECT_TRUE(saw_swap_in);
    EXPECT_GT(sched.get_metrics().total_preemptions, 0);
    EXPECT_EQ(sched.get_metrics().finished_reqs, 2);
    EXPECT_EQ(sched.block_manager().num_free_gpu_blocks(), 3);  // Zero memory leak!
    EXPECT_EQ(sched.block_manager().num_free_cpu_blocks(), 8);
}

TEST(SchedulerTest, ShortestJobFirstAdmitsShorterRequestFirst) {
    SchedulerConfig cfg;
    cfg.max_num_seqs = 1;
    cfg.enable_prefix_cache = false;
    cfg.scheduling_policy = SchedulingPolicyType::CONTINUOUS_SJF;

    Scheduler sched(/*gpu_blocks=*/16, /*cpu_blocks=*/0, /*block_size=*/4, cfg);
    sched.add_request(make_req(1, {1, 2, 3, 4, 5, 6, 7, 8}, 20));  // long job (28)
    sched.add_request(make_req(2, {9, 10}, 2));                    // short job (4)

    const ScheduleOutput out1 = sched.step();
    ASSERT_EQ(out1.prefill_seqs.size(), 1u);
    EXPECT_EQ(out1.prefill_seqs[0].request_id, 2u);  // Short job jumps ahead!
}

}  // namespace
}  // namespace lolaserve
