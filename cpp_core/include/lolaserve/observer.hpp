#pragma once

#include <cstdint>

#include "lolaserve/types.hpp"

namespace lolaserve {

struct ScheduleOutput;

struct SchedulerMetrics {
    std::uint64_t step_id = 0;
    std::int32_t running_reqs = 0;
    std::int32_t waiting_reqs = 0;
    std::int32_t swapped_reqs = 0;
    std::int32_t finished_reqs = 0;
    std::int32_t total_preemptions = 0;
    BlockMemoryStats memory_stats;
    double prefix_cache_hit_rate = 0.0;
    std::int32_t cached_prefix_blocks = 0;
};

/**
 * @brief Observer interface for decoupling scheduling core from metrics, DB logging, and UI.
 */
class IEngineObserver {
public:
    virtual ~IEngineObserver() = default;
    virtual void on_step_scheduled(const ScheduleOutput& output,
                                   const SchedulerMetrics& metrics) = 0;
    virtual void on_request_finished(const SequenceRequest& req) = 0;
};

}  // namespace lolaserve
