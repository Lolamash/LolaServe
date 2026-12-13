#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "lolaserve/block_manager.hpp"
#include "lolaserve/observer.hpp"
#include "lolaserve/radix_cache.hpp"
#include "lolaserve/scheduler.hpp"
#include "lolaserve/types.hpp"

namespace py = pybind11;
using namespace lolaserve;

PYBIND11_MODULE(_lolaserve_core, m) {
    m.doc() = "LolaServe C++17 Core: Paged KV-Cache, Radix Prefix Cache, and Continuous Batching";

    py::enum_<RequestState>(m, "RequestState")
        .value("WAITING", RequestState::WAITING)
        .value("RUNNING_PREFILL", RequestState::RUNNING_PREFILL)
        .value("RUNNING_DECODE", RequestState::RUNNING_DECODE)
        .value("SWAPPED", RequestState::SWAPPED)
        .value("FINISHED", RequestState::FINISHED)
        .value("ABORTED", RequestState::ABORTED);

    py::enum_<BlockVisualState>(m, "BlockVisualState")
        .value("FREE", BlockVisualState::FREE)
        .value("ALLOCATED_EXCLUSIVE", BlockVisualState::ALLOCATED_EXCLUSIVE)
        .value("ALLOCATED_SHARED", BlockVisualState::ALLOCATED_SHARED)
        .value("CACHED_EVICTABLE", BlockVisualState::CACHED_EVICTABLE);

    py::enum_<SchedulingPolicyType>(m, "SchedulingPolicyType")
        .value("STATIC", SchedulingPolicyType::STATIC)
        .value("CONTINUOUS_FCFS", SchedulingPolicyType::CONTINUOUS_FCFS)
        .value("CONTINUOUS_SJF", SchedulingPolicyType::CONTINUOUS_SJF);

    py::enum_<PreemptionPolicyType>(m, "PreemptionPolicyType")
        .value("RECOMPUTE", PreemptionPolicyType::RECOMPUTE)
        .value("SWAP", PreemptionPolicyType::SWAP);

    py::class_<BlockSnapshot>(m, "BlockSnapshot")
        .def(py::init<>())
        .def_readonly("block_id", &BlockSnapshot::block_id)
        .def_readonly("visual_state", &BlockSnapshot::visual_state)
        .def_readonly("ref_count", &BlockSnapshot::ref_count)
        .def_readonly("num_tokens", &BlockSnapshot::num_tokens);

    py::class_<BlockMemoryStats>(m, "BlockMemoryStats")
        .def(py::init<>())
        .def_readonly("num_gpu_blocks", &BlockMemoryStats::num_gpu_blocks)
        .def_readonly("num_cpu_blocks", &BlockMemoryStats::num_cpu_blocks)
        .def_readonly("block_size", &BlockMemoryStats::block_size)
        .def_readonly("free_gpu_blocks", &BlockMemoryStats::free_gpu_blocks)
        .def_readonly("active_gpu_blocks", &BlockMemoryStats::active_gpu_blocks)
        .def_readonly("shared_gpu_blocks", &BlockMemoryStats::shared_gpu_blocks)
        .def_readonly("cached_evictable_blocks", &BlockMemoryStats::cached_evictable_blocks)
        .def_readonly("free_cpu_blocks", &BlockMemoryStats::free_cpu_blocks)
        .def_readonly("gpu_utilization", &BlockMemoryStats::gpu_utilization);

    py::class_<CopyOnWriteOp>(m, "CopyOnWriteOp")
        .def(py::init<>())
        .def_readonly("src_block_id", &CopyOnWriteOp::src_block_id)
        .def_readonly("dst_block_id", &CopyOnWriteOp::dst_block_id);

    py::class_<SwapMapping>(m, "SwapMapping")
        .def(py::init<>())
        .def_readonly("src_block_id", &SwapMapping::src_block_id)
        .def_readonly("dst_block_id", &SwapMapping::dst_block_id);

    py::class_<SequenceRequest>(m, "SequenceRequest")
        .def(py::init<>())
        .def_readwrite("request_id", &SequenceRequest::request_id)
        .def_readwrite("prompt_tokens", &SequenceRequest::prompt_tokens)
        .def_readwrite("output_tokens", &SequenceRequest::output_tokens)
        .def_readwrite("max_new_tokens", &SequenceRequest::max_new_tokens)
        .def_readwrite("eos_token_id", &SequenceRequest::eos_token_id)
        .def_readonly("computed_tokens", &SequenceRequest::computed_tokens)
        .def_readonly("cached_prefix_tokens", &SequenceRequest::cached_prefix_tokens)
        .def_readonly("preemption_count", &SequenceRequest::preemption_count)
        .def_readonly("state", &SequenceRequest::state)
        .def_readonly("gpu_block_table", &SequenceRequest::gpu_block_table)
        .def("total_tokens", &SequenceRequest::total_tokens);

    // =========================================================================
    // TODO(Lab 4.1a): 绑定 SchedulerConfig（5 个可读写字段）
    // 提示：使用 .def(py::init<>()) 和 .def_readwrite(...) 暴露：
    //   max_num_seqs, max_num_batched_tokens, enable_prefix_cache,
    //   scheduling_policy, preemption_policy
    // =========================================================================

    py::class_<ScheduledSeqInfo>(m, "ScheduledSeqInfo")
        .def(py::init<>())
        .def_readonly("request_id", &ScheduledSeqInfo::request_id)
        .def_readonly("is_prefill", &ScheduledSeqInfo::is_prefill)
        .def_readonly("num_computed_tokens", &ScheduledSeqInfo::num_computed_tokens)
        .def_readonly("num_tokens_to_compute", &ScheduledSeqInfo::num_tokens_to_compute)
        .def_readonly("cached_prefix_tokens", &ScheduledSeqInfo::cached_prefix_tokens)
        .def_readonly("input_tokens", &ScheduledSeqInfo::input_tokens)
        .def_readonly("block_table", &ScheduledSeqInfo::block_table);

    // =========================================================================
    // TODO(Lab 4.1b): 绑定 ScheduleOutput（8 个只读字段 + is_empty 方法）
    // 提示：step_id, prefill_seqs, decode_seqs, cow_ops, blocks_to_swap_out,
    //       blocks_to_swap_in, num_preempted, total_batched_tokens, is_empty
    // =========================================================================

    py::class_<StepCommitResult>(m, "StepCommitResult")
        .def(py::init<>())
        .def_readonly("finished_request_ids", &StepCommitResult::finished_request_ids);

    py::class_<SchedulerMetrics>(m, "SchedulerMetrics")
        .def(py::init<>())
        .def_readonly("step_id", &SchedulerMetrics::step_id)
        .def_readonly("running_reqs", &SchedulerMetrics::running_reqs)
        .def_readonly("waiting_reqs", &SchedulerMetrics::waiting_reqs)
        .def_readonly("swapped_reqs", &SchedulerMetrics::swapped_reqs)
        .def_readonly("finished_reqs", &SchedulerMetrics::finished_reqs)
        .def_readonly("total_preemptions", &SchedulerMetrics::total_preemptions)
        .def_readonly("memory_stats", &SchedulerMetrics::memory_stats)
        .def_readonly("prefix_cache_hit_rate", &SchedulerMetrics::prefix_cache_hit_rate)
        .def_readonly("cached_prefix_blocks", &SchedulerMetrics::cached_prefix_blocks);

    // =========================================================================
    // TODO(Lab 4.1c): 绑定核心 Scheduler 类并显式释放 Python GIL！
    // 提示（详见 labs/lab4_pybind_and_async_engine.md §1.1 & Task 4.1）：
    //   - 构造函数: py::init<std::int32_t, std::int32_t, std::int32_t, SchedulerConfig>()
    //     带参数名 num_gpu_blocks, num_cpu_blocks, block_size, config=SchedulerConfig{}
    //   - 方法: add_request, abort_request, has_unfinished_requests,
    //           current_step, get_metrics, get_block_states_snapshot
    //   - 关键！step 与 commit_step_outputs 必须添加：
    //       py::call_guard<py::gil_scoped_release>()
    // =========================================================================
}
