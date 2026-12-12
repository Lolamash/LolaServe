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

    py::class_<SchedulerConfig>(m, "SchedulerConfig")
        .def(py::init<>())
        .def_readwrite("max_num_seqs", &SchedulerConfig::max_num_seqs)
        .def_readwrite("max_num_batched_tokens", &SchedulerConfig::max_num_batched_tokens)
        .def_readwrite("enable_prefix_cache", &SchedulerConfig::enable_prefix_cache)
        .def_readwrite("scheduling_policy", &SchedulerConfig::scheduling_policy)
        .def_readwrite("preemption_policy", &SchedulerConfig::preemption_policy);

    py::class_<ScheduledSeqInfo>(m, "ScheduledSeqInfo")
        .def(py::init<>())
        .def_readonly("request_id", &ScheduledSeqInfo::request_id)
        .def_readonly("is_prefill", &ScheduledSeqInfo::is_prefill)
        .def_readonly("num_computed_tokens", &ScheduledSeqInfo::num_computed_tokens)
        .def_readonly("num_tokens_to_compute", &ScheduledSeqInfo::num_tokens_to_compute)
        .def_readonly("cached_prefix_tokens", &ScheduledSeqInfo::cached_prefix_tokens)
        .def_readonly("input_tokens", &ScheduledSeqInfo::input_tokens)
        .def_readonly("block_table", &ScheduledSeqInfo::block_table);

    py::class_<ScheduleOutput>(m, "ScheduleOutput")
        .def(py::init<>())
        .def_readonly("step_id", &ScheduleOutput::step_id)
        .def_readonly("prefill_seqs", &ScheduleOutput::prefill_seqs)
        .def_readonly("decode_seqs", &ScheduleOutput::decode_seqs)
        .def_readonly("cow_ops", &ScheduleOutput::cow_ops)
        .def_readonly("blocks_to_swap_out", &ScheduleOutput::blocks_to_swap_out)
        .def_readonly("blocks_to_swap_in", &ScheduleOutput::blocks_to_swap_in)
        .def_readonly("num_preempted", &ScheduleOutput::num_preempted)
        .def_readonly("total_batched_tokens", &ScheduleOutput::total_batched_tokens)
        .def("is_empty", &ScheduleOutput::is_empty);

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

    py::class_<Scheduler>(m, "Scheduler")
        .def(py::init<std::int32_t, std::int32_t, std::int32_t, SchedulerConfig>(),
             py::arg("num_gpu_blocks"), py::arg("num_cpu_blocks"), py::arg("block_size"),
             py::arg("config") = SchedulerConfig{})
        .def("add_request", &Scheduler::add_request, py::arg("request"))
        .def("abort_request", &Scheduler::abort_request, py::arg("request_id"))
        .def("step", &Scheduler::step, py::call_guard<py::gil_scoped_release>())
        .def("commit_step_outputs", &Scheduler::commit_step_outputs, py::arg("generated_tokens"),
             py::call_guard<py::gil_scoped_release>())
        .def("has_unfinished_requests", &Scheduler::has_unfinished_requests)
        .def("current_step", &Scheduler::current_step)
        .def("get_metrics", &Scheduler::get_metrics)
        .def("get_block_states_snapshot", &Scheduler::get_block_states_snapshot);
}
