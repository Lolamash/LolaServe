"""Bridge selecting the compiled C++17 pybind11 core when available."""

from __future__ import annotations

try:
    from lolaserve import _lolaserve_core as _core  # type: ignore[attr-defined]

    USING_CPP_CORE = True
    CORE_BACKEND_NAME = "cpp17_pybind11"
except ImportError:
    from lolaserve import _py_fallback as _core

    USING_CPP_CORE = False
    CORE_BACKEND_NAME = "python_preview"

BlockMemoryStats = _core.BlockMemoryStats
BlockSnapshot = _core.BlockSnapshot
BlockVisualState = _core.BlockVisualState
CopyOnWriteOp = _core.CopyOnWriteOp
PreemptionPolicyType = _core.PreemptionPolicyType
RequestState = _core.RequestState
ScheduleOutput = _core.ScheduleOutput
ScheduledSeqInfo = _core.ScheduledSeqInfo
Scheduler = _core.Scheduler
SchedulerConfig = _core.SchedulerConfig
SchedulerMetrics = _core.SchedulerMetrics
SchedulingPolicyType = _core.SchedulingPolicyType
SequenceRequest = _core.SequenceRequest
StepCommitResult = _core.StepCommitResult
SwapMapping = _core.SwapMapping

__all__ = [
    "USING_CPP_CORE",
    "CORE_BACKEND_NAME",
    "BlockMemoryStats",
    "BlockSnapshot",
    "BlockVisualState",
    "CopyOnWriteOp",
    "PreemptionPolicyType",
    "RequestState",
    "ScheduleOutput",
    "ScheduledSeqInfo",
    "Scheduler",
    "SchedulerConfig",
    "SchedulerMetrics",
    "SchedulingPolicyType",
    "SequenceRequest",
    "StepCommitResult",
    "SwapMapping",
]
