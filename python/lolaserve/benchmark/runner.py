"""Automated controlled benchmark suite comparing scheduling & prefix-caching strategies.

Runs the exact same mixed-length, shared-system-prompt workload across multiple engine
configurations and persists full telemetry into SQLite for paper charts & Web UI display.
"""

from __future__ import annotations

import math
import random
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from lolaserve.core_bridge import (
    PreemptionPolicyType,
    Scheduler,
    SchedulerConfig,
    SchedulingPolicyType,
    SequenceRequest,
)
from lolaserve.runners.base import ModelProfileConfig
from lolaserve.runners.simulated_runner import SimulatedRooflineRunner

if TYPE_CHECKING:
    from lolaserve.db.session import DatabaseManager


@dataclass
class WorkloadSpec:
    num_requests: int = 24
    shared_prefix_tokens: int = 96
    unique_suffix_min: int = 16
    unique_suffix_max: int = 48
    output_min: int = 8
    output_max: int = 64
    num_gpu_blocks: int = 96
    num_cpu_blocks: int = 64
    block_size: int = 16
    max_num_seqs: int = 8
    seed: int = 42


def _generate_synthetic_workload(spec: WorkloadSpec) -> List[Dict[str, Any]]:
    rng = random.Random(spec.seed)
    # 2 shared system-prompt templates (simulates real multi-tenant RAG / agent prompts)
    sys_prompts = [
        [2000 + i for i in range(spec.shared_prefix_tokens)],
        [5000 + i for i in range(spec.shared_prefix_tokens)],
    ]

    reqs: List[Dict[str, Any]] = []
    for idx in range(spec.num_requests):
        sys_prefix = sys_prompts[idx % len(sys_prompts)]
        suffix_len = rng.randint(spec.unique_suffix_min, spec.unique_suffix_max)
        suffix = [10000 + idx * 100 + j for j in range(suffix_len)]
        # Mix short and long outputs (heavy-tail distribution highlights Continuous Batching gains!)
        if idx % 4 == 0:
            max_new = spec.output_max
        else:
            max_new = rng.randint(spec.output_min, max(spec.output_min + 4, spec.output_max // 3))
        # Staggered Poisson-like arrivals across steps
        arrival_step = (idx // 3) * 2
        reqs.append(
            {
                "request_id": idx + 1,
                "prompt_tokens": sys_prefix + suffix,
                "max_new_tokens": max_new,
                "arrival_step": arrival_step,
            }
        )
    return reqs


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[k]


async def run_single_benchmark(
    *,
    name: str,
    policy: SchedulingPolicyType,
    policy_label: str,
    preemption: PreemptionPolicyType,
    preemption_label: str,
    enable_prefix_cache: bool,
    spec: WorkloadSpec,
    db: Optional[DatabaseManager] = None,
    model_profile_id: Optional[int] = None,
) -> Dict[str, Any]:
    profile = ModelProfileConfig(
        name=f"Sim-Qwen2.5-7B-4090D-B{spec.block_size}",
        num_gpu_blocks=spec.num_gpu_blocks,
        num_cpu_blocks=spec.num_cpu_blocks,
        block_size=spec.block_size,
    )
    runner = SimulatedRooflineRunner(profile)

    cfg = SchedulerConfig()
    cfg.max_num_seqs = spec.max_num_seqs
    cfg.max_num_batched_tokens = 2048
    cfg.enable_prefix_cache = enable_prefix_cache
    cfg.scheduling_policy = policy
    cfg.preemption_policy = preemption

    sched = Scheduler(spec.num_gpu_blocks, spec.num_cpu_blocks, spec.block_size, cfg)
    workload = _generate_synthetic_workload(spec)

    started_at = datetime.now(timezone.utc)
    sim_clock_ms = 0.0
    req_meta: Dict[int, Dict[str, Any]] = {}
    pending = list(workload)

    peak_util = 0.0
    total_generated_tokens = 0
    step_series: List[Dict[str, Any]] = []

    step_idx = 0
    safety_limit = 5000
    while (pending or sched.has_unfinished_requests()) and step_idx < safety_limit:
        # Admit requests whose arrival_step <= current step
        still_pending = []
        for item in pending:
            if item["arrival_step"] <= step_idx:
                sr = SequenceRequest()
                sr.request_id = item["request_id"]
                sr.prompt_tokens = list(item["prompt_tokens"])
                sr.max_new_tokens = item["max_new_tokens"]
                sr.eos_token_id = runner.eos_token_id
                sched.add_request(sr)
                req_meta[item["request_id"]] = {
                    "prompt_tokens": len(item["prompt_tokens"]),
                    "submitted_ms": sim_clock_ms,
                    "first_token_ms": None,
                    "finish_ms": None,
                    "cached_prefix_tokens": 0,
                    "generated_tokens": 0,
                }
            else:
                still_pending.append(item)
        pending = still_pending

        if not sched.has_unfinished_requests():
            step_idx += 1
            sim_clock_ms += 1.0
            continue

        sched_out = sched.step()
        if sched_out.is_empty():
            step_idx += 1
            continue

        exec_res = runner.execute_step(sched_out)
        sim_clock_ms += exec_res.step_latency_ms
        commit_res = sched.commit_step_outputs(exec_res.generated_tokens)
        finished_ids = set(commit_res.finished_request_ids)

        prefill_map = {s.request_id: s for s in sched_out.prefill_seqs}
        for rid in exec_res.generated_tokens:
            meta = req_meta[rid]
            meta["generated_tokens"] += 1
            total_generated_tokens += 1
            if rid in prefill_map and meta["first_token_ms"] is None:
                meta["first_token_ms"] = sim_clock_ms
                meta["cached_prefix_tokens"] = prefill_map[rid].cached_prefix_tokens
            if rid in finished_ids:
                meta["finish_ms"] = sim_clock_ms

        m = sched.get_metrics()
        peak_util = max(peak_util, m.memory_stats.gpu_utilization)
        step_tps = (exec_res.prefill_tokens_executed + exec_res.decode_tokens_executed) / max(
            exec_res.step_latency_ms / 1000.0, 1e-4
        )
        if step_idx % 2 == 0 or len(step_series) < 40:
            step_series.append(
                {
                    "step": m.step_id,
                    "running": m.running_reqs,
                    "waiting": m.waiting_reqs,
                    "swapped": m.swapped_reqs,
                    "gpu_blocks_used": m.memory_stats.active_gpu_blocks,
                    "gpu_blocks_total": m.memory_stats.num_gpu_blocks,
                    "shared_blocks": m.cached_prefix_blocks,
                    "tps": round(step_tps, 1),
                    "util_pct": round(m.memory_stats.gpu_utilization * 100.0, 1),
                }
            )
        step_idx += 1

    final_metrics = sched.get_metrics()
    ttfts: List[float] = []
    tpots: List[float] = []
    for meta in req_meta.values():
        if meta["first_token_ms"] is not None:
            ttft = meta["first_token_ms"] - meta["submitted_ms"]
            ttfts.append(ttft)
            if meta["finish_ms"] is not None and meta["generated_tokens"] > 1:
                tpot = (meta["finish_ms"] - meta["first_token_ms"]) / (meta["generated_tokens"] - 1)
                tpots.append(tpot)

    total_time_s = max(sim_clock_ms / 1000.0, 1e-4)
    throughput_tps = round(total_generated_tokens / total_time_s, 2)
    avg_ttft_ms = round(sum(ttfts) / len(ttfts), 2) if ttfts else 0.0
    p99_tpot_ms = round(_percentile(tpots, 99.0), 2)
    finished_at = datetime.now(timezone.utc)

    run_id: Optional[int] = None
    if db is not None:
        from lolaserve.db.models import BenchmarkRun, EngineMetricsSnapshot, InferenceRequestRecord

        if model_profile_id is None:
            model_profile_id = await db.get_or_create_profile(profile)
        async with db.session_factory() as session:
            run_row = BenchmarkRun(
                model_profile_id=model_profile_id,
                name=name,
                scheduling_policy=policy_label,
                preemption_policy=preemption_label,
                enable_prefix_cache=enable_prefix_cache,
                total_requests=len(req_meta),
                throughput_tok_s=throughput_tps,
                avg_ttft_ms=avg_ttft_ms,
                p99_tpot_ms=p99_tpot_ms,
                peak_kv_utilization=round(peak_util, 4),
                prefix_cache_hit_rate=round(final_metrics.prefix_cache_hit_rate, 4),
                total_preemptions=final_metrics.total_preemptions,
                total_steps=final_metrics.step_id,
                status="completed",
                started_at=started_at,
                finished_at=finished_at,
            )
            session.add(run_row)
            await session.flush()
            run_id = run_row.id

            for rid, meta in req_meta.items():
                ttft = (meta["first_token_ms"] - meta["submitted_ms"]) if meta["first_token_ms"] else 0.0
                total_lat = (meta["finish_ms"] - meta["submitted_ms"]) if meta["finish_ms"] else 0.0
                tpot = (
                    (meta["finish_ms"] - meta["first_token_ms"]) / max(1, meta["generated_tokens"] - 1)
                    if meta["finish_ms"] and meta["first_token_ms"]
                    else 0.0
                )
                session.add(
                    InferenceRequestRecord(
                        request_uid=f"bench-{run_id}-{rid}-{uuid.uuid4().hex[:6]}",
                        model_profile_id=model_profile_id,
                        benchmark_run_id=run_id,
                        prompt_tokens=meta["prompt_tokens"],
                        cached_prefix_tokens=meta["cached_prefix_tokens"],
                        generated_tokens=meta["generated_tokens"],
                        ttft_ms=round(ttft, 2),
                        tpot_ms=round(tpot, 2),
                        total_latency_ms=round(total_lat, 2),
                        preemption_count=0,
                        final_state="FINISHED",
                    )
                )

            for pt in step_series[:60]:
                session.add(
                    EngineMetricsSnapshot(
                        benchmark_run_id=run_id,
                        step_id=pt["step"],
                        running_reqs=pt["running"],
                        waiting_reqs=pt["waiting"],
                        swapped_reqs=pt["swapped"],
                        gpu_blocks_used=pt["gpu_blocks_used"],
                        gpu_blocks_total=pt["gpu_blocks_total"],
                        shared_prefix_blocks=pt["shared_blocks"],
                        step_throughput_tok_s=pt["tps"],
                    )
                )
            await session.commit()

    return {
        "run_id": run_id,
        "name": name,
        "scheduling_policy": policy_label,
        "preemption_policy": preemption_label,
        "enable_prefix_cache": enable_prefix_cache,
        "total_requests": len(req_meta),
        "total_steps": final_metrics.step_id,
        "total_sim_time_ms": round(sim_clock_ms, 2),
        "throughput_tok_s": throughput_tps,
        "avg_ttft_ms": avg_ttft_ms,
        "p99_tpot_ms": p99_tpot_ms,
        "peak_kv_utilization_pct": round(peak_util * 100.0, 2),
        "prefix_cache_hit_rate_pct": round(final_metrics.prefix_cache_hit_rate * 100.0, 2),
        "total_preemptions": final_metrics.total_preemptions,
        "step_series": step_series,
    }


async def run_comparison_suite(
    spec: Optional[WorkloadSpec] = None,
    db: Optional[DatabaseManager] = None,
) -> Dict[str, Any]:
    """Runs the 3-way headline comparison for the course paper & Web Console."""
    wl = spec or WorkloadSpec()
    configs = [
        (
            "Static Batching (Baseline)",
            SchedulingPolicyType.STATIC,
            "static",
            PreemptionPolicyType.RECOMPUTE,
            "recompute",
            False,
        ),
        (
            "Continuous Batching (FCFS)",
            SchedulingPolicyType.CONTINUOUS_FCFS,
            "continuous_fcfs",
            PreemptionPolicyType.RECOMPUTE,
            "recompute",
            False,
        ),
        (
            "Continuous + Radix Prefix Cache",
            SchedulingPolicyType.CONTINUOUS_FCFS,
            "continuous_fcfs",
            PreemptionPolicyType.SWAP,
            "swap",
            True,
        ),
    ]

    results = []
    for label, pol, pol_name, pre, pre_name, use_cache in configs:
        res = await run_single_benchmark(
            name=label,
            policy=pol,
            policy_label=pol_name,
            preemption=pre,
            preemption_label=pre_name,
            enable_prefix_cache=use_cache,
            spec=wl,
            db=db,
        )
        results.append(res)

    baseline = results[0]
    best = results[-1]
    speedup = round(best["throughput_tok_s"] / max(baseline["throughput_tok_s"], 1e-4), 2)
    ttft_reduction_pct = round(
        (1.0 - best["avg_ttft_ms"] / max(baseline["avg_ttft_ms"], 1e-4)) * 100.0, 1
    )

    return {
        "workload": wl.__dict__,
        "summary": {
            "throughput_speedup_x": speedup,
            "ttft_reduction_pct": ttft_reduction_pct,
            "prefix_hit_rate_pct": best["prefix_cache_hit_rate_pct"],
        },
        "results": results,
    }
