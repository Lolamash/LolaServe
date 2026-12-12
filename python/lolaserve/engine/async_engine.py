"""AsyncLLMEngine: bridges FastAPI SSE/WebSocket layer with C++17 Scheduler & ModelRunner."""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional, Set

from lolaserve.core_bridge import (
    CORE_BACKEND_NAME,
    PreemptionPolicyType,
    Scheduler,
    SchedulerConfig,
    SchedulingPolicyType,
    SequenceRequest,
)
from lolaserve.db.models import InferenceRequestRecord
from lolaserve.db.session import DatabaseManager
from lolaserve.runners.base import IModelRunner, ModelProfileConfig
from lolaserve.runners.simulated_runner import SimulatedRooflineRunner

POLICY_NAME_MAP = {
    "static": SchedulingPolicyType.STATIC,
    "continuous_fcfs": SchedulingPolicyType.CONTINUOUS_FCFS,
    "continuous_sjf": SchedulingPolicyType.CONTINUOUS_SJF,
}

PREEMPTION_NAME_MAP = {
    "recompute": PreemptionPolicyType.RECOMPUTE,
    "swap": PreemptionPolicyType.SWAP,
}


@dataclass
class TokenChunk:
    request_uid: str
    token_id: int
    text: str
    finished: bool = False
    telemetry: Optional[Dict[str, Any]] = None


@dataclass
class _ActiveRequestStream:
    request_id: int
    request_uid: str
    prompt_tokens: int
    queue: asyncio.Queue[TokenChunk]
    submitted_at: float
    first_token_at: Optional[float] = None
    cached_prefix_tokens: int = 0
    generated_tokens: int = 0
    accumulated_sim_ms: float = 0.0
    sim_ttft_ms: float = 0.0
    preemption_count: int = 0
    generated_token_ids: List[int] = field(default_factory=list)
    emitted_text: str = ""


class AsyncLLMEngine:
    """Asynchronous iteration-level LLM serving engine with live observability."""

    def __init__(
        self,
        profile: Optional[ModelProfileConfig] = None,
        runner: Optional[IModelRunner] = None,
        db: Optional[DatabaseManager] = None,
        scheduling_policy: str = "continuous_fcfs",
        preemption_policy: str = "recompute",
        enable_prefix_cache: bool = True,
        max_num_seqs: int = 16,
        visual_pacing_ms: float = 28.0,
    ) -> None:
        self.profile = profile or ModelProfileConfig()
        self.runner: IModelRunner = runner or SimulatedRooflineRunner(self.profile)
        self.db = db
        self.model_profile_id: Optional[int] = None
        self.visual_pacing_ms = visual_pacing_ms

        self._scheduling_policy_name = scheduling_policy
        self._preemption_policy_name = preemption_policy
        self._enable_prefix_cache = enable_prefix_cache
        self._max_num_seqs = max_num_seqs

        self.scheduler = self._build_scheduler()
        self._next_req_id = 1
        self._streams: Dict[int, _ActiveRequestStream] = {}
        self._ws_subscribers: Set[asyncio.Queue[Dict[str, Any]]] = set()
        self._wakeup = asyncio.Event()
        self._loop_task: Optional[asyncio.Task[None]] = None
        self._running = False
        self._lock = asyncio.Lock()
        self._recent_step_history: List[Dict[str, Any]] = []

    def _build_scheduler(self) -> Scheduler:
        cfg = SchedulerConfig()
        cfg.max_num_seqs = self._max_num_seqs
        cfg.max_num_batched_tokens = 2048
        cfg.enable_prefix_cache = self._enable_prefix_cache
        cfg.scheduling_policy = POLICY_NAME_MAP.get(
            self._scheduling_policy_name, SchedulingPolicyType.CONTINUOUS_FCFS
        )
        cfg.preemption_policy = PREEMPTION_NAME_MAP.get(
            self._preemption_policy_name, PreemptionPolicyType.RECOMPUTE
        )
        return Scheduler(
            self.profile.num_gpu_blocks,
            self.profile.num_cpu_blocks,
            self.profile.block_size,
            cfg,
        )

    async def start(self) -> None:
        if self.db is not None:
            await self.db.init_db()
            self.model_profile_id = await self.db.get_or_create_profile(self.profile)
        if not self._running:
            self._running = True
            self._loop_task = asyncio.create_task(self._engine_loop())

    async def stop(self) -> None:
        self._running = False
        self._wakeup.set()
        if self._loop_task is not None:
            self._loop_task.cancel()
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass
            self._loop_task = None

    async def reconfigure(
        self,
        *,
        scheduling_policy: Optional[str] = None,
        preemption_policy: Optional[str] = None,
        enable_prefix_cache: Optional[bool] = None,
        num_gpu_blocks: Optional[int] = None,
        block_size: Optional[int] = None,
        max_num_seqs: Optional[int] = None,
    ) -> Dict[str, Any]:
        async with self._lock:
            if scheduling_policy in POLICY_NAME_MAP:
                self._scheduling_policy_name = scheduling_policy
            if preemption_policy in PREEMPTION_NAME_MAP:
                self._preemption_policy_name = preemption_policy
            if enable_prefix_cache is not None:
                self._enable_prefix_cache = enable_prefix_cache
            if num_gpu_blocks is not None and num_gpu_blocks >= 8:
                self.profile.num_gpu_blocks = num_gpu_blocks
            if block_size is not None and block_size >= 4:
                self.profile.block_size = block_size
            if max_num_seqs is not None and max_num_seqs >= 1:
                self._max_num_seqs = max_num_seqs

            # Terminate any in-flight streams cleanly before resetting scheduler pool
            for st in list(self._streams.values()):
                await st.queue.put(TokenChunk(st.request_uid, -1, "", finished=True))
            self._streams.clear()
            self._recent_step_history.clear()
            self.scheduler = self._build_scheduler()

        status = self.get_status_payload()
        await self._broadcast_ws(status)
        return status

    def subscribe_ws(self) -> asyncio.Queue[Dict[str, Any]]:
        q: asyncio.Queue[Dict[str, Any]] = asyncio.Queue(maxsize=32)
        self._ws_subscribers.add(q)
        return q

    def unsubscribe_ws(self, q: asyncio.Queue[Dict[str, Any]]) -> None:
        self._ws_subscribers.discard(q)

    async def _broadcast_ws(self, payload: Dict[str, Any]) -> None:
        dead: List[asyncio.Queue[Dict[str, Any]]] = []
        for q in self._ws_subscribers:
            try:
                if q.full():
                    q.get_nowait()
                q.put_nowait(payload)
            except Exception:
                dead.append(q)
        for q in dead:
            self._ws_subscribers.discard(q)

    def get_status_payload(self, last_step_ms: float = 0.0) -> Dict[str, Any]:
        metrics = self.scheduler.get_metrics()
        mem = metrics.memory_stats
        snaps = self.scheduler.get_block_states_snapshot()
        return {
            "core_backend": CORE_BACKEND_NAME,
            "hardware": self.runner.get_hardware_info(),
            "config": {
                "scheduling_policy": self._scheduling_policy_name,
                "preemption_policy": self._preemption_policy_name,
                "enable_prefix_cache": self._enable_prefix_cache,
                "max_num_seqs": self._max_num_seqs,
                "num_gpu_blocks": mem.num_gpu_blocks,
                "num_cpu_blocks": mem.num_cpu_blocks,
                "block_size": mem.block_size,
            },
            "metrics": {
                "step_id": metrics.step_id,
                "running_reqs": metrics.running_reqs,
                "waiting_reqs": metrics.waiting_reqs,
                "swapped_reqs": metrics.swapped_reqs,
                "finished_reqs": metrics.finished_reqs,
                "total_preemptions": metrics.total_preemptions,
                "free_gpu_blocks": mem.free_gpu_blocks,
                "active_gpu_blocks": mem.active_gpu_blocks,
                "shared_gpu_blocks": mem.shared_gpu_blocks,
                "cached_evictable_blocks": mem.cached_evictable_blocks,
                "gpu_utilization": round(mem.gpu_utilization, 4),
                "prefix_cache_hit_rate": round(metrics.prefix_cache_hit_rate, 4),
                "cached_prefix_blocks": metrics.cached_prefix_blocks,
                "last_step_latency_ms": last_step_ms,
            },
            "blocks": [
                {
                    "id": b.block_id,
                    "state": int(b.visual_state),
                    "ref": b.ref_count,
                    "toks": b.num_tokens,
                }
                for b in snaps
            ],
            "history": self._recent_step_history[-40:],
        }

    async def generate_stream(
        self, prompt: str, max_new_tokens: int = 32
    ) -> AsyncIterator[TokenChunk]:
        prompt_ids = self.runner.encode(prompt)
        req_uid = f"req-{uuid.uuid4().hex[:10]}"
        q: asyncio.Queue[TokenChunk] = asyncio.Queue()

        async with self._lock:
            req_id = self._next_req_id
            self._next_req_id += 1
            seq = SequenceRequest()
            seq.request_id = req_id
            seq.prompt_tokens = prompt_ids
            seq.max_new_tokens = max(1, min(max_new_tokens, 512))
            seq.eos_token_id = self.runner.eos_token_id
            self.scheduler.add_request(seq)

            self._streams[req_id] = _ActiveRequestStream(
                request_id=req_id,
                request_uid=req_uid,
                prompt_tokens=len(prompt_ids),
                queue=q,
                submitted_at=time.perf_counter(),
            )
            self._wakeup.set()

        while True:
            chunk = await q.get()
            yield chunk
            if chunk.finished:
                break

    async def _persist_finished_request(self, st: _ActiveRequestStream, tpot_ms: float) -> None:
        if self.db is None or self.model_profile_id is None:
            return
        async with self.db.session_factory() as session:
            rec = InferenceRequestRecord(
                request_uid=st.request_uid,
                model_profile_id=self.model_profile_id,
                benchmark_run_id=None,
                prompt_tokens=st.prompt_tokens,
                cached_prefix_tokens=st.cached_prefix_tokens,
                generated_tokens=st.generated_tokens,
                ttft_ms=round(st.sim_ttft_ms, 3),
                tpot_ms=round(tpot_ms, 3),
                total_latency_ms=round(st.accumulated_sim_ms, 3),
                preemption_count=st.preemption_count,
                final_state="FINISHED",
            )
            session.add(rec)
            await session.commit()

    async def _engine_loop(self) -> None:
        while self._running:
            if not self.scheduler.has_unfinished_requests():
                self._wakeup.clear()
                try:
                    await asyncio.wait_for(self._wakeup.wait(), timeout=0.5)
                except asyncio.TimeoutError:
                    continue

            async with self._lock:
                if not self.scheduler.has_unfinished_requests():
                    continue
                sched_out = self.scheduler.step()
                if sched_out.is_empty():
                    await asyncio.sleep(0.01)
                    continue

                # Execute inference step (offloaded cleanly so event loop stays responsive)
                exec_res = await asyncio.to_thread(self.runner.execute_step, sched_out)
                commit_res = self.scheduler.commit_step_outputs(exec_res.generated_tokens)
                finished_set = set(commit_res.finished_request_ids)

                # Update stream telemetry & emit SSE chunks
                now = time.perf_counter()
                prefill_map = {s.request_id: s for s in sched_out.prefill_seqs}
                for req_id, tok_id in exec_res.generated_tokens.items():
                    st = self._streams.get(req_id)
                    if st is None:
                        continue
                    st.generated_tokens += 1
                    st.accumulated_sim_ms += exec_res.step_latency_ms
                    if req_id in prefill_map and st.first_token_at is None:
                        st.first_token_at = now
                        st.cached_prefix_tokens = prefill_map[req_id].cached_prefix_tokens
                        st.sim_ttft_ms = st.accumulated_sim_ms

                    is_done = req_id in finished_set
                    st.generated_token_ids.append(tok_id)
                    if self.runner.runner_type == "pytorch_paged":
                        full_text = self.runner.decode(st.generated_token_ids)
                        if is_done or not full_text.endswith("\ufffd"):
                            text_piece = full_text[len(st.emitted_text) :]
                            st.emitted_text = full_text
                        else:
                            text_piece = ""
                    else:
                        text_piece = self.runner.decode_token(tok_id)
                    telemetry: Optional[Dict[str, Any]] = None
                    if is_done:
                        decode_steps = max(1, st.generated_tokens - 1)
                        tpot_ms = (
                            (st.accumulated_sim_ms - st.sim_ttft_ms) / decode_steps
                            if st.generated_tokens > 1
                            else st.sim_ttft_ms
                        )
                        telemetry = {
                            "request_uid": st.request_uid,
                            "prompt_tokens": st.prompt_tokens,
                            "cached_prefix_tokens": st.cached_prefix_tokens,
                            "generated_tokens": st.generated_tokens,
                            "ttft_ms": round(st.sim_ttft_ms, 2),
                            "tpot_ms": round(tpot_ms, 2),
                            "total_latency_ms": round(st.accumulated_sim_ms, 2),
                        }
                        self._streams.pop(req_id, None)
                        asyncio.create_task(self._persist_finished_request(st, tpot_ms))

                    await st.queue.put(
                        TokenChunk(
                            request_uid=st.request_uid,
                            token_id=tok_id,
                            text=text_piece,
                            finished=is_done,
                            telemetry=telemetry,
                        )
                    )

                # Record step history & broadcast to live WebSocket dashboard
                step_tps = (
                    (exec_res.prefill_tokens_executed + exec_res.decode_tokens_executed)
                    / max(exec_res.step_latency_ms / 1000.0, 1e-4)
                )
                m = self.scheduler.get_metrics()
                self._recent_step_history.append(
                    {
                        "step": m.step_id,
                        "tps": round(step_tps, 1),
                        "util": round(m.memory_stats.gpu_utilization * 100.0, 1),
                        "running": m.running_reqs,
                        "waiting": m.waiting_reqs,
                        "hit_rate": round(m.prefix_cache_hit_rate * 100.0, 1),
                    }
                )
                if len(self._recent_step_history) > 120:
                    self._recent_step_history = self._recent_step_history[-120:]
                payload = self.get_status_payload(last_step_ms=exec_res.step_latency_ms)

            await self._broadcast_ws(payload)

            if self.runner.runner_type == "simulated_roofline" and self.visual_pacing_ms > 0:
                await asyncio.sleep(self.visual_pacing_ms / 1000.0)
