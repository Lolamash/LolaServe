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

    def _decode_stream_piece(self, st: _ActiveRequestStream, tok_id: int, is_done: bool) -> str:
        """TODO(Lab 4.2a): 实现多字节 UTF-8 增量安全流式解码缓冲（防中文 BPE 乱码）。

        步骤（详见 labs/lab4_pybind_and_async_engine.md §1.3 & Task 4.2）：
          1. st.generated_token_ids.append(tok_id)
          2. 若 self.runner.runner_type == "pytorch_paged"：
             - full_text = self.runner.decode(st.generated_token_ids)
             - 若 is_done 或 not full_text.endswith("\\ufffd")：
                 截取增量 text_piece = full_text[len(st.emitted_text):]
                 更新 st.emitted_text = full_text，返回 text_piece
             - 否则返回 ""（等待下一个 Token 拼齐完整多字节汉字）
          3. 否则（仿真模式）：直接返回 self.runner.decode_token(tok_id)。
        """
        raise NotImplementedError("TODO(Lab 4.2a): implement AsyncLLMEngine._decode_stream_piece")

    async def _run_single_step(self) -> Optional[Dict[str, Any]]:
        """TODO(Lab 4.2b): 在 self._lock 保护下执行单个异步推理步进并推送 TokenChunk。

        步骤（详见 labs/lab4_pybind_and_async_engine.md §1.2 & Task 4.2）：
          1. async with self._lock:
             - 若 not self.scheduler.has_unfinished_requests(): return None
             - sched_out = self.scheduler.step()
             - 若 sched_out.is_empty(): await asyncio.sleep(0.01); return None
             - 使用 await asyncio.to_thread(self.runner.execute_step, sched_out)
               把前向计算卸载到工作线程，避免阻塞 FastAPI 事件循环！
             - commit_res = self.scheduler.commit_step_outputs(exec_res.generated_tokens)
             - 遍历 exec_res.generated_tokens：
               * 更新 st.generated_tokens、st.accumulated_sim_ms；
               * 若首次在 prefill_seqs 中出现，记录 first_token_at、cached_prefix_tokens、sim_ttft_ms；
               * 调用 self._decode_stream_piece(st, tok_id, is_done) 得到安全文本片段；
               * 若 is_done：计算 tpot_ms、构造 telemetry 字典、pop 出 self._streams、
                 用 asyncio.create_task(self._persist_finished_request(st, tpot_ms)) 异步落库；
               * await st.queue.put(TokenChunk(...)) 推送给 SSE 流。
             - 追加步进历史记录到 self._recent_step_history（保留最近 120 条），
               返回 self.get_status_payload(last_step_ms=exec_res.step_latency_ms)。
        """
        raise NotImplementedError("TODO(Lab 4.2b): implement AsyncLLMEngine._run_single_step")

    async def _engine_loop(self) -> None:
        while self._running:
            if not self.scheduler.has_unfinished_requests():
                self._wakeup.clear()
                try:
                    await asyncio.wait_for(self._wakeup.wait(), timeout=0.5)
                except asyncio.TimeoutError:
                    continue

            payload = await self._run_single_step()
            if payload is not None:
                await self._broadcast_ws(payload)

            if self.runner.runner_type == "simulated_roofline" and self.visual_pacing_ms > 0:
                await asyncio.sleep(self.visual_pacing_ms / 1000.0)
