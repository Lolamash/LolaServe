"""FastAPI OpenAI-compatible Serving Gateway, WebSocket Telemetry & Benchmark API."""

from __future__ import annotations

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import desc, select

from lolaserve.benchmark.runner import WorkloadSpec, run_comparison_suite
from lolaserve.core_bridge import CORE_BACKEND_NAME
from lolaserve.db.models import BenchmarkRun, InferenceRequestRecord
from lolaserve.db.session import DatabaseManager
from lolaserve.engine.async_engine import AsyncLLMEngine
from lolaserve.runners.base import IModelRunner, ModelProfileConfig
from lolaserve.runners.simulated_runner import SimulatedRooflineRunner


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "lolaserve-default"
    messages: List[ChatMessage]
    max_tokens: int = Field(default=32, ge=1, le=512)
    stream: bool = False


class CompletionRequest(BaseModel):
    model: str = "lolaserve-default"
    prompt: str
    max_tokens: int = Field(default=32, ge=1, le=512)
    stream: bool = False


class ReconfigureRequest(BaseModel):
    scheduling_policy: Optional[str] = None
    preemption_policy: Optional[str] = None
    enable_prefix_cache: Optional[bool] = None
    num_gpu_blocks: Optional[int] = Field(default=None, ge=16, le=512)
    block_size: Optional[int] = Field(default=None, ge=4, le=64)
    max_num_seqs: Optional[int] = Field(default=None, ge=1, le=64)


class DemoBurstRequest(BaseModel):
    num_requests: int = Field(default=6, ge=2, le=20)
    shared_system_prompt: str = (
        "你是一个专注于大语言模型推理系统优化的AI架构师，请结合分页KV-Cache内存池、"
        "RadixTree前缀缓存复用与连续批处理调度机制，简明准确地回答用户的技术问题。"
    )
    max_tokens: int = Field(default=28, ge=8, le=96)


class BenchmarkRunRequest(BaseModel):
    num_requests: int = Field(default=24, ge=6, le=120)
    shared_prefix_tokens: int = Field(default=96, ge=16, le=256)
    num_gpu_blocks: int = Field(default=96, ge=24, le=512)
    block_size: int = Field(default=16, ge=4, le=32)
    max_num_seqs: int = Field(default=8, ge=2, le=32)
    seed: int = 42


def _build_runner_from_env() -> tuple[ModelProfileConfig, IModelRunner]:
    runner_type = os.getenv("LOLASERVE_RUNNER", "simulated_roofline").lower()
    model_path = os.getenv("LOLASERVE_MODEL_PATH", "Qwen/Qwen2.5-0.5B-Instruct")
    num_gpu_blocks = int(os.getenv("LOLASERVE_GPU_BLOCKS", "96"))
    block_size = int(os.getenv("LOLASERVE_BLOCK_SIZE", "16"))

    if runner_type == "pytorch_paged":
        from lolaserve.runners.pytorch_paged_runner import PyTorchPagedRunner

        profile = ModelProfileConfig(
            name=model_path,
            runner_type="pytorch_paged",
            model_path=model_path,
            num_gpu_blocks=num_gpu_blocks,
            num_cpu_blocks=64,
            block_size=block_size,
        )
        return profile, PyTorchPagedRunner(profile)

    profile = ModelProfileConfig(
        name="Sim-Qwen2.5-7B-4090D",
        runner_type="simulated_roofline",
        num_gpu_blocks=num_gpu_blocks,
        num_cpu_blocks=64,
        block_size=block_size,
    )
    return profile, SimulatedRooflineRunner(profile)


def create_app(
    *,
    db_url: Optional[str] = None,
    engine: Optional[AsyncLLMEngine] = None,
    visual_pacing_ms: float = 28.0,
) -> FastAPI:
    db_manager = DatabaseManager(db_url) if db_url else DatabaseManager()
    if engine is None:
        profile, runner = _build_runner_from_env()
        engine = AsyncLLMEngine(
            profile=profile,
            runner=runner,
            db=db_manager,
            visual_pacing_ms=visual_pacing_ms,
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await engine.start()
        app.state.engine = engine
        app.state.db = engine.db or db_manager
        try:
            yield
        finally:
            await engine.stop()
            await (engine.db or db_manager).close()

    app = FastAPI(
        title="LolaServe LLM Serving Engine",
        version="0.1.0",
        description="Paged KV-Cache, Radix Prefix Caching & Continuous Batching LLM Engine",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    frontend_path = Path(__file__).resolve().parents[3] / "frontend" / "index.html"

    @app.get("/")
    async def serve_console() -> Any:
        if frontend_path.exists():
            return FileResponse(str(frontend_path))
        return {"message": "LolaServe API is running", "core_backend": CORE_BACKEND_NAME}

    @app.get("/api/health")
    async def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "core_backend": CORE_BACKEND_NAME,
            "runner": engine.runner.runner_type,
        }

    @app.get("/api/engine/status")
    async def engine_status() -> Dict[str, Any]:
        return engine.get_status_payload()

    @app.post("/api/engine/reconfigure")
    async def reconfigure_engine(body: ReconfigureRequest) -> Dict[str, Any]:
        return await engine.reconfigure(
            scheduling_policy=body.scheduling_policy,
            preemption_policy=body.preemption_policy,
            enable_prefix_cache=body.enable_prefix_cache,
            num_gpu_blocks=body.num_gpu_blocks,
            block_size=body.block_size,
            max_num_seqs=body.max_num_seqs,
        )

    @app.post("/api/engine/demo-burst")
    async def launch_demo_burst(body: DemoBurstRequest) -> Dict[str, Any]:
        """Launches concurrent requests sharing a system prompt so UI heatmap animates live."""
        questions = [
            "请解释 PagedAttention 如何消除显存碎片？",
            "RadixTree 前缀缓存是如何减少 TTFT 首字延迟的？",
            "Continuous Batching 相比 Static Batching 为什么吞吐更高？",
            "显存不足时 Recompute 和 Swap 抢占各有什么优缺点？",
            "Copy-on-Write 在多请求共享前缀块时何时触发？",
            "pybind11 释放 GIL 对并发推理服务有什么意义？",
        ]

        async def _consume(prompt: str, max_toks: int) -> None:
            async for _ in engine.generate_stream(prompt, max_new_tokens=max_toks):
                pass

        for i in range(body.num_requests):
            q = questions[i % len(questions)]
            full_prompt = f"{body.shared_system_prompt}\n用户问题 #{i + 1}: {q}\n回答："
            # Mix short and long outputs so Continuous Batching dynamics are clearly visible
            toks = body.max_tokens if i % 3 == 0 else max(10, body.max_tokens // 2)
            asyncio.create_task(_consume(full_prompt, toks))

        return {"status": "burst_launched", "num_requests": body.num_requests}

    def _format_chat_prompt(messages: List[ChatMessage]) -> str:
        return engine.runner.format_chat_prompt([{"role": m.role, "content": m.content} for m in messages])

    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatCompletionRequest) -> Any:
        prompt = _format_chat_prompt(body.messages)
        created_ts = int(time.time())

        if body.stream:
            async def sse_gen() -> AsyncIterator[str]:
                async for chunk in engine.generate_stream(prompt, max_new_tokens=body.max_tokens):
                    payload = {
                        "id": chunk.request_uid,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": body.model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": chunk.text} if chunk.text else {},
                                "finish_reason": "stop" if chunk.finished else None,
                            }
                        ],
                    }
                    if chunk.telemetry is not None:
                        payload["lolaserve_telemetry"] = chunk.telemetry
                    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(sse_gen(), media_type="text/event-stream")

        pieces: List[str] = []
        telemetry: Dict[str, Any] = {}
        req_uid = "req-sync"
        async for chunk in engine.generate_stream(prompt, max_new_tokens=body.max_tokens):
            req_uid = chunk.request_uid
            if chunk.text:
                pieces.append(chunk.text)
            if chunk.telemetry:
                telemetry = chunk.telemetry

        return {
            "id": req_uid,
            "object": "chat.completion",
            "created": created_ts,
            "model": body.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "".join(pieces).strip()},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": telemetry.get("prompt_tokens", 0),
                "completion_tokens": telemetry.get("generated_tokens", 0),
                "total_tokens": telemetry.get("prompt_tokens", 0) + telemetry.get("generated_tokens", 0),
                "cached_prefix_tokens": telemetry.get("cached_prefix_tokens", 0),
            },
            "lolaserve_telemetry": telemetry,
        }

    @app.post("/v1/completions")
    async def text_completions(body: CompletionRequest) -> Any:
        chat_body = ChatCompletionRequest(
            model=body.model,
            messages=[ChatMessage(role="user", content=body.prompt)],
            max_tokens=body.max_tokens,
            stream=body.stream,
        )
        return await chat_completions(chat_body)

    @app.post("/api/benchmarks/run")
    async def run_benchmarks(body: BenchmarkRunRequest) -> Dict[str, Any]:
        spec = WorkloadSpec(
            num_requests=body.num_requests,
            shared_prefix_tokens=body.shared_prefix_tokens,
            num_gpu_blocks=body.num_gpu_blocks,
            block_size=body.block_size,
            max_num_seqs=body.max_num_seqs,
            seed=body.seed,
        )
        return await run_comparison_suite(spec=spec, db=app.state.db)

    @app.get("/api/benchmarks")
    async def list_benchmarks(limit: int = 20) -> List[Dict[str, Any]]:
        async with app.state.db.session_factory() as session:
            stmt = select(BenchmarkRun).order_by(desc(BenchmarkRun.id)).limit(limit)
            rows = (await session.execute(stmt)).scalars().all()
            return [
                {
                    "id": r.id,
                    "name": r.name,
                    "scheduling_policy": r.scheduling_policy,
                    "preemption_policy": r.preemption_policy,
                    "enable_prefix_cache": r.enable_prefix_cache,
                    "total_requests": r.total_requests,
                    "throughput_tok_s": r.throughput_tok_s,
                    "avg_ttft_ms": r.avg_ttft_ms,
                    "p99_tpot_ms": r.p99_tpot_ms,
                    "peak_kv_utilization_pct": round(r.peak_kv_utilization * 100.0, 2),
                    "prefix_cache_hit_rate_pct": round(r.prefix_cache_hit_rate * 100.0, 2),
                    "total_preemptions": r.total_preemptions,
                    "total_steps": r.total_steps,
                    "started_at": r.started_at.isoformat() if r.started_at else None,
                }
                for r in rows
            ]

    @app.get("/api/requests/recent")
    async def recent_requests(limit: int = 30) -> List[Dict[str, Any]]:
        async with app.state.db.session_factory() as session:
            stmt = (
                select(InferenceRequestRecord)
                .order_by(desc(InferenceRequestRecord.id))
                .limit(limit)
            )
            rows = (await session.execute(stmt)).scalars().all()
            return [
                {
                    "request_uid": r.request_uid,
                    "prompt_tokens": r.prompt_tokens,
                    "cached_prefix_tokens": r.cached_prefix_tokens,
                    "generated_tokens": r.generated_tokens,
                    "ttft_ms": r.ttft_ms,
                    "tpot_ms": r.tpot_ms,
                    "total_latency_ms": r.total_latency_ms,
                    "final_state": r.final_state,
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                }
                for r in rows
            ]

    @app.websocket("/ws/metrics")
    async def ws_metrics(websocket: WebSocket) -> None:
        await websocket.accept()
        q = engine.subscribe_ws()
        try:
            await websocket.send_json(engine.get_status_payload())
            while True:
                try:
                    payload = await asyncio.wait_for(q.get(), timeout=2.0)
                    await websocket.send_json(payload)
                except asyncio.TimeoutError:
                    await websocket.send_json(engine.get_status_payload())
        except WebSocketDisconnect:
            pass
        finally:
            engine.unsubscribe_ws(q)

    return app


app = create_app()
