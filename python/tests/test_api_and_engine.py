"""End-to-end tests for LolaServe Python engine, benchmark suite, DB, and FastAPI gateway."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from lolaserve.api.app import create_app
from lolaserve.benchmark.runner import WorkloadSpec, run_comparison_suite
from lolaserve.db.session import DatabaseManager


@pytest.mark.asyncio
async def test_benchmark_comparison_shows_continuous_and_prefix_gains(tmp_path: Path) -> None:
    db_url = f"sqlite+aiosqlite:///{(tmp_path / 'bench.db').as_posix()}"
    db = DatabaseManager(db_url)
    await db.init_db()
    try:
        spec = WorkloadSpec(
            num_requests=18,
            shared_prefix_tokens=64,
            num_gpu_blocks=96,
            block_size=16,
            max_num_seqs=6,
            seed=7,
        )
        report = await run_comparison_suite(spec=spec, db=db)
        assert len(report["results"]) == 3
        static_res, cont_res, radix_res = report["results"]

        # Continuous batching must beat static batching in throughput
        assert cont_res["throughput_tok_s"] > static_res["throughput_tok_s"]
        # Prefix cache must record substantial prefix hits and cut TTFT sharply
        assert radix_res["prefix_cache_hit_rate_pct"] > 35.0
        assert radix_res["avg_ttft_ms"] < cont_res["avg_ttft_ms"]
        assert report["summary"]["throughput_speedup_x"] > 1.0
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_fastapi_chat_completions_and_prefix_cache_hit(tmp_path: Path) -> None:
    db_url = f"sqlite+aiosqlite:///{(tmp_path / 'api.db').as_posix()}"
    app = create_app(db_url=db_url, visual_pacing_ms=0.0)

    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            health = await client.get("/api/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"

            sys_prompt = " ".join(f"sys_token_{i}" for i in range(40))

            # First request populates RadixPrefixCache
            r1 = await client.post(
                "/v1/chat/completions",
                json={
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": "Explain PagedAttention"},
                    ],
                    "max_tokens": 10,
                    "stream": False,
                },
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["usage"]["completion_tokens"] == 10
            assert d1["usage"]["cached_prefix_tokens"] == 0

            # Second request with same system prompt hits RadixPrefixCache!
            r2 = await client.post(
                "/v1/chat/completions",
                json={
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": "Explain Continuous Batching"},
                    ],
                    "max_tokens": 10,
                    "stream": False,
                },
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["usage"]["cached_prefix_tokens"] > 0

            # Streaming SSE endpoint test
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "Hello LolaServe"}],
                    "max_tokens": 6,
                    "stream": True,
                },
            ) as stream_resp:
                assert stream_resp.status_code == 200
                chunks = []
                async for line in stream_resp.aiter_lines():
                    if line.startswith("data: ") and line != "data: [DONE]":
                        chunks.append(json.loads(line[6:]))
                assert len(chunks) == 6
                assert chunks[-1]["choices"][0]["finish_reason"] == "stop"

            # Verify Benchmark API + DB persistence
            bench_resp = await client.post(
                "/api/benchmarks/run",
                json={"num_requests": 12, "shared_prefix_tokens": 48, "num_gpu_blocks": 64},
            )
            assert bench_resp.status_code == 200
            hist_resp = await client.get("/api/benchmarks")
            assert hist_resp.status_code == 200
            assert len(hist_resp.json()) >= 3
