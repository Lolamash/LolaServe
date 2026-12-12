"""SQLAlchemy 2.0 ORM models matching docs/ARCHITECTURE.md Section 7 ER Diagram."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class ModelProfile(Base):
    __tablename__ = "model_profiles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(128), unique=True, nullable=False)
    runner_type: Mapped[str] = mapped_column(String(64), nullable=False)
    num_layers: Mapped[int] = mapped_column(Integer, nullable=False, default=28)
    num_kv_heads: Mapped[int] = mapped_column(Integer, nullable=False, default=4)
    head_dim: Mapped[int] = mapped_column(Integer, nullable=False, default=128)
    block_size: Mapped[int] = mapped_column(Integer, nullable=False, default=16)
    num_gpu_blocks: Mapped[int] = mapped_column(Integer, nullable=False, default=128)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class BenchmarkRun(Base):
    __tablename__ = "benchmark_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_profile_id: Mapped[int] = mapped_column(ForeignKey("model_profiles.id"), nullable=False)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    scheduling_policy: Mapped[str] = mapped_column(String(32), nullable=False)
    preemption_policy: Mapped[str] = mapped_column(String(32), nullable=False)
    enable_prefix_cache: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    total_requests: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    throughput_tok_s: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    avg_ttft_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    p99_tpot_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    peak_kv_utilization: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    prefix_cache_hit_rate: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    total_preemptions: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_steps: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="completed")
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class InferenceRequestRecord(Base):
    __tablename__ = "inference_requests"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_uid: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    model_profile_id: Mapped[int] = mapped_column(ForeignKey("model_profiles.id"), nullable=False)
    benchmark_run_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("benchmark_runs.id"), nullable=True
    )
    prompt_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    cached_prefix_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    generated_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    ttft_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    tpot_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    total_latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    preemption_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    final_state: Mapped[str] = mapped_column(String(32), nullable=False, default="FINISHED")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class EngineMetricsSnapshot(Base):
    __tablename__ = "engine_metrics_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    benchmark_run_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("benchmark_runs.id"), nullable=True
    )
    step_id: Mapped[int] = mapped_column(Integer, nullable=False)
    running_reqs: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    waiting_reqs: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    swapped_reqs: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    gpu_blocks_used: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    gpu_blocks_total: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    shared_prefix_blocks: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    step_throughput_tok_s: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
