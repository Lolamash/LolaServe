"""Database initialization and async SQLAlchemy session management."""

from __future__ import annotations

import os
from typing import AsyncIterator

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from lolaserve.db.models import Base, ModelProfile
from lolaserve.runners.base import ModelProfileConfig

DEFAULT_DB_URL = os.getenv("LOLASERVE_DB_URL", "sqlite+aiosqlite:///./lolaserve.db")


class DatabaseManager:
    def __init__(self, db_url: str = DEFAULT_DB_URL) -> None:
        self.db_url = db_url
        self.engine: AsyncEngine = create_async_engine(db_url, echo=False, future=True)
        self.session_factory = async_sessionmaker(
            self.engine, class_=AsyncSession, expire_on_commit=False
        )

    async def init_db(self) -> None:
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def close(self) -> None:
        await self.engine.dispose()

    async def get_or_create_profile(self, cfg: ModelProfileConfig) -> int:
        async with self.session_factory() as session:
            stmt = select(ModelProfile).where(ModelProfile.name == cfg.name)
            row = (await session.execute(stmt)).scalar_one_or_none()
            if row is not None:
                return row.id
            profile = ModelProfile(
                name=cfg.name,
                runner_type=cfg.runner_type,
                num_layers=cfg.num_layers,
                num_kv_heads=cfg.num_kv_heads,
                head_dim=cfg.head_dim,
                block_size=cfg.block_size,
                num_gpu_blocks=cfg.num_gpu_blocks,
            )
            session.add(profile)
            await session.commit()
            await session.refresh(profile)
            return profile.id

    async def session(self) -> AsyncIterator[AsyncSession]:
        async with self.session_factory() as s:
            yield s
