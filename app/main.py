"""FastAPI application entrypoint with auto-seeding and static SPA serving."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.agents.orchestrator import LabelingOrchestrator
from app.api.routes import router
from app.config import get_settings
from app.seed.demo_data import seed_demo_data
from app.storage.db import Database


def create_app(
    db_path: str | Path | None = None,
    auto_seed: bool = True,
    eager_init: bool = True,
) -> FastAPI:
    resolved_db_path = db_path or get_settings().sqlite_db_path

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if getattr(app.state, "db", None) is None:
            db = Database(resolved_db_path)
            app.state.db = db
            app.state.orchestrator = LabelingOrchestrator(db)
        if auto_seed:
            seed_demo_data(app.state.db, force=False)
        yield

    app = FastAPI(
        title="Frontier Labeler — 5-Layer Multimodal Data-Labeling Agent System",
        version="0.1.0",
        lifespan=lifespan,
    )

    if eager_init:
        db = Database(resolved_db_path)
        orchestrator = LabelingOrchestrator(db)
        if auto_seed:
            seed_demo_data(db, force=False)
        app.state.db = db
        app.state.orchestrator = orchestrator
    else:
        app.state.db = None
        app.state.orchestrator = None

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)

    dist_dir = Path(__file__).resolve().parent.parent / "frontend" / "dist"
    if dist_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="frontend")

    return app


app = create_app(eager_init=False)
