
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api.dependencies import load_app_state
from src.api.routes import router

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up: loading data + model ...")
    app.state.app_state = load_app_state()
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Two-Tower Follow Recommender",
    description="Stage 1 (candidate retrieval) + Stage 2 (two-tower neural ranking).",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(router)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}