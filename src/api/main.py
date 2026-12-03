"""Async HTTP service for the shared financial RAG pipeline."""

from array import array
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from statistics import fmean
from threading import Lock
from typing import Any

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from src.generation.pipeline import FinRAGPipeline
from src.schemas import PipelineVersion, QueryResponse


class QueryRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1)
    version: PipelineVersion = PipelineVersion.V4
    use_cache: bool = True


class _QueryMetrics:
    """Count completed, validated queries. Successful responses supply latency samples."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._by_version = dict.fromkeys(PipelineVersion, 0)
        self._errors = 0
        self._hits = 0
        self._latencies = array("d")

    def record(self, version: PipelineVersion, response: QueryResponse | None) -> None:
        with self._lock:
            self._by_version[version] += 1
            if response is None:
                self._errors += 1
            else:
                self._hits += response.cache_hit
                self._latencies.append(response.latency_ms)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            by_version = self._by_version.copy()
            errors, hits = self._errors, self._hits
            latencies = self._latencies[:]
        count = sum(by_version.values())
        p50, p95 = np.percentile(latencies, [50, 95]).tolist() if latencies else (0.0, 0.0)
        return {
            "request_count": count,
            "error_count": errors,
            "cache_hits": hits,
            "cache_hit_ratio": hits / count if count else 0.0,
            "avg_latency_ms": fmean(latencies) if latencies else 0.0,
            "p50_latency_ms": p50,
            "p95_latency_ms": p95,
            "by_version": by_version,
        }


def create_app(
    pipeline: FinRAGPipeline | None = None,
    warmup_versions: Sequence[PipelineVersion] = (PipelineVersion.V4,),
) -> FastAPI:
    """Own one pipeline per lifespan and warm internally created instances before serving."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        active = FinRAGPipeline() if pipeline is None else pipeline
        app.state.pipeline = active
        app.state.metrics = _QueryMetrics()
        try:
            app.state.cache = await run_in_threadpool(lambda: active.semantic_cache)
            if pipeline is None:
                await run_in_threadpool(active.warmup, warmup_versions)
            app.state.ready = True
            yield
        finally:
            app.state.ready = False
            await run_in_threadpool(active.close)

    app = FastAPI(title="HK-FinRAG", lifespan=lifespan)
    app.state.ready = False

    @app.post("/v1/query")
    async def query(req: QueryRequest) -> QueryResponse:
        try:
            response = await run_in_threadpool(
                app.state.pipeline.query, req.question, version=req.version, use_cache=req.use_cache
            )
        except Exception:
            app.state.metrics.record(req.version, None)
            raise
        app.state.metrics.record(req.version, response)
        return response

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "ready": app.state.ready,
            "cache_backend": app.state.cache.backend,
            "versions": list(PipelineVersion),
        }

    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        return {**app.state.metrics.snapshot(), "semantic_cache": app.state.cache.stats()}

    return app


app = create_app()
