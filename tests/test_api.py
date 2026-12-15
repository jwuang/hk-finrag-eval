"""Offline Gate 7 tests for the ASGI app, Locust workload and container configuration."""

import asyncio
import csv
import json
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier, Event, Lock
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import fakeredis
import pytest
import requests
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient
from openai.types.chat import ChatCompletionMessage

from src.api import main
from src.config import REPO_ROOT, Settings
from src.generation.pipeline import FinRAGPipeline
from src.generation.semantic_cache import SemanticCache
from src.retrieval.reranker import CrossEncoderReranker
from src.schemas import Citation, PipelineVersion, QueryResponse, TokenUsage, ToolCallTrace
from src.utils.openai_client import ChatResult, EmbeddingResult
from tests.test_cache import KEY, QUESTION, RetrievalFakes, answer_json


class _PipeWakeupLoop(asyncio.SelectorEventLoop):
    """Wake TestClient's asyncio thread with an anonymous pipe on socket-restricted POSIX hosts."""

    def _make_self_pipe(self) -> None:
        self._reader, self._writer = os.pipe()
        os.set_blocking(self._reader, False)
        os.set_blocking(self._writer, False)
        self._add_reader(self._reader, os.read, self._reader, 4096)

    def _write_to_self(self) -> None:
        try:
            os.write(self._writer, b"\0")
        except BlockingIOError:
            pass  # A pending byte already wakes the loop.

    def _close_self_pipe(self) -> None:
        self._remove_reader(self._reader)
        os.close(self._reader)
        os.close(self._writer)


def offline_client(app: FastAPI, *, raise_server_exceptions: bool = True) -> TestClient:
    options = {"loop_factory": _PipeWakeupLoop} if os.name == "posix" else {}
    return TestClient(app, backend_options=options, raise_server_exceptions=raise_server_exceptions)


@pytest.fixture
def fake() -> Mock:
    pipeline = Mock(spec=FinRAGPipeline)
    pipeline.semantic_cache.backend = "fakeredis"
    pipeline.semantic_cache.stats.return_value = {
        "backend": "fakeredis", "hits": 17, "misses": 3, "hit_rate": 0.85,
    }
    return pipeline


@pytest.mark.parametrize("backend", ["redis", "fakeredis"])
def test_health_and_injected_pipeline_lifespan(fake: Mock, backend: str) -> None:
    fake.semantic_cache.backend = backend
    app = main.create_app(fake)
    with offline_client(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {
            "status": "ok", "ready": True, "cache_backend": backend,
            "versions": ["v1", "v2", "v3", "v4"],
        }
        fake.warmup.assert_not_called()
        fake.close.assert_not_called()
    assert app.state.ready is False
    fake.close.assert_called_once_with()


@pytest.mark.parametrize("versions", [None, (PipelineVersion.V1, PipelineVersion.V3)])
def test_default_pipeline_warms_before_ready_and_closes(fake, monkeypatch, versions) -> None:
    constructor = Mock(return_value=fake)
    monkeypatch.setattr(main, "FinRAGPipeline", constructor)
    app = main.create_app() if versions is None else main.create_app(warmup_versions=versions)
    constructor.assert_not_called()
    ready_during_warmup = []
    fake.warmup.side_effect = lambda _: ready_during_warmup.append(app.state.ready)
    with offline_client(app) as client:
        assert client.get("/health").json()["ready"] is True
        constructor.assert_called_once_with()
        fake.warmup.assert_called_once_with(versions or (PipelineVersion.V4,))
        assert ready_during_warmup == [False]
    assert app.state.ready is False
    fake.close.assert_called_once_with()


def test_health_returns_503_when_not_ready_and_metrics_bounds_latencies(fake) -> None:
    app = main.create_app(fake)
    with offline_client(app) as client:
        app.state.ready = False
        not_ready = client.get("/health")
        assert not_ready.status_code == 503
        assert not_ready.json()["ready"] is False
        app.state.ready = True
        assert client.get("/health").status_code == 200

    with pytest.raises(ValueError, match="max_latency_samples"):
        main._QueryMetrics(max_latency_samples=0)
    metrics = main._QueryMetrics(max_latency_samples=3)
    for latency in (10.0, 20.0, 30.0, 40.0):
        metrics.record(PipelineVersion.V4, QueryResponse(answer="ok", latency_ms=latency))
    snap = metrics.snapshot()
    assert snap["request_count"] == 4
    assert snap["avg_latency_ms"] == pytest.approx(30.0)
    assert snap["p50_latency_ms"] == pytest.approx(30.0)


def test_failed_warmup_releases_pipeline(fake, monkeypatch) -> None:
    monkeypatch.setattr(main, "FinRAGPipeline", lambda: fake)
    fake.warmup.side_effect = RuntimeError("offline warmup failure")
    app = main.create_app()
    with pytest.raises(RuntimeError, match="warmup failure"), offline_client(app):
        pytest.fail("startup succeeded")
    assert app.state.ready is False
    fake.close.assert_called_once_with()


@pytest.mark.parametrize("version", list(PipelineVersion))
@pytest.mark.parametrize("use_cache", [True, False])
def test_query_returns_full_response_and_forwards_options(fake, version, use_cache) -> None:
    answer = QueryResponse(
        version=version, answer="Margin was 20%.", numeric_value=20, unit="%",
        citations=[Citation(doc_name="Filing", page_num=7, chunk_id="c7")],
        tool_calls=[ToolCallTrace(name="calculate_financial_metric", arguments={"x": 2}, result=20)],
        abstained=False, latency_ms=12.5, cache_hit=use_cache and version == PipelineVersion.V4,
        token_usage=TokenUsage(prompt_tokens=30, completion_tokens=5),
    )
    fake.query.return_value = answer
    with offline_client(main.create_app(fake)) as client:
        response = client.post("/v1/query", json={
            "question": QUESTION, "version": version, "use_cache": use_cache,
        })
    assert response.status_code == 200
    assert response.json() == answer.model_dump(mode="json")
    fake.query.assert_called_once_with(QUESTION, version=version, use_cache=use_cache)


@pytest.mark.parametrize("invalid", [
    {"question": ""}, {"question": "  \t\n "}, {"question": QUESTION, "version": "v5"},
])
def test_query_validation(fake, invalid) -> None:
    with offline_client(main.create_app(fake)) as client:
        assert client.post("/v1/query", json=invalid).status_code == 422
        assert client.get("/metrics").json()["request_count"] == 0
    fake.query.assert_not_called()


def test_metrics_count_queries_errors_and_successful_latencies(fake) -> None:
    fake.query.side_effect = [
        QueryResponse(answer="cached", latency_ms=2, cache_hit=True),
        QueryResponse(version="v1", answer="cold", latency_ms=10),
        QueryResponse(version="v1", answer="cold", latency_ms=20),
        QueryResponse(version="v2", answer="cold", latency_ms=40),
        RuntimeError("offline query failure"),
    ]
    with offline_client(main.create_app(fake), raise_server_exceptions=False) as client:
        initial = client.get("/metrics")
        assert initial.status_code == 200
        assert initial.json() == {
            "request_count": 0, "error_count": 0, "cache_hits": 0, "cache_hit_ratio": 0,
            "avg_latency_ms": 0, "p50_latency_ms": 0, "p95_latency_ms": 0,
            "by_version": dict.fromkeys(PipelineVersion, 0),
            "semantic_cache": fake.semantic_cache.stats.return_value,
        }
        assert client.post("/v1/query", json={"question": QUESTION}).status_code == 200
        fake.query.assert_called_once_with(QUESTION, version=PipelineVersion.V4, use_cache=True)
        for version in ("v1", "v1", "v2"):
            assert client.post("/v1/query", json={"question": QUESTION, "version": version}).is_success
        assert client.post("/v1/query", json={"question": QUESTION}).status_code == 500
        assert client.get("/metrics").json() == {
            "request_count": 5, "error_count": 1, "cache_hits": 1, "cache_hit_ratio": 0.2,
            "avg_latency_ms": 18, "p50_latency_ms": 15, "p95_latency_ms": pytest.approx(37),
            "by_version": {"v1": 2, "v2": 1, "v3": 0, "v4": 2},
            "semantic_cache": fake.semantic_cache.stats.return_value,
        }


def test_encoder_limits_prediction_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Mock()
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=Mock(return_value=model))
    )
    monkeypatch.setitem(sys.modules, "torch.nn", SimpleNamespace(Identity=object))
    monkeypatch.setattr("src.retrieval.reranker.detect_device", lambda: "cpu")
    hits = RetrievalFakes().hits[:8]
    model.predict.return_value = [0.0] * len(hits)
    CrossEncoderReranker().rerank(QUESTION, hits)
    model.predict.assert_called_once_with(
        [(QUESTION, hit.chunk.text) for hit in hits], batch_size=4, show_progress_bar=False,
    )


def test_concurrent_inference_leaves_cache_hits_health_and_metrics_responsive() -> None:
    retrieval = RetrievalFakes()
    callers = 10
    cold_batch = Barrier(callers, timeout=10)
    scoring, release = Event(), Event()
    counter_lock = Lock()
    active = peak = calls = 0

    def embed(texts):
        if texts != [QUESTION]:
            cold_batch.wait()
        return EmbeddingResult(model="offline", embeddings=[[1.0]], cache_hit=True, latency_ms=1)

    def score(pairs):
        nonlocal active, peak, calls
        with counter_lock:
            active += 1
            calls += 1
            peak = max(peak, active)
        scoring.set()
        try:
            assert release.wait(10)
            return [-20.0] * len(pairs)  # Abstain before generation.
        finally:
            with counter_lock:
                active -= 1

    reranker = CrossEncoderReranker(scorer=score)
    embeddings = Mock()
    embeddings.embed_texts.side_effect = embed
    with closing(fakeredis.FakeRedis()) as db:
        cache = SemanticCache(redis_client=db)
        cache.store(QUESTION, [1.0], KEY, QueryResponse(answer="replay", latency_ms=42))
        pipeline = FinRAGPipeline(
            openai_client=embeddings, hybrid_retriever=retrieval.hybrid,
            reranker=reranker, semantic_cache=cache,
        )
        with offline_client(main.create_app(pipeline)) as client, ThreadPoolExecutor(callers) as pool:
            cold = [pool.submit(client.post, "/v1/query", json={
                "question": f"Cold lookup {n}", "use_cache": False,
            }) for n in range(callers)]
            try:
                assert scoring.wait(10)
                assert pipeline._cold_lock.locked()
                assert reranker._infer_lock.locked()
                assert client.get("/health").json()["ready"] is True
                hit = client.post("/v1/query", json={"question": QUESTION})
                assert hit.is_success and hit.json()["cache_hit"] and hit.json()["answer"] == "replay"
                during = client.get("/metrics").json()
                assert during["request_count"] == during["cache_hits"] == 1
                assert during["semantic_cache"]["hits"] == 1
                assert retrieval.hybrid.retrieve_with_meta.call_count == 1
            finally:
                release.set()
            for future in cold:
                result = future.result(timeout=10)
                assert result.is_success and result.json()["abstained"]
            assert (calls, peak) == (callers, 1)
            final = client.get("/metrics").json()
            assert final["by_version"]["v4"] == final["request_count"] == callers + 1
            assert final["cache_hit_ratio"] == 1 / (callers + 1)
            assert final["error_count"] == 0


@pytest.mark.parametrize("replay", [QUESTION, "How much revenue did Tencent report in FY 2025?"])
def test_overlapping_v4_misses_generate_once(replay: str, monkeypatch: pytest.MonkeyPatch) -> None:
    retrieval = RetrievalFakes()
    client = Mock()
    generating, waiter_missed, release = Event(), Event(), Event()

    def embed(texts):
        vector = [1.0, 0.0] if texts == [QUESTION] else [0.98, 0.2]
        return EmbeddingResult(model="offline", embeddings=[vector], cache_hit=True, latency_ms=1)

    def generate(*args, **kwargs):
        assert pipeline._cold_lock.locked()
        generating.set()
        assert release.wait(10)
        return ChatResult(
            model="offline", latency_ms=1, cache_hit=False, finish_reason="stop",
            message=ChatCompletionMessage(role="assistant", content=answer_json()),
        )

    client.embed_texts.side_effect = embed
    client.chat_completion.side_effect = generate
    with closing(fakeredis.FakeRedis()) as db:
        cache = SemanticCache(redis_client=db)
        lookup = cache.lookup

        def observe_lookup(question, vector, key, **kwargs):
            cached = lookup(question, vector, key, **kwargs)
            if cached is None and generating.is_set():
                waiter_missed.set()
                if question != QUESTION:
                    # The first caller can finish between the fast lookup and lock acquisition.
                    first.result(timeout=10)
            return cached

        monkeypatch.setattr(cache, "lookup", observe_lookup)
        with FinRAGPipeline(
            openai_client=client, hybrid_retriever=retrieval.hybrid, reranker=retrieval.reranker,
            semantic_cache=cache,
        ) as pipeline, ThreadPoolExecutor(2) as pool:
            first = pool.submit(pipeline.run_with_trace, QUESTION)
            try:
                assert generating.wait(10)
                second = pool.submit(pipeline.run_with_trace, replay)
                assert waiter_missed.wait(10)
            finally:
                release.set()
            cold, warm = first.result(timeout=10), second.result(timeout=10)
            assert not cold.response.cache_hit and warm.response.cache_hit
            assert warm.response.answer == cold.response.answer
            assert warm.response.token_usage.total_tokens == 0 and warm.retrieved_chunks == []
            retrieval.hybrid.retrieve_with_meta.assert_called_once()
            retrieval.reranker.rerank.assert_called_once()
            client.chat_completion.assert_called_once()
            assert cache.stats()["hits"] == 1


@pytest.fixture
def workload(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setenv("LOCUST_SKIP_MONKEY_PATCH", "1")
    from eval import load_test

    for field in load_test.LoadSettings.model_fields:
        monkeypatch.delenv(f"LOAD_TEST_{field.upper()}", raising=False)
    return load_test


def test_sampler_covers_both_benchmarks_and_replays_real_paraphrases(workload, tmp_path) -> None:
    originals = set()
    examples = workload.BENCHMARK_EXAMPLES
    for name, pairs in examples.items():
        source = (Settings.benchmarks_dir / name).read_text(encoding="utf-8").splitlines()
        questions = {json.loads(line)["question"] for line in source if line.strip()}
        assert pairs.keys() <= questions
        originals.update(questions)
    loaded = workload.load_questions()
    assert len(loaded) == len(originals) == 140
    assert set(loaded) == originals

    sampler = workload.QuerySampler(loaded)
    seen = set()
    replays = []
    for _ in range(20):
        added = 0
        for _ in range(10):
            query = sampler.next_question()
            if query in originals and query not in seen:
                seen.add(query)
                added += 1
            else:
                replays.append(query)
        assert added == 7
    assert seen == originals and len(replays) == 60
    hot = {q: p for pairs in examples.values() for q, p in pairs.items() if p}
    assert set(replays) <= set(hot) | set(hot.values())
    assert set(replays) & hot.keys() and set(replays) & set(hot.values())
    fallback = set(workload.load_questions(tmp_path))
    assert hot.keys() < fallback == {q for pairs in examples.values() for q in pairs}
    # A checkout with just one benchmark still uses its full contents.
    filename = "financebench_eval.jsonl"
    (tmp_path / filename).write_bytes((Settings.benchmarks_dir / filename).read_bytes())
    partial = workload.load_questions(tmp_path)
    assert len(partial) == 60 + len(examples["hkex_verified.jsonl"])


def test_sampler_replays_only_hot_originals_when_paraphrases_are_disabled(workload) -> None:
    questions = workload.load_questions()
    hot = {
        question: paraphrase
        for pairs in workload.BENCHMARK_EXAMPLES.values()
        for question, paraphrase in pairs.items()
        if paraphrase
    }
    sampler = workload.QuerySampler(questions, include_paraphrases=False)
    emitted = [sampler.next_question() for _ in range(200)]
    assert set(emitted) == set(questions)
    assert set(emitted).isdisjoint(hot.values())
    seen = set()
    replays = []
    for query in emitted:
        if query in seen:
            replays.append(query)
        seen.add(query)
    assert len(replays) == 60 and set(replays) <= hot.keys()

    default_sampler = workload.QuerySampler(questions)
    default_emitted = [default_sampler.next_question() for _ in range(200)]
    assert list(dict.fromkeys(q for q in emitted if q in hot)) == list(
        dict.fromkeys(q for q in default_emitted if q in hot)
    )


def test_load_settings_defaults_and_uncached_overrides(workload, monkeypatch, tmp_path) -> None:
    settings = workload.LoadSettings()
    assert (settings.version, settings.use_cache, settings.mode) == ("v4", True, "v4_cached")
    assert settings.output_csv == Settings.results_dir / "load_test_stats.csv"
    assert settings.request_timeout == 360
    assert settings.include_paraphrases is True
    monkeypatch.setenv("LOAD_TEST_VERSION", "v3")
    monkeypatch.setenv("LOAD_TEST_USE_CACHE", "false")
    monkeypatch.setenv("LOAD_TEST_INCLUDE_PARAPHRASES", "false")
    monkeypatch.setenv("LOAD_TEST_REQUEST_TIMEOUT", "75")
    monkeypatch.setenv("LOAD_TEST_OUTPUT_CSV", str(tmp_path / "override.csv"))
    settings = workload.LoadSettings()
    assert (settings.version, settings.use_cache, settings.mode) == ("v3", False, "v3_uncached")
    assert settings.include_paraphrases is False
    assert settings.request_timeout == 75 and settings.output_csv == tmp_path / "override.csv"
    monkeypatch.setenv("LOAD_TEST_MODE_LABEL", "baseline")
    assert workload.LoadSettings().mode == "baseline"


def test_locust_response_accounting_and_quitting_summary(workload, monkeypatch, tmp_path, caplog):
    from locust.env import Environment

    path = tmp_path / "results" / "load_test_stats.csv"
    monkeypatch.setenv("LOAD_TEST_OUTPUT_CSV", str(path))
    env = Environment(host="http://offline.invalid")
    workload.events.test_start.fire(environment=env)
    assert env.stop_timeout == 360
    monkeypatch.setattr(workload.FinancialUser, "host", env.host)
    user = workload.FinancialUser(env)
    replies = iter([
        (200, {"cache_hit": True}), (200, {"cache_hit": False}),
        (503, {}), (422, {}), (200, {"cache_hit": "false"}), (0, {}),
    ])
    latencies = iter([10, 20, 30, 40, 50, 60])

    @env.events.request.add_listener
    def record(request_type, name, exception, **kwargs):
        assert (request_type, name) == ("POST", "/v1/query")
        env.stats.log_request(request_type, name, next(latencies), 0)
        if exception is not None:
            env.stats.log_error(request_type, name, exception)

    def send(request, **kwargs):
        assert kwargs["timeout"] == 360
        payload = json.loads(request.body)
        assert payload["version"] == "v4" and payload["use_cache"] is True and payload["question"]
        status, body = next(replies)
        if not status:
            raise requests.Timeout("offline timeout", request=request)
        reply = requests.Response()
        reply.request, reply.status_code, reply.url = request, status, request.url
        reply._content = json.dumps(body).encode()
        return reply

    monkeypatch.setattr(user.client, "send", send)
    with user.client:
        for _ in range(6):
            user.query()
    env.stats.total.start_time, env.stats.total.last_request_timestamp = 100, 112
    metrics = Mock()
    metrics.json.return_value = {"cache_hit_ratio": 0.875}
    get_metrics = Mock(return_value=metrics)
    monkeypatch.setattr(workload.requests, "get", get_metrics)
    with caplog.at_level(logging.INFO):
        workload.events.quitting.fire(environment=env)
    get_metrics.assert_called_once_with(f"{env.host}/metrics", timeout=5)
    assert "cache_hit_ratio=0.875" in caplog.text
    with path.open(newline="") as source:
        reader = csv.DictReader(source)
        assert reader.fieldnames == (
            "mode,version,use_cache,total_requests,failure_count,error_rate,server_5xx_count,"
            "cache_hit_rate,rps,p50_ms,p95_ms,mean_ms,max_ms,duration_s"
        ).split(",")
        row, = reader
    assert (row["mode"], row["version"], row["use_cache"]) == ("v4_cached", "v4", "true")
    assert {k: float(v) for k, v in row.items() if k not in {"mode", "version", "use_cache"}} == {
        "total_requests": 6, "failure_count": 4, "error_rate": 4 / 6, "server_5xx_count": 1,
        "cache_hit_rate": 0.5, "rps": 0.5, "p50_ms": 40, "p95_ms": 60, "mean_ms": 35,
        "max_ms": 60, "duration_s": 12,
    }
    baseline = {**row, "mode": "v4_uncached", "use_cache": "false", "cache_hit_rate": "0"}
    workload.write_summary(path, baseline)
    updated = {**row, "total_requests": "12"}
    workload.write_summary(path, updated)
    workload.write_summary(path, updated)
    with path.open(newline="") as source:
        assert list(csv.DictReader(source)) == [updated, baseline]


def test_container_configuration() -> None:
    dockerfile = (REPO_ROOT / "Dockerfile").read_text()
    lines = dockerfile.splitlines()
    cache_dir = "/home/finrag/.cache/huggingface"
    assert any(
        "install -d -o finrag -g finrag" in line and cache_dir in line.split()
        for line in dockerfile.replace("\\\n", " ").splitlines()
    )
    assert "USER finrag" in lines
    assert "FROM python:3.12-slim" in dockerfile and "WORKDIR /app" in dockerfile
    assert "ARG TORCH_BACKEND=cpu" in lines
    assert 'ARG TORCH_INDEX_URL=""' in lines
    assert (
        'RUN if [ -n "${TORCH_INDEX_URL}" ]; then '
        "UV_HTTP_TIMEOUT=180 uv pip install --system --no-cache "
        '--index-strategy unsafe-best-match --extra-index-url "${TORCH_INDEX_URL}" -r pyproject.toml; '
        "else UV_HTTP_TIMEOUT=180 uv pip install --system --no-cache "
        '--torch-backend="${TORCH_BACKEND}" -r pyproject.toml; fi'
    ) in " ".join(dockerfile.replace("\\\n", " ").split())
    assert "EXPOSE 8000" in lines
    healthcheck = next(line for line in lines if line.startswith("HEALTHCHECK "))
    assert "--start-period=300s" in healthcheck.split() and "/health" in dockerfile
    assert json.loads(lines[-1].removeprefix("CMD ")) == [
        "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000",
    ]
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text())
    assert "hf_cache" in compose["volumes"]
    services = compose["services"]
    assert set(services) == {"redis", "api"}
    assert services["redis"]["image"] == "redis:7-alpine"
    assert services["redis"]["healthcheck"]["test"] == ["CMD", "redis-cli", "ping"]
    api = services["api"]
    assert api["build"] == "." and "8000:8000" in api["ports"] and ".env" in api["env_file"]
    assert api["environment"]["REDIS_URL"] == "redis://redis:6379/0"
    assert api["depends_on"]["redis"]["condition"] == "service_healthy"
    assert {
        "./data:/app/data", "./results:/app/results", f"hf_cache:{cache_dir}",
    } <= set(api["volumes"])


def test_gpu_compose_overlay() -> None:
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.gpu.yml").read_text())
    assert set(compose["services"]) == {"api"}
    api = compose["services"]["api"]
    assert api["build"]["context"] == "."
    assert api["build"]["args"]["TORCH_BACKEND"] == "${TORCH_BACKEND:-cu126}"
    assert api["environment"]["RERANKER_MODEL"] == "${RERANKER_MODEL:-auto}"
    assert api["deploy"]["resources"]["reservations"]["devices"] == [
        {"driver": "nvidia", "count": 1, "capabilities": ["gpu"]},
    ]


def test_dockerignore_excludes_local_inputs() -> None:
    rules = [
        line for line in (REPO_ROOT / ".dockerignore").read_text().splitlines()
        if line and not line.startswith("#")
    ]
    assert rules[0] == "**"
    assert {".env", ".env.*", ".venv", "data", "results"} <= {rule.rstrip("/") for rule in rules}
    assert {rule for rule in rules if rule.startswith("!")} == {
        "!pyproject.toml", "!src/**/*.py", "!eval/**/*.py",
    }
