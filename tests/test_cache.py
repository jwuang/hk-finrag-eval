"""Phase 5 cache and pipeline tests. All model responses travel over an in-memory transport."""

import json
import logging
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier
from time import perf_counter
from typing import Any
from unittest.mock import Mock, patch

import fakeredis
import httpx
import pytest
import redis
from openai import BadRequestError, OpenAI
from openai.types.chat import ChatCompletionMessageParam
from tqdm import tqdm

from src.config import Settings
from src.generation import pipeline as pipeline_module
from src.generation import python_sandbox
from src.generation.pipeline import FinRAGPipeline, PipelineTrace
from src.generation.semantic_cache import MetadataKey, SemanticCache
from src.retrieval.hybrid_retriever import HybridRetriever, QueryMetadata, extract_query_metadata
from src.retrieval.reranker import CrossEncoderReranker, FinancialQueryExpander
from src.retrieval.vector_store import V1_COLLECTION, V2_COLLECTION, VectorStore
from src.schemas import (
    Chunk,
    Citation,
    PipelineVersion,
    QueryResponse,
    RetrievalResult,
    TokenUsage,
    ToolCallTrace,
)
from src.utils.openai_client import OpenAIClient
from tests.test_phase0_core import OfflineAPI

pytest_plugins = ("tests.test_phase0_core",)

KEY: MetadataKey = ("v4", "Tencent Holdings", (2025,))
QUESTION = "What was Tencent's revenue in FY25?"
REF = {"doc_name": "Tencent-2025", "page_num": 7, "chunk_id": "tencent:7"}


@pytest.fixture
def db() -> Iterator[fakeredis.FakeRedis]:
    with closing(fakeredis.FakeRedis()) as fake:
        yield fake


@pytest.fixture
def cache(db: fakeredis.FakeRedis) -> SemanticCache:
    return SemanticCache(redis_client=db)


@pytest.fixture
def response() -> QueryResponse:
    return QueryResponse(
        answer="Growth was 20%.",
        numeric_value=20,
        unit="%",
        citations=[Citation(**REF)],
        tool_calls=[
            ToolCallTrace(
                name=python_sandbox.TOOL_NAME,
                arguments={"expression": "yoy_growth(120,100)", "description": "Revenue growth"},
                result=20,
            )
        ],
        latency_ms=4321,
        token_usage=TokenUsage(prompt_tokens=12, completion_tokens=4, estimated_cost_usd=0.03),
    )


@pytest.mark.parametrize("available", [False, True])
def test_probes_configured_redis_and_falls_back_with_warning(
    available: bool,
    settings: Settings,
    caplog: pytest.LogCaptureFixture,
    response: QueryResponse,
    db: fakeredis.FakeRedis,
) -> None:
    settings.redis_url = "redis://offline.invalid:6381/3"
    connection = Mock(wraps=db)
    if not available:
        connection.ping.side_effect = redis.ConnectionError("offline fixture")
    with (
        patch.object(redis.Redis, "from_url", return_value=connection) as connect,
        caplog.at_level(logging.WARNING),
        closing(SemanticCache(settings)) as cache,
    ):
        connect.assert_called_once()
        assert connect.call_args.args == (settings.redis_url,)
        assert connect.call_args.kwargs["socket_connect_timeout"] <= 1
        connection.ping.assert_called_once_with()
        assert cache.stats()["backend"] == ("redis" if available else "fakeredis")
        warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
        assert any("fakeredis" in msg and "Redis" in msg for msg in warnings) == (not available)
        cache.store(QUESTION, [1, 0], KEY, response)
        assert cache.lookup(QUESTION, [1, 0], KEY).cache_hit
    connection.close.assert_called_once_with()


def test_inclusive_cosine_threshold_round_trip_and_usage(
    cache: SemanticCache, response: QueryResponse
) -> None:
    cache.store(QUESTION, [3, 0], KEY, response)
    start = perf_counter()
    hit = cache.lookup("Revenue for the year?", [24, 7], KEY)  # cosine = 24 / 25
    elapsed = (perf_counter() - start) * 1000
    assert hit is not None and hit.cache_hit and 0 < hit.latency_ms <= elapsed
    assert hit.token_usage == TokenUsage(estimated_cost_usd=0.0)
    assert hit.model_dump(
        exclude={"cache_hit", "latency_ms", "token_usage"}
    ) == response.model_dump(exclude={"cache_hit", "latency_ms", "token_usage"})
    assert (
        not response.cache_hit
        and response.latency_ms == 4321
        and response.token_usage.total_tokens == 16
    )
    assert cache.lookup(QUESTION, [24, 8], KEY) is None
    assert cache.lookup("dimension mismatch", [1, 0, 0], KEY) is None
    assert cache.stats() == {"hits": 1, "misses": 2, "hit_rate": 1 / 3, "backend": "fakeredis"}


def test_lookup_returns_closest_vector_and_store_replaces_normalized_query(
    cache: SemanticCache,
    db: fakeredis.FakeRedis,
    response: QueryResponse,
) -> None:
    cache.store("FIRST", [1, 0], KEY, response.model_copy(update={"answer": "first"}))
    cache.store("Closer", [1, 0.1], KEY, response.model_copy(update={"answer": "closer"}))
    assert cache.lookup("first", [1, 0.09], KEY).answer == "closer"
    cache.store("  cLoser  ", [0, 1], KEY, response.model_copy(update={"answer": "replacement"}))
    assert cache.lookup("an alternative", [1, 0.09], KEY).answer == "first"
    with patch.object(
        db, "hvals", side_effect=AssertionError("exact replay scanned the partition")
    ):
        assert cache.lookup("closer", [0, 2], KEY).answer == "replacement"


def test_text_redis_client_and_configurable_threshold(response: QueryResponse) -> None:
    with closing(fakeredis.FakeRedis(decode_responses=True)) as db:
        cache = SemanticCache(redis_client=db, threshold=1.0)
        cache.store("利潤", [0, 2], KEY, response.model_copy(update={"answer": "利潤\n20%"}))
        assert cache.lookup("利潤", [0, 1], KEY).answer == "利潤\n20%"
        assert cache.lookup("profit", [0.01, 1], KEY) is None
        assert cache.lookup("profit", [0, 3], KEY).answer == "利潤\n20%"


def test_metadata_partitions_and_scoped_clear(
    cache: SemanticCache, db: fakeredis.FakeRedis, response: QueryResponse
) -> None:
    db.set("another-application", "keep")
    key = ("v4", "Tencent Holdings", (2024, 2025))
    cache.store(QUESTION, [1, 0], key, response)
    for different in (
        ("v3", key[1], key[2]),
        ("v4", "Meituan", key[2]),
        ("v4", None, key[2]),
        ("v4", key[1], (2025,)),
        ("v4", key[1], ()),
        ("v4", key[1], (2023, 2025)),
    ):
        assert cache.lookup(QUESTION, [1, 0], different) is None
    peer = SemanticCache(redis_client=db)
    assert peer.lookup(QUESTION, [2, 0], ("v4", key[1], (2025, 2024))).answer == response.answer
    assert (
        peer.stats()
        == cache.stats()
        == {"hits": 1, "misses": 6, "hit_rate": 1 / 7, "backend": "fakeredis"}
    )
    peer.clear()
    assert cache.stats() == {"hits": 0, "misses": 0, "hit_rate": 0, "backend": "fakeredis"}
    assert cache.lookup(QUESTION, [1, 0], key) is None
    peer.close()
    assert db.get("another-application") == b"keep"


def test_shared_concurrent_stores_and_counters(
    cache: SemanticCache, db: fakeredis.FakeRedis, response: QueryResponse
) -> None:
    peer = SemanticCache(redis_client=db)

    def put_and_read(i: int) -> None:
        vector = [float(i == j) for j in range(16)]
        cache.store(str(i), vector, KEY, response.model_copy(update={"answer": str(i)}))
        assert peer.lookup(str(i), vector, KEY).answer == str(i)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(put_and_read, range(16)))
    assert cache.stats()["hits"] == peer.stats()["hits"] == 16


@pytest.mark.parametrize("vector", [[], [0, 0], [float("nan")], [float("inf")]])
def test_undefined_cosine(
    cache: SemanticCache, vector: list[float], response: QueryResponse
) -> None:
    with pytest.raises(ValueError, match="embedding"):
        cache.store(QUESTION, vector, KEY, response)
    with pytest.raises(ValueError, match="embedding"):
        cache.lookup(QUESTION, vector, KEY)


def test_ttl_seconds_sets_partition_expiry(db: fakeredis.FakeRedis, response: QueryResponse) -> None:
    with pytest.raises(ValueError, match="ttl_seconds"):
        SemanticCache(redis_client=db, ttl_seconds=0)
    with patch.object(db, "expire", wraps=db.expire) as expire:
        cache = SemanticCache(redis_client=db, ttl_seconds=60)
        cache.store(QUESTION, [1, 0], KEY, response)
        expire.assert_called_once()
        assert expire.call_args.args[1] == 60
        assert cache.lookup(QUESTION, [1, 0], KEY).cache_hit


def test_runtime_redis_errors_degrade_gracefully(
    response: QueryResponse, caplog: pytest.LogCaptureFixture
) -> None:
    broken = Mock(spec=redis.Redis)
    broken.hset.side_effect = redis.ConnectionError("lost redis")
    broken.hget.side_effect = redis.ConnectionError("lost redis")
    broken.hmget.side_effect = redis.ConnectionError("lost redis")
    broken.scan_iter.side_effect = redis.ConnectionError("lost redis")
    cache = SemanticCache(redis_client=broken)
    assert cache.backend == "redis"
    with caplog.at_level(logging.WARNING):
        cache.store(QUESTION, [1, 0], KEY, response)
        assert cache.lookup(QUESTION, [1, 0], KEY) is None
        assert cache.stats() == {"hits": 0, "misses": 0, "hit_rate": 0.0, "backend": "redis"}
        cache.clear()
    assert len(caplog.records) == 4


class RetrievalFakes:
    def __init__(self) -> None:
        self.hits = [
            RetrievalResult(
                chunk=Chunk(
                    doc_name=REF["doc_name"],
                    page_num=n,
                    chunk_id=f"tencent:{n}",
                    company=KEY[1],
                    fiscal_year=2025,
                    chunk_type="table",
                    text="HKD million\n| Metric | FY25 | FY24 |\n| Revenue | 120 | 100 |",
                ),
                score=0.03,
                rank=i,
            )
            for i, n in enumerate(range(7, 29), 1)
        ]
        self.score = 0.15
        self.store = Mock(spec=VectorStore)
        self.store.search.side_effect = lambda name, *, query_vector, top_k: self.hits[:top_k]
        self.hybrid = Mock(spec=HybridRetriever)
        self.hybrid.store = self.store
        self.hybrid.route_query.side_effect = lambda q: extract_query_metadata(
            q, ["Tencent Holdings", "Meituan"]
        )
        # The effective filter deliberately falls back to the full corpus.
        self.hybrid.retrieve_with_meta.side_effect = lambda q, *, query_vector, metadata, top_k: (
            self.hits[:top_k],
            QueryMetadata(),
        )
        self.reranker = Mock(spec=CrossEncoderReranker)
        self.reranker.top_n = 20
        self.reranker.rerank.side_effect = lambda q, pool, *, top_k: [
            h.model_copy(update={"rank": i, "score": self.score})
            for i, h in enumerate(pool[:top_k], 1)
        ]


@pytest.fixture
def retrieval() -> RetrievalFakes:
    return RetrievalFakes()


@pytest.fixture
def pipeline(
    client: OpenAIClient, retrieval: RetrievalFakes, cache: SemanticCache
) -> Iterator[FinRAGPipeline]:
    with FinRAGPipeline(
        openai_client=client,
        vector_store=retrieval.store,
        hybrid_retriever=retrieval.hybrid,
        reranker=retrieval.reranker,
        semantic_cache=cache,
    ) as instance:
        yield instance


def answer_json(**overrides: Any) -> str:
    return json.dumps(
        {
            "answer": "Revenue was HK$120 million.",
            "numeric_value": 120,
            "unit": "HKD million",
            "citations": [REF],
            "abstained": False,
            **overrides,
        }
    )


def finish(body: dict[str, Any], content: str) -> httpx.Response:
    return OfflineAPI.completion(body, {"role": "assistant", "content": content}, "stop")


def tool_turn(body: dict[str, Any], calls: list[tuple[str, str]]) -> httpx.Response:
    return OfflineAPI.completion(
        body,
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "type": "function",
                    "id": call_id,
                    "function": {
                        "name": python_sandbox.TOOL_NAME,
                        "arguments": json.dumps(
                            {"expression": expr, "description": "Revenue, HKD million"}
                        ),
                    },
                }
                for call_id, expr in calls
            ],
        },
        "tool_calls",
    )


@pytest.mark.parametrize("version", [PipelineVersion.V1, "v2", PipelineVersion.V3, "v4"])
def test_all_four_ablations(
    version: PipelineVersion | str,
    pipeline: FinRAGPipeline,
    retrieval: RetrievalFakes,
    client: OpenAIClient,
    api: OfflineAPI,
    cache: SemanticCache,
) -> None:
    def generate(path: str, body: dict[str, Any]) -> httpx.Response | None:
        if path == "embeddings":
            return None
        system = body["messages"][0]["content"]
        assert body["model"] == client.settings.openai_gen_model and body["temperature"] == 0.0
        if version == "v1":
            assert all(
                s not in system.lower()
                for s in ("cite", "citation", "abstain", "table", "calculator")
            )
        else:
            assert "Markdown" in system and "[doc_name, p. page_num]" in system
        if version == "v4":
            assert body["response_format"]["json_schema"]["strict"]
            assert body["tools"] == [python_sandbox.CALCULATE_FINANCIAL_METRIC_TOOL]
            return finish(body, answer_json())
        assert "tools" not in body
        text = "Revenue was HK$120 million."
        return finish(
            body, text if version == "v1" else text + " [Tencent-2025, p. 7] [Invented, p. 91]"
        )

    api.override = generate
    trace = pipeline.run_with_trace(QUESTION, version=version)
    r = trace.response
    assert (
        isinstance(trace, PipelineTrace)
        and QueryResponse.model_validate_json(r.model_dump_json()) == r
    )
    assert r.version == version and not r.abstained and not r.cache_hit and r.latency_ms > 0
    assert (r.numeric_value, r.unit, r.tool_calls) == (120, "HKD million", [])
    assert r.citations[0] == Citation(**REF) and "Invented" not in r.answer
    assert len(trace.retrieved_chunks) == 5
    assert trace.top_rerank_score == (0.15 if version in ("v3", "v4") else None)
    assert trace.routed_metadata == (None if version == "v1" else QueryMetadata(KEY[1], KEY[2]))
    assert [path for path, _ in api.requests] == ["embeddings", "chat/completions"]
    assert (
        r.token_usage.prompt_tokens == len(QUESTION) + 10 and r.token_usage.completion_tokens == 4
    )
    assert r.token_usage.total_tokens == len(QUESTION) + 14
    assert r.token_usage.estimated_cost_usd == pytest.approx((len(QUESTION) * 0.02 + 52) / 1e6)
    vector = [len(QUESTION), ord(QUESTION[0])]
    if version == "v1":
        retrieval.store.search.assert_called_once_with(V1_COLLECTION, query_vector=vector, top_k=5)
        retrieval.hybrid.retrieve_with_meta.assert_not_called()
    else:
        retrieval.hybrid.retrieve_with_meta.assert_called_once_with(
            QUESTION,
            query_vector=vector,
            metadata=trace.routed_metadata,
            top_k=5 if version == "v2" else 20,
        )
    if version in ("v3", "v4"):
        args = retrieval.reranker.rerank.call_args
        assert args.args[0] == QUESTION and len(args.args[1]) == 20 and args.kwargs["top_k"] == 5
    else:
        retrieval.reranker.rerank.assert_not_called()
    assert cache.stats()["misses"] == int(version == "v4")


def test_calculator_recovery_multi_call_turns_and_grounded_sources(
    pipeline: FinRAGPipeline,
    client: OpenAIClient,
    api: OfflineAPI,
) -> None:
    question = "What was Tencent's YoY revenue growth in FY25?"

    def generate(path: str, body: dict[str, Any]) -> httpx.Response | None:
        if path == "embeddings":
            assert body["input"] == [question]
            return None
        assert body["model"] == client.settings.openai_gen_model and body["temperature"] == 0.0
        assert body["tools"] == [python_sandbox.CALCULATE_FINANCIAL_METRIC_TOOL]
        assert body["response_format"]["json_schema"]["strict"] is True
        messages = body["messages"]
        assert "Never do mental arithmetic" in messages[0]["content"]
        outputs = [m for m in messages if m["role"] == "tool"]
        if not outputs:
            return tool_turn(body, [("bad", "120/0"), ("sum", "sum([100,20])")])
        assert [(c["id"], c["type"]) for c in messages[2]["tool_calls"]] == [
            ("bad", "function"),
            ("sum", "function"),
        ]
        assert outputs[0]["tool_call_id"] == "bad" and json.loads(outputs[0]["content"])["error"]
        assert (
            outputs[1]["tool_call_id"] == "sum"
            and json.loads(outputs[1]["content"])["result"] == 120
        )
        if len(outputs) == 2:
            return tool_turn(body, [("growth", "yoy_growth(120,100)")])
        assert (
            outputs[2]["tool_call_id"] == "growth"
            and json.loads(outputs[2]["content"])["result"] == 20
        )
        return finish(
            body,
            answer_json(
                answer="Revenue grew 20%. [Unknown, p. 1]",
                numeric_value=20,
                unit="%",
                citations=[REF, REF, {**REF, "page_num": 8}, {**REF, "chunk_id": "unseen"}],
            ),
        )

    api.override = generate
    with patch.object(
        python_sandbox, "execute_calculate_tool", wraps=python_sandbox.execute_calculate_tool
    ) as execute:
        r = pipeline.query(question)
    assert execute.call_count == 3
    assert r.answer == "Revenue grew 20%. [Tencent-2025, p. 7]" and r.citations == [Citation(**REF)]
    assert r.numeric_value == 20 and r.unit == "%" and not r.abstained
    assert [(t.result, bool(t.error)) for t in r.tool_calls] == [
        (None, True),
        (120, False),
        (20, False),
    ]
    assert (
        r.token_usage.prompt_tokens == len(question) + 30 and r.token_usage.completion_tokens == 12
    )
    assert r.token_usage.total_tokens == len(question) + 42
    assert r.token_usage.estimated_cost_usd == pytest.approx((len(question) * 0.02 + 3 * 52) / 1e6)


def test_four_tool_rounds_then_structured_synthesis(
    pipeline: FinRAGPipeline, api: OfflineAPI
) -> None:
    def generate(path: str, body: dict[str, Any]) -> httpx.Response | None:
        if path == "embeddings":
            return None
        count = sum(m["role"] == "tool" for m in body["messages"])
        assert body["response_format"]["type"] == "json_schema"
        if count < 4:
            assert body["tools"]
            return tool_turn(body, [(f"calc-{count}", "sum([100,20])")])
        assert "tools" not in body and count == 4
        return finish(body, answer_json())

    api.override = generate
    response = pipeline.query(QUESTION, use_cache=False)
    assert len(response.tool_calls) == 4 and all(t.result == 120 for t in response.tool_calls)
    assert response.token_usage.total_tokens == len(QUESTION) + 5 * 14


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (
            400,
            (
                "Function tools with reasoning_effort are not supported for gpt-6.2-sol in "
                "/v1/chat/completions. To use function tools, use /v1/responses or set "
                "reasoning_effort to 'none'."
            ),
        ),
        (422, "Set reasoning_effort to 'none' when tools are enabled."),
    ],
)
def test_tool_reasoning_fallback_is_scoped_and_replays_from_sqlite(
    status: int, message: str, client: OpenAIClient, api: OfflineAPI, sdk: OpenAI, tmp_path: Path
) -> None:
    model = "gpt-6.2-sol"
    messages: list[ChatCompletionMessageParam] = [{"role": "user", "content": QUESTION}]
    tools = [python_sandbox.CALCULATE_FINANCIAL_METRIC_TOOL]

    def reject(path: str, body: dict[str, Any]) -> httpx.Response | None:
        assert path == "chat/completions"
        if body["model"] == model and body.get("tools") and body.get("reasoning_effort") != "none":
            return httpx.Response(status, json={"error": {"message": message}})
        return None

    api.override = reject
    first = client.chat_completion(messages, model=model, tools=tools)
    assert first.finish_reason == "tool_calls" and not first.cache_hit
    original, retry = [body for _, body in api.requests]
    assert "reasoning_effort" not in original and retry == {**original, "reasoning_effort": "none"}
    assert not client.chat_completion(messages, model=model, tools=tools, max_tokens=80).cache_hit
    assert len(api.requests) == 3 and api.requests[-1][1] == {**retry, "max_tokens": 80}

    with OpenAIClient(client.settings, client=sdk, cache_path=tmp_path / "cache.db") as reopened:
        for limit in (None, 80):
            replay = reopened.chat_completion(messages, model=model, tools=tools, max_tokens=limit)
            assert replay.cache_hit and replay.message == first.message and replay.total_tokens == 0
    assert len(api.requests) == 3
    client.chat_completion(messages, model=model)
    client.chat_completion(messages, model="other-model", tools=tools)
    assert all("reasoning_effort" not in body for _, body in api.requests[3:])
    explicit = client.chat_completion(messages, model=model, reasoning_effort="low")
    assert not explicit.cache_hit and api.requests[-1][1]["reasoning_effort"] == "low"


@pytest.mark.parametrize("has_tools", [False, True])
def test_reasoning_rejection_stops_after_applicable_retry(
    has_tools: bool, client: OpenAIClient, api: OfflineAPI
) -> None:
    def reject(path: str, body: dict[str, Any]) -> httpx.Response:
        assert len(api.requests) <= (2 if has_tools else 1)
        return httpx.Response(
            400,
            json={"error": {"message": "Function tools with reasoning_effort are not supported"}},
        )

    api.override = reject
    with pytest.raises(BadRequestError):
        client.chat_completion(
            [{"role": "user", "content": QUESTION}],
            tools=[python_sandbox.CALCULATE_FINANCIAL_METRIC_TOOL] if has_tools else None,
        )
    efforts = [body.get("reasoning_effort") for _, body in api.requests]
    assert efforts == ([None, "none"] if has_tools else [None])


@pytest.mark.parametrize("empty", [False, True])
def test_stage_a_skips_generation_after_reranking_expanded_queries(
    empty: bool,
    pipeline: FinRAGPipeline,
    retrieval: RetrievalFakes,
    api: OfflineAPI,
) -> None:
    question = "Compare Tencent revenue in FY24 and FY25."

    def expand(path: str, body: dict[str, Any]) -> httpx.Response | None:
        if path == "embeddings":
            return None
        assert body["response_format"]["json_schema"]["name"] == "SearchQueries"
        return finish(body, '{"sub_queries":["Tencent revenue FY24"]}')

    api.override = expand
    if empty:
        retrieval.hits.clear()
    retrieval.score = 0.049
    trace = pipeline.run_with_trace(question)
    r = trace.response
    assert (
        r.abstained
        and r.numeric_value is r.unit is None
        and r.citations == []
        and r.tool_calls == []
    )
    assert "evidence" in r.answer and not any(ch.isdigit() for ch in r.answer)
    assert trace.top_rerank_score == (None if empty else 0.049)
    assert [path for path, _ in api.requests] == ["embeddings", "chat/completions"]
    assert r.token_usage.total_tokens == len(question) + 14
    warm = pipeline.query(question)
    assert warm.abstained and warm.cache_hit and len(api.requests) == 2
    retrieval.reranker.rerank.assert_called_once()


@pytest.mark.parametrize("invented_amount", [False, True])
def test_stage_b_grounded_refusal(
    invented_amount: bool,
    pipeline: FinRAGPipeline,
    api: OfflineAPI,
) -> None:
    explanation = "The filings do not disclose revenue for that subsidiary."

    def generate(path: str, body: dict[str, Any]) -> httpx.Response | None:
        if path == "embeddings":
            return None
        system = body["messages"][0]["content"].lower()
        assert all(
            word in system for word in ("company", "quarter", "undisclosed metric", "subsidiary")
        )
        return finish(
            body,
            answer_json(
                answer=explanation + (" It might be $98 million." if invented_amount else ""),
                numeric_value=98,
                unit="USD million",
                abstained=True,
            ),
        )

    api.override = generate
    r = pipeline.query("What was Tencent's undisclosed satellite subsidiary revenue in FY25?")
    assert r.abstained and r.numeric_value is r.unit is None and not r.citations
    if invented_amount:
        assert "98" not in r.answer
    else:
        assert r.answer == explanation
    assert [path for path, _ in api.requests] == ["embeddings", "chat/completions"]


def test_unverifiable_citation_cannot_support_a_quant_answer(
    pipeline: FinRAGPipeline, api: OfflineAPI
) -> None:
    api.override = lambda path, body: (
        finish(body, answer_json(citations=[{**REF, "chunk_id": "different-chunk"}]))
        if path == "chat/completions"
        else None
    )
    response = pipeline.query(QUESTION)
    assert response.abstained and response.numeric_value is response.unit is None
    assert "verify" in response.answer and "120" not in response.answer and response.citations == []


@pytest.mark.parametrize("version, score", [("v1", 0), ("v2", 0), ("v3", 0), ("v4", 0.05)])
def test_only_v4_scores_strictly_below_cutoff_trigger_the_guard(
    version: str, score: float, pipeline: FinRAGPipeline, retrieval: RetrievalFakes, api: OfflineAPI
) -> None:
    retrieval.score = score
    if version != "v4":
        retrieval.hits.clear()
    api.override = lambda path, body: (
        finish(body, answer_json() if version == "v4" else "The answer is unavailable.")
        if path == "chat/completions"
        else None
    )
    response = pipeline.query(QUESTION, version=version, use_cache=False)
    assert not response.abstained
    assert [path for path, _ in api.requests] == ["embeddings", "chat/completions"]


def test_warm_cache_short_circuits_and_no_cache_bypasses_both_operations(
    pipeline: FinRAGPipeline,
    api: OfflineAPI,
    client: OpenAIClient,
    retrieval: RetrievalFakes,
    cache: SemanticCache,
) -> None:
    api.override = lambda path, body: (
        finish(body, answer_json()) if path == "chat/completions" else None
    )
    with patch.object(client, "chat_completion", wraps=client.chat_completion) as chat:
        cold = pipeline.run_with_trace(QUESTION)
        warm = pipeline.run_with_trace(QUESTION)
        assert chat.call_count == 1 and retrieval.reranker.rerank.call_count == 1
        assert not cold.response.cache_hit and warm.response.cache_hit
        assert (
            warm.response.answer == cold.response.answer
            and warm.response.token_usage == TokenUsage(estimated_cost_usd=0)
        )
        assert (
            warm.retrieved_chunks == []
            and warm.top_rerank_score is None
            and warm.routed_metadata == cold.routed_metadata
        )
        before = cache.stats()
        with (
            patch.object(cache, "lookup", side_effect=AssertionError),
            patch.object(cache, "store", side_effect=AssertionError),
        ):
            bypass = pipeline.query(QUESTION, use_cache=False)
        assert (
            not bypass.cache_hit
            and chat.call_count == 2
            and retrieval.reranker.rerank.call_count == 2
        )
        assert (
            before
            == cache.stats()
            == {"hits": 1, "misses": 1, "hit_rate": 0.5, "backend": "fakeredis"}
        )


def test_pipeline_partitions_on_requested_route_even_after_retrieval_fallback(
    pipeline: FinRAGPipeline,
    api: OfflineAPI,
    cache: SemanticCache,
) -> None:
    def generate(path: str, body: dict[str, Any]) -> httpx.Response | None:
        if path == "embeddings":
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "data": [{"index": 0, "embedding": [1, 0], "object": "embedding"}],
                    "object": "list",
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                },
            )
        return finish(body, answer_json())

    api.override = generate
    for q in (QUESTION, QUESTION.replace("Tencent", "Meituan"), QUESTION.replace("FY25", "FY24")):
        assert not pipeline.query(q).cache_hit
    assert pipeline.query("Tencent sales in fiscal year 2025?").cache_hit
    assert (cache.stats()["hits"], cache.stats()["misses"]) == (1, 3)


@pytest.mark.parametrize("version", ["v3", "v4"])
def test_rewrites_fuse_evidence_and_account_for_every_call(
    version: str,
    pipeline: FinRAGPipeline,
    retrieval: RetrievalFakes,
    api: OfflineAPI,
) -> None:
    question = "Compare Tencent FCF in FY24 and FY25."
    rewritten_hit = retrieval.hits[20]
    retrieval.hybrid.retrieve_with_meta.side_effect = [
        (retrieval.hits[:20], QueryMetadata()),
        ([rewritten_hit], QueryMetadata()),
        ([rewritten_hit, retrieval.hits[21]], QueryMetadata()),
    ]

    def generate(path: str, body: dict[str, Any]) -> httpx.Response | None:
        if path == "embeddings":
            assert body["input"] == [question]
            return None
        if body.get("response_format", {}).get("json_schema", {}).get("name") == "SearchQueries":
            return finish(
                body, json.dumps({"sub_queries": ["cash receipts FY24", "cash spending FY25"]})
            )
        return finish(
            body, answer_json() if version == "v4" else "HK$120 million. [Tencent-2025, p. 7]"
        )

    api.override = generate
    trace = pipeline.run_with_trace(question, version=version, use_cache=False)
    assert len(trace.retrieved_chunks) == 5 and trace.top_rerank_score == 0.15
    retrieval.reranker.rerank.assert_called_once()
    args, kwargs = retrieval.reranker.rerank.call_args
    original, pool = args
    assert original == question and len(pool) == 20 and kwargs == {"top_k": 5}
    assert pool[0].chunk == rewritten_hit.chunk
    calls = retrieval.hybrid.retrieve_with_meta.call_args_list
    assert [call.args[0] for call in calls] == [
        question + " (free cash flow)",
        "cash receipts FY24",
        "cash spending FY25",
    ]
    assert [call.kwargs["metadata"].fiscal_years for call in calls] == [
        (2024, 2025),
        (2024,),
        (2025,),
    ]
    assert all(
        call.kwargs["metadata"].company == KEY[1] and call.kwargs["top_k"] == 20 for call in calls
    )
    assert all(call.kwargs["query_vector"] is calls[0].kwargs["query_vector"] for call in calls)
    assert [path for path, _ in api.requests] == [
        "embeddings",
        "chat/completions",
        "chat/completions",
    ]
    assert trace.response.token_usage.total_tokens == len(question) + 28
    assert trace.response.token_usage.estimated_cost_usd == pytest.approx(
        (len(question) * 0.02 + 104) / 1e6
    )


def test_concurrent_requests_keep_separate_expansion_usage_and_settings(
    client: OpenAIClient,
    retrieval: RetrievalFakes,
    api: OfflineAPI,
) -> None:
    rendezvous = Barrier(2)

    def generate(path: str, body: dict[str, Any]) -> httpx.Response | None:
        if path == "embeddings":
            return None
        if body.get("response_format"):
            rendezvous.wait(timeout=5)
            return finish(body, '{"sub_queries":[]}')
        return finish(body, "HK$120 million.")

    api.override = generate
    expander = FinancialQueryExpander(client, use_llm_expansion=False)
    with FinRAGPipeline(
        openai_client=client,
        hybrid_retriever=retrieval.hybrid,
        reranker=retrieval.reranker,
        query_expander=expander,
    ) as instance:
        questions = [
            "Compare Tencent revenue for FY24 and FY25.",
            "Compare Tencent profit for FY24 and FY25.",
        ]
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(instance.run_with_trace, q, version="v3", use_llm_expansion=True)
                for q in questions
            ]
            totals = [f.result(timeout=10).response.token_usage.total_tokens for f in futures]
        assert totals == [len(q) + 28 for q in questions]
        assert expander.client is client and not expander.use_llm_expansion
        assert (
            instance.run_with_trace(
                questions[0], version="v3", use_llm_expansion=False
            ).response.token_usage.total_tokens
            == 0
        )


def test_lazy_qdrant_ownership_and_cli(
    client: OpenAIClient,
    retrieval: RetrievalFakes,
    api: OfflineAPI,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "qdrant"
    chunks = [h.chunk for h in retrieval.hits[:5]]
    # Later parser tests fork workers in this process.
    monkeypatch.setattr(tqdm, "monitor_interval", 0)
    with VectorStore(path, client) as store:
        for name in (V1_COLLECTION, V2_COLLECTION):
            store.index_chunks(name, chunks)
    factory = Mock(side_effect=lambda client: VectorStore(path, client))
    monkeypatch.setattr(pipeline_module, "VectorStore", factory)
    monkeypatch.setattr(
        pipeline_module, "HybridRetriever", lambda store: HybridRetriever(store, chunks)
    )
    api.override = lambda path, body: (
        finish(body, answer_json() if body.get("tools") else "HK$120 million.")
        if path == "chat/completions"
        else None
    )
    with FinRAGPipeline(openai_client=client, reranker=retrieval.reranker) as owned:
        factory.assert_not_called()
        owned.query(QUESTION, version="v1")
        owned.query(QUESTION, version="v2")
        factory.assert_called_once_with(client=client)
    owned.close()
    with pytest.raises(RuntimeError, match="closed"):
        owned.query(QUESTION)
    with VectorStore(path, client) as shared:
        real_hybrid = HybridRetriever(shared, chunks)
        # Either consumer can borrow the hybrid's existing Qdrant handle for its v1 route.
        with FinRAGPipeline(openai_client=client, hybrid_retriever=real_hybrid) as borrowed:
            assert borrowed.query(QUESTION, version="v1").numeric_value == 120
        assert shared.collection_count(V2_COLLECTION) == 5
        monkeypatch.setattr(
            pipeline_module,
            "FinRAGPipeline",
            lambda: FinRAGPipeline(
                openai_client=client, hybrid_retriever=real_hybrid, reranker=retrieval.reranker
            ),
        )
        pipeline_module.main(["--version", "v4", "--question", QUESTION, "--no-cache"])
        out = capsys.readouterr()
        assert QueryResponse.model_validate_json(out.out).citations == [Citation(**REF)]
        assert "\n  " in out.out and "citations=1 tool_calls=0 abstained=False" in out.err
    factory.assert_called_once()


def test_cli_repeated_questions_share_a_pipeline(
    pipeline: FinRAGPipeline,
    response: QueryResponse,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    factory = Mock(return_value=pipeline)
    monkeypatch.setattr(pipeline_module, "FinRAGPipeline", factory)
    questions = [QUESTION, "What was Tencent's operating margin?"]
    answers = [response.model_copy(update={"answer": q}) for q in questions]
    with patch.object(pipeline, "query", side_effect=answers) as query:
        pipeline_module.main(
            [
                "--version",
                "v4",
                "--no-cache",
                "--question",
                questions[0],
                "--question",
                questions[1],
            ]
        )
    factory.assert_called_once_with()
    assert [c.args for c in query.call_args_list] == [(q,) for q in questions]
    assert all(c.kwargs == {"version": "v4", "use_cache": False} for c in query.call_args_list)
    out = capsys.readouterr()
    assert json.loads(out.out) == [r.model_dump(mode="json") for r in answers]
    assert out.err.count("abstained=False") == len(questions)


def test_record_miss_false_and_contended_v4_miss_counts_once(
    db: fakeredis.FakeRedis,
    retrieval: RetrievalFakes,
    api: OfflineAPI,
    client: OpenAIClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = SemanticCache(redis_client=db)
    assert cache.lookup(QUESTION, [1, 0], KEY, record_miss=False) is None
    assert cache.stats()["misses"] == 0

    api.override = lambda path, body: (
        finish(body, answer_json()) if path == "chat/completions" else None
    )
    entered, second_missed, release = Barrier(2), Barrier(2), Barrier(2)
    orig_retrieve = retrieval.hybrid.retrieve_with_meta.side_effect
    orig_lookup = cache.lookup

    def observe_lookup(*args, **kwargs):
        res = orig_lookup(*args, **kwargs)
        if args[0] != QUESTION and kwargs.get("record_miss", True):
            second_missed.wait(timeout=5)
        return res

    def slow_retrieve(*args, **kwargs):
        if not second_missed.broken and args[0] == QUESTION:
            entered.wait(timeout=5)
            release.wait(timeout=5)
        return orig_retrieve(*args, **kwargs)

    monkeypatch.setattr(cache, "lookup", observe_lookup)
    retrieval.hybrid.retrieve_with_meta.side_effect = slow_retrieve
    with FinRAGPipeline(
        openai_client=client,
        hybrid_retriever=retrieval.hybrid,
        reranker=retrieval.reranker,
        semantic_cache=cache,
    ) as pipeline, ThreadPoolExecutor(2) as pool:
        first = pool.submit(pipeline.run_with_trace, QUESTION)
        entered.wait(timeout=5)
        second = pool.submit(pipeline.run_with_trace, "Different question about revenue?")
        second_missed.wait(timeout=5)
        release.wait(timeout=5)
        assert not first.result(timeout=5).response.cache_hit
        assert not second.result(timeout=5).response.cache_hit
    assert cache.stats() == {"hits": 0, "misses": 2, "hit_rate": 0.0, "backend": "fakeredis"}
