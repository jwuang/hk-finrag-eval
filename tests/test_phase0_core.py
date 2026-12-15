"""Phase 0 contracts exercised through the real SDK with an in-memory HTTP transport."""

import ast
import json
import sqlite3
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date
from decimal import Decimal
from pathlib import Path
from threading import Event, Lock
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from openai import BadRequestError, OpenAI
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam, ChatCompletionToolParam
from openai.types.shared_params import ResponseFormatJSONSchema
from pydantic import BaseModel, Field, ValidationError

from scripts import check_env
from src.config import REPO_ROOT, Settings, get_settings, reload_settings
from src.schemas import (
    Chunk,
    Citation,
    EvalSample,
    FailureCategory,
    LLMJudgeOutput,
    PipelineVersion,
    QueryResponse,
    QuestionCategory,
    RetrievalResult,
    TokenUsage,
    ToolCallTrace,
)
from src.utils.device import detect_device, resolve_reranker_model
from src.utils.openai_client import OpenAIClient

MESSAGES: list[ChatCompletionMessageParam] = [{"role": "user", "content": "Report the amount."}]


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[Settings]:
    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)
        monkeypatch.delenv(field, raising=False)
    monkeypatch.setattr(Settings, "model_config", {**Settings.model_config, "env_file": None})
    get_settings.cache_clear()
    yield get_settings()
    get_settings.cache_clear()


class OfflineAPI:
    """No network sockets. The SDK still encodes requests and parses real response shapes."""

    def __init__(self, settings: Settings) -> None:
        self.models = [
            settings.openai_gen_model,
            settings.openai_judge_model,
            settings.openai_embed_model,
        ]
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.lock = Lock()
        self.override: Callable[[str, dict[str, Any]], httpx.Response | None] | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/v1/")
        body = json.loads(request.content) if request.content else {}
        with self.lock:
            self.requests.append((path, body))
        if self.override is not None:
            replacement = self.override(path, body)
            if replacement is not None:
                return replacement
        if path == "models":
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {"id": model, "object": "model", "created": 0, "owned_by": "test"}
                        for model in self.models
                    ],
                },
            )
        if path == "embeddings":
            batch = body["input"]
            tokens = sum(len(text) for text in batch)
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "model": body["model"],
                    "data": [
                        {"object": "embedding", "index": i, "embedding": [len(text), ord(text[0])]}
                        for i, text in reversed(list(enumerate(batch)))
                    ],
                    "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
                },
            )
        assert path == "chat/completions"
        message: dict[str, Any] = {"role": "assistant", "content": "OK"}
        finish = "stop"
        if body.get("response_format", {}).get("type") == "json_schema":
            message["content"] = json.dumps({"value": "12.50", "as_of": "2024-12-31"})
        if body.get("tools"):
            finish = "tool_calls"
            message.update(
                content=None,
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "calculate", "arguments": "{}"},
                    }
                ],
            )
        return self.completion(body, message, finish)

    @staticmethod
    def completion(body: dict[str, Any], message: dict[str, Any], finish: str) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [{"index": 0, "finish_reason": finish, "message": message}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
            },
        )


@pytest.fixture
def api(settings: Settings) -> OfflineAPI:
    return OfflineAPI(settings)


@pytest.fixture
def sdk(api: OfflineAPI) -> Iterator[OpenAI]:
    with OpenAI(
        api_key="offline-test",
        base_url="https://offline.invalid/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(api), trust_env=False),
    ) as client:
        yield client


@pytest.fixture
def client(settings: Settings, sdk: OpenAI, tmp_path: Path) -> Iterator[OpenAIClient]:
    with OpenAIClient(
        settings,
        client=sdk,
        cache_path=tmp_path / "cache.db",
        prices_per_million={
            settings.openai_gen_model: (2.0, 8.0),
            settings.openai_judge_model: (3.0, 9.0),
        },
    ) as cached:
        yield cached


def test_settings_dotenv_precedence_reload_and_paths(
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file = tmp_path / "fixture.env"
    file.write_text(
        "OPENAI_API_KEY=fake-key\nOPENAI_BASE_URL=\nOPENAI_GEN_MODEL=file-model\n"
        "UNRELATED_SETTING=unused\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Settings, "model_config", {**Settings.model_config, "env_file": file})
    loaded = Settings()
    assert loaded.openai_api_key and loaded.openai_api_key.get_secret_value() == "fake-key"
    assert "fake-key" not in repr(loaded)
    assert loaded.openai_base_url is None
    assert loaded.openai_gen_model == "file-model"
    assert (settings.openai_gen_model, settings.openai_judge_model) == ("gpt-6-luna", "gpt-6.2-sol")
    assert settings.openai_embed_model == "text-embedding-3-small"
    assert [
        p.relative_to(REPO_ROOT).as_posix()
        for p in (
            loaded.openai_cache_path,
            loaded.raw_pdfs_dir,
            loaded.parsed_dir,
            loaded.qdrant_db_dir,
            loaded.benchmarks_dir,
            loaded.results_dir,
        )
    ] == [
        "data/cache/openai_cache.db",
        "data/raw_pdfs",
        "data/parsed",
        "data/qdrant_db",
        "data/benchmarks",
        "results",
    ]
    monkeypatch.setenv("OPENAI_GEN_MODEL", "environment-model")
    monkeypatch.setenv("OPENAI_BASE_URL", "  ")
    assert Settings().openai_gen_model == "environment-model"
    assert get_settings() is settings
    assert reload_settings().openai_gen_model == "environment-model"
    assert get_settings().openai_base_url is None
    monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.invalid/v1")
    assert reload_settings().openai_base_url == "https://proxy.invalid/v1"


def test_schema_round_trips_and_validation() -> None:
    sample = EvalSample(
        id="example-1",
        source="hkex",
        category=QuestionCategory.NUMERICAL_REASONING,
        doc_name="filing",
        company="Example",
        fiscal_year=2024,
        question="What was Example's 2024 margin?",
        gold_answer="25%",
        gold_numeric=25,
        unit="%",
        formula_expression="50/200*100",
        evidence_pages=[4],
        evidence_text="Profit 50, revenue 200",
    )
    assert EvalSample.model_validate_json(sample.model_dump_json()) == sample
    with pytest.raises(ValidationError):
        EvalSample.model_validate({**sample.model_dump(), "evidence_pages": [0]})
    with pytest.raises(ValidationError):
        EvalSample.model_validate({**sample.model_dump(), "category": "unknown"})
    chunk = Chunk(
        chunk_id="c4",
        doc_name="filing",
        company="Example",
        fiscal_year=2024,
        page_num=4,
        chunk_type="table",
        text=sample.evidence_text,
    )
    hit = RetrievalResult(chunk=chunk, rank=1, score=0.9)
    answer = QueryResponse(
        answer="25%",
        numeric_value=25,
        unit="%",
        version=PipelineVersion.V4,
        citations=[Citation(doc_name=hit.chunk.doc_name, page_num=hit.chunk.page_num)],
        tool_calls=[
            ToolCallTrace(name="calculate", arguments={"expression": "50/200*100"}, result=25)
        ],
        latency_ms=2.5,
        token_usage=TokenUsage(prompt_tokens=5, completion_tokens=3),
    )
    assert QueryResponse.model_validate_json(answer.model_dump_json()) == answer
    assert answer.token_usage.total_tokens == 8
    judge = LLMJudgeOutput(
        faithfulness=1,
        answer_correctness=0.8,
        failure_category=FailureCategory.NONE,
        reason="Grounded in the table",
    )
    assert judge.model_dump(mode="json")["failure_category"] == "none"
    with pytest.raises(ValidationError):
        LLMJudgeOutput.model_validate({**judge.model_dump(), "faithfulness": 1.1})
    with pytest.raises(ValidationError):
        TokenUsage(prompt_tokens=-1)


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [
        (True, True, "cuda"),
        (False, True, "mps"),
        (False, False, "cpu"),
    ],
)
def test_device_selection(
    cuda: bool, mps: bool, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    assert detect_device() == expected
    assert resolve_reranker_model("auto", expected) == (
        "BAAI/bge-reranker-base" if expected == "cpu" else "BAAI/bge-reranker-v2-m3"
    )
    assert resolve_reranker_model("custom/model", expected) == "custom/model"
    monkeypatch.setitem(sys.modules, "torch", None)
    assert detect_device() == "cpu"


def test_chat_cache_persistence_canonical_payload_and_billing(
    client: OpenAIClient,
    sdk: OpenAI,
    settings: Settings,
    tmp_path: Path,
    api: OfflineAPI,
) -> None:
    cold = client.chat_completion(MESSAGES, max_tokens=8)
    reordered: list[ChatCompletionMessageParam] = [
        {"content": "Report the amount.", "role": "user"}
    ]
    warm = client.chat_completion(reordered, temperature=0, max_tokens=8)
    assert cold.content == warm.content == "OK"
    assert not cold.cache_hit and warm.cache_hit
    assert cold.latency_ms >= 0 and warm.latency_ms >= 0
    assert (cold.prompt_tokens, cold.completion_tokens, cold.total_tokens) == (10, 4, 14)
    assert cold.estimated_cost_usd == pytest.approx((10 * 2 + 4 * 8) / 1_000_000)
    assert (
        warm.prompt_tokens,
        warm.completion_tokens,
        warm.total_tokens,
        warm.estimated_cost_usd,
    ) == (0, 0, 0, 0)
    stats = client.session_usage
    assert (stats.calls, stats.api_calls, stats.cache_hits, stats.total_tokens) == (2, 1, 1, 14)
    assert stats.estimated_cost_usd == cold.estimated_cost_usd
    db_path = tmp_path / "cache.db"
    with closing(sqlite3.connect(db_path)) as db:
        assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        model, key = db.execute("SELECT model, payload_hash FROM openai_cache").fetchone()
        assert model == settings.openai_gen_model and len(bytes.fromhex(key)) == 32
    with OpenAIClient(settings, cache_path=db_path, client=sdk) as reopened:
        assert reopened.chat_completion(MESSAGES, max_tokens=8).cache_hit
        assert reopened.session_usage.api_calls == 0
    assert len(api.requests) == 1
    assert not client.chat_completion(MESSAGES, max_tokens=9).cache_hit
    assert not client.chat_completion(MESSAGES, max_tokens=8, temperature=1).cache_hit
    assert not client.chat_completion(
        MESSAGES, max_tokens=8, response_format={"type": "text"}
    ).cache_hit
    other = client.chat_completion(MESSAGES, max_tokens=8, model="another-model")
    assert not other.cache_hit and other.estimated_cost_usd is None
    assert client.session_usage.estimated_cost_usd is None


def test_tool_calls_replay(client: OpenAIClient, api: OfflineAPI) -> None:
    tools: list[ChatCompletionToolParam] = [{"type": "function", "function": {"name": "calculate"}}]
    first = client.chat_completion(MESSAGES, tools=tools, tool_choice="auto")
    second = client.chat_completion(MESSAGES, tools=tools, tool_choice="auto")
    assert first.finish_reason == "tool_calls" and first.message.tool_calls
    assert first.message.tool_calls[0].id == "call_1"
    assert second.cache_hit and second.message == first.message
    assert not client.chat_completion(MESSAGES, tools=tools, tool_choice="required").cache_hit
    assert [body["tool_choice"] for _, body in api.requests] == ["auto", "required"]


def _reject_chat_tool_reasoning(body: dict[str, Any]) -> httpx.Response:
    if body.get("reasoning_effort") == "none":
        message = (
            "Unsupported value: 'reasoning_effort' does not support 'none' with this model. "
            "Supported values are: 'low', 'medium', 'high', and 'xhigh'."
        )
    else:
        message = (
            "Function tools with reasoning_effort are not supported for gpt-6.2-sol in "
            "/v1/chat/completions. To use function tools, use /v1/responses or set "
            "reasoning_effort to 'none'."
        )
    return httpx.Response(400, json={"error": {"message": message}})


def _responses_reply(
    body: dict[str, Any], output: list[dict[str, Any]], status: str = "completed"
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "resp-test",
            "object": "response",
            "model": body["model"],
            "created_at": 123.0,
            "status": status,
            "output": output,
            "parallel_tool_calls": True,
            "tools": body.get("tools", []),
            "tool_choice": body.get("tool_choice", "auto"),
            "usage": {
                "input_tokens": 11,
                "output_tokens": 7,
                "total_tokens": 18,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 2},
            },
        },
    )


@pytest.mark.parametrize("reject_temperature", [False, True])
def test_responses_tool_loop_memoization_and_sqlite_replay(
    reject_temperature: bool, client: OpenAIClient, api: OfflineAPI, sdk: OpenAI, tmp_path: Path
) -> None:
    model = "gpt-6.2-sol"
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": "Use the filing."},
        {"role": "system", "content": "Use the calculator."},
        *MESSAGES,
    ]
    schema = {
        "type": "object",
        "properties": {"value": {"type": "number"}},
        "required": ["value"],
        "additionalProperties": False,
    }
    format_ = ResponseFormatJSONSchema(
        type="json_schema",
        json_schema={
            "name": "amount",
            "schema": schema,
            "strict": True,
        },
    )
    tools: list[ChatCompletionToolParam] = [
        {
            "type": "function",
            "function": {"name": "calculate", "description": "Calculate", "parameters": schema},
        },
        {"type": "function", "function": {"name": "lookup", "strict": False}},
    ]
    calls = [
        {
            "type": "function_call",
            "call_id": "call-a",
            "name": "calculate",
            "arguments": '{"value":2}',
        },
        {"type": "function_call", "call_id": "call-b", "name": "lookup", "arguments": "{}"},
    ]
    final_json = '{"value":2}'

    def respond(path: str, body: dict[str, Any]) -> httpx.Response | None:
        if path == "chat/completions":
            if body["model"] == model and body.get("tools"):
                return _reject_chat_tool_reasoning(body)
            return None
        assert path == "responses"
        if reject_temperature and "temperature" in body:
            return httpx.Response(
                422,
                json={
                    "error": {
                        "message": "Unsupported parameter: temperature",
                        "param": "temperature",
                    }
                },
            )
        followup = body["input"][-1].get("type") == "function_call_output"
        output = [
            {
                "type": "message",
                "id": "msg-1",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {"type": "output_text", "text": part, "annotations": []}
                    for part in (['{"value":', "2}"] if followup else ["Calculating."])
                ],
            }
        ]
        if not followup:
            output.extend(
                {**call, "id": f"fc-{i}", "status": "completed"} for i, call in enumerate(calls)
            )
        return _responses_reply(body, output)

    api.override = respond
    first = client.chat_completion(
        messages,
        model=model,
        tools=tools,
        tool_choice="required",
        max_tokens=80,
        response_format=format_,
    )
    assert first.finish_reason == "tool_calls" and first.content == "Calculating."
    assert first.message.tool_calls and [tc.id for tc in first.message.tool_calls] == [
        "call-a",
        "call-b",
    ]
    assert [body.get("reasoning_effort") for _, body in api.requests[:2]] == [None, "none"]
    initial_paths = ["chat/completions"] * 2 + ["responses"] * (1 + int(reject_temperature))
    assert [path for path, _ in api.requests] == initial_paths
    expected = {
        "model": model,
        "instructions": "Use the filing.\n\nUse the calculator.",
        "input": MESSAGES,
        "tools": [
            {
                "type": "function",
                "name": "calculate",
                "description": "Calculate",
                "parameters": schema,
                "strict": True,
            },
            {"type": "function", "name": "lookup", "strict": False},
        ],
        "tool_choice": "required",
        "text": {"format": {"type": "json_schema", **format_["json_schema"]}},
        "max_output_tokens": 80,
    }
    assert api.requests[2][1] == {**expected, "temperature": 0.0}
    if reject_temperature:
        assert api.requests[3][1] == expected

    history: list[ChatCompletionMessageParam] = [
        *messages,
        first.message.model_dump(mode="json", exclude_none=True),
        {"role": "tool", "tool_call_id": "call-a", "content": "2"},
        {"role": "tool", "tool_call_id": "call-b", "content": "done"},
    ]
    final = client.chat_completion(history, model=model, response_format=format_)
    assert (
        final.content == final_json
        and final.finish_reason == "stop"
        and not final.message.tool_calls
    )
    assert len(api.requests) == len(initial_paths) + 1
    path, body = api.requests[-1]
    assert path == "responses" and "tools" not in body and "tool_choice" not in body
    assert body["input"] == [
        *MESSAGES,
        {"role": "assistant", "content": "Calculating."},
        *calls,
        {"type": "function_call_output", "call_id": "call-a", "output": "2"},
        {"type": "function_call_output", "call_id": "call-b", "output": "done"},
    ]
    assert body["text"] == expected["text"] and ("temperature" in body) == (not reject_temperature)
    for result in (first, final):
        assert not result.cache_hit
        assert (result.prompt_tokens, result.completion_tokens, result.total_tokens) == (11, 7, 18)
        assert result.estimated_cost_usd == pytest.approx((11 * 3 + 7 * 9) / 1e6)
    assert client.session_usage.api_calls == 2 and client.session_usage.total_tokens == 36

    db_path = tmp_path / "cache.db"
    with closing(sqlite3.connect(db_path)) as db:
        rows = db.execute("SELECT response_json FROM openai_cache ORDER BY rowid").fetchall()
    saved = [ChatCompletion.model_validate_json(row[0]) for row in rows]
    assert [c.choices[0].message for c in saved] == [first.message, final.message]
    for chat in saved:
        assert chat.usage and chat.usage.total_tokens == 18
        assert chat.id == "resp-test" and chat.created == 123 and chat.model == model
        assert ChatCompletion.model_validate_json(chat.model_dump_json()) == chat
    with OpenAIClient(client.settings, client=sdk, cache_path=db_path) as reopened:
        a = reopened.chat_completion(
            messages,
            model=model,
            tools=tools,
            tool_choice="required",
            max_tokens=80,
            response_format=format_,
        )
        b = reopened.chat_completion(history, model=model, response_format=format_)
        assert (
            a.cache_hit and b.cache_hit and [a.message, b.message] == [first.message, final.message]
        )
        assert reopened.session_usage.api_calls == reopened.session_usage.total_tokens == 0
    assert len(api.requests) == len(initial_paths) + 1

    client.chat_completion(
        MESSAGES,
        model=model,
        tools=tools,
        response_format={"type": "json_object"},
        reasoning_effort="low",
        tool_choice={"type": "function", "function": {"name": "calculate"}},
    )
    assert len(api.requests) == len(initial_paths) + 2
    path, fresh = api.requests[-1]
    assert path == "responses" and "instructions" not in fresh and "reasoning_effort" not in fresh
    assert fresh["text"] == {"format": {"type": "json_object"}} and fresh["reasoning"] == {
        "effort": "low"
    }
    assert fresh["tool_choice"] == {"type": "function", "name": "calculate"}
    assert ("temperature" in fresh) == (not reject_temperature)
    client.chat_completion(MESSAGES, model=model)
    client.chat_completion(MESSAGES, model="other-model", tools=tools)
    assert [path for path, _ in api.requests[-2:]] == ["chat/completions", "chat/completions"]
    assert all(body["temperature"] == 0.0 for _, body in api.requests[-2:])


@pytest.mark.parametrize(
    ("status", "content", "reason", "refusal"),
    [
        (
            "incomplete",
            [{"type": "output_text", "text": "partial", "annotations": []}],
            "length",
            None,
        ),
        (
            "completed",
            [{"type": "refusal", "refusal": "Missing evidence."}],
            "stop",
            "Missing evidence.",
        ),
    ],
)
def test_responses_preserves_length_and_refusal(
    status: str,
    content: list[dict[str, Any]],
    reason: str,
    refusal: str | None,
    client: OpenAIClient,
    api: OfflineAPI,
) -> None:
    def respond(path: str, body: dict[str, Any]) -> httpx.Response:
        if path == "chat/completions":
            return _reject_chat_tool_reasoning(body)
        assert path == "responses" and "reasoning" not in body
        return _responses_reply(
            body,
            [
                {
                    "type": "message",
                    "id": "msg",
                    "role": "assistant",
                    "status": status,
                    "content": content,
                }
            ],
            status,
        )

    api.override = respond
    result = client.chat_completion(
        MESSAGES,
        tools=[{"type": "function", "function": {"name": "calc"}}],
        reasoning_effort="none",
    )
    assert [path for path, _ in api.requests] == ["chat/completions", "responses"]
    assert result.finish_reason == reason and result.message.refusal == refusal
    assert result.content == (None if refusal else "partial")


def test_chat_tool_history_stays_on_chat_when_none_works(
    client: OpenAIClient, api: OfflineAPI
) -> None:
    def respond(path: str, body: dict[str, Any]) -> httpx.Response | None:
        assert path == "chat/completions"
        if body.get("tools") and body.get("reasoning_effort") != "none":
            return _reject_chat_tool_reasoning(body)
        return None

    api.override = respond
    first = client.chat_completion(
        MESSAGES, tools=[{"type": "function", "function": {"name": "calculate"}}]
    )
    final = client.chat_completion(
        [
            *MESSAGES,
            first.message.model_dump(mode="json", exclude_none=True),
            {"role": "tool", "tool_call_id": "call_1", "content": "2"},
        ]
    )
    assert final.content == "OK"
    assert [body.get("reasoning_effort") for _, body in api.requests] == [None, "none", None]


def test_responses_propagates_unrelated_errors_and_only_caches_success(
    client: OpenAIClient, api: OfflineAPI
) -> None:
    tools: list[ChatCompletionToolParam] = [{"type": "function", "function": {"name": "calculate"}}]

    def reject(path: str, body: dict[str, Any]) -> httpx.Response:
        if path == "chat/completions":
            return _reject_chat_tool_reasoning(body)
        assert path == "responses"
        return httpx.Response(400, json={"error": {"message": "Invalid input", "param": "input"}})

    api.override = reject
    with pytest.raises(BadRequestError, match="Invalid input"):
        client.chat_completion(MESSAGES, tools=tools)
    assert [p for p, _ in api.requests] == ["chat/completions", "chat/completions", "responses"]
    assert client.session_usage.api_calls == 0

    api.override = lambda path, body: _responses_reply(
        body,
        [
            {
                "type": "function_call",
                "call_id": "call-retry",
                "arguments": "{}",
                "name": "calculate",
            }
        ],
    )
    result = client.chat_completion(MESSAGES, tools=tools)
    assert result.finish_reason == "tool_calls" and result.content is None and not result.cache_hit
    assert client.chat_completion(MESSAGES, tools=tools).cache_hit
    assert len(api.requests) == 4 and api.requests[-1][0] == "responses"
    assert api.requests[-1][1]["temperature"] == 0.0


def test_embeddings_only_bill_unique_misses_and_restore_order(
    client: OpenAIClient,
    api: OfflineAPI,
) -> None:
    texts = ["b", "aa", "b", "ccc", "aa"]
    cold = client.embed_texts(texts, batch_size=2)
    partial = client.embed_texts(["aa", "dddd", "b", "dddd"], batch_size=1)
    warm = client.embed_texts(list(reversed(texts)), batch_size=1)
    assert not cold.cache_hit and not partial.cache_hit and warm.cache_hit
    assert cold.embeddings == [[len(t), ord(t[0])] for t in texts]
    assert warm.embeddings == cold.embeddings[::-1]
    assert partial.embeddings[1] == partial.embeddings[3] == [4, ord("d")]
    assert [body["input"] for _, body in api.requests] == [["b", "aa"], ["ccc"], ["dddd"]]
    assert (cold.prompt_tokens, cold.completion_tokens, cold.total_tokens) == (6, 0, 6)
    assert partial.prompt_tokens == 4 and warm.total_tokens == 0
    stats = client.session_usage
    assert (stats.api_calls, stats.cache_hits, stats.total_tokens) == (3, 1, 10)
    assert stats.estimated_cost_usd == pytest.approx(10 * 0.02 / 1_000_000)
    assert client.embed_texts([]).embeddings == []
    with pytest.raises(ValueError, match="batch_size"):
        client.embed_texts(texts, batch_size=0)
    assert not client.embed_texts(["b"], model="other-embedder").cache_hit


class ReportValue(BaseModel):
    amount: Decimal = Field(alias="value")
    as_of: date


def test_structured_outputs_use_strict_schema_and_replay_json(
    client: OpenAIClient,
    settings: Settings,
    api: OfflineAPI,
    tmp_path: Path,
) -> None:
    cold = client.parse_structured(MESSAGES, ReportValue)
    warm = client.parse_structured(MESSAGES, ReportValue)
    assert cold.model == settings.openai_judge_model
    assert not cold.cache_hit and warm.cache_hit
    assert (
        warm.parsed == cold.parsed == ReportValue(value=Decimal("12.50"), as_of=date(2024, 12, 31))
    )
    assert warm.model_dump(mode="json")["parsed"]["as_of"] == "2024-12-31"
    assert (cold.total_tokens, warm.total_tokens) == (14, 0)
    assert api.requests[0][1]["response_format"]["json_schema"]["strict"] is True
    with closing(sqlite3.connect(tmp_path / "cache.db")) as db:
        (encoded,) = db.execute("SELECT response_json FROM openai_cache").fetchone()
        assert json.loads(encoded) == {"value": "12.50", "as_of": "2024-12-31"}

    class RevisedValue(ReportValue):
        currency: str = "HKD"

    assert not client.parse_structured(MESSAGES, RevisedValue).cache_hit
    assert not client.chat_completion(MESSAGES, model=settings.openai_judge_model).cache_hit
    assert len(api.requests) == 3


@pytest.mark.parametrize(
    ("message", "finish", "error"),
    [
        ({"role": "assistant", "content": None, "refusal": "Unavailable"}, "stop", ValueError),
        ({"role": "assistant", "content": "{"}, "length", ValueError),
        ({"role": "assistant", "content": "{}"}, "stop", ValidationError),
    ],
)
def test_unusable_structured_replies_count_usage_and_leave_cache_empty(
    client: OpenAIClient,
    api: OfflineAPI,
    message: dict[str, Any],
    finish: str,
    error: type[ValueError],
) -> None:
    api.override = lambda path, body: api.completion(body, message, finish)
    with pytest.raises(error):
        client.parse_structured(MESSAGES, ReportValue)
    assert client.session_usage.total_tokens == 14
    api.override = None
    assert not client.parse_structured(MESSAGES, ReportValue).cache_hit
    assert client.parse_structured(MESSAGES, ReportValue).cache_hit
    assert client.session_usage.total_tokens == 28 and len(api.requests) == 2


def test_model_parameter_fallback_and_unrelated_errors(
    client: OpenAIClient, api: OfflineAPI
) -> None:
    def reject_unsupported(path: str, body: dict[str, Any]) -> httpx.Response | None:
        for param in ("temperature", "max_tokens"):
            if param in body:
                return httpx.Response(
                    400,
                    json={
                        "error": {
                            "message": f"Unsupported parameter: {param}",
                            "param": param,
                            "code": "unsupported_parameter",
                        }
                    },
                )
        return None

    api.override = reject_unsupported
    cold = client.chat_completion(MESSAGES, max_tokens=8)
    assert not cold.cache_hit and cold.content == "OK"
    assert client.chat_completion(MESSAGES, max_tokens=8).cache_hit
    assert len(api.requests) == 3 and client.session_usage.api_calls == 1
    final_body = api.requests[-1][1]
    assert "temperature" not in final_body and "max_tokens" not in final_body
    assert final_body["max_completion_tokens"] == 8
    api.override = lambda path, body: httpx.Response(
        400,
        json={
            "error": {
                "param": "messages",
                "message": "Invalid messages",
                "code": "invalid_value",
            }
        },
    )
    with pytest.raises(BadRequestError):
        client.chat_completion(MESSAGES, max_tokens=9)
    assert len(api.requests) == 4


@pytest.mark.parametrize("error", [429, 503, "connection", "timeout"])
def test_transient_errors_retry(client: OpenAIClient, api: OfflineAPI, error: int | str) -> None:
    def fail_once(path: str, body: dict[str, Any]) -> httpx.Response | None:
        if len(api.requests) > 1:
            return None
        if error == "connection":
            raise httpx.ConnectError("offline connection test")
        if error == "timeout":
            raise httpx.ReadTimeout("offline timeout test")
        assert isinstance(error, int)
        return httpx.Response(error, json={"error": {"message": "retry later"}})

    api.override = fail_once
    assert not client.chat_completion(MESSAGES).cache_hit
    assert client.chat_completion(MESSAGES).cache_hit
    assert len(api.requests) == 2 and client.session_usage.total_tokens == 14


def test_interrupted_batch_preserves_successful_rows_and_usage(
    client: OpenAIClient, api: OfflineAPI
) -> None:
    def fail_second(path: str, body: dict[str, Any]) -> httpx.Response | None:
        if body["input"] == ["bb"]:
            return httpx.Response(
                400, json={"error": {"message": "invalid input", "param": "input"}}
            )
        return None

    api.override = fail_second
    with pytest.raises(BadRequestError):
        client.embed_texts(["a", "bb"], batch_size=1)
    assert client.session_usage.prompt_tokens == 1
    api.override = None
    resumed = client.embed_texts(["a", "bb"], batch_size=1)
    assert resumed.prompt_tokens == 2 and client.session_usage.prompt_tokens == 3
    assert [body["input"] for _, body in api.requests] == [["a"], ["bb"], ["bb"]]


def test_concurrent_shared_database_suppresses_duplicate_misses(
    client: OpenAIClient,
    sdk: OpenAI,
    settings: Settings,
    tmp_path: Path,
    api: OfflineAPI,
) -> None:
    entered, release = Event(), Event()

    def hold_embedding(path: str, body: dict[str, Any]) -> None:
        if path == "embeddings":
            entered.set()
            assert release.wait(timeout=10)

    api.override = hold_embedding
    with OpenAIClient(settings, client=sdk, cache_path=tmp_path / "cache.db") as second_client:
        with ThreadPoolExecutor(max_workers=8) as pool:
            first = pool.submit(client.embed_texts, ["a", "bb"])
            try:
                assert entered.wait(timeout=10)
                others = [
                    pool.submit(c.embed_texts, ["bb", "a", "bb"])
                    for c in (client, second_client, second_client, client)
                ]
                # An unrelated cache key can finish while the embedding request is in flight.
                assert (
                    pool.submit(client.chat_completion, MESSAGES).result(timeout=5).content == "OK"
                )
            finally:
                release.set()
            assert not first.result(timeout=5).cache_hit
            for future in others:
                result = future.result(timeout=5)
                assert result.cache_hit and result.total_tokens == 0
                assert result.embeddings == [[2, 98], [1, 97], [2, 98]]
        assert client.session_usage.cache_hits + second_client.session_usage.cache_hits == 4
    assert [path for path, _ in api.requests] == ["embeddings", "chat/completions"]


def test_check_env_model_gate_and_probes(
    client: OpenAIClient,
    settings: Settings,
    api: OfflineAPI,
    capsys: pytest.CaptureFixture[str],
) -> None:
    models = api.models
    api.models = ["gpt-alternative", "vendor/embedding-alternative"]
    assert not check_env._check_api(client, settings)
    error = capsys.readouterr().err
    for key in ("OPENAI_GEN_MODEL", "OPENAI_JUDGE_MODEL", "OPENAI_EMBED_MODEL"):
        assert key in error
    assert "gpt-alternative" in error and "vendor/embedding-alternative" in error
    assert [path for path, _ in api.requests] == ["models"]
    api.models = models
    assert check_env._check_api(client, settings)
    assert capsys.readouterr().out.count("repeat cache_hit=True") == 2
    assert [path for path, _ in api.requests] == [
        "models",
        "models",
        "embeddings",
        "chat/completions",
    ]


def test_check_env_missing_key(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["check_env.py"])
    assert check_env.main() == 1
    assert "OPENAI_API_KEY is unset" in capsys.readouterr().err


def test_src_has_no_module_level_eval_imports() -> None:
    offenders: list[str] = []
    for path in sorted((REPO_ROOT / "src").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "eval" or alias.name.startswith("eval."):
                        offenders.append(f"{path.relative_to(REPO_ROOT)}: import {alias.name}")
            elif (
                isinstance(node, ast.ImportFrom)
                and node.level == 0
                and node.module
                and (node.module == "eval" or node.module.startswith("eval."))
            ):
                offenders.append(f"{path.relative_to(REPO_ROOT)}: from {node.module}")
    assert offenders == []
