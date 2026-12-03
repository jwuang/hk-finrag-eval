"""Synchronous OpenAI calls with a persistent, per-model SQLite cache."""

import hashlib
import json
import logging
import math
import sqlite3
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from threading import Condition, RLock
from time import perf_counter
from types import TracebackType
from typing import ClassVar, Generic, Self, TypeVar

from openai import (
    APIConnectionError,
    APIStatusError,
    OpenAI,
    RateLimitError,
    pydantic_function_tool,
)
from openai.types import CompletionUsage
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionMessage,
    ChatCompletionMessageParam,
    ChatCompletionToolChoiceOptionParam,
    ChatCompletionToolParam,
)
from openai.types.chat.completion_create_params import (
    CompletionCreateParamsNonStreaming,
    ResponseFormat,
)
from openai.types.create_embedding_response import Usage as EmbeddingUsage
from openai.types.shared_params import ResponseFormatJSONSchema
from pydantic import BaseModel
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

from src.config import Settings, get_settings
from src.schemas import TokenUsage

logger = logging.getLogger(__name__)
T = TypeVar("T")
ModelT = TypeVar("ModelT", bound=BaseModel)


class CallMetrics(TokenUsage):
    """Incremental API usage for this invocation, including only uncached work."""

    model: str
    latency_ms: float
    cache_hit: bool


class EmbeddingResult(CallMetrics):
    embeddings: list[list[float]]


class ChatResult(CallMetrics):
    message: ChatCompletionMessage
    finish_reason: str

    @property
    def content(self) -> str | None:
        return self.message.content


class StructuredResult(CallMetrics, Generic[ModelT]):
    parsed: ModelT


class SessionUsage(TokenUsage):
    """Charged-endpoint responses, completed wrapper calls and full cache hits."""

    api_calls: int
    calls: int
    cache_hits: int


def _digest(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _transient(error: BaseException) -> bool:
    return isinstance(error, (APIConnectionError, RateLimitError)) or (
        isinstance(error, APIStatusError)
        and (error.status_code in {408, 429} or 500 <= error.status_code < 600)
    )


def _log_retry(state: RetryCallState) -> None:
    logger.warning("Retrying OpenAI request", extra={"fields": {"attempt": state.attempt_number}})


@retry(
    retry=retry_if_exception(_transient),
    wait=wait_random_exponential(min=0.5, max=8),
    stop=stop_after_attempt(4),
    before_sleep=_log_retry,
    reraise=True,
)
def _request(call: Callable[[], T]) -> T:
    return call()


def _rejected_option(error: APIStatusError, params: Mapping[str, object]) -> str | None:
    if error.status_code not in {400, 422}:
        return None
    message = error.message.casefold()
    unsupported = (
        error.code in ("unsupported_parameter", "unsupported_value")
        or any(
            word in message
            for word in (
                "unsupported",
                "not supported",
                "does not support",
                "only the default",
                "unrecognized",
                "unknown parameter",
                "not allowed",
            )
        )
        or ("max_completion_tokens" in message and "instead" in message)
    )
    if unsupported:
        for name in ("temperature", "max_tokens"):
            if name in params and (error.param == name or (not error.param and name in message)):
                return name
    return None


def _chat_params(
    model: str,
    messages: Sequence[ChatCompletionMessageParam],
    temperature: float | None,
    max_tokens: int | None,
) -> CompletionCreateParamsNonStreaming:
    params: CompletionCreateParamsNonStreaming = {"model": model, "messages": list(messages)}
    if temperature is not None:
        params["temperature"] = float(temperature)
    if max_tokens is not None:
        params["max_tokens"] = max_tokens
    return params


class OpenAIClient:
    """Share a client across threads. Close it after its callers have finished.

    Prices are (input USD, output USD) per million tokens. Supply account-specific
    rates for custom models. An unknown rate makes the cost estimate unknown.
    Injected SDK clients remain owned by their caller.
    """

    # Reserve overlapping misses across clients in this process using the same database.
    _ready: ClassVar[Condition] = Condition(RLock())
    _in_flight: ClassVar[set[tuple[Path, str, str]]] = set()

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: OpenAI | None = None,
        cache_path: Path | None = None,
        prices_per_million: Mapping[str, tuple[float, float]] | None = None,
    ) -> None:
        self.settings = settings if settings is not None else get_settings()
        self._prices = {
            "text-embedding-3-small": (0.02, 0.0),
            "text-embedding-3-large": (0.13, 0.0),
            "gpt-6-luna": (0.10, 0.50),
            "gpt-6.2-sol": (2.00, 10.00),
            "gpt-6.2-astra": (8.00, 40.00),
            **(prices_per_million or {}),
        }
        if any(
            len(pair) != 2 or any(r < 0 or not math.isfinite(r) for r in pair)
            for pair in self._prices.values()
        ):
            raise ValueError("Expected nonnegative, finite input/output prices per million tokens")
        self._owns_client = client is None
        if client is None:
            if self.settings.openai_api_key is None:
                raise ValueError("OPENAI_API_KEY is required for live requests")
            client = OpenAI(
                api_key=self.settings.openai_api_key.get_secret_value(),
                # The SDK re-reads an empty OPENAI_BASE_URL from os.environ if passed None.
                base_url=self.settings.openai_base_url or "https://api.openai.com/v1",
                max_retries=0,
            )
        self._client = client
        self._path = (cache_path or self.settings.openai_cache_path).resolve()
        self._lock = RLock()
        self._rejected_chat_options: dict[str, set[str]] = {}
        self._usage = TokenUsage(estimated_cost_usd=0.0)
        self._api_calls = self._calls = self._cache_hits = 0
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._ready:
            self._db = sqlite3.connect(self._path, check_same_thread=False, timeout=30)
            with self._db:
                self._db.execute("PRAGMA journal_mode=WAL")
                self._db.execute(
                    "CREATE TABLE IF NOT EXISTS openai_cache (model TEXT NOT NULL, "
                    "payload_hash TEXT NOT NULL, response_json TEXT NOT NULL, "
                    "PRIMARY KEY (model, payload_hash))"
                )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._db.close()
            if self._owns_client:
                self._client.close()

    @property
    def session_usage(self) -> SessionUsage:
        with self._lock:
            return SessionUsage(
                **self._usage.model_dump(),
                api_calls=self._api_calls,
                calls=self._calls,
                cache_hits=self._cache_hits,
            )

    @contextmanager
    def _reserve(self, model: str, keys: Collection[str]) -> Iterator[None]:
        claims = {(self._path, model, key) for key in keys}
        with self._ready:
            self._ready.wait_for(lambda: claims.isdisjoint(self._in_flight))
            self._in_flight.update(claims)
        try:
            yield
        finally:
            with self._ready:
                self._in_flight.difference_update(claims)
                self._ready.notify_all()

    def _read(self, model: str, key: str) -> str | None:
        with self._lock:
            row = self._db.execute(
                "SELECT response_json FROM openai_cache WHERE model=? AND payload_hash=?",
                (model, key),
            ).fetchone()
        return str(row[0]) if row is not None else None

    def _write(self, rows: Iterable[tuple[str, str, str]]) -> None:
        with self._lock, self._db:
            self._db.executemany(
                "INSERT INTO openai_cache (model, payload_hash, response_json) VALUES (?, ?, ?)"
                " ON CONFLICT(model, payload_hash) DO NOTHING",
                rows,
            )

    def _record_usage(
        self, model: str, usage: CompletionUsage | EmbeddingUsage | None
    ) -> TokenUsage:
        prompt = usage.prompt_tokens if usage is not None else 0
        completion = getattr(usage, "completion_tokens", 0)
        prices = self._prices.get(model)
        cost = None
        if prices is not None and usage is not None:
            cost = (prompt * prices[0] + completion * prices[1]) / 1_000_000
        billed = TokenUsage(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=usage.total_tokens if usage is not None else 0,
            estimated_cost_usd=cost,
        )
        with self._lock:
            self._usage += billed
            self._api_calls += 1
        return billed

    def _metrics(self, model: str, start: float, hit: bool, usage: TokenUsage) -> CallMetrics:
        metrics = CallMetrics(
            **usage.model_dump(),
            model=model,
            cache_hit=hit,
            latency_ms=(perf_counter() - start) * 1000,
        )
        with self._lock:
            self._calls += 1
            self._cache_hits += int(hit)
        logger.debug("OpenAI call completed", extra={"fields": metrics.model_dump()})
        return metrics

    def list_models(self) -> list[str]:
        """Read the live account catalog. Model listing consumes no inference tokens."""
        return _request(lambda: sorted(model.id for model in self._client.models.list()))

    def embed_texts(
        self, texts: Sequence[str], model: str | None = None, batch_size: int = 64
    ) -> EmbeddingResult:
        """Return vectors in input order and charge only the unique missing texts."""
        start = perf_counter()
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if isinstance(texts, str):
            raise TypeError("Pass a sequence of texts, such as [text]")
        model = model or self.settings.openai_embed_model
        keys = {
            text: _digest({"operation": "embedding", "input": text})
            for text in dict.fromkeys(texts)
        }
        vectors: dict[str, list[float]] = {}
        usage = TokenUsage(estimated_cost_usd=0.0)
        with self._reserve(model, keys.values()):
            for text, key in keys.items():
                raw = self._read(model, key)
                if raw is not None:
                    vectors[text] = json.loads(raw)
            missing = [text for text in keys if text not in vectors]
            for offset in range(0, len(missing), batch_size):
                batch = missing[offset : offset + batch_size]
                response = _request(
                    partial(
                        self._client.embeddings.create,
                        model=model,
                        input=batch,
                        encoding_format="float",
                    )
                )
                usage += self._record_usage(model, response.usage)
                ordered = sorted(response.data, key=lambda item: item.index)
                if [item.index for item in ordered] != list(range(len(batch))):
                    raise ValueError("Embedding response indices do not match the requested batch")
                for text, item in zip(batch, ordered, strict=True):
                    if not item.embedding:
                        raise ValueError("OpenAI returned an empty embedding")
                    vectors[text] = item.embedding
                self._write(
                    (model, keys[text], json.dumps(vectors[text], allow_nan=False))
                    for text in batch
                )
        metrics = self._metrics(model, start, bool(keys) and not missing, usage)
        return EmbeddingResult(**metrics.model_dump(), embeddings=[vectors[text] for text in texts])

    def _send_chat(
        self, params: CompletionCreateParamsNonStreaming
    ) -> tuple[ChatCompletion, TokenUsage]:
        model = params["model"]
        while True:
            options = params.copy()
            with self._lock:
                rejected = self._rejected_chat_options.get(model, ())
                if "temperature" in rejected:
                    options.pop("temperature", None)
                if "max_tokens" in rejected and "max_tokens" in options:
                    options["max_completion_tokens"] = options.pop("max_tokens")
            try:
                response = _request(partial(self._client.chat.completions.create, **options))
                return response, self._record_usage(model, response.usage)
            except APIStatusError as error:
                name = _rejected_option(error, options)
                if name is None:
                    raise
                with self._lock:
                    self._rejected_chat_options.setdefault(model, set()).add(name)

    def _cached_completion(
        self,
        start: float,
        operation: str,
        params: CompletionCreateParamsNonStreaming,
        output_type: type[ModelT],
        decode: Callable[[ChatCompletion], tuple[ModelT, str]],
    ) -> tuple[ModelT, CallMetrics]:
        model = params["model"]
        key = _digest({"operation": operation, **params})
        with self._reserve(model, [key]):
            raw = self._read(model, key)
            if raw is not None:
                value = output_type.model_validate_json(raw)
                return value, self._metrics(model, start, True, TokenUsage(estimated_cost_usd=0.0))
            response, usage = self._send_chat(params)
            if not response.choices:
                raise ValueError("OpenAI returned a completion with no choices")
            value, encoded = decode(response)
            self._write([(model, key, encoded)])
        return value, self._metrics(model, start, False, usage)

    def chat_completion(
        self,
        messages: Sequence[ChatCompletionMessageParam],
        model: str | None = None,
        temperature: float | None = 0.0,
        tools: Sequence[ChatCompletionToolParam] | None = None,
        tool_choice: ChatCompletionToolChoiceOptionParam | None = None,
        response_format: ResponseFormat | None = None,
        max_tokens: int | None = None,
    ) -> ChatResult:
        start = perf_counter()
        params = _chat_params(
            model or self.settings.openai_gen_model, messages, temperature, max_tokens
        )
        if tools is not None:
            params["tools"] = list(tools)
        if tool_choice is not None:
            params["tool_choice"] = tool_choice
        if response_format is not None:
            params["response_format"] = response_format

        value, metrics = self._cached_completion(
            start, "chat", params, ChatCompletion, lambda chat: (chat, chat.model_dump_json())
        )
        choice = value.choices[0]
        return ChatResult(
            **metrics.model_dump(), message=choice.message, finish_reason=choice.finish_reason
        )

    def parse_structured(
        self,
        messages: Sequence[ChatCompletionMessageParam],
        response_model: type[ModelT],
        model: str | None = None,
        temperature: float | None = 0.0,
        max_tokens: int | None = None,
    ) -> StructuredResult[ModelT]:
        """Use the configured judge by default and replay the original validated JSON."""
        start = perf_counter()
        params = _chat_params(
            model or self.settings.openai_judge_model, messages, temperature, max_tokens
        )
        # Use the SDK's strict Pydantic schema. Read usage before validating a billed reply.
        schema = pydantic_function_tool(response_model)["function"]
        params["response_format"] = ResponseFormatJSONSchema(
            type="json_schema",
            json_schema={
                "name": schema["name"],
                "schema": schema["parameters"],
                "strict": True,
            },
        )

        def decode(response: ChatCompletion) -> tuple[ModelT, str]:
            choice = response.choices[0]
            message = choice.message
            if message.refusal or message.content is None or choice.finish_reason != "stop":
                raise ValueError(
                    f"No complete structured output (finish_reason={choice.finish_reason})"
                )
            return response_model.model_validate_json(message.content), message.content

        value, metrics = self._cached_completion(
            start, "structured", params, response_model, decode
        )
        return StructuredResult[ModelT](**metrics.model_dump(), parsed=value)
