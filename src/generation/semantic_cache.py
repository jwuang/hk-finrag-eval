"""Redis-backed cosine lookup within a pipeline version, company and fiscal-year set."""

import json
import logging
import math
from base64 import b64decode, b64encode
from collections.abc import Sequence
from time import perf_counter

import fakeredis
import numpy as np
import redis
from numpy.typing import NDArray
from redis.backoff import NoBackoff
from redis.retry import Retry

from src.config import Settings, get_settings
from src.schemas import QueryResponse, TokenUsage

logger = logging.getLogger(__name__)
MetadataKey = tuple[str, str | None, tuple[int, ...]]
_PREFIX = "hk-finrag:semantic-cache:"
_STATS = _PREFIX + "stats"


def _partition(key: MetadataKey) -> str:
    version, company, years = key
    return _PREFIX + json.dumps([version, company, sorted(set(years))], separators=(",", ":"))


def _unit_vector(embedding: Sequence[float]) -> NDArray[np.float64]:
    vector = np.array(embedding, dtype="<f8")
    scale = np.max(np.abs(vector), initial=0)
    if vector.ndim != 1 or not scale or not math.isfinite(scale):
        raise ValueError("expected a finite, nonzero query embedding")
    vector /= scale
    vector /= np.linalg.norm(vector)
    return vector


def _unpack(entry: bytes | str) -> tuple[bytes, bytes]:
    raw = entry.encode("utf-8") if isinstance(entry, str) else entry
    packed, _, response_json = raw.partition(b"\n")
    return packed, response_json


class SemanticCache:
    """A shared Redis client stays owned by the caller that injected it."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        redis_client: redis.Redis | None = None,
        threshold: float = 0.96,
    ) -> None:
        if not -1 <= threshold <= 1:
            raise ValueError("cosine threshold must be between -1 and 1")
        self.threshold = threshold
        self._owns_client = redis_client is None
        if redis_client is None:
            try:
                redis_client = redis.Redis.from_url(
                    (settings or get_settings()).redis_url,
                    socket_connect_timeout=1.0,
                    socket_timeout=1.0,
                    retry=Retry(NoBackoff(), 0),
                )
                redis_client.ping()
            except (redis.ConnectionError, redis.TimeoutError, OSError):
                if redis_client is not None:
                    redis_client.close()
                logger.warning(
                    "Redis is unreachable. Using an in-process fakeredis semantic cache."
                )
                redis_client = fakeredis.FakeRedis()
        self._client = redis_client
        self.backend = "fakeredis" if isinstance(redis_client, fakeredis.FakeRedis) else "redis"

    def store(
        self,
        query: str,
        query_embedding: Sequence[float],
        metadata_key: MetadataKey,
        response: QueryResponse,
    ) -> None:
        normalized = " ".join(query.casefold().split())
        # Packed doubles avoid parsing thousands of decimal literals per candidate. Base64
        # also works with shared Redis clients configured to decode responses as text.
        packed = b64encode(_unit_vector(query_embedding).tobytes()).decode("ascii")
        entry = packed + "\n" + response.model_dump_json()
        # One HSET replaces both the vector and its response, including across workers.
        self._client.hset(_partition(metadata_key), normalized, entry)

    def lookup(
        self, query: str, query_embedding: Sequence[float], metadata_key: MetadataKey
    ) -> QueryResponse | None:
        start = perf_counter()
        key = _partition(metadata_key)
        vector = _unit_vector(query_embedding)
        packed = b64encode(vector.tobytes())
        normalized = " ".join(query.casefold().split())
        exact = self._client.hget(key, normalized)
        if exact is not None:
            stored, response_json = _unpack(exact)
            if stored == packed:
                return self._hit(response_json, start)

        best_score = -math.inf
        best_response = None
        for entry in self._client.hvals(key):
            stored, response_json = _unpack(entry)
            if stored == packed:
                return self._hit(response_json, start)
            candidate = np.frombuffer(b64decode(stored), dtype="<f8")
            if candidate.size != vector.size:
                continue
            score = float(vector @ candidate)
            if score >= self.threshold and score > best_score:
                best_score, best_response = score, response_json
        if best_response is not None:
            return self._hit(best_response, start)
        self._client.hincrby(_STATS, "misses", 1)
        return None

    def _hit(self, response_json: bytes, start: float) -> QueryResponse:
        response = QueryResponse.model_validate_json(response_json)
        response.cache_hit = True
        response.token_usage = TokenUsage(estimated_cost_usd=0.0)
        self._client.hincrby(_STATS, "hits", 1)
        response.latency_ms = (perf_counter() - start) * 1000
        return response

    def stats(self) -> dict[str, int | float | str]:
        hits, misses = (int(n or 0) for n in self._client.hmget(_STATS, ["hits", "misses"]))
        return {
            "hits": hits,
            "misses": misses,
            "hit_rate": hits / (hits + misses) if hits + misses else 0.0,
            "backend": self.backend,
        }

    def clear(self) -> None:
        keys = list(self._client.scan_iter(match=_PREFIX + "*"))
        if keys:
            self._client.delete(*keys)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
