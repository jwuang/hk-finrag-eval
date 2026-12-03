"""Persistent dense indices. Share one VectorStore per local Qdrant directory."""

from __future__ import annotations

import argparse
import ctypes
import gc
import sys
from collections import deque
from collections.abc import Generator, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from itertools import islice
from pathlib import Path
from threading import RLock
from types import TracebackType
from typing import Self
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models
from tqdm import tqdm

from src.config import get_settings
from src.schemas import Chunk, RetrievalResult
from src.utils.openai_client import OpenAIClient

V1_COLLECTION = "v1_naive"
V2_COLLECTION = "v2_table_aware"
COLLECTION_VERSIONS = {V1_COLLECTION: "v1", V2_COLLECTION: "v2"}
MAX_EMBED_BYTES = 8191


def trim_heap() -> None:
    """Collect garbage and ask glibc to release unused heap pages."""
    gc.collect()
    if sys.platform == "linux":
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass


_trim_heap = trim_heap


def load_chunks(collection_name: str, parsed_dir: Path | None = None) -> list[Chunk]:
    version = COLLECTION_VERSIONS[collection_name]
    directory = parsed_dir or get_settings().parsed_dir
    chunks = []
    for corpus in ("financebench", "hkex"):
        with (directory / f"{corpus}_{version}.jsonl").open(encoding="utf-8") as source:
            chunks.extend(Chunk.model_validate_json(line) for line in source if line.strip())
    return chunks


def _embedding_input(text: str) -> str:
    # A byte-level BPE uses at most one token per UTF-8 byte, even on dense tables or CJK.
    return text[:MAX_EMBED_BYTES].encode("utf-8")[:MAX_EMBED_BYTES].decode("utf-8", errors="ignore")


def _embedded_batches(
    client: OpenAIClient, model: str, chunks: Sequence[Chunk], batch_size: int, max_workers: int
) -> Generator[tuple[Sequence[Chunk], list[list[float]]], None, None]:
    def embed(offset: int) -> tuple[Sequence[Chunk], list[list[float]]]:
        batch = chunks[offset : offset + batch_size]
        result = client.embed_texts(
            [_embedding_input(chunk.text) for chunk in batch], model=model, batch_size=batch_size
        )
        return batch, result.embeddings

    offsets = iter(range(0, len(chunks), batch_size))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        # Bound resident vectors and preserve input order for repeated point IDs.
        pending = deque(pool.submit(embed, offset) for offset in islice(offsets, max_workers))
        while pending:
            batch = pending.popleft().result()
            if (offset := next(offsets, None)) is not None:
                pending.append(pool.submit(embed, offset))
            yield batch


def _index_dimension(config: models.CollectionConfig, model: str) -> int | None:
    params = config.params.vectors
    if (
        isinstance(params, models.VectorParams)
        and params.distance == models.Distance.COSINE
        and (config.metadata or {}).get("embedding_model") == model
    ):
        return params.size
    return None


def _payload_filter(
    company: str | None, fiscal_years: Sequence[int] | None, doc_name: str | None
) -> models.Filter | None:
    conditions = [
        models.FieldCondition(key=key, match=models.MatchValue(value=value))
        for key, value in (("company", company), ("doc_name", doc_name))
        if value is not None
    ]
    if fiscal_years:
        conditions.append(
            models.FieldCondition(key="fiscal_year", match=models.MatchAny(any=list(fiscal_years)))
        )
    return models.Filter(must=conditions) if conditions else None


class VectorStore:
    """Own the directory lock. An injected OpenAI client remains owned by its caller."""

    def __init__(self, path: str | Path | None = None, client: OpenAIClient | None = None) -> None:
        self.settings = client.settings if client is not None else get_settings()
        self._client = client
        self._owns_client = client is None
        self._lock = RLock()
        self._closed = False
        qdrant_path = str(path or self.settings.qdrant_db_dir)
        self.qdrant = QdrantClient(path=qdrant_path, force_disable_check_same_thread=True)
        if qdrant_path != ":memory:":
            _trim_heap()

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
            if not self._closed:
                self.qdrant.close()
                if self._owns_client and self._client is not None:
                    self._client.close()
                self._closed = True

    def _embedding_client(self) -> OpenAIClient:
        with self._lock:
            if self._closed:
                raise RuntimeError("VectorStore is closed")
            if self._client is None:
                self._client = OpenAIClient(self.settings)
            return self._client

    def embed_query(self, query: str) -> list[float]:
        if not query.strip():
            raise ValueError("query must contain text")
        return self._embedding_client().embed_texts([_embedding_input(query)]).embeddings[0]

    def collection_count(self, collection_name: str) -> int:
        with self._lock:
            if not self.qdrant.collection_exists(collection_name):
                return 0
            return self.qdrant.count(collection_name).count

    def _prepare_collection(self, name: str, model: str, dimension: int, rebuild: bool) -> None:
        metadata = {"embedding_model": model, "index_complete": False}
        if self.qdrant.collection_exists(name):
            config = self.qdrant.get_collection(name).config
            if not rebuild and _index_dimension(config, model) == dimension:
                self.qdrant.update_collection(name, metadata=metadata)
                return
            self.qdrant.delete_collection(name)
        self.qdrant.create_collection(
            name,
            vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
            metadata=metadata,
        )

    def index_chunks(
        self,
        collection_name: str,
        chunks: Iterable[Chunk],
        *,
        rebuild: bool = False,
        batch_size: int = 64,
        max_workers: int = 6,
    ) -> int:
        """Upsert in input order. Resubmit the corpus to resume an interrupted build."""
        if min(batch_size, max_workers) < 1:
            raise ValueError("batch_size and max_workers must be positive")
        if not isinstance(chunks, Sequence):
            chunks = list(chunks)
        if not chunks:
            if rebuild:
                raise ValueError("an empty rebuild cannot determine the vector dimension")
            return self.collection_count(collection_name)
        model = self.settings.openai_embed_model
        dimension = None
        with (
            self._lock,
            tqdm(total=len(chunks), desc=collection_name, unit="chunk") as progress,
            closing(
                _embedded_batches(self._embedding_client(), model, chunks, batch_size, max_workers)
            ) as batches,
        ):
            for batch, vectors in batches:
                if len(vectors) != len(batch):
                    raise ValueError("expected one embedding per chunk")
                size = len(vectors[0]) if dimension is None else dimension
                if not size or any(len(vector) != size for vector in vectors):
                    raise ValueError("inconsistent embedding dimensions in the index build")
                if dimension is None:
                    self._prepare_collection(collection_name, model, size, rebuild)
                    dimension = size
                points = models.Batch(
                    ids=[str(uuid5(NAMESPACE_URL, chunk.chunk_id)) for chunk in batch],
                    vectors=vectors,
                    payloads=[chunk.model_dump() for chunk in batch],
                )
                self.qdrant.upsert(collection_name, points=points, wait=True)
                progress.update(len(batch))
            self.qdrant.update_collection(collection_name, metadata={"index_complete": True})
            return self.collection_count(collection_name)

    def search(
        self,
        collection_name: str,
        query: str | None = None,
        *,
        top_k: int = 5,
        company: str | None = None,
        fiscal_years: Sequence[int] | None = None,
        doc_name: str | None = None,
        query_vector: Sequence[float] | None = None,
    ) -> list[RetrievalResult]:
        """Search with text or a reusable vector from the active embedding model."""
        if top_k <= 0:
            return []
        with self._lock:
            collection = self.qdrant.get_collection(collection_name)
            config = collection.config
            if (config.metadata or {}).get("index_complete") is False:
                raise ValueError(f"incomplete index {collection_name!r}. Rerun its build.")
            dimension = _index_dimension(config, self.settings.openai_embed_model)
            if dimension is None:
                raise ValueError(
                    f"embedding model mismatch for {collection_name!r}. Rebuild the index."
                )
            vector = (
                list(query_vector) if query_vector is not None else self.embed_query(query or "")
            )
            if len(vector) != dimension:
                raise ValueError(
                    f"embedding dimension mismatch for {collection_name!r}: "
                    f"index expects {dimension}, query has {len(vector)}"
                )
            filters = _payload_filter(company, fiscal_years, doc_name)
            limit = top_k + 1
            while True:
                hits = self.qdrant.query_points(
                    collection_name,
                    query=vector,
                    limit=limit,
                    query_filter=filters,
                    with_payload=True,
                    with_vectors=False,
                ).points
                # Local Qdrant can return equal scores in a different order after reopening.
                # Include the entire cutoff tie before choosing by stable chunk ID.
                if len(hits) < limit or hits[-1].score < hits[top_k - 1].score:
                    break
                if collection.points_count is not None and limit >= collection.points_count:
                    break
                limit *= 2
        candidates = [(hit.score, Chunk.model_validate(hit.payload)) for hit in hits]
        candidates.sort(key=lambda item: (-item[0], item[1].chunk_id))
        return [
            RetrievalResult(chunk=chunk, rank=rank, score=score)
            for rank, (score, chunk) in enumerate(candidates[:top_k], 1)
        ]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build local Qdrant collections from parsed filings"
    )
    parser.add_argument("--build", action="store_true", required=True)
    parser.add_argument(
        "--rebuild", action="store_true", help="Replace even a compatible collection"
    )
    parser.add_argument("--collection", choices=("all", *COLLECTION_VERSIONS), default="all")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    names = COLLECTION_VERSIONS if args.collection == "all" else [args.collection]
    with VectorStore() as store:
        for name in names:
            count = store.index_chunks(
                name, load_chunks(name), rebuild=args.rebuild, max_workers=args.workers
            )
            print(f"{name}: {count:,} points")


if __name__ == "__main__":
    main()
