"""Financial query expansion, cross-encoder reranking and the Gate 4 retrieval comparison."""

from __future__ import annotations

import argparse
import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from functools import partial
from itertools import zip_longest
from pathlib import Path
from statistics import fmean
from threading import Lock

from pydantic import BaseModel

from eval.metrics import compute_retrieval_metrics
from eval.validate_benchmark import read_samples
from src.config import get_settings
from src.retrieval.hybrid_retriever import (
    HybridRetriever,
    QueryMetadata,
    fiscal_years_in,
    reciprocal_rank_fusion,
)
from src.retrieval.vector_store import V1_COLLECTION, V2_COLLECTION, VectorStore
from src.schemas import EvalSample, QuestionCategory, RetrievalResult
from src.utils.device import detect_device, resolve_reranker_model
from src.utils.openai_client import OpenAIClient

Scorer = Callable[[list[tuple[str, str]]], Iterable[float]]


def _sigmoid(logit: float) -> float:
    tail = math.exp(-abs(logit))
    value = 1 / (1 + tail) if logit >= 0 else tail / (1 + tail)
    # Finite extreme logits can round to exactly 0 or 1 in double precision.
    return min(math.nextafter(1.0, 0.0), max(math.nextafter(0.0, 1.0), value))


class CrossEncoderReranker:
    """Score only the leading candidates. An injected scorer must return raw logits."""

    def __init__(
        self,
        *,
        top_n: int = 20,
        scorer: Scorer | None = None,
        model_name: str | None = None,
        batch_size: int | None = None,
    ) -> None:
        if top_n < 1:
            raise ValueError("top_n must be positive")
        if batch_size is not None and batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.top_n = top_n
        self.model_name = model_name
        self.batch_size = batch_size
        self._scorer = scorer
        self._load_lock = Lock()
        self._infer_lock = Lock()

    def _get_scorer(self) -> Scorer:
        with self._load_lock:
            if self._scorer is None:
                from sentence_transformers import CrossEncoder
                from torch.nn import Identity

                device = detect_device()
                configured = (
                    self.model_name if self.model_name is not None else get_settings().reranker_model
                )
                name = resolve_reranker_model(configured, device)
                # Request logits explicitly. Single-label CrossEncoders can default to sigmoid.
                model = CrossEncoder(name, device=device, activation_fn=Identity())
                batch_size = (
                    self.batch_size if self.batch_size is not None else (4 if device == "cpu" else 16)
                )
                self._scorer = partial(model.predict, batch_size=batch_size, show_progress_bar=False)
            return self._scorer

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievalResult],
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        pool = candidates[: self.top_n]
        if not pool or top_k <= 0:
            return []
        pairs = [(query, hit.chunk.text) for hit in pool]
        with self._infer_lock:
            logits = [float(value) for value in self._get_scorer()(pairs)]
        if not all(math.isfinite(value) for value in logits):
            raise ValueError("cross-encoder returned a non-finite logit")
        ordered = sorted(zip(logits, pool, strict=True), key=lambda item: -item[0])
        return [
            RetrievalResult(chunk=hit.chunk, rank=rank, score=_sigmoid(logit))
            for rank, (logit, hit) in enumerate(ordered[:top_k], 1)
        ]


_ABBREVIATIONS = {
    "yoy": "year-over-year",
    "qoq": "quarter-over-quarter",
    "fcf": "free cash flow",
    "sg&a": "selling general and administrative",
    "capex": "capital expenditure",
    "eps": "earnings per share",
    "ads": "American Depositary Share",
    "md&a": "Management Discussion and Analysis",
    "ebitda": "earnings before interest taxes depreciation and amortization",
    "cet1": "common equity tier 1",
    "roe": "return on equity",
    "roa": "return on assets",
    "nim": "net interest margin",
    "d&a": "depreciation and amortization",
    "opex": "operating expenses",
    "pbt": "profit before tax",
    "pat": "profit after tax",
}
_ABBREVIATION = re.compile(
    r"(?<![\w&])(?:" + "|".join(map(re.escape, _ABBREVIATIONS)) + r")(?![\w&])"
)
_MULTI_HOP = re.compile(
    r"\b(?:compar(?:e[ds]?|ing|ison)|versus|vs|reconcil\w*|(?:difference|relationship) between|"
    r"exceed(?:ed)?|explain (?:why|how)|what drove|drivers? of|contribut(?:e[ds]?|ing) to|"
    r"(?:affect|impact)(?:ed)?|and (?:what|which|how|why|explain|identify|calculate)|"
    r"using\b.{0,60}\b(?:conversion|ratio|definition))\b",
    re.IGNORECASE,
)


def expand_abbreviations(query: str) -> str:
    folded = query.casefold()
    phrases = dict.fromkeys(_ABBREVIATIONS[abbr] for abbr in _ABBREVIATION.findall(folded))
    additions = [phrase for phrase in phrases if phrase.casefold() not in folded]
    return f"{query} ({', '.join(additions)})" if additions else query


def is_multi_hop_query(query: str) -> bool:
    return len(fiscal_years_in(query)) > 1 or query.count("?") > 1 or bool(_MULTI_HOP.search(query))


class SearchQueries(BaseModel):
    sub_queries: list[str]


class FinancialQueryExpander:
    def __init__(
        self,
        client: OpenAIClient | None = None,
        *,
        use_llm_expansion: bool = False,
    ) -> None:
        self.client = client
        self.use_llm_expansion = use_llm_expansion

    def expand(self, query: str) -> list[str]:
        """Keep the enriched original first and add up to two distinct evidence searches."""
        original = expand_abbreviations(query)
        searches = [original]
        if self.use_llm_expansion and self.client is not None and is_multi_hop_query(query):
            response = self.client.parse_structured(
                [
                    {
                        "role": "system",
                        "content": (
                            "Split the financial question into at most two concise search queries for "
                            "distinct pieces of evidence in annual reports. Keep the company and relevant "
                            "fiscal years. Return search queries without answering the question."
                        ),
                    },
                    {"role": "user", "content": original},
                ],
                SearchQueries,
                model=self.client.settings.openai_gen_model,
                temperature=0.0,
            )
            seen = {query.strip().casefold(), original.strip().casefold()}
            for text in response.parsed.sub_queries:
                search = expand_abbreviations(" ".join(text.split()))
                if search and search.casefold() not in seen:
                    searches.append(search)
                    seen.add(search.casefold())
                    if len(searches) == 3:
                        break
        return searches

    def retrieve(
        self,
        query: str,
        hybrid: HybridRetriever,
        reranker: CrossEncoderReranker,
        *,
        top_k: int = 5,
        query_vector: Sequence[float] | None = None,
    ) -> list[RetrievalResult]:
        if top_k <= 0:
            return []
        scope = hybrid.route_query(query)
        rankings = []
        for search in self.expand(query):
            # A focused sub-query may omit qualifiers that were present in the original.
            sub = hybrid.route_query(search)
            metadata = QueryMetadata(
                sub.company or scope.company, sub.fiscal_years or scope.fiscal_years
            )
            rankings.append(
                hybrid.retrieve(
                    search,
                    top_k=reranker.top_n,
                    metadata=metadata,
                    query_vector=query_vector if search == query else None,
                )
            )
        pool = (
            reciprocal_rank_fusion(rankings, top_k=reranker.top_n)
            if len(rankings) > 1
            else rankings[0]
        )
        return reranker.rerank(query, pool, top_k=top_k)


def select_smoke_samples(count: int, benchmarks_dir: Path | None = None) -> list[EvalSample]:
    """Round-robin over source and question category, with stable sampling within each stratum."""
    directory = benchmarks_dir or get_settings().benchmarks_dir
    groups = defaultdict(list)
    for filename in ("hkex_verified.jsonl", "financebench_eval.jsonl"):
        for sample in read_samples(directory / filename):
            if (
                sample.is_answerable
                and sample.evidence_pages
                and sample.category != QuestionCategory.UNANSWERABLE
            ):
                groups[sample.source, sample.category].append(sample)
    rng = random.Random(42)
    strata = []
    for category in (
        QuestionCategory.DIRECT_LOOKUP,
        QuestionCategory.NUMERICAL_REASONING,
        QuestionCategory.MULTI_HOP,
    ):
        for source in ("hkex", "financebench"):
            group = sorted(groups[source, category], key=lambda s: s.id)
            rng.shuffle(group)
            strata.append(group)
    ordered = [sample for row in zip_longest(*strata) for sample in row if sample is not None]
    if not 1 <= count <= len(ordered):
        raise ValueError(f"smoke sample count must be between 1 and {len(ordered)}")
    return ordered[:count]


def smoke_eval(
    samples: Sequence[EvalSample],
    store: VectorStore,
    hybrid: HybridRetriever,
    reranker: CrossEncoderReranker,
) -> None:
    expander = FinancialQueryExpander(use_llm_expansion=False)
    scores: dict[str, dict[str, list[float]]] = {v: defaultdict(list) for v in ("v1", "v2", "v3")}
    for sample in samples:
        query = sample.question
        vector = store.embed_query(query)
        rankings = {
            "v1": store.search(V1_COLLECTION, query_vector=vector, top_k=5),
            "v2": hybrid.retrieve(query, query_vector=vector, top_k=5),
            "v3": expander.retrieve(query, hybrid, reranker, query_vector=vector, top_k=5),
        }
        for version, hits in rankings.items():
            metrics = compute_retrieval_metrics(
                hits, sample.doc_name, sample.evidence_pages, ks=(5,)
            )
            for name, value in metrics.items():
                if value is not None:
                    scores[version][name].append(value)
    counts = Counter(sample.source for sample in samples)
    print(
        f"Layer 1 retrieval on {len(samples)} questions (HKEX {counts['hkex']}, FinanceBench {counts['financebench']})"
    )
    print(f"{'Version':<9}{'Doc Recall@5':>15}{'Page Recall@5':>15}{'MRR@5':>10}{'NDCG@5':>10}")
    for version, metrics in scores.items():
        print(
            f"{version:<9}{fmean(metrics['doc_recall@5']):>15.4f}{fmean(metrics['page_recall@5']):>15.4f}"
            f"{fmean(metrics['mrr@5']):>10.4f}{fmean(metrics['ndcg@5']):>10.4f}"
        )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare dense, hybrid and reranked retrieval")
    parser.add_argument("--smoke-eval", type=int, metavar="N", required=True)
    args = parser.parse_args(argv)
    samples = select_smoke_samples(args.smoke_eval)
    with VectorStore() as store:
        if not all(store.collection_count(name) for name in (V1_COLLECTION, V2_COLLECTION)):
            parser.error("build both collections with python -m src.retrieval.vector_store --build")
        smoke_eval(samples, store, HybridRetriever(store), CrossEncoderReranker())


if __name__ == "__main__":
    main()
