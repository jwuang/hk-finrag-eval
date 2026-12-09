"""Compare Layer 1 retrieval quality and local cross-encoder latency."""

from __future__ import annotations

import argparse
import csv
import gc
import sys
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, median, quantiles
from time import perf_counter

import httpx
from openai import OpenAI

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.metrics import compute_retrieval_metrics
from eval.run_ablation import BENCHMARKS, RETRIEVAL, _mean, _table, read_traces
from eval.validate_benchmark import atomic_text, read_samples
from src.config import BASE_RERANKER, Settings
from src.retrieval.hybrid_retriever import HybridRetriever, QueryMetadata, reciprocal_rank_fusion
from src.retrieval.reranker import CrossEncoderReranker, FinancialQueryExpander, expand_abbreviations
from src.retrieval.vector_store import VectorStore, _embedding_input
from src.schemas import EvalSample, QuestionCategory, RetrievalResult
from src.utils.device import detect_device
from src.utils.openai_client import OpenAIClient

TOP_K = 10
POOL_K = 20
MODELS = {"v3_base": BASE_RERANKER, "v3_m3": "BAAI/bge-reranker-v2-m3"}
METRIC_COLUMNS = tuple(key.replace("@", "_at_") for key in RETRIEVAL)
LATENCY_COLUMNS = tuple(
    f"{stage}_{stat}_ms" for stage in ("rerank", "retrieval") for stat in ("p50", "p95", "mean")
)
GROUP_COLUMNS = ("scope", "benchmark", "category", "variant")
CONFIG_COLUMNS = ("model_name", "device", "batch_size")
CSV_COLUMNS = (*GROUP_COLUMNS, *CONFIG_COLUMNS, "sample_count", *METRIC_COLUMNS, *LATENCY_COLUMNS)
SummaryRow = dict[str, str | float | int | None]


@dataclass
class RankedQuery:
    sample: EvalSample
    hits: list[RetrievalResult]
    retrieval_ms: float
    rerank_ms: float | None = None


@dataclass
class CandidatePool:
    sample: EvalSample
    hits: list[RetrievalResult]
    pool_ms: float


def _deny_openai_request(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        403,
        json={"error": {"message": "OpenAI cache miss in --strict-cache-only mode"}},
        request=request,
    )


def _prepare_queries(
    samples: Sequence[EvalSample], client: OpenAIClient, hybrid: HybridRetriever
) -> tuple[list[RankedQuery], list[CandidatePool]]:
    expander = FinancialQueryExpander(client, use_llm_expansion=True)
    baseline, pools = [], []
    for sample in samples:
        question = sample.question
        vector = client.embed_texts([_embedding_input(question)]).embeddings[0]

        start = perf_counter()
        routed = hybrid.route_query(question)
        hits, _ = hybrid.retrieve_with_meta(
            question, query_vector=vector, metadata=routed, top_k=TOP_K
        )
        baseline.append(RankedQuery(sample, hits, (perf_counter() - start) * 1000))

        start = perf_counter()
        searches = expander.expand(question)
        # Match FinRAGPipeline._reranked, including the original ranking for single searches.
        primary = expand_abbreviations(question)
        rankings = []
        for search in searches:
            metadata = routed
            if search not in (question, primary):
                sub = hybrid.route_query(search)
                metadata = QueryMetadata(
                    sub.company or routed.company, sub.fiscal_years or routed.fiscal_years
                )
            hits, _ = hybrid.retrieve_with_meta(
                search, query_vector=vector, metadata=metadata, top_k=POOL_K
            )
            rankings.append(hits)
        pool = rankings[0] if len(rankings) == 1 else reciprocal_rank_fusion(rankings, top_k=POOL_K)
        pools.append(CandidatePool(sample, pool, (perf_counter() - start) * 1000))
    return baseline, pools


def _score_pools(
    pools: Sequence[CandidatePool], model_name: str, batch_size: int | None
) -> list[RankedQuery]:
    if not pools:
        return []

    import torch

    reranker = CrossEncoderReranker(top_n=POOL_K, model_name=model_name, batch_size=batch_size)
    try:
        warmup = next((pool for pool in pools if pool.hits), pools[0])
        reranker.rerank(warmup.sample.question, warmup.hits, top_k=TOP_K)
        rankings = []
        for pool in pools:
            start = perf_counter()
            hits = reranker.rerank(pool.sample.question, pool.hits, top_k=TOP_K)
            rerank_ms = (perf_counter() - start) * 1000
            rankings.append(RankedQuery(pool.sample, hits, pool.pool_ms + rerank_ms, rerank_ms))
        return rankings
    finally:
        del reranker
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _latency_stats(stage: str, latencies: Sequence[float]) -> dict[str, float | None]:
    p50 = median(latencies) if latencies else None
    p95 = quantiles(latencies, n=20, method="inclusive")[-1] if len(latencies) > 1 else p50
    return {
        f"{stage}_p50_ms": p50,
        f"{stage}_p95_ms": p95,
        f"{stage}_mean_ms": fmean(latencies) if latencies else None,
    }


def _summarize(
    rankings: dict[str, list[RankedQuery]], device: str, batch_size: int
) -> list[SummaryRow]:
    rows = []
    for variant, ranked in rankings.items():
        scored = [
            (
                query,
                compute_retrieval_metrics(
                    query.hits, query.sample.doc_name, query.sample.evidence_pages, ks=(3, 5, 10)
                ),
            )
            for query in ranked
        ]
        for benchmark in ("combined", *BENCHMARKS):
            for category in ("all", *QuestionCategory):
                group = [
                    (query, scores)
                    for query, scores in scored
                    if (benchmark == "combined" or query.sample.source == benchmark)
                    and (category == "all" or query.sample.category == category)
                ]
                row: SummaryRow = {
                    "scope": "overall" if category == "all" else "category",
                    "benchmark": benchmark,
                    "category": category,
                    "variant": variant,
                    "model_name": MODELS.get(variant, "none"),
                    "device": "cpu" if variant == "v2" else device,
                    "batch_size": None if variant == "v2" else batch_size,
                    "sample_count": len(group),
                }
                for key, column in zip(RETRIEVAL, METRIC_COLUMNS, strict=True):
                    row[column] = _mean(scores[key] for _, scores in group)
                rerank_ms = [query.rerank_ms for query, _ in group if query.rerank_ms is not None]
                row.update(_latency_stats("rerank", rerank_ms))
                row.update(_latency_stats("retrieval", [query.retrieval_ms for query, _ in group]))
                rows.append(row)
    return rows


def _trace_parity(rankings: Sequence[RankedQuery], traces_dir: Path) -> str:
    traces = {
        benchmark: read_traces(traces_dir / f"{benchmark}_v4.jsonl")
        for benchmark in BENCHMARKS
    }
    exact = 0
    mismatched, missing = [], []
    for query in rankings:
        trace = traces[query.sample.source].get(query.sample.id)
        if trace is None:
            missing.append(query.sample.id)
        elif [hit.chunk.chunk_id for hit in query.hits[:5]] == [
            page.chunk_id for page in trace.retrieved_pages[:5]
        ]:
            exact += 1
        else:
            mismatched.append(query.sample.id)
    return "\n".join(
        (
            f"v3_base top-5 trace parity against CPU v4: {exact}/{len(rankings)} exact matches",
            f"Mismatched sample IDs: {', '.join(mismatched) or 'none'}",
            f"Missing trace sample IDs: {', '.join(missing) or 'none'}",
        )
    )


def _write_outputs(
    rows: Sequence[SummaryRow], output_csv: Path, output_md: Path, parity: str | None
) -> None:
    with atomic_text(output_csv) as out:
        writer = csv.DictWriter(out, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    quality = {key: key for key in (*GROUP_COLUMNS, "sample_count", *METRIC_COLUMNS)}
    latency = {key: key for key in (*GROUP_COLUMNS, *CONFIG_COLUMNS, *LATENCY_COLUMNS)}
    with atomic_text(output_md) as out:
        out.write(
            "# GPU reranker comparison\n\n"
            "v2 uses table-aware hybrid RRF. Both v3 variants rerank the same candidate pool.\n\n"
            "Retrieval timings exclude query embedding. For v3, retrieval includes query "
            "expansion, pool retrieval and reranking. Rerank timings exclude model load and warmup.\n\n"
            f"## Retrieval quality\n\n{_table(rows, quality)}\n\n"
            f"## Latency\n\n{_table(rows, latency)}\n"
        )
        if parity is not None:
            out.write("\n## Trace parity\n\n" + "\n\n".join(parity.splitlines()) + "\n")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-csv", type=Path, default=Settings.results_dir / "gpu_reranker_comparison.csv"
    )
    parser.add_argument(
        "--output-md", type=Path, default=Settings.results_dir / "gpu_reranker_comparison.md"
    )
    parser.add_argument("--batch-size", type=int, help="Override the device's default batch size")
    parser.add_argument(
        "--strict-cache-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require cached OpenAI embeddings and query expansions",
    )
    parser.add_argument("--check-trace-parity", action="store_true")
    args = parser.parse_args(argv)
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.output_csv.resolve() == args.output_md.resolve():
        parser.error("--output-csv and --output-md must refer to different files")

    samples = [
        sample
        for filename in BENCHMARKS.values()
        for sample in read_samples(Settings.benchmarks_dir / filename)
    ]
    with ExitStack() as resources:
        sdk = None
        if args.strict_cache_only:
            http_client = resources.enter_context(
                httpx.Client(transport=httpx.MockTransport(_deny_openai_request), trust_env=False)
            )
            sdk = resources.enter_context(
                OpenAI(
                    api_key="cache-only",
                    base_url="https://api.openai.com/v1",
                    http_client=http_client,
                    max_retries=0,
                )
            )
        client = resources.enter_context(OpenAIClient(client=sdk))
        store = resources.enter_context(VectorStore(client=client))
        baseline, pools = _prepare_queries(samples, client, HybridRetriever(store))
        if args.strict_cache_only and client.session_usage.api_calls != 0:
            raise AssertionError("Expected zero OpenAI API calls in --strict-cache-only mode")

    device = detect_device()
    batch_size = args.batch_size if args.batch_size is not None else (4 if device == "cpu" else 16)
    rankings = {"v2": baseline}
    for variant, model_name in MODELS.items():
        rankings[variant] = _score_pools(pools, model_name, args.batch_size)
    rows = _summarize(rankings, device, batch_size)
    parity = None
    if args.check_trace_parity:
        parity = _trace_parity(rankings["v3_base"], Settings.results_dir / "traces")
        print(parity)
    _write_outputs(rows, args.output_csv, args.output_md, parity)


if __name__ == "__main__":
    main()
