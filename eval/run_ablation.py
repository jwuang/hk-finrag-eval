"""Run the four FinRAG stages sequentially, judging and checkpointing each cold answer."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import deque
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from pathlib import Path
from statistics import fmean
from threading import Lock
from time import perf_counter
from typing import Any, Literal, Self, TextIO
from uuid import uuid4

import redis
from pydantic import BaseModel, FiniteFloat, ValidationError, model_validator

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.metrics import (
    compute_retrieval_metrics,
    compute_system_metrics,
    false_refusal_rate_item,
    llm_judge_eval,
    numeric_accuracy,
    refusal_accuracy,
)
from eval.validate_benchmark import atomic_text, read_samples
from src.config import Settings
from src.generation.pipeline import FinRAGPipeline, PipelineTrace, format_excerpts
from src.generation.semantic_cache import _STATS, SemanticCache
from src.schemas import EvalSample, LLMJudgeOutput, PipelineVersion, QueryResponse, QuestionCategory
from src.utils.openai_client import OpenAIClient

BENCHMARKS = {"financebench": "financebench_eval.jsonl", "hkex": "hkex_verified.jsonl"}
RETRIEVAL = tuple(
    f"{metric}@{k}" for metric in ("doc_recall", "page_recall") for k in (3, 5, 10)
) + (
    "mrr@5",
    "ndcg@5",
)


class RetrievedPage(BaseModel):
    doc_name: str
    page_num: int
    chunk_id: str
    score: FiniteFloat


class TraceRow(BaseModel):
    sample_id: str
    benchmark: Literal["financebench", "hkex"]
    version: PipelineVersion
    category: QuestionCategory
    company: str
    doc_name: str
    question: str
    is_answerable: bool
    gold_answer: str
    gold_numeric: FiniteFloat | None
    gold_unit: str | None
    evidence_pages: list[int]
    retrieved_pages: list[RetrievedPage]
    top_rerank_score: FiniteFloat | None
    response: QueryResponse
    retrieval_metrics: dict[str, FiniteFloat | None]
    numeric_accuracy: FiniteFloat | None = None
    refusal_accuracy: FiniteFloat | None = None
    false_refusal: FiniteFloat | None = None
    judge: LLMJudgeOutput
    cache_mode: Literal["cold", "warm"]
    cache_backend: str | None = None

    @model_validator(mode="after")
    def _score_answer(self) -> Self:
        """Use the same deterministic metrics for new answers and resumed checkpoints."""
        response = self.response
        # v1–v3 recorded numbers parsed from prose. v4 emits structured model output.
        structured = self.version == PipelineVersion.V4
        self.numeric_accuracy = numeric_accuracy(
            response.answer,
            response.numeric_value if structured else None,
            response.unit if structured else None,
            self.gold_numeric,
            self.gold_unit,
            question_context=self.question if self.benchmark == "financebench" else None,
            gold_answer=self.gold_answer,
        )
        self.refusal_accuracy = refusal_accuracy(
            response.abstained, response.answer, self.is_answerable
        )
        self.false_refusal = false_refusal_rate_item(
            response.abstained, response.answer, self.is_answerable
        )
        return self


def read_traces(path: Path, *, repair_tail: bool = False) -> dict[str, TraceRow]:
    """Read complete records. A killed append can leave one torn final UTF-8/JSON line."""
    rows: dict[str, TraceRow] = {}
    if not path.exists():
        return rows
    with path.open("rb+" if repair_tail else "rb") as stream:
        while raw := stream.readline():
            if raw.strip():
                try:
                    row = TraceRow.model_validate_json(raw)
                except ValidationError as exc:
                    if raw.endswith(b"\n") or exc.errors()[0]["type"] != "json_invalid":
                        raise ValueError(
                            f"Invalid trace in {path} at byte {stream.tell() - len(raw)}"
                        ) from exc
                    if repair_tail:
                        stream.truncate(stream.tell() - len(raw))
                    break
                if row.sample_id in rows:
                    raise ValueError(f"Duplicate sample {row.sample_id!r} in {path}")
                rows[row.sample_id] = row
            if repair_tail and not raw.endswith(b"\n"):
                stream.write(b"\n")  # A complete last record can be missing only its newline.
    return rows


def _append(out: TextIO, row: TraceRow) -> None:
    out.write(row.model_dump_json() + "\n")
    out.flush()
    os.fsync(out.fileno())


def _grade(sample: EvalSample, trace: PipelineTrace, client: OpenAIClient) -> TraceRow:
    hits, response = trace.retrieved_chunks[:10], trace.response
    scores = compute_retrieval_metrics(hits, sample.doc_name, sample.evidence_pages)
    judge = llm_judge_eval(
        sample.question,
        sample.gold_answer,
        format_excerpts(hits[:5], response.version),
        response.answer,
        client=client,
        is_answerable=sample.is_answerable,
        gold_numeric=sample.gold_numeric,
        gold_unit=sample.unit,
    )
    return TraceRow(
        sample_id=sample.id,
        benchmark=sample.source,
        version=response.version,
        category=sample.category,
        company=sample.company,
        doc_name=sample.doc_name,
        question=sample.question,
        is_answerable=sample.is_answerable,
        gold_answer=sample.gold_answer,
        gold_numeric=sample.gold_numeric,
        gold_unit=sample.unit,
        evidence_pages=sample.evidence_pages,
        retrieved_pages=[
            RetrievedPage(
                **h.chunk.model_dump(include={"doc_name", "page_num", "chunk_id"}), score=h.score
            )
            for h in hits
        ],
        top_rerank_score=trace.top_rerank_score,
        response=response,
        retrieval_metrics={key: scores[key] for key in RETRIEVAL},
        judge=judge,
        cache_mode="cold",
    )


def _cold_pass(
    path: Path,
    missing: Sequence[EvalSample],
    version: PipelineVersion,
    pipeline: FinRAGPipeline,
    judge_client: OpenAIClient,
    workers: int,
) -> None:
    write_lock = Lock()
    with path.open("a", encoding="utf-8") as out, ThreadPoolExecutor(max_workers=workers) as pool:

        def grade_and_save(sample: EvalSample, trace: PipelineTrace) -> None:
            row = _grade(sample, trace, judge_client)
            with write_lock:
                _append(out, row)

        pending = deque()
        for sample in missing:
            if len(pending) == workers:
                pending.popleft().result()
            # Only this thread touches local Qdrant or the CrossEncoder.
            trace = pipeline.run_with_trace(
                sample.question, version=version, use_cache=False, retrieval_k=10
            )
            pending.append(pool.submit(grade_and_save, sample, trace))
        for future in pending:
            future.result()


class _ReplayHashes(redis.Redis):
    """Give the semantic cache's single-key hash commands a private Redis keyspace."""

    def __init__(self, backend: redis.Redis) -> None:
        super().__init__(connection_pool=backend.connection_pool)
        self._prefix = f"hk-finrag:replay:{uuid4().hex}:"
        self._keys: set[str] = set()

    def execute_command(self, command: str, key: str, *args: Any, **options: Any) -> Any:
        name = self._prefix + key
        result = super().execute_command(command, name, *args, **options)
        if command in {"HSET", "HINCRBY"} and name not in self._keys:
            self._keys.add(name)
            super().execute_command("EXPIRE", name, 86400)
        return result

    def clear_hashes(self) -> None:
        if self._keys:
            super().execute_command("DEL", *self._keys)
            self._keys.clear()


class _ReplayCache(SemanticCache):
    """Use the configured Redis/fakeredis backend for both private entries and counters."""

    def __init__(self) -> None:
        super().__init__()
        with ExitStack() as resources:
            resources.callback(self._client.close)
            self._hashes = resources.enter_context(_ReplayHashes(self._client))
            self._client = self._hashes
            resources.callback(self.clear)
            # Initialize the counter before timing the first hit.
            self._hashes.hset(_STATS, mapping={"hits": 0, "misses": 0})
            self._resources = resources.pop_all()

    def clear(self) -> None:
        self._hashes.clear_hashes()

    def close(self) -> None:
        self._resources.close()


def _warm_pass(
    path: Path, cold: Sequence[TraceRow], done: dict[str, TraceRow], pipeline: FinRAGPipeline
) -> None:
    with closing(_ReplayCache()) as cache, path.open("a", encoding="utf-8") as out:
        for row in cold:
            pipeline.seed_cache(row.question, row.response, cache)
        for row in cold:
            if row.sample_id in done:
                continue
            start = perf_counter()
            replay = pipeline.run_with_trace(
                row.question, version="v4", use_cache=True, semantic_cache=cache
            )
            elapsed_ms = (perf_counter() - start) * 1000
            response = replay.response
            timing = {"cache_hit", "latency_ms", "token_usage"}
            if not response.cache_hit or response.model_dump(
                exclude=timing
            ) != row.response.model_dump(exclude=timing):
                raise ValueError(
                    f"Warm replay did not return the seeded answer for {row.sample_id}"
                )
            # Preserve the cold evidence and grade for the identical answer. Time the whole replay.
            response = response.model_copy(update={"latency_ms": elapsed_ms})
            _append(
                out,
                row.model_copy(
                    update={
                        "response": response,
                        "cache_mode": "warm",
                        "cache_backend": cache.backend,
                    }
                ),
            )


def _mean(values: Iterable[float | None]) -> float | None:
    applicable = [value for value in values if value is not None]
    return fmean(applicable) if applicable else None


def _aggregate(
    rows: Sequence[TraceRow], scope: str, benchmark: str, category: str, version: str
) -> dict[str, Any]:
    system = compute_system_metrics([row.response for row in rows]).model_dump()
    result = {
        "scope": scope,
        "benchmark": benchmark,
        "category": category,
        "version": version,
        "sample_count": system.pop("sample_count"),
    }
    for key in RETRIEVAL:
        result[key.replace("@", "_at_")] = _mean(row.retrieval_metrics[key] for row in rows)
    result.update(
        numeric_accuracy=_mean(r.numeric_accuracy for r in rows),
        faithfulness=_mean(r.judge.faithfulness for r in rows),
        answer_correctness=_mean(r.judge.answer_correctness for r in rows),
        refusal_accuracy=_mean(r.refusal_accuracy for r in rows),
        false_refusal_rate=_mean(r.false_refusal for r in rows),
    )
    return {**result, **system}


def _table(rows: Sequence[dict[str, Any]], columns: dict[str, str]) -> str:
    lines = ["| " + " | ".join(columns.values()) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        cells = []
        for key in columns:
            value = row[key]
            if value is None:
                cells.append("N/A")
            elif isinstance(value, float):
                cells.append(
                    f"{value:,.4f}" if key == "est_cost_per_100_queries_usd" else f"{value:,.3f}"
                )
            elif key == "category":
                cells.append(value.replace("_", " ").capitalize())
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_summary(results_dir: Path) -> None:
    groups: list[dict[str, Any]] = []
    all_rows = []
    stages = [v.value for v in PipelineVersion] + ["v4_warm"]
    for benchmark in BENCHMARKS:
        for stage in stages:
            all_rows.extend(
                read_traces(results_dir / "traces" / f"{benchmark}_{stage}.jsonl").values()
            )
    for benchmark in ("combined", *BENCHMARKS):
        for stage in stages:
            subset = [
                r
                for r in all_rows
                if (benchmark == "combined" or r.benchmark == benchmark)
                and (f"{r.version}_warm" if r.cache_mode == "warm" else r.version) == stage
            ]
            groups.append(_aggregate(subset, "overall", benchmark, "all", stage))
            if stage != "v4_warm":
                for category in QuestionCategory:
                    groups.append(
                        _aggregate(
                            [r for r in subset if r.category == category],
                            "category",
                            benchmark,
                            category.value,
                            stage,
                        )
                    )
    with atomic_text(results_dir / "ablation_summary.csv") as out:
        writer = csv.DictWriter(out, fieldnames=list(groups[0]))
        writer.writeheader()
        writer.writerows(groups)

    names = {"combined": "Combined", "financebench": "FinanceBench", "hkex": "HKEX"}
    retrieval = {k.replace("@", "_at_"): k.replace("_recall", " R").upper() for k in RETRIEVAL}
    quality = {
        "numeric_accuracy": "Numeric accuracy",
        "faithfulness": "Faithfulness",
        "answer_correctness": "Answer correctness",
        "refusal_accuracy": "Refusal accuracy",
        "false_refusal_rate": "False refusal rate",
    }
    system = {
        "p50_ms": "P50 ms",
        "p95_ms": "P95 ms",
        "mean_ms": "Mean ms",
        "avg_prompt_tokens": "Prompt tokens/query",
        "avg_completion_tokens": "Completion tokens/query",
        "est_cost_per_100_queries_usd": "USD/100 queries",
        "cache_hit_rate": "Cache hit rate",
    }
    prefix = {"version": "Version", "sample_count": "N"}
    notes = [
        "# Ablation study",
        "Scores range from 0 to 1. The tables cover completed trace rows on disk. Each applicable query carries equal weight. N/A marks an empty denominator or unknown cost.",
        "Document recall measures recovery of the named filing. Page metrics require gold evidence pages. Retrieval uses up to ten ranked chunks. Generation and judging use the first five.",
        "Numeric accuracy uses questions with a gold number. Refusal accuracy uses questions with no supported answer. False refusal rate uses answerable questions.",
        "Cold queries bypass the semantic cache. Tokens and cost are incremental pipeline usage under the persistent OpenAI request cache. Judge calls are excluded. Warm rows carry the verified cold answer’s evidence and grade. Their latency covers routing, embedding lookup and semantic lookup.",
    ]
    backends = sorted({r.cache_backend for r in all_rows if r.cache_backend})
    if backends:
        notes.append("Warm replays used " + ", ".join(backends) + ".")
    for benchmark, label in names.items():
        overall = [r for r in groups if r["benchmark"] == benchmark and r["scope"] == "overall"]
        notes.append(f"## {label} overall")
        for heading, columns in (
            ("Retrieval", retrieval),
            ("Answer quality", quality),
            ("Latency and usage", system),
        ):
            notes.extend((f"### {heading}", _table(overall, {**prefix, **columns})))
    notes.append("## Category breakdown")
    for benchmark, label in names.items():
        cats = [
            r
            for cat in QuestionCategory
            for r in groups
            if r["benchmark"] == benchmark and r["category"] == cat
        ]
        notes.extend(
            (
                f"### {label}",
                _table(
                    cats,
                    {"category": "Category", **prefix, "page_recall_at_5": "Page R@5", **quality},
                ),
            )
        )
    with atomic_text(results_dir / "ablation_summary.md") as out:
        out.write("\n\n".join(notes) + "\n")


def run_ablation(
    *,
    benchmark: str = "all",
    versions: Sequence[PipelineVersion | str] = tuple(PipelineVersion),
    limit: int | None = None,
    overwrite: bool = False,
    skip_warm_cache: bool = False,
    judge_workers: int = 6,
    benchmarks_dir: Path = Settings.benchmarks_dir,
    results_dir: Path = Settings.results_dir,
    pipeline: FinRAGPipeline | None = None,
    judge_client: OpenAIClient | None = None,
) -> None:
    if judge_workers < 1 or (limit is not None and limit < 1):
        raise ValueError("judge_workers and limit must be positive")
    requested = {PipelineVersion(v) for v in versions}
    datasets = {}
    for name in BENCHMARKS if benchmark == "all" else [benchmark]:
        samples = read_samples(benchmarks_dir / BENCHMARKS[name])[:limit]
        if len({s.id for s in samples}) != len(samples) or any(s.source != name for s in samples):
            raise ValueError(f"Invalid sample IDs or source in {name}")
        datasets[name] = samples
    traces_dir = results_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as resources:
        for version in PipelineVersion:
            if version not in requested:
                continue
            warmed = False
            for name, samples in datasets.items():
                path = traces_dir / f"{name}_{version}.jsonl"
                warm_path = traces_dir / f"{name}_v4_warm.jsonl"
                if overwrite:
                    if version == PipelineVersion.V4:
                        warm_path.unlink(missing_ok=True)
                    path.unlink(missing_ok=True)
                completed = read_traces(path, repair_tail=True)
                missing = [s for s in samples if s.id not in completed]
                replay = version == PipelineVersion.V4 and not skip_warm_cache
                warm_done = read_traces(warm_path, repair_tail=True) if replay else {}
                need_warm = replay and any(s.id not in warm_done for s in samples)
                if not missing and not need_warm:
                    continue
                if judge_client is None and (pipeline is None or missing):
                    judge_client = resources.enter_context(OpenAIClient())
                if pipeline is None:
                    pipeline = resources.enter_context(FinRAGPipeline(openai_client=judge_client))
                if not warmed:
                    pipeline.warmup([version])
                    warmed = True
                if missing:
                    assert judge_client is not None
                    print(f"{name} {version}: {len(missing)} cold queries", flush=True)
                    _cold_pass(path, missing, version, pipeline, judge_client, judge_workers)
                if need_warm:
                    print(f"{name} v4: warm replay", flush=True)
                    cold = read_traces(path)
                    _warm_pass(warm_path, [cold[s.id] for s in samples], warm_done, pipeline)
    write_summary(results_dir)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("all", *BENCHMARKS), default="all")
    parser.add_argument(
        "--versions", choices=list(PipelineVersion), nargs="+", default=list(PipelineVersion)
    )
    parser.add_argument("--limit", type=int, help="Maximum samples per selected benchmark")
    parser.add_argument("--overwrite", action="store_true", help="Replace the selected trace files")
    parser.add_argument("--skip-warm-cache", action="store_true")
    parser.add_argument("--judge-workers", type=int, default=6)
    run_ablation(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
