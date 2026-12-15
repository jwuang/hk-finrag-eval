"""Offline Phase 6 regression tests with hand-scored rankings and a private Redis server double."""

import csv
import json
import math
import re
import sys
from collections import Counter
from contextlib import closing, nullcontext
from threading import Barrier, Event, get_ident, main_thread
from types import SimpleNamespace
from unittest.mock import Mock

import fakeredis
import pytest
import redis
from PIL import Image

from eval import error_analysis
from eval import run_ablation as ablation
from eval.validate_benchmark import write_samples
from src.config import Settings
from src.generation import pipeline as generation
from src.generation.pipeline import FinRAGPipeline, PipelineTrace
from src.generation.semantic_cache import SemanticCache
from src.retrieval.hybrid_retriever import QueryMetadata
from src.schemas import (
    Chunk,
    EvalSample,
    FailureCategory,
    LLMJudgeOutput,
    PipelineVersion,
    QueryResponse,
    QuestionCategory,
    RetrievalResult,
    TokenUsage,
)
from tests.test_cache import QUESTION, REF, RetrievalFakes, answer_json, finish

pytest_plugins = ("tests.test_phase0_core",)


def sample(index: int) -> EvalSample:
    category = list(QuestionCategory)[index]
    return EvalSample(
        id=f"sample-{index}",
        source="financebench" if index < 2 else "hkex",
        category=category,
        question=f"Question {index}?",
        doc_name=f"Filing {index}",
        company="ACME",
        fiscal_year=2025,
        gold_answer=["USD 100 million", "20%", "The subsidiary grew.", "Undisclosed."][index],
        gold_numeric=[100, 20, None, None][index],
        unit=["USD million", "%", None, None][index],
        evidence_pages=[2, 9] if index < 3 else [],
        is_answerable=index < 3,
    )


class FakePipeline:
    def __init__(self, samples):
        self.samples = {s.question: s for s in samples}
        self.calls = []
        self.warmups = []
        self.seeds = []
        self.on_cold = None

    def warmup(self, versions):
        self.warmups.extend(versions)

    def seed_cache(self, question, response, cache):
        self.seeds.append(question)
        cache.store(question, [len(question), ord(question[-2])], ("v4", "ACME", (2025,)), response)

    def run_with_trace(self, question, *, version, use_cache, retrieval_k=5, semantic_cache=None):
        assert get_ident() == main_thread().ident
        assert version == self.warmups[-1]
        self.calls.append((version, question, use_cache))
        route = QueryMetadata("ACME", (2025,))
        if use_cache:
            assert version == "v4"
            response = semantic_cache.lookup(
                question, [len(question), ord(question[-2])], ("v4", "ACME", (2025,))
            )
            assert response is not None
            return PipelineTrace(response, [], route, None)
        if self.on_cold:
            self.on_cold(question)
        assert retrieval_k == 10
        s = self.samples[question]
        i = int(s.id[-1])
        hits = []
        for rank in range(1, 11):
            doc = s.doc_name if rank == 9 or (rank == 2 and i != 1) else "Other filing"
            chunk = Chunk(
                doc_name=doc,
                page_num=rank,
                chunk_id=f"c-{rank}",
                company=s.company,
                fiscal_year=s.fiscal_year,
                chunk_type="text",
                text=f"Evidence {rank}",
            )
            hits.append(RetrievalResult(chunk=chunk, rank=rank, score=1 / rank))
        response = QueryResponse(
            version=version,
            answer=["USD 0.1 billion", "15%", "Information unavailable.", "Undisclosed."][i],
            numeric_value=[0.1, 15, None, None][i],
            unit=["USD billion", "%", None, None][i],
            abstained=i >= 2,
            latency_ms=100 * (i + 1),
            token_usage=TokenUsage(
                prompt_tokens=10 * (i + 1),
                completion_tokens=2 * (i + 1),
                estimated_cost_usd=0.001 * (i + 1),
            ),
        )
        return PipelineTrace(
            response,
            hits,
            route if version != "v1" else None,
            1 if version in ("v3", "v4") else None,
        )


class FakeJudge:
    settings = SimpleNamespace(openai_judge_model="offline-judge")

    def __init__(self):
        self.calls = []
        self.barrier = None

    def parse_structured(self, messages, output_type, *, model, temperature):
        assert (
            output_type is LLMJudgeOutput
            and model == self.settings.openai_judge_model
            and temperature == 0
        )
        payload = json.loads(messages[-1]["content"])
        assert len(payload["contexts"]) == 5
        assert all(
            context.endswith(f"Evidence {i}") for i, context in enumerate(payload["contexts"], 1)
        )
        if self.barrier is not None:
            self.barrier.wait(timeout=5)
        self.calls.append((payload["question"], get_ident()))
        i = int(payload["question"][-2])
        return SimpleNamespace(
            parsed=LLMJudgeOutput(
                faithfulness=[1, 0.5, 0.75, 1][i],
                answer_correctness=[1, 0, 0, 1][i],
                failure_category=["none", "arithmetic_error", "false_refusal", "none"][i],
                reason=f"Checked {i}.",
            )
        )


@pytest.fixture
def study(tmp_path, monkeypatch):
    samples = [sample(i) for i in range(4)]
    for name, filename in ablation.BENCHMARKS.items():
        write_samples(tmp_path / filename, (s for s in samples if s.source == name))
    server = fakeredis.FakeServer()
    monkeypatch.setattr(redis.Redis, "from_url", lambda *a, **k: fakeredis.FakeRedis(server=server))
    pipeline, client = FakePipeline(samples), FakeJudge()
    results = tmp_path / "results"

    def run(**options):
        ablation.run_ablation(
            benchmarks_dir=tmp_path,
            results_dir=results,
            pipeline=pipeline,
            judge_client=client,
            **options,
        )

    return SimpleNamespace(
        run=run,
        pipeline=pipeline,
        judge=client,
        results=results,
        traces=results / "traces",
        server=server,
        samples=samples,
    )


def summary_rows(results):
    with (results / "ablation_summary.csv").open(newline="", encoding="utf-8") as f:
        return {
            (r["scope"], r["benchmark"], r["category"], r["version"]): r for r in csv.DictReader(f)
        }


def test_four_stages_real_warm_replay_and_exact_three_layer_aggregates(study):
    study.run(versions=["v4", "v1", "v3", "v2"], judge_workers=2)
    assert study.pipeline.warmups == list(PipelineVersion)
    assert [v for v, _, warm in study.pipeline.calls if not warm] == [
        v for v in PipelineVersion for _ in range(4)
    ]
    assert len(study.judge.calls) == 16 and all(
        t != main_thread().ident for _, t in study.judge.calls
    )
    assert study.pipeline.seeds == [s.question for s in study.samples]
    for bench in ablation.BENCHMARKS:
        for v in PipelineVersion:
            rows = ablation.read_traces(study.traces / f"{bench}_{v}.jsonl")
            assert set(rows) == {s.id for s in study.samples if s.source == bench}
            for row in rows.values():
                assert (
                    row.benchmark == bench
                    and row.cache_mode == "cold"
                    and not row.response.cache_hit
                )
                assert len(row.retrieved_pages) == 10 and set(row.retrieval_metrics) == set(
                    ablation.RETRIEVAL
                )
        cold = ablation.read_traces(study.traces / f"{bench}_v4.jsonl")
        warm = ablation.read_traces(study.traces / f"{bench}_v4_warm.jsonl")
        for sid, w in warm.items():
            assert (
                w.response.cache_hit
                and w.response.latency_ms > 0
                and w.cache_backend == "fakeredis"
            )
            assert w.response.token_usage == TokenUsage(estimated_cost_usd=0)
            assert w.retrieved_pages == cold[sid].retrieved_pages and w.judge == cold[sid].judge
            assert w.response.answer == cold[sid].response.answer and w.cache_mode == "warm"
    summary = summary_rows(study.results)
    assert len(summary) == 3 * (5 + 4 * 4)
    v4 = summary["overall", "combined", "all", "v4"]
    expected = {
        "sample_count": 4,
        "doc_recall_at_3": 0.75,
        "doc_recall_at_5": 0.75,
        "doc_recall_at_10": 1,
        "page_recall_at_3": 1 / 3,
        "page_recall_at_5": 1 / 3,
        "page_recall_at_10": 5 / 6,
        "mrr_at_5": 1 / 3,
        "ndcg_at_5": (2 / 3) * (1 / math.log2(3)) / (1 + 1 / math.log2(3)),
        "numeric_accuracy": 0.5,
        "faithfulness": 0.8125,
        "answer_correctness": 0.5,
        "refusal_accuracy": 1,
        "false_refusal_rate": 1 / 3,
        "p50_ms": 250,
        "p95_ms": 385,
        "mean_ms": 250,
        "avg_prompt_tokens": 25,
        "avg_completion_tokens": 5,
        "est_cost_per_100_queries_usd": 0.25,
        "cache_hit_rate": 0,
    }
    for metric, value in expected.items():
        assert float(v4[metric]) == pytest.approx(value), metric
    warm = summary["overall", "combined", "all", "v4_warm"]
    assert float(warm["cache_hit_rate"]) == 1 and float(warm["est_cost_per_100_queries_usd"]) == 0
    assert float(warm["p50_ms"]) > 0 and warm["numeric_accuracy"] == v4["numeric_accuracy"]
    assert summary["overall", "financebench", "all", "v4"]["refusal_accuracy"] == ""
    category = summary["category", "hkex", "unanswerable", "v4"]
    assert (
        category["page_recall_at_5"] == category["numeric_accuracy"] == ""
        and float(category["refusal_accuracy"]) == 1
    )
    md = (study.results / "ablation_summary.md").read_text()
    assert "N/A" in md and re.search(r"\bnan\b", md, re.IGNORECASE) is None
    assert all(
        label in md
        for label in (
            "Combined overall",
            "FinanceBench overall",
            "| Unanswerable |",
            "HKEX overall",
            "Category breakdown",
            "v4_warm",
        )
    )
    before = {p.name: p.read_bytes() for p in study.traces.glob("*.jsonl")}
    study.run()
    assert len(study.pipeline.calls) == 20 and len(study.judge.calls) == 16
    assert before == {p.name: p.read_bytes() for p in study.traces.glob("*.jsonl")}


def test_crash_flush_partial_line_and_missing_only_resume(study, monkeypatch):
    path = study.traces / "financebench_v1.jsonl"
    flushed = Event()
    append = ablation._append

    def signal_flush(out, row):
        append(out, row)
        flushed.set()

    def interrupt(question):
        if question == study.samples[1].question:
            assert flushed.wait(timeout=5)
            assert list(ablation.read_traces(path)) == ["sample-0"]
            raise RuntimeError("interrupted query")

    monkeypatch.setattr(ablation, "_append", signal_flush)
    study.pipeline.on_cold = interrupt
    options = {"benchmark": "financebench", "versions": ["v1"]}
    with pytest.raises(RuntimeError, match="interrupted query"):
        study.run(**options)
    with path.open("ab") as out:
        out.write(b'{"sample_id":"\xe4')
    study.pipeline.on_cold = None
    study.run(**options)
    assert len(path.read_text().splitlines()) == 2 and list(ablation.read_traces(path)) == [
        "sample-0",
        "sample-1",
    ]
    assert Counter(q for q, _ in study.judge.calls) == Counter(
        s.question for s in study.samples[:2]
    )
    path.write_bytes(path.read_bytes().rstrip(b"\n"))
    study.run(**options)
    assert path.read_bytes().endswith(b"\n")
    with path.open("ab") as out:
        out.write(b"{bad}\n")
    with pytest.raises(ValueError, match="Invalid trace"):
        study.run(**options)


@pytest.mark.parametrize(
    ("benchmark", "version", "predicted", "unit", "expected"),
    [
        ("financebench", "v1", 3, "million", 1),
        ("financebench", "v2", 3, "million", 1),
        ("hkex", "v2", 1577, "USD million", 0),
        ("financebench", "v4", 3, "million", 0),
        ("financebench", "v4", 1577, "USD million", 1),
    ],
)
def test_grading_uses_benchmark_units_and_preserves_structured_values(
    benchmark, version, predicted, unit, expected
):
    ref = sample(0).model_copy(
        update={
            "source": benchmark,
            "question": "What was 3M's capex (in USD millions)?",
            "gold_answer": "$1577.00",
            "gold_numeric": 1577,
            "unit": "USD",
        }
    )
    response = QueryResponse(
        version=version,
        answer="3M’s FY2018 capital expenditures were USD 1,577 million.",
        numeric_value=predicted,
        unit=unit,
        latency_ms=10,
    )
    judge = Mock()
    judge.parse_structured.return_value.parsed = LLMJudgeOutput(
        faithfulness=1, answer_correctness=1, failure_category="none", reason="Correct amount."
    )
    row = ablation._grade(ref, PipelineTrace(response, [], None, None), judge)
    assert row.numeric_accuracy == expected
    assert row.response == response and row.gold_unit == "USD"


def test_resumed_summary_rescores_saved_prose_without_model_calls(study):
    options = {"versions": ["v2"], "benchmark": "financebench", "limit": 1}
    study.run(**options)
    path = study.traces / "financebench_v2.jsonl"
    raw = json.loads(path.read_text())
    raw.update(
        question="What was the working capital ratio?",
        gold_answer="0.68",
        gold_numeric=0.68,
        gold_unit=None,
        numeric_accuracy=0,
    )
    raw["response"].update(
        answer="The working capital ratio was **0.68**, calculated as current assets of $5,121.3 million divided by current liabilities.",
        numeric_value=5121.3,
        unit="USD million",
    )
    path.write_text(json.dumps(raw) + "\n")
    checkpoint = path.read_bytes()
    study.run(**options)
    assert path.read_bytes() == checkpoint
    assert len(study.judge.calls) == len(study.pipeline.calls) == 1
    assert (
        float(
            summary_rows(study.results)["overall", "financebench", "all", "v2"]["numeric_accuracy"]
        )
        == 1
    )


def test_parallel_judges_and_partial_warm_resume_overwrite_limit(study):
    other = study.traces / "financebench_v4.jsonl"
    study.judge.barrier = Barrier(2)
    study.run(benchmark="financebench", versions=["v4"], judge_workers=2, skip_warm_cache=True)
    assert len({thread for _, thread in study.judge.calls}) == 2
    assert not (study.traces / "financebench_v4_warm.jsonl").exists()
    saved = other.read_bytes()
    study.judge.barrier = None
    study.run(benchmark="hkex", versions=["v4"], limit=1)
    warm_path = study.traces / "hkex_v4_warm.jsonl"
    original = warm_path.read_bytes()
    study.run(benchmark="hkex", versions=["v4"])
    assert warm_path.read_bytes().startswith(original) and len(ablation.read_traces(warm_path)) == 2
    assert study.pipeline.seeds[-2:] == [s.question for s in study.samples[2:]]
    assert len(study.judge.calls) == 4
    study.run(benchmark="hkex", versions=["v4"], limit=1, overwrite=True, skip_warm_cache=True)
    assert not warm_path.exists() and len(ablation.read_traces(study.traces / "hkex_v4.jsonl")) == 1
    assert other.read_bytes() == saved
    assert summary_rows(study.results)["overall", "combined", "all", "v4"]["sample_count"] == "3"


def test_replay_cache_isolated_from_other_queries_and_benchmarks(study):
    with (
        closing(fakeredis.FakeRedis(server=study.server)) as db,
        closing(ablation._ReplayCache()) as first,
        closing(ablation._ReplayCache()) as second,
    ):
        original = SemanticCache(redis_client=db)
        key, vec = ("v4", "ACME", (2025,)), [1, 0]
        existing = QueryResponse(answer="existing", latency_ms=3)
        original.store("same", vec, key, existing)
        assert first.lookup("same", vec, key) is None
        first.store("same", vec, key, existing.model_copy(update={"answer": "benchmark"}))
        assert first.lookup("same", vec, key).answer == "benchmark"
        assert second.lookup("same", vec, key) is None
        assert first.stats() == {"hits": 1, "misses": 1, "hit_rate": 0.5, "backend": "fakeredis"}
        assert second.stats()["hits"] == 0 and second.stats()["misses"] == 1
        assert original.stats()["hits"] == original.stats()["misses"] == 0
        second.clear()
        assert second.stats()["misses"] == 0 and first.stats()["hits"] == 1
        assert original.lookup("same", vec, key).answer == "existing"
    with closing(fakeredis.FakeRedis(server=study.server)) as db:
        assert not list(db.scan_iter(match="hk-finrag:replay:*"))
        assert SemanticCache(redis_client=db).lookup("same", vec, key).answer == "existing"


@pytest.mark.parametrize("wrong_answer", [False, True])
def test_warm_miss_or_wrong_answer_is_never_written_as_a_hit(study, monkeypatch, wrong_answer):
    options = {"benchmark": "hkex", "versions": ["v4"], "limit": 1}
    study.run(**options, skip_warm_cache=True)
    replay = study.pipeline.run_with_trace

    def bad_replay(*args, **kwargs):
        trace = replay(*args, **kwargs)
        trace.response.cache_hit = wrong_answer
        if wrong_answer:
            trace.response.answer = "A different cached answer."
        return trace

    monkeypatch.setattr(study.pipeline, "run_with_trace", bad_replay)
    with pytest.raises(ValueError, match="seeded answer"):
        study.run(**options)
    assert not ablation.read_traces(study.traces / "hkex_v4_warm.jsonl")
    assert len(study.judge.calls) == 1


def test_warm_latency_times_the_pipeline_call(study, monkeypatch):
    study.run(benchmark="hkex", versions=["v4"], limit=1, skip_warm_cache=True)
    ticks = iter([10.0, 10.0125])
    monkeypatch.setattr(ablation, "perf_counter", lambda: next(ticks))
    study.run(benchmark="hkex", versions=["v4"], limit=1)
    (row,) = ablation.read_traces(study.traces / "hkex_v4_warm.jsonl").values()
    assert row.response.latency_ms == pytest.approx(12.5)
    assert len(study.judge.calls) == 1


def test_error_report_counts_all_categories_and_selects_diverse_low_scores(study):
    study.run(versions=["v4"], skip_warm_cache=True)
    base = ablation.read_traces(study.traces / "financebench_v4.jsonl")["sample-0"]
    cases = [
        ("financebench", "none", 1),
        ("financebench", "hallucination", 0),
        ("financebench", "hallucination", 0.01),
        ("financebench", "retrieval_miss", 0.3),
        ("financebench", "unit_mismatch", 0.6),
        ("hkex", "false_refusal", 0.05),
        ("hkex", "arithmetic_error", 0.2),
        ("hkex", "table_parse_error", 0.1),
        ("hkex", "none", 1),
    ]
    for name in ablation.BENCHMARKS:
        with (study.traces / f"{name}_v4.jsonl").open("w") as out:
            for i, (bench, category, score) in enumerate(cases):
                if bench == name:
                    row = base.model_copy(
                        update={
                            "sample_id": f"case-{i}",
                            "benchmark": bench,
                            "judge": LLMJudgeOutput(
                                faithfulness=0.7,
                                answer_correctness=score,
                                failure_category=category,
                                reason="The evidence conflicts.",
                            ),
                        }
                    )
                    out.write(row.model_dump_json() + "\n")
    (study.traces / "hkex_v4_warm.jsonl").write_text("ignored warm trace\n")
    report = study.results / "error_analysis.md"
    error_analysis.main(["--traces-dir", str(study.traces), "--output", str(report)])
    md = report.read_text()

    def cell(rows, category):
        count = sum(c[1] == category for c in rows)
        return f"{count} ({100 * count / len(rows):.1f}%)"

    for cat in FailureCategory:
        assert (
            f"| {cat} | {cell(cases, cat)} | {cell(cases[:5], cat)} | {cell(cases[5:], cat)} |"
            in md
        )
    assert [line for line in md.splitlines() if line.startswith("### ")] == [
        f"### case-{i}" for i in (1, 5, 7, 6, 3)
    ]
    assert all(
        t in md
        for t in (
            "Gold pages",
            "Retrieved pages",
            "Predicted answer",
            base.gold_answer,
            "The evidence conflicts.",
            "Numeric accuracy",
            "Faithfulness",
            "Answer correctness",
        )
    )
    error_analysis.write_error_analysis(study.traces, report, top_k=2)
    assert report.read_text().count("### case-") == 2


def test_three_300_dpi_figures_with_missing_scores(study, tmp_path, monkeypatch):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    from eval import plot_results

    study.run()
    charts = tmp_path / "charts"
    plot_results.main(
        ["--summary-csv", str(study.results / "ablation_summary.csv"), "--charts-dir", str(charts)]
    )
    assert {p.stem for p in charts.iterdir()} == {
        "ablation_progression",
        "category_breakdown",
        "latency_cache_comparison",
    }
    for path in charts.iterdir():
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        with Image.open(path) as img:
            assert min(img.info["dpi"]) >= 300 and min(img.size) >= 1500
            img.verify()


def test_gpu_followup_figure_300_dpi(study, tmp_path, monkeypatch):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    from eval import plot_results

    study.run()
    charts = tmp_path / "charts"
    plot_results.main(
        [
            "--summary-csv",
            str(study.results / "ablation_summary.csv"),
            "--charts-dir",
            str(charts),
            "--gpu-comparison-csv",
            str(Settings.results_dir / "gpu_reranker_comparison.csv"),
            "--load-test-csv",
            str(Settings.results_dir / "load_test_stats.csv"),
        ]
    )
    gpu_chart = charts / "gpu_followup_comparison.png"
    assert gpu_chart.is_file()
    assert gpu_chart.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    with Image.open(gpu_chart) as img:
        assert min(img.info["dpi"]) >= 300 and min(img.size) >= 1500
        img.verify()
    with pytest.raises(SystemExit):
        plot_results.main(["--gpu-comparison-csv", str(Settings.results_dir / "gpu_reranker_comparison.csv")])


def test_warmup_loads_shared_resources_in_stage_order_once(monkeypatch):
    events = []

    def make_client():
        events.append("client")
        return nullcontext(Mock())

    def make_store(*, client):
        events.append("qdrant")
        return nullcontext(Mock())

    def make_hybrid(store):
        events.append("bm25")
        return SimpleNamespace(store=store)

    def load_model(*args, **kwargs):
        events.append("model")
        return SimpleNamespace(predict=Mock())

    monkeypatch.setattr(generation, "OpenAIClient", make_client)
    monkeypatch.setattr(generation, "VectorStore", make_store)
    monkeypatch.setattr(generation, "HybridRetriever", make_hybrid)
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=load_model)
    )
    monkeypatch.setitem(sys.modules, "torch.nn", SimpleNamespace(Identity=lambda: None))
    monkeypatch.setattr("src.retrieval.reranker.detect_device", lambda: "cpu")
    with FinRAGPipeline() as pipe:
        pipe.warmup(["v1"])
        assert events == ["client", "qdrant"]
        pipe.warmup([PipelineVersion.V2])
        assert events == ["client", "qdrant", "bm25"]
        pipe.warmup(["v3", "v4"])
        pipe.warmup()
        assert events == ["client", "qdrant", "bm25", "model"]
    with pytest.raises(RuntimeError, match="closed"):
        pipe.warmup()


@pytest.mark.parametrize("version", list(PipelineVersion))
def test_ten_ranked_hits_one_retrieval_five_generation_contexts(version, client, api):
    retrieval = RetrievalFakes()
    for hit in retrieval.hits:
        hit.chunk.text = f"TEXT-{hit.rank:02}"

    def generate(path, body):
        if path != "chat/completions":
            return None
        prompt = body["messages"][-1]["content"]
        assert "TEXT-05" in prompt and "TEXT-06" not in prompt
        return finish(
            body,
            answer_json()
            if version == "v4"
            else f"Revenue was HK$120 million. [{REF['doc_name']}, p. 7]",
        )

    api.override = generate
    with FinRAGPipeline(
        openai_client=client,
        vector_store=retrieval.store,
        hybrid_retriever=retrieval.hybrid,
        reranker=retrieval.reranker,
    ) as pipe:
        trace = pipe.run_with_trace(QUESTION, version=version, use_cache=False, retrieval_k=10)
        assert [h.rank for h in trace.retrieved_chunks] == list(range(1, 11))
        assert all(c.page_num < 12 for c in trace.response.citations) and trace.response.citations
        if version in ("v3", "v4"):
            retrieval.reranker.rerank.assert_called_once()
            assert retrieval.reranker.rerank.call_args.kwargs == {"top_k": 10}
        if version == "v4":
            with closing(fakeredis.FakeRedis()) as db:
                cache = SemanticCache(redis_client=db)
                pipe.seed_cache(QUESTION, trace.response, cache)
                replay = pipe.run_with_trace(QUESTION, semantic_cache=cache)
                assert replay.response.cache_hit and replay.response.answer == trace.response.answer
                retrieval.reranker.rerank.assert_called_once()
        assert [p for p, _ in api.requests] == ["embeddings", "chat/completions"]


def test_committed_traces_match_recomputed_deterministic_scores() -> None:
    traces_dir = Settings.results_dir / "traces"
    files = sorted(traces_dir.glob("*.jsonl"))
    assert len(files) == 10
    for path in files:
        raw_rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        parsed_rows = list(ablation.read_traces(path).values())
        assert len(raw_rows) == len(parsed_rows)
        for raw, parsed in zip(raw_rows, parsed_rows, strict=True):
            for field in ("numeric_accuracy", "refusal_accuracy", "false_refusal"):
                assert raw.get(field) == getattr(parsed, field)
