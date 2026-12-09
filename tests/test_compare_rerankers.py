"""Offline tests for the Layer 1 comparison CLI and reranker overrides."""

from __future__ import annotations

import csv
import sys
from collections.abc import Sequence
from contextlib import nullcontext
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call
from weakref import ReferenceType, ref

import pytest
from openai import PermissionDeniedError

from eval import compare_rerankers as compare
from eval.run_ablation import RetrievedPage, TraceRow
from eval.validate_benchmark import write_samples
from src.config import Settings
from src.retrieval import reranker as retrieval
from src.retrieval.hybrid_retriever import QueryMetadata, reciprocal_rank_fusion
from src.retrieval.reranker import SearchQueries, expand_abbreviations
from src.schemas import (
    Chunk,
    EvalSample,
    LLMJudgeOutput,
    QueryResponse,
    QuestionCategory,
    RetrievalResult,
    TokenUsage,
)


def _hits() -> list[RetrievalResult]:
    return [
        RetrievalResult(
            chunk=Chunk(
                chunk_id=f"chunk-{rank}", doc_name="Filing", company="Acme", fiscal_year=2025,
                page_num=rank, chunk_type="text", text=f"Excerpt {rank}",
            ),
            rank=rank,
            score=1 / rank,
        )
        for rank in range(1, 21)
    ]


@pytest.fixture
def samples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[EvalSample]:
    data = [
        EvalSample(
            id="fb-1", source="financebench", category=QuestionCategory.MULTI_HOP,
            question="Compare Acme's EPS in 2024 and 2025?", doc_name="Filing",
            company="Acme", fiscal_year=2025, gold_answer="It increased.", evidence_pages=[1, 10],
        ),
        EvalSample(
            id="hk-1", source="hkex", category=QuestionCategory.UNANSWERABLE,
            question="What was the unreported revenue?", doc_name="Filing", company="Acme",
            fiscal_year=2025, gold_answer="Undisclosed.", is_answerable=False,
        ),
    ]
    for name, filename in compare.BENCHMARKS.items():
        write_samples(tmp_path / filename, (sample for sample in data if sample.source == name))
    monkeypatch.setattr(Settings, "benchmarks_dir", tmp_path)
    monkeypatch.setattr(Settings, "results_dir", tmp_path / "results")
    monkeypatch.setattr(Settings, "openai_cache_path", tmp_path / "openai.db")
    monkeypatch.setattr(compare, "VectorStore", lambda *, client: nullcontext(object()))
    return data


def _write_trace(sample: EvalSample, hits: Sequence[RetrievalResult]) -> None:
    row = TraceRow(
        sample_id=sample.id, benchmark=sample.source, version="v4", category=sample.category,
        company=sample.company, doc_name=sample.doc_name, question=sample.question,
        is_answerable=sample.is_answerable, gold_answer=sample.gold_answer, gold_numeric=None,
        gold_unit=None, evidence_pages=sample.evidence_pages,
        retrieved_pages=[
            RetrievedPage(
                doc_name=hit.chunk.doc_name, page_num=hit.chunk.page_num,
                chunk_id=hit.chunk.chunk_id, score=hit.score,
            )
            for hit in hits
        ],
        top_rerank_score=0.5,
        response=QueryResponse(
            version="v4", answer=sample.gold_answer, abstained=not sample.is_answerable,
            latency_ms=1, token_usage=TokenUsage(),
        ),
        retrieval_metrics={},
        judge=LLMJudgeOutput(
            faithfulness=1, answer_correctness=1, failure_category="none", reason="Fixture",
        ),
        cache_mode="cold",
    )
    path = Settings.results_dir / "traces" / f"{sample.source}_v4.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(row.model_dump_json() + "\n", encoding="utf-8")


def test_cross_encoder_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Mock()
    model.return_value.predict.return_value = [0.0]
    identity = object()
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=model))
    monkeypatch.setitem(sys.modules, "torch.nn", SimpleNamespace(Identity=lambda: identity))
    monkeypatch.setattr(retrieval, "detect_device", lambda: "cpu")
    settings = Mock(side_effect=AssertionError("Explicit models do not need settings"))
    monkeypatch.setattr(retrieval, "get_settings", settings)

    encoder = retrieval.CrossEncoderReranker(model_name=compare.MODELS["v3_m3"], batch_size=2)
    model.assert_not_called()
    assert encoder.rerank("query", _hits()[:1])[0].score == 0.5
    model.assert_called_once_with(compare.MODELS["v3_m3"], device="cpu", activation_fn=identity)
    model.return_value.predict.assert_called_once_with(
        [("query", "Excerpt 1")], batch_size=2, show_progress_bar=False
    )
    settings.assert_not_called()


@pytest.mark.parametrize("batch_size", [0, -1])
def test_invalid_batch_size(batch_size: int) -> None:
    with pytest.raises(ValueError, match="batch_size must be positive"):
        retrieval.CrossEncoderReranker(batch_size=batch_size)


def test_cli_reuses_pools_and_writes_metrics_and_trace_parity(
    tmp_path: Path, samples: list[EvalSample], monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    question, single = (sample.question for sample in samples)
    primary = expand_abbreviations(question)
    subquery = "Acme earnings in 2024"
    route = QueryMetadata("Acme", (2024, 2025))
    sub_route = QueryMetadata(None, (2024,))
    vector = [0.125]
    hits = _hits()
    sub_hits = [*hits[1:], hits[0]]
    sub_hits = [hit.model_copy(update={"rank": rank}) for rank, hit in enumerate(sub_hits, 1)]

    cached_client = Mock(settings=Settings(), session_usage=SimpleNamespace(api_calls=0))
    cached_client.embed_texts.return_value = SimpleNamespace(embeddings=[vector])
    cached_client.parse_structured.return_value = SimpleNamespace(
        parsed=SearchQueries(sub_queries=[subquery])
    )
    monkeypatch.setattr(compare, "OpenAIClient", lambda *, client: nullcontext(cached_client))
    hybrid = Mock()
    hybrid.route_query.side_effect = [route, sub_route, route]
    hybrid.retrieve_with_meta.side_effect = [
        (hits[:10], route), (hits, route), (sub_hits, sub_route), (hits[:10], route), (hits, route),
    ]
    monkeypatch.setattr(compare, "HybridRetriever", lambda store: hybrid)
    monkeypatch.setattr(compare, "detect_device", lambda: "cuda")
    monkeypatch.setattr(compare, "perf_counter", count(step=0.001).__next__)

    calls: list[tuple[str, str, Sequence[RetrievalResult]]] = []
    instances: list[ReferenceType[FakeReranker]] = []
    empty_cache = Mock()

    class FakeReranker:
        def __init__(self, *, top_n: int, model_name: str, batch_size: int | None) -> None:
            assert top_n == 20 and batch_size == 3
            assert empty_cache.call_count == len(instances)
            assert all(instance() is None for instance in instances)
            instances.append(ref(self))
            self.model_name = model_name

        def rerank(
            self, query: str, candidates: Sequence[RetrievalResult], top_k: int
        ) -> list[RetrievalResult]:
            assert top_k == 10
            calls.append((self.model_name, query, candidates))
            return list(candidates[:top_k])

    monkeypatch.setattr(compare, "CrossEncoderReranker", FakeReranker)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, empty_cache=empty_cache)
    ))
    expected_pool = reciprocal_rank_fusion([hits, sub_hits], top_k=20)
    _write_trace(samples[0], [*expected_pool[:5], hits[-1]])
    _write_trace(samples[1], list(reversed(hits[:5])))

    output_csv = tmp_path / "outputs" / "comparison.csv"
    output_md = output_csv.with_suffix(".md")
    compare.main([
        "--output-csv", str(output_csv), "--output-md", str(output_md),
        "--batch-size", "3", "--check-trace-parity",
    ])

    assert cached_client.embed_texts.call_args_list == [call([question]), call([single])]
    cached_client.parse_structured.assert_called_once()
    assert cached_client.parse_structured.call_args.args[0][-1]["content"] == primary
    assert hybrid.route_query.call_args_list == [call(question), call(subquery), call(single)]
    assert hybrid.retrieve_with_meta.call_args_list == [
        call(question, query_vector=vector, metadata=route, top_k=10),
        call(primary, query_vector=vector, metadata=route, top_k=20),
        call(subquery, query_vector=vector, metadata=QueryMetadata("Acme", (2024,)), top_k=20),
        call(single, query_vector=vector, metadata=route, top_k=10),
        call(single, query_vector=vector, metadata=route, top_k=20),
    ]
    assert [(model, query) for model, query, _ in calls] == [
        (model, query) for model in compare.MODELS.values() for query in (question, question, single)
    ]
    assert calls[0][2] == expected_pool
    assert calls[0][2] is calls[1][2] is calls[3][2] is calls[4][2]
    assert calls[2][2] is calls[5][2] is hits
    assert empty_cache.call_count == 2

    with output_csv.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        assert reader.fieldnames == (
            "scope benchmark category variant model_name device batch_size sample_count "
            "doc_recall_at_3 doc_recall_at_5 doc_recall_at_10 page_recall_at_3 page_recall_at_5 "
            "page_recall_at_10 mrr_at_5 ndcg_at_5 rerank_p50_ms rerank_p95_ms rerank_mean_ms "
            "retrieval_p50_ms retrieval_p95_ms retrieval_mean_ms"
        ).split()
    assert len(rows) == 45
    by_group = {(r["benchmark"], r["category"], r["variant"]): r for r in rows}
    v2 = by_group["combined", "all", "v2"]
    base = by_group["combined", "all", "v3_base"]
    unanswerable = by_group["hkex", "unanswerable", "v3_base"]
    assert v2["model_name"] == "none" and v2["rerank_p50_ms"] == ""
    assert v2["page_recall_at_5"] == "0.5" and v2["page_recall_at_10"] == "1.0"
    assert v2["mrr_at_5"] == "1.0"
    assert float(v2["ndcg_at_5"]) == pytest.approx(0.613147, abs=1e-6)
    assert base["device"] == "cuda" and base["batch_size"] == "3" and base["sample_count"] == "2"
    for statistic in ("p50", "p95", "mean"):
        assert float(v2[f"retrieval_{statistic}_ms"]) == pytest.approx(1)
        assert float(base[f"rerank_{statistic}_ms"]) == pytest.approx(1)
        assert float(base[f"retrieval_{statistic}_ms"]) == pytest.approx(2)
    assert unanswerable["sample_count"] == "1" and unanswerable["doc_recall_at_5"] == "1.0"
    assert all(unanswerable[key] == "" for key in ("page_recall_at_5", "mrr_at_5", "ndcg_at_5"))
    assert by_group["hkex", "multi_hop", "v3_m3"]["sample_count"] == "0"

    md = output_md.read_text(encoding="utf-8")
    stdout = capsys.readouterr().out
    assert "| category | hkex | Unanswerable | v3_base | 1 | 1.000 | 1.000 | 1.000 | N/A |" in md
    for expected in ("1/2 exact matches", "Mismatched sample IDs: hk-1"):
        assert expected in md and expected in stdout


@pytest.mark.parametrize("endpoint", ["embeddings", "chat/completions"])
def test_strict_cache_blocks_requests_on_a_real_cache_miss(
    samples: list[EvalSample], monkeypatch: pytest.MonkeyPatch, endpoint: str,
) -> None:
    if endpoint == "chat/completions":
        monkeypatch.setattr(compare.OpenAIClient, "embed_texts", Mock(
            return_value=SimpleNamespace(embeddings=[[0.125]])
        ))
    hybrid = Mock()
    hybrid.retrieve_with_meta.return_value = ([], QueryMetadata())
    monkeypatch.setattr(compare, "HybridRetriever", Mock(return_value=hybrid))
    with pytest.raises(PermissionDeniedError, match="OpenAI cache miss in --strict-cache-only mode") as error:
        compare.main([])
    assert error.value.request.url.path == f"/v1/{endpoint}"
    assert not Settings.results_dir.exists()


@pytest.mark.parametrize("opt_out", [False, True])
def test_strict_cache_checks_session_usage_before_scoring(
    samples: list[EvalSample], monkeypatch: pytest.MonkeyPatch, opt_out: bool,
) -> None:
    def open_client(*, client: object | None) -> nullcontext[SimpleNamespace]:
        assert (client is None) == opt_out
        return nullcontext(SimpleNamespace(session_usage=SimpleNamespace(api_calls=1)))

    monkeypatch.setattr(compare, "OpenAIClient", open_client)
    monkeypatch.setattr(compare, "HybridRetriever", Mock())
    prepare = Mock(return_value=([], []))
    monkeypatch.setattr(compare, "_prepare_queries", prepare)
    score = Mock(return_value=[])
    monkeypatch.setattr(compare, "_score_pools", score)
    monkeypatch.setattr(compare, "detect_device", lambda: "cpu")
    if opt_out:
        compare.main(["--no-strict-cache-only"])
        assert score.call_args_list == [call([], model, None) for model in compare.MODELS.values()]
        assert (Settings.results_dir / "gpu_reranker_comparison.csv").exists()
        assert (Settings.results_dir / "gpu_reranker_comparison.md").exists()
    else:
        with pytest.raises(AssertionError, match="Expected zero OpenAI API calls"):
            compare.main([])
        score.assert_not_called()
        assert not Settings.results_dir.exists()
    assert prepare.call_args.args[0] == samples
