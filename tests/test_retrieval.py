"""Phase 4 against on-disk temporary Qdrant and SQLite, with an in-memory OpenAI transport."""

import json
import math
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch
from uuid import NAMESPACE_URL, UUID, uuid5

import httpx
import pytest
from openai import BadRequestError, OpenAI

from src.config import Settings
from src.retrieval import reranker, vector_store
from src.retrieval.hybrid_retriever import (
    HybridRetriever,
    QueryMetadata,
    extract_query_metadata,
    financial_tokenize,
    reciprocal_rank_fusion,
)
from src.retrieval.reranker import (
    CrossEncoderReranker,
    FinancialQueryExpander,
    expand_abbreviations,
    is_multi_hop_query,
    select_smoke_samples,
)
from src.retrieval.vector_store import V1_COLLECTION, V2_COLLECTION, VectorStore
from src.schemas import Chunk, EvalSample, QuestionCategory, RetrievalResult
from src.utils.openai_client import OpenAIClient
from tests.test_phase0_core import OfflineAPI

pytest_plugins = ("tests.test_phase0_core",)


def chunk(
    page: int,
    company: str = "Tencent Holdings",
    year: int = 2025,
    *,
    text: str | None = None,
) -> Chunk:
    name = f"{company}-{year}"
    return Chunk(
        chunk_id=f"{name}:p{page}",
        doc_name=name,
        page_num=page,
        fiscal_year=year,
        company=company,
        ticker="0700.HK" if company == "Tencent Holdings" else None,
        chunk_type="table",
        text=text or f"profit growth from operations on page {page}",
    )


def ranking(*pages: int) -> list[RetrievalResult]:
    return [
        RetrievalResult(chunk=chunk(page), score=100 - i, rank=i) for i, page in enumerate(pages, 1)
    ]


@pytest.fixture
def store(client: OpenAIClient, tmp_path: Path) -> Iterator[VectorStore]:
    with VectorStore(tmp_path / "qdrant", client=client) as db:
        yield db


def test_trim_heap_handles_platform_and_libc(monkeypatch: pytest.MonkeyPatch) -> None:
    with (
        patch.object(vector_store.gc, "collect") as collect,
        patch.object(vector_store.ctypes, "CDLL") as load_libc,
    ):
        monkeypatch.setattr(sys, "platform", "darwin")
        vector_store._trim_heap()
        load_libc.assert_not_called()

        monkeypatch.setattr(sys, "platform", "linux")
        vector_store._trim_heap()
        load_libc.assert_called_once_with("libc.so.6")
        load_libc.return_value.malloc_trim.assert_called_once_with(0)

        load_libc.return_value = object()  # libc without malloc_trim
        vector_store._trim_heap()
        load_libc.side_effect = OSError("libc.so.6 unavailable")
        vector_store._trim_heap()
        assert collect.call_count == 4


def test_vector_store_trims_only_on_disk(tmp_path: Path, client: OpenAIClient) -> None:
    with patch.object(vector_store, "_trim_heap") as trim:
        with VectorStore(":memory:", client):
            trim.assert_not_called()
        with VectorStore(tmp_path, client):
            trim.assert_called_once_with()


def test_index_payload_uuid_filters_guard_and_reopen(
    client: OpenAIClient,
    api: OfflineAPI,
    tmp_path: Path,
) -> None:
    path = tmp_path / "qdrant"
    long_text = "table 股價💹" * 5000
    table = chunk(1, text=long_text)
    others = [chunk(2), chunk(3, year=2024), chunk(4, "Adobe")]
    with VectorStore(path, client) as store:
        assert store.collection_count(V1_COLLECTION) == 0
        assert store.index_chunks(V1_COLLECTION, [table, *others]) == 4
        assert store.index_chunks(V2_COLLECTION, [table]) == 1
        stored = store.qdrant.get_collection(V1_COLLECTION).config
        assert stored.params.vectors.size == 2  # OfflineAPI's actual response dimension
        assert stored.metadata["embedding_model"] == client.settings.openai_embed_model
        first_input = api.requests[0][1]["input"][0]
        assert 0 < len(first_input.encode()) <= 8191
        assert len(first_input) < len(long_text) and long_text.startswith(first_input)
        point_id = uuid5(NAMESPACE_URL, table.chunk_id)
        (point,) = store.qdrant.retrieve(V1_COLLECTION, ids=[str(point_id)], with_payload=True)
        assert UUID(str(point.id)) == point_id and point.payload == table.model_dump()
        assert store.search(V1_COLLECTION, "earnings", company="absent") == []
        vector = store.embed_query("profit")
        calls = client.session_usage.calls
        filtered = store.search(
            V1_COLLECTION,
            query_vector=vector,
            top_k=8,
            company=table.company,
            fiscal_years=[2024, 2025],
            doc_name=table.doc_name,
        )
        assert {hit.chunk.page_num for hit in filtered} == {1, 2}
        assert [hit.rank for hit in filtered] == [1, 2] and filtered[0].score >= filtered[1].score
        assert {
            hit.chunk.fiscal_year
            for hit in store.search(V1_COLLECTION, query_vector=vector, fiscal_years=[2024])
        } == {2024}
        assert client.session_usage.calls == calls
        updated = table.model_copy(update={"text": "updated income table"})
        assert store.index_chunks(V1_COLLECTION, [updated]) == 4
    # Querying with a precomputed vector can reopen the index without opening an API client.
    with VectorStore(path) as reopened:
        assert reopened.collection_count(V2_COLLECTION) == 1
        assert reopened.search(V2_COLLECTION, query_vector=vector)[0].chunk == table
        (found,) = reopened.qdrant.retrieve(V1_COLLECTION, ids=[str(point_id)])
        assert found.payload == updated.model_dump()
    assert client.embed_texts(["profit"]).cache_hit  # injected client outlives either store


@pytest.mark.parametrize("change", ["dimension", "model", "rebuild"])
def test_replaces_incompatible_or_explicitly_rebuilt_collection(
    change: str,
    store: VectorStore,
    client: OpenAIClient,
    api: OfflineAPI,
) -> None:
    store.index_chunks(V1_COLLECTION, [chunk(1), chunk(2)])
    store.index_chunks(V2_COLLECTION, [chunk(3)])
    dimension = 5 if change == "dimension" else 2

    def embed(path: str, body: dict[str, Any]) -> httpx.Response:
        assert path == "embeddings"
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "object": "list",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
                "data": [
                    {"object": "embedding", "index": i, "embedding": [1.0] * dimension}
                    for i in range(len(body["input"]))
                ],
            },
        )

    api.override = embed
    if change == "model":
        client.settings.openai_embed_model = "different-model-same-dimension"
    if change != "rebuild":
        with pytest.raises(ValueError, match="embedding (model|dimension) mismatch"):
            store.search(V1_COLLECTION, query_vector=[1.0] * dimension)
    assert store.index_chunks(V1_COLLECTION, [chunk(9)], rebuild=change == "rebuild") == 1
    config = store.qdrant.get_collection(V1_COLLECTION).config
    assert config.params.vectors.size == dimension
    assert config.metadata["embedding_model"] == client.settings.openai_embed_model
    assert [hit.chunk for hit in store.search(V1_COLLECTION, "query")] == [chunk(9)]
    assert store.collection_count(V2_COLLECTION) == 1


def test_cutoff_score_ties_are_stable_across_reopening(
    client: OpenAIClient, tmp_path: Path
) -> None:
    chunks = [chunk(i, text="identical financial disclosure") for i in range(1, 14)]
    expected = sorted(c.chunk_id for c in chunks)[:5]
    path = tmp_path / "ties"
    with VectorStore(path, client) as store:
        store.index_chunks(V2_COLLECTION, iter(chunks))
        vector = store.embed_query("financial disclosure")
        assert [
            h.chunk.chunk_id for h in store.search(V2_COLLECTION, query_vector=vector)
        ] == expected
    with VectorStore(path, client) as reopened:
        assert [
            h.chunk.chunk_id for h in reopened.search(V2_COLLECTION, query_vector=vector)
        ] == expected


def test_concurrent_default_batches_persist_and_replay(
    store: VectorStore,
    api: OfflineAPI,
    client: OpenAIClient,
    sdk: OpenAI,
    tmp_path: Path,
) -> None:
    barrier = Barrier(6)

    def concurrent(path: str, body: dict[str, Any]) -> None:
        assert path == "embeddings" and len(body["input"]) == 64
        barrier.wait(timeout=10)

    api.override = concurrent
    chunks = [chunk(page) for page in range(1, 385)]
    assert store.index_chunks(V1_COLLECTION, chunks) == 384
    assert len(api.requests) == 6
    with OpenAIClient(client.settings, client=sdk, cache_path=tmp_path / "cache.db") as warm:
        with VectorStore(tmp_path / "another-index", warm) as other:
            assert other.index_chunks(V2_COLLECTION, chunks) == 384
        assert warm.session_usage.cache_hits == 6 and warm.session_usage.api_calls == 0


def test_interrupted_build_can_resume_and_keeps_completed_embeddings(
    store: VectorStore,
    api: OfflineAPI,
) -> None:
    chunks = [chunk(1, text="good row"), chunk(2, text="interrupted row")]

    def interrupt(path: str, body: dict[str, Any]) -> httpx.Response | None:
        if body["input"] == ["interrupted row"]:
            return httpx.Response(400, json={"error": {"message": "fixture interruption"}})
        return None

    api.override = interrupt
    with pytest.raises(BadRequestError, match="fixture interruption"):
        store.index_chunks(V1_COLLECTION, chunks, batch_size=1, max_workers=1)
    with pytest.raises(ValueError, match="incomplete index"):
        store.search(V1_COLLECTION, query_vector=[1.0, 1.0])
    api.override = None
    assert store.index_chunks(V1_COLLECTION, chunks, batch_size=1, max_workers=1) == 2
    assert Counter(body["input"][0] for _, body in api.requests) == {
        "good row": 1,
        "interrupted row": 2,
    }
    assert len(store.search(V1_COLLECTION, query_vector=[1.0, 1.0])) == 2


def test_financial_tokens_survive_boilerplate_and_single_letter_filtering() -> None:
    terms = (
        "0700.HK 9988.HK 3690.HK 0005.HK 2025 FY2026 34,229 422,593 422593 "
        "12.85 EBITDA YoY QoQ Q4 FCF MD&A CET1 EPS ADS ROE SG&A CapEx 3M 0 7"
    )
    query = (
        "Please answer the following question based on the annual report of the company: "
        f"What was in the fiscal year? x Y ({terms})"
    )
    assert financial_tokenize(query) == terms.casefold().split()


def test_bm25_indexes_body_and_returns_full_prefixed_chunk(store: VectorStore) -> None:
    prefix = "[Company: Adobe | Doc: ADOBE_2016_10K | Fiscal Year: 2016 | Page: 73 | Type: table]"
    table = chunk(73, "Adobe", 2016, text=f"{prefix}\n[Note 4] EBITDA 34,229")
    prose = chunk(74, "Adobe", 2016, text="The annual report of the company")
    hybrid = HybridRetriever(store, [table, prose])

    assert financial_tokenize(table.text) == ["note", "4", "ebitda", "34,229"]
    assert "adobe" in financial_tokenize(f"Appendix {prefix}")
    assert hybrid.sparse_search("Adobe 2016 73") == []
    hits = hybrid.sparse_search("What was EBITDA in the annual report of the company?")
    assert [hit.chunk.text for hit in hits] == [f"{prefix}\n[Note 4] EBITDA 34,229"]


@pytest.mark.parametrize(
    ("alias", "company"),
    [
        ("Tencent", "Tencent Holdings"),
        ("0700.HK", "Tencent Holdings"),
        ("700.hk", "Tencent Holdings"),
        ("0700", "Tencent Holdings"),
        ("Alibaba", "Alibaba Group"),
        ("BABA", "Alibaba Group"),
        ("9988.HK", "Alibaba Group"),
        ("9988", "Alibaba Group"),
        ("Meituan", "Meituan"),
        ("3690", "Meituan"),
        ("3690.HK", "Meituan"),
        ("HSBC", "HSBC Holdings"),
        ("0005.hk", "HSBC Holdings"),
        ("0005", "HSBC Holdings"),
        ("3M", "3M"),
        ("johnson & johnson", "Johnson & Johnson"),
        ("J&J", "Johnson & Johnson"),
        ("Activision blizzard", "Activision Blizzard"),
        ("Adobe", "Adobe"),
        ("JPM", "JPMorgan"),
        ("CVS", "CVS Health"),
        ("Coca Cola", "Coca-Cola"),
        ("pepsico", "PepsiCo"),
    ],
)
def test_aliases_and_canonical_years(alias: str, company: str) -> None:
    companies = [
        "Tencent Holdings",
        "Alibaba Group",
        "Meituan",
        "HSBC Holdings",
        "3M",
        "Johnson",
        "Johnson & Johnson",
        "Activision Blizzard",
        "Adobe",
        "JPMorgan",
        "CVS Health",
        "Coca-Cola",
        "PepsiCo",
    ]
    query = f"Compare {alias} in FY26 to fiscal 2025, FY2025 and 2024 (2014 and 2031 excluded)"
    assert extract_query_metadata(query, companies) == QueryMetadata(company, (2024, 2025, 2026))


def test_indexed_tickers_word_boundaries_and_year_range() -> None:
    indexed = chunk(1, "Demo Holdings").model_copy(update={"ticker": "0123.HK"})
    for alias in ("demo", "0123", "123.HK", "0123.hk"):
        assert extract_query_metadata(f"{alias} in FY 15 and 2030", [indexed]) == QueryMetadata(
            "Demo Holdings", (2015, 2030)
        )
    assert (
        extract_query_metadata(
            "13M and x0123, top 5, 12025 or 2025.50?", [indexed, "3M", "HSBC Holdings"]
        )
        == QueryMetadata()
    )
    assert (
        extract_query_metadata("AWK's EPS", {"American Water Works": "AWK"}).company
        == "American Water Works"
    )
    assert extract_query_metadata("2015,2024,2030 and 2025,500", []).fiscal_years == (
        2015,
        2024,
        2030,
    )


@pytest.mark.parametrize(
    ("question", "stages"),
    [
        ("Adobe profit from FY2015 to FY2016", [QueryMetadata("Adobe", (2016,))]),
        (
            "Tencent profit FY24 and FY25",
            [
                QueryMetadata("Tencent Holdings", (2025,)),
                QueryMetadata("Tencent Holdings", (2024, 2025)),
            ],
        ),
        (
            "HSBC profit FY24 and FY25",
            [
                QueryMetadata("HSBC Holdings", (2025,)),
                QueryMetadata("HSBC Holdings", (2024, 2025)),
                QueryMetadata("HSBC Holdings"),
                QueryMetadata(),
            ],
        ),
        (
            "Tencent profit FY25",
            [QueryMetadata("Tencent Holdings", (2025,)), QueryMetadata("Tencent Holdings")],
        ),
        (
            "HSBC profit FY25",
            [
                QueryMetadata("HSBC Holdings", (2025,)),
                QueryMetadata("HSBC Holdings"),
                QueryMetadata(),
            ],
        ),
        ("Profit FY2025", [QueryMetadata(None, (2025,))]),
        ("Profit FY24 and FY25", [QueryMetadata(None, (2025,))]),
        ("Profit FY2015", [QueryMetadata(None, (2015,)), QueryMetadata()]),
    ],
)
def test_both_branches_fall_back_on_unique_candidates_and_reuse_one_vector(
    store: VectorStore,
    client: OpenAIClient,
    question: str,
    stages: list[QueryMetadata],
) -> None:
    chunks = [
        *(chunk(i, year=2024) for i in range(1, 3)),
        *(chunk(i) for i in range(3, 6)),
        *(chunk(i, "HSBC Holdings") for i in range(6, 9)),
        chunk(1, "Adobe", 2015),
        *(chunk(i, "Adobe", 2016) for i in range(1, 6)),
    ]
    store.index_chunks(V2_COLLECTION, chunks)
    hybrid = HybridRetriever(store, chunks)
    before = client.session_usage.calls
    with (
        patch.object(store, "search", wraps=store.search) as dense,
        patch.object(hybrid, "sparse_search", wraps=hybrid.sparse_search) as sparse,
    ):
        hits, effective = hybrid.retrieve_with_meta(question, top_k=2)
    assert effective == stages[-1] and client.session_usage.calls == before + 1
    for branch in (dense, sparse):
        assert [
            QueryMetadata(call.kwargs["company"], call.kwargs["fiscal_years"])
            for call in branch.call_args_list
        ] == stages
        assert all(call.kwargs["top_k"] == 30 for call in branch.call_args_list)
    assert len(hits) == 2 and all(
        not effective.company or h.chunk.company == effective.company for h in hits
    )
    assert all(
        not effective.fiscal_years or h.chunk.fiscal_year in effective.fiscal_years for h in hits
    )
    assert [hit.rank for hit in hits] == [1, 2]
    assert len({id(call.kwargs["query_vector"]) for call in dense.call_args_list}) == 1


def test_sparse_filters_precede_top_k_and_require_lexical_evidence(store: VectorStore) -> None:
    distractors = [chunk(i, "Adobe", text="FCF FCF FCF") for i in range(1, 36)]
    wanted = chunk(50, text="FCF 422,593")
    hybrid = HybridRetriever(store, [*distractors, wanted, chunk(51, year=2024, text="FCF")])
    assert [
        h.chunk
        for h in hybrid.sparse_search("FCF", top_k=1, company=wanted.company, fiscal_years=(2025,))
    ] == [wanted]
    assert hybrid.sparse_search("422,593")[0].chunk == wanted
    assert hybrid.sparse_search("422,594") == []


def test_hand_scored_reciprocal_rank_fusion_and_ties() -> None:
    hits = reciprocal_rank_fusion((ranking(1, 2, 3, 5), ranking(2, 1, 4, 4, 6)))
    assert [hit.chunk.page_num for hit in hits] == [1, 2, 3, 4, 5, 6]
    assert [h.score for h in hits] == pytest.approx(
        [1 / 61 + 1 / 62, 1 / 62 + 1 / 61, 1 / 63, 1 / 63, 1 / 64, 1 / 65]
    )
    assert [h.rank for h in hits] == list(range(1, 7))


def test_cross_encoder_scores_original_query_exactly_once_and_limits_window() -> None:
    original = ranking(*range(1, 26))
    scorer = Mock(return_value=[-10] * 15 + [-2, 0, 2, 1, -1])
    hits = CrossEncoderReranker(scorer=scorer).rerank("original question", original)
    scorer.assert_called_once_with([("original question", h.chunk.text) for h in original[:20]])
    assert [h.chunk.page_num for h in hits] == [18, 19, 17, 20, 16]
    assert [h.score for h in hits] == pytest.approx(
        [1 / (1 + math.exp(-v)) for v in (2, 1, 0, -1, -2)]
    )
    assert [h.rank for h in hits] == [1, 2, 3, 4, 5]
    assert original[17].rank == 18
    extreme = CrossEncoderReranker(scorer=lambda _: [1000, -1000]).rerank("q", original[:2])
    assert 0 < extreme[1].score < extreme[0].score < 1


@pytest.mark.parametrize(
    ("device", "model_name", "batch_size"),
    [
        ("cpu", "BAAI/bge-reranker-base", 4),
        ("cuda", "BAAI/bge-reranker-v2-m3", 16),
        ("mps", "BAAI/bge-reranker-v2-m3", 16),
    ],
)
def test_lazy_model_selects_device_and_batch_size_and_requests_raw_logits(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    model_name: str,
    batch_size: int,
) -> None:
    settings.reranker_model = "auto"
    identity = object()
    model = Mock()
    model.return_value.predict.return_value = [0]
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=model))
    monkeypatch.setitem(sys.modules, "torch.nn", SimpleNamespace(Identity=lambda: identity))
    monkeypatch.setattr(reranker, "detect_device", lambda: device)
    encoder = CrossEncoderReranker()
    assert encoder.rerank("q", []) == []
    model.assert_not_called()
    for _ in range(2):
        assert encoder.rerank("q", ranking(1))[0].score == 0.5
    model.assert_called_once_with(model_name, device=device, activation_fn=identity)
    assert model.return_value.predict.call_args.kwargs["batch_size"] == batch_size


def test_abbreviation_expansion_and_multi_hop_detection() -> None:
    query = "YoY QoQ FCF SG&A CapEx EPS ADS MD&A EBITDA CET1 ROE ROA NIM D&A OpEx PBT PAT"
    expanded = expand_abbreviations(query)
    assert expanded.startswith(query)
    for phrase in (
        "year-over-year",
        "quarter-over-quarter",
        "free cash flow",
        "selling general and administrative",
        "capital expenditure",
        "earnings per share",
        "American Depositary Share",
        "Management Discussion and Analysis",
        "earnings before interest taxes depreciation and amortization",
        "common equity tier 1",
        "return on equity",
        "return on assets",
        "net interest margin",
        "depreciation and amortization",
        "operating expenses",
        "profit before tax",
        "profit after tax",
    ):
        assert phrase in expanded
    assert expand_abbreviations(expanded) == expanded
    assert expand_abbreviations("steps towards targets") == "steps towards targets"
    assert not is_multi_hop_query("What was Tencent's EPS in FY25?")
    assert is_multi_hop_query("What were the margins in FY24 and FY25?")
    assert is_multi_hop_query("What was EBITDA and why did management change guidance?")
    assert is_multi_hop_query("How did the increase in funding costs affect NIM?")


@pytest.mark.parametrize("enabled", [False, True])
def test_expansion_retrieval_fusion_and_sqlite_generation_cache(
    enabled: bool,
    client: OpenAIClient,
    api: OfflineAPI,
    sdk: OpenAI,
    tmp_path: Path,
) -> None:
    query = "Compare Tencent FCF in FY24 and FY25."
    original = expand_abbreviations(query)
    sub_queries = [
        "",
        "Cash additions FY24",
        "Cash additions FY24",
        "Cash proceeds FY25",
        "excess query",
    ]

    def generate(path: str, body: dict[str, Any]) -> httpx.Response:
        assert path == "chat/completions" and body["model"] == client.settings.openai_gen_model
        return api.completion(
            body, {"role": "assistant", "content": json.dumps({"sub_queries": sub_queries})}, "stop"
        )

    api.override = generate
    hybrid = Mock(spec=HybridRetriever)
    hybrid.route_query.side_effect = lambda q: extract_query_metadata(q, ["Tencent Holdings"])
    hybrid.retrieve.side_effect = [
        ranking(*range(1, 21)),
        ranking(21, *range(2, 21)),
        ranking(21, *range(3, 22)),
    ]
    scorer = Mock(side_effect=lambda pairs: list(reversed(range(len(pairs)))))
    expander = FinancialQueryExpander(client, use_llm_expansion=enabled)
    assert expander.expand("Find Tencent EPS") == ["Find Tencent EPS (earnings per share)"]
    assert api.requests == []
    hits = expander.retrieve(query, hybrid, CrossEncoderReranker(scorer=scorer), query_vector=[9.0])
    searches = [original, "Cash additions FY24", "Cash proceeds FY25"] if enabled else [original]
    assert [call.args[0] for call in hybrid.retrieve.call_args_list] == searches
    for call in hybrid.retrieve.call_args_list:
        assert call.kwargs["top_k"] == 20 and call.kwargs["query_vector"] is None
        assert call.kwargs["metadata"].company == "Tencent Holdings"
    (pairs,) = scorer.call_args.args
    assert len(pairs) == len(set(pairs)) == 20 and {q for q, _ in pairs} == {query}
    assert [h.rank for h in hits] == [1, 2, 3, 4, 5]
    if enabled:
        assert chunk(21).text in {text for _, text in pairs}
        assert hybrid.retrieve.call_args.kwargs["metadata"].fiscal_years == (2025,)
        with OpenAIClient(client.settings, client=sdk, cache_path=tmp_path / "cache.db") as warm:
            assert FinancialQueryExpander(warm, use_llm_expansion=True).expand(query) == searches
            assert warm.session_usage.cache_hits == 1 and warm.session_usage.api_calls == 0
    else:
        assert [h.chunk.page_num for h in hits] == [1, 2, 3, 4, 5]
    assert len(api.requests) == int(enabled)


def test_build_and_smoke_cli_use_stratified_answerable_samples_and_zero_generation(
    settings: Settings,
    client: OpenAIClient,
    api: OfflineAPI,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for name in ("parsed_dir", "benchmarks_dir"):
        monkeypatch.setattr(Settings, name, tmp_path)
    db = tmp_path / "qdrant"
    monkeypatch.setattr(vector_store, "VectorStore", lambda: VectorStore(db, client))
    monkeypatch.setattr(reranker, "VectorStore", lambda: VectorStore(db, client))
    monkeypatch.setattr(
        reranker,
        "CrossEncoderReranker",
        lambda: CrossEncoderReranker(scorer=lambda pairs: [0.0] * len(pairs)),
    )
    for source, filename, company in (
        ("hkex", "hkex_verified.jsonl", "Tencent Holdings"),
        ("financebench", "financebench_eval.jsonl", "Adobe"),
    ):
        evidence = chunk(1, company)
        for version in ("v1", "v2"):
            doc = evidence if version == "v2" else evidence.model_copy(update={"page_num": 2})
            (tmp_path / f"{source}_{version}.jsonl").write_text(doc.model_dump_json() + "\n")
        samples = [
            EvalSample(
                id=f"{source}-{category}-{i}",
                source=source,
                company=company,
                doc_name=evidence.doc_name,
                fiscal_year=2025,
                category=category,
                is_answerable=category != QuestionCategory.UNANSWERABLE,
                question=f"What was {company} FCF in FY25 and why did it change? ({i})",
                evidence_pages=[1],
                gold_answer="fixture",
            )
            for category in QuestionCategory
            for i in range(4)
        ]
        (tmp_path / filename).write_text("".join(s.model_dump_json() + "\n" for s in samples))
    selected = select_smoke_samples(15)
    assert selected == select_smoke_samples(15)
    assert len({s.id for s in selected}) == 15 and all(s.is_answerable for s in selected)
    groups = Counter((s.source, s.category) for s in selected)
    assert len(groups) == 6 and set(groups.values()) == {2, 3}
    vector_store.main(["--build", "--collection", "all", "--rebuild", "--workers", "2"])
    reranker.main(["--smoke-eval", "6"])
    output = capsys.readouterr().out
    assert all(label in output for label in ("Doc Recall@5", "Page Recall@5", "MRR@5", "NDCG@5"))
    rows = {
        line.split()[0]: list(map(float, line.split()[1:]))
        for line in output.splitlines()
        if line.startswith(("v1 ", "v2 ", "v3 "))
    }
    assert set(rows) == {"v1", "v2", "v3"}
    assert rows["v1"][1:] == [0.0, 0.0, 0.0]
    assert rows["v2"][1] == rows["v3"][1] == 1.0
    assert {path for path, _ in api.requests} == {"embeddings"}
