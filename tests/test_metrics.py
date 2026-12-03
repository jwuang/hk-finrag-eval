"""Phase 2 metrics with hand-scored rankings, financial answers, and offline SDK calls."""

import json
from collections.abc import Iterator
from math import inf, log2, nextafter
from pathlib import Path
from typing import Any

import httpx
import pytest
from openai import OpenAI

from eval.metrics import (
    compute_retrieval_metrics,
    compute_system_metrics,
    doc_recall_at_k,
    false_refusal_rate_item,
    is_clean_refusal,
    llm_judge_eval,
    mrr_at_k,
    ndcg_at_k,
    normalize_unit_scale,
    numeric_accuracy,
    page_recall_at_k,
    parse_numeric_and_unit,
    refusal_accuracy,
)
from src.config import Settings
from src.schemas import (
    Chunk,
    FailureCategory,
    LLMJudgeOutput,
    QueryResponse,
    RetrievalResult,
    TokenUsage,
)
from src.utils.openai_client import OpenAIClient
from tests.test_phase0_core import MESSAGES, OfflineAPI

pytest_plugins = ("tests.test_phase0_core",)


def ranking(*pages: tuple[str, int]) -> list[RetrievalResult]:
    return [
        RetrievalResult(
            chunk=Chunk(
                chunk_id=f"chunk-{rank}",
                doc_name=doc,
                company="Example",
                fiscal_year=2024,
                page_num=page,
                chunk_type="text",
                text="Report excerpt",
            ),
            rank=rank,
            score=1 / rank,
        )
        for rank, (doc, page) in enumerate(pages, start=1)
    ]


def test_retrieval_retains_chunk_ranks_but_counts_each_gold_page_once() -> None:
    hits = ranking(("other", 7), ("filing", 2), ("filing", 7), ("filing", 7), ("filing", 9))
    gold = [7, 9, 11, 9]
    assert doc_recall_at_k(hits, "filing", 1) == 0.0
    assert doc_recall_at_k(hits, "filing", 2) == 1.0
    assert page_recall_at_k(hits, "filing", gold, 2) == 0.0
    assert page_recall_at_k(hits, "filing", gold, 4) == 1 / 3
    assert page_recall_at_k(hits, "filing", gold, 5) == 2 / 3
    assert mrr_at_k(hits, "filing", gold, 2) == 0.0
    assert mrr_at_k(hits, "filing", gold) == 1 / 3
    # Relevant ranks 3 and 5. Three gold pages would ideally occupy ranks 1, 2 and 3.
    ideal = 1 + 1 / log2(3) + 0.5
    assert ndcg_at_k(hits, "filing", gold) == pytest.approx((0.5 + 1 / log2(6)) / ideal)
    assert compute_retrieval_metrics(hits, "filing", gold, ks=(3,)) == {
        "doc_recall@3": 1.0,
        "page_recall@3": 1 / 3,
        "mrr@3": 1 / 3,
        "ndcg@3": pytest.approx(0.5 / ideal),
    }


def test_ndcg_caps_ideal_at_cutoff_and_ignores_repeated_hits() -> None:
    hits = ranking(("filing", 3), ("filing", 5), ("filing", 3), ("filing", 5))
    assert ndcg_at_k(hits, "filing", [3, 5, 7], k=2) == 1.0
    assert ndcg_at_k(hits, "filing", [3, 5], k=10) == 1.0
    assert ndcg_at_k(hits, "filing", [3], k=10) == 1.0
    assert ndcg_at_k(hits, "other", [3], k=10) == 0.0


def test_missing_evidence_and_empty_rankings() -> None:
    hits = ranking(("filing", 3))
    scores = compute_retrieval_metrics(hits, "filing", [])
    for k in (3, 5, 10):
        assert scores[f"doc_recall@{k}"] == 1.0
        for metric in ("page_recall", "mrr", "ndcg"):
            assert scores[f"{metric}@{k}"] is None
    for results, cutoff in (([], 5), (hits, 0)):
        assert set(compute_retrieval_metrics(results, "filing", [3], (cutoff,)).values()) == {0.0}


@pytest.mark.parametrize(
    ("text", "display", "unit", "base", "dimension"),
    [
        ("(45.2)", -45.2, None, -45.2, "number"),
        ("Net loss was ($45.2 million).", -45.2, "USD million", -45.2e6, "USD"),
        ("(45.2) million HKD", -45.2, "HKD million", -45.2e6, "HKD"),
        ("−HK$1,250k", -1250, "HKD thousand", -1.25e6, "HKD"),
        ("USD -2.5m", -2.5, "USD million", -2.5e6, "USD"),
        ("2.5 mn RMB", 2.5, "RMB million", 2.5e6, "CNY"),
        ("CNY 2.5bn", 2.5, "CNY billion", 2.5e9, "CNY"),
        ("€3b", 3, "EUR billion", 3e9, "EUR"),
        ("£.5t", 0.5, "GBP trillion", 5e11, "GBP"),
        ("0.5 trillion GBP", 0.5, "GBP trillion", 5e11, "GBP"),
        ("25 basis points", 25, "bps", 0.25, "%"),
        ("−12 bps", -12, "bps", -0.12, "%"),
        ("1 percentage point", 1, "percentage points", 1, "%"),
        ("1.3 pp", 1.3, "percentage points", 1.3, "%"),
        ("1.5 percent", 1.5, "%", 1.5, "%"),
        ("−.45%", -0.45, "%", -0.45, "%"),
        ("2 times", 2, "x", 2, "x"),
        ("1.2x", 1.2, "x", 1.2, "x"),
        ("In 2024, the count was 35.", 35, None, 35, "number"),
    ],
)
def test_display_amount_and_normalized_dimension(
    text: str, display: float, unit: str | None, base: float, dimension: str
) -> None:
    assert parse_numeric_and_unit(text) == (display, unit)
    normalized, actual_dimension = normalize_unit_scale(display, unit)
    assert actual_dimension == dimension
    assert normalized == pytest.approx(base)


@pytest.mark.parametrize(
    ("text", "numeric", "unit", "gold", "gold_unit", "expected"),
    [
        ("$1.25 billion", None, None, 1250, "USD million", 1.0),
        ("$1,250 million", None, None, 1.25, "$ billion", 1.0),
        ("Profit was $1.25 billion dollars.", None, None, 1250, "USD million", 1.0),
        ("$1.25 million", None, None, 1.25, "$ billion", 0.0),
        ("RMB 2,500 thousand", None, None, 2.5, "CNY millions", 1.0),
        ("The balance was 1.25 RMBbn.", None, None, 1250, "CNYmn", 1.0),
        ("($45.2 million)", None, None, -45_200, "USD k", 1.0),
        ("($45.2 million)", None, None, 45.2, "USD mn", 0.0),
        ("HK$10m", None, None, 10, "USD million", 0.0),
        ("10%", None, None, 10, "times", 0.0),
        ("same count", 25, "shares", 25, "days", 0.0),
        ("25 million", None, None, 25e6, None, 1.0),
        ("€1.25 billion", 1250, "USD million", 1.25, "$ billion", 1.0),
        ("€1.25 billion", 900, "EUR million", 1.25, "EUR billion", 0.0),
        ("Revenue moved from $900 million to $1.25 billion.", 1.25, None, 1250, "USD m", 1.0),
        ("Reported in HKD million", 1.25, None, 1250, "HKD thousand", 1.0),
        ("1.25", None, "USD billion", 1250, "USD million", 1.0),
        ("The count hasn't fallen from 4.", None, None, 4, None, 1.0),
        ("0.55%", None, None, 0.5, "%", 1.0),
        ("0.5501%", None, None, 0.5, "%", 0.0),
        ("", nextafter(0.55, inf), "%", 0.5, "%", 0.0),
        ("50.5%", None, None, 50, "percent", 1.0),
        ("125 bps", None, None, 1.25, "%", 1.0),
        ("1.25%", None, None, 125, "basis points", 1.0),
        ("1.31 pp", None, None, 125, "bps", 0.0),
        ("100.99", None, None, 100, None, 1.0),
        ("101.01", None, None, 100, None, 0.0),
        ("−101", None, None, -100, None, 1.0),
        ("−0.0001", None, None, 0, None, 1.0),
        ("0.00011", None, None, 0, None, 0.0),
        ("0", None, None, 0, None, 1.0),
        ("No figure disclosed.", None, None, 0, None, 0.0),
        ("Qualitative answer", None, None, None, None, None),
    ],
)
def test_numeric_accuracy(
    text: str,
    numeric: float | None,
    unit: str | None,
    gold: float | None,
    gold_unit: str | None,
    expected: float | None,
) -> None:
    assert numeric_accuracy(text, numeric, unit, gold, gold_unit) == expected


def test_custom_tolerance_and_no_amount() -> None:
    assert numeric_accuracy("", 102, "x", 100, "times", tol=0.02) == 1.0
    assert numeric_accuracy("", 102, "x", 100, "times", tol=0.019) == 0.0
    assert parse_numeric_and_unit("Not disclosed in the 2024 annual report.") == (None, None)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("3M’s FY2018 capital expenditures were USD 1,577 million.", (1577, "USD million")),
        ("3M's capex was $1,577 million.", (1577, "USD million")),
        ("3M reported net PP&E of USD 8.738 billion.", (8.738, "USD billion")),
        ("3M", (None, None)),
        ("$3m", (3, "USD million")),
        ("HK$3M", (3, "HKD million")),
        ("USD 3M", (3, "USD million")),
        ("3 million", (3, "million")),
        ("3mn", (3, "million")),
        ("3.5m", (3.5, "million")),
        (
            "Marketing Services grew in fiscal 2025. Revenue was RMB 145 billion.",
            (145, "RMB billion"),
        ),
    ],
)
def test_issuer_names_and_fiscal_years_are_not_financial_amounts(text, expected):
    assert parse_numeric_and_unit(text) == expected


@pytest.mark.parametrize("separator", [", calculated as ", ". This uses "])
def test_headline_ratio_precedes_calculation_operands(separator):
    text = (
        "General Mills’s FY2020 working capital ratio was **0.68**"
        + separator
        + "total current assets of $5,121.3 million divided by total current liabilities."
    )
    assert parse_numeric_and_unit(text) == (0.68, None)
    assert numeric_accuracy(text, None, None, 0.68, None) == 1
    assert numeric_accuracy(text, 0.68, None, 0.68, None) == 1
    assert numeric_accuracy(text, None, None, 5121.3, None) == 0
    assert numeric_accuracy(text, 0.7, "x", 0.68, None) == 0


@pytest.mark.parametrize(
    ("text", "numeric", "unit", "gold", "gold_unit", "expected"),
    [
        ("$0 million", None, None, 0, None, 1),
        ("", 0, "USD billion", 0, None, 1),
        ("", 0.00001, "USD", 0, None, 0),
        ("24.26×", None, None, 24.26, None, 1),
        ("", 24.26, "times", 24.26, None, 1),
        ("24.26", None, None, 24.26, "x", 1),
        ("24.26%", None, None, 24.26, None, 0),
        ("USD 24.26", None, None, 24.26, "times", 0),
    ],
)
def test_compatible_zero_and_dimensionless_multiples(
    text, numeric, unit, gold, gold_unit, expected
):
    assert numeric_accuracy(text, numeric, unit, gold, gold_unit) == expected


@pytest.mark.parametrize(
    ("question", "reference", "gold", "gold_unit", "answer", "expected"),
    [
        ("What was net income (in USD millions)?", "$11588.00", 11588, "USD", "$11.588 billion", 1),
        ("Answer in USD billions.", "$8.70", 8.7, "USD", "$8,738 million", 1),
        ("Give the result in USD thousands.", "1577", 1577, None, "$1.577 million", 1),
        ("Report all figures in USD thousands.", "1577", 1577, None, "$1.577 million", 1),
        ("Answer in units of percents.", "4.2", 4.2, None, "4.18%", 1),
        ("Answer in USD millions.", "$1.2 billion", 1.2, "USD", "$1,200 million", 1),
        ("Answer in USD millions.", "$1.2 billion", 1.2, "USD", "$1.2 million", 0),
        ("Answer in USD millions.", "1.2", 1.2, "USD thousand", "$1,200", 1),
        ("Answer in USD millions.", "1.2", 1.2, "HKD", "$1.2 million", 0),
        ("What was the amount?", "$11588.00", 11588, "USD", "$11,588 million", 0),
        (
            "The inputs are reported in USD millions. What was the count?",
            "7",
            7,
            None,
            "$7 million",
            0,
        ),
        ("What was return on assets (ROA)?", "-0.02", -0.02, None, "−2%", 1),
        ("What was the return?", "-0.02", -0.02, None, "−2.05%", 1),
        ("What was Apple's FY2022 return?", "-0.02", -0.02, None, "−2%", 1),
        ("What was the ratio?", "-0.02", -0.02, None, "−2.051%", 0),
        ("What was FY2022 ROA? Round to two decimals.", "-0.02", -0.02, None, "−1.53%", 0),
        ("What was the ratio?", "-2%", -2, "%", "-0.02", 1),
        ("Return your answer to two decimal places.", "-0.02", -0.02, None, "−2%", 0),
        ("What was the revenue (in USD millions)?", "$100", 100, "USD", "$101.01 million", 0),
    ],
)
def test_explicit_question_units_and_ratio_tolerances(
    question, reference, gold, gold_unit, answer, expected
):
    assert (
        numeric_accuracy(
            answer, None, None, gold, gold_unit, question_context=question, gold_answer=reference
        )
        == expected
    )


@pytest.mark.parametrize(
    ("abstained", "answer", "clean", "refused"),
    [
        (True, "", True, True),
        (True, "This falls outside the supplied filing.", True, True),
        (False, "Insufficient evidence to answer.", True, True),
        (False, "The FY 2024 report does not disclose this on pages 12–14.", True, True),
        (False, "I can’t determine it from the 2024 annual report (p. 37).", True, True),
        (False, "The figure is not in the provided context.", True, True),
        (
            False,
            "No standalone fiscal year 2025 profit before tax is disclosed [HSBC-2025-EN, p. 87] [HSBC-2025-EN, p. 89].",
            True,
            True,
        ),
        (False, "The filing does not provide the breakdown [2024-10-K, p. 87].", True, True),
        (False, "3M did not disclose segment profit [3M-2024, p. 34].", True, True),
        (False, "The reports do not state the amount [2025 Q3, p. 4].", True, True),
        (False, "The ratio cannot be calculated [FY-2025, p. 87].", True, True),
        (
            False,
            "No forecast is disclosed [2025-10-K, p. 87], but I estimate HK$4.2 million.",
            False,
            False,
        ),
        (False, "The result is not disclosed, but I estimate [HK$4m].", False, False),
        (False, "Not disclosed, but I estimate HK$4.2 million.", False, False),
        (True, "My estimate is (45.2).", False, True),
        (True, "It was 0%.", False, True),
        (False, "Not disclosed, perhaps five million dollars.", False, False),
        (False, "Revenue was HK$4m. The breakdown is not disclosed.", False, False),
        (False, "Revenue was HK$3.5 million.", False, False),
        (False, "Revenue increased.", False, False),
        (False, "", False, False),
    ],
)
def test_refusal_and_false_refusal(
    abstained: bool, answer: str, clean: bool, refused: bool
) -> None:
    assert is_clean_refusal(abstained, answer) is clean
    assert refusal_accuracy(abstained, answer, False) == float(clean)
    assert refusal_accuracy(abstained, answer, True) is None
    assert false_refusal_rate_item(abstained, answer, True) == float(refused)
    assert false_refusal_rate_item(abstained, answer, False) is None


def test_system_metrics_including_cached_queries() -> None:
    responses = [
        QueryResponse(
            answer="amount",
            latency_ms=latency,
            cache_hit=hit,
            token_usage=TokenUsage(
                prompt_tokens=prompt, completion_tokens=completion, estimated_cost_usd=cost
            ),
        )
        for latency, hit, prompt, completion, cost in [
            (50, False, 10, 4, 0.02),
            (10, True, 0, 0, 0.0),
            (30, False, 30, 8, 0.06),
            (20, True, 0, 0, 0.0),
        ]
    ]
    assert compute_system_metrics(responses).model_dump() == {
        "sample_count": 4,
        "p50_ms": 25,
        "p95_ms": 47,
        "mean_ms": 27.5,
        "avg_prompt_tokens": 10,
        "avg_completion_tokens": 3,
        "est_cost_per_100_queries_usd": 2,
        "cache_hit_rate": 0.5,
    }
    responses[0].token_usage.estimated_cost_usd = None
    unknown = compute_system_metrics(responses)
    assert unknown.est_cost_per_100_queries_usd is None and unknown.mean_ms == 27.5


def test_system_metrics_empty_and_singleton() -> None:
    assert compute_system_metrics([]).model_dump(exclude_none=True) == {"sample_count": 0}
    query = QueryResponse(
        answer="", latency_ms=7, cache_hit=True, token_usage=TokenUsage(estimated_cost_usd=0)
    )
    single = compute_system_metrics([query])
    assert single.sample_count == 1
    assert single.p50_ms == single.p95_ms == single.mean_ms == 7
    assert single.est_cost_per_100_queries_usd == 0 and single.cache_hit_rate == 1


@pytest.fixture
def client(tmp_path: Path, settings: Settings, sdk: OpenAI) -> Iterator[OpenAIClient]:
    configured = settings.model_copy(update={"openai_judge_model": "fixture-judge"})
    with OpenAIClient(configured, client=sdk, cache_path=tmp_path / "cache.db") as cached:
        yield cached


def test_structured_judge_and_sqlite_replay(
    client: OpenAIClient, api: OfflineAPI, sdk: OpenAI, tmp_path: Path
) -> None:
    verdict = LLMJudgeOutput(
        faithfulness=1,
        answer_correctness=1,
        failure_category=FailureCategory.NONE,
        reason="The amounts and currencies match the table.",
    )

    def judge(path: str, body: dict[str, Any]) -> httpx.Response:
        return api.completion(
            body, {"role": "assistant", "content": verdict.model_dump_json()}, "stop"
        )

    api.override = judge
    args = ("What was revenue?", "HK$1.5m", ["HKD in thousands", "Revenue 1,500"], "HK$1,500k")
    assert llm_judge_eval(*args, client=client, gold_numeric=1.5, gold_unit="HKD m") == verdict
    body = api.requests[0][1]
    assert body["model"] == "fixture-judge" and body["temperature"] == 0.0
    schema = body["response_format"]["json_schema"]
    assert schema["name"] == "LLMJudgeOutput" and schema["strict"] is True
    assert json.loads(body["messages"][1]["content"]) == {
        "question": args[0],
        "gold_answer": args[1],
        "contexts": args[2],
        "pred_answer": args[3],
        "is_answerable": True,
        "gold_numeric": 1.5,
        "gold_unit": "HKD m",
    }
    with OpenAIClient(client.settings, client=sdk, cache_path=tmp_path / "cache.db") as reopened:
        assert (
            llm_judge_eval(*args, client=reopened, gold_numeric=1.5, gold_unit="HKD m") == verdict
        )
        assert len(api.requests) == 1
        usage = reopened.session_usage
        assert (usage.cache_hits, usage.api_calls, usage.total_tokens) == (1, 0, 0)
        llm_judge_eval(*args, client=reopened, is_answerable=False)
        assert len(api.requests) == 2
        assert json.loads(api.requests[-1][1]["messages"][1]["content"])["is_answerable"] is False
        llm_judge_eval(*args, client=reopened, model="alternate-judge")
        assert len(api.requests) == 3 and api.requests[-1][1]["model"] == "alternate-judge"


def test_model_option_learning_applies_to_new_payloads_and_preserves_cache_keys(
    client: OpenAIClient, api: OfflineAPI, sdk: OpenAI, tmp_path: Path
) -> None:

    def reject_options(path: str, body: dict[str, Any]) -> httpx.Response | None:
        if body["model"] == "restricted":
            for option in ("max_tokens", "temperature"):
                if option in body:
                    return httpx.Response(
                        400,
                        json={
                            "error": {
                                "message": f"Unsupported parameter: {option}",
                                "param": option,
                                "code": "unsupported_parameter",
                            }
                        },
                    )
        return None

    api.override = reject_options
    assert not client.chat_completion(MESSAGES, model="restricted", max_tokens=8).cache_hit
    assert len(api.requests) == 3
    assert api.requests[0][1]["max_tokens"] == 8
    assert api.requests[1][1]["max_completion_tokens"] == 8
    assert "temperature" in api.requests[1][1] and "temperature" not in api.requests[2][1]
    assert not client.chat_completion(MESSAGES, model="restricted", max_tokens=19).cache_hit
    assert len(api.requests) == 4
    adapted = api.requests[-1][1]
    assert adapted["max_completion_tokens"] == 19
    assert "max_tokens" not in adapted and "temperature" not in adapted
    client.chat_completion(MESSAGES, model="unrestricted", max_tokens=19, temperature=0.7)
    assert len(api.requests) == 5
    assert api.requests[-1][1]["max_tokens"] == 19 and api.requests[-1][1]["temperature"] == 0.7
    # A fresh instance knows no adaptations. Both original request hashes must still replay.
    with OpenAIClient(client.settings, client=sdk, cache_path=tmp_path / "cache.db") as reopened:
        for limit in (8, 19):
            assert reopened.chat_completion(
                MESSAGES, model="restricted", max_tokens=limit
            ).cache_hit
        assert len(api.requests) == 5
        reopened.chat_completion(MESSAGES, model="restricted", max_tokens=21)
        assert len(api.requests) == 8 and api.requests[5][1]["max_tokens"] == 21


def test_default_pricing_and_unpriced_custom_model(client: OpenAIClient) -> None:
    # The offline chat endpoint returns ten input and four output tokens per response.
    for model, cost in [("gpt-6-luna", 3e-6), ("gpt-6.2-sol", 60e-6), ("gpt-6.2-astra", 240e-6)]:
        assert client.chat_completion(MESSAGES, model=model).estimated_cost_usd == pytest.approx(
            cost
        )
    for model, cost in [("text-embedding-3-small", 0.2e-6), ("text-embedding-3-large", 1.3e-6)]:
        result = client.embed_texts(["0123456789"], model=model)
        assert result.estimated_cost_usd == pytest.approx(cost)
    assert (
        client.chat_completion(MESSAGES, model="custom-unpriced-model").estimated_cost_usd is None
    )
    assert client.session_usage.estimated_cost_usd is None
