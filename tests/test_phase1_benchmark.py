"""Offline benchmark construction, from source bytes through human-reviewed JSONL."""

from __future__ import annotations

import csv
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock

import httpx
import pymupdf
import pytest
from openai import OpenAI
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam
from openai.types.shared_params import ResponseFormatJSONSchema

from eval import extract_hkex_pages as extract
from eval import fetch_financebench as finance
from eval import generate_hkex_qa as generate
from eval import validate_benchmark as validate
from src.schemas import EvalSample
from src.schemas import QuestionCategory as Q
from src.utils.openai_client import OpenAIClient, StructuredResult


def financial_pdf() -> bytes:
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((50, 50), "Cover")
        page = pdf.new_page()
        page.insert_text((50, 40), "Consolidated Income Statement")
        page.insert_text((50, 60), "Revenue was 120 million. Prior revenue was 100 million.")
        for x in (50, 220, 310):
            page.draw_line((x, 85), (x, 155))
        for y in (85, 110, 135, 155):
            page.draw_line((50, y), (310, y))
        for y, left, right in [
            (103, "Item", "2025"),
            (128, "Revenue", "120"),
            (150, "Gross Profit", "30"),
        ]:
            page.insert_text((55, y), left)
            page.insert_text((225, y), right)
        page = pdf.new_page()
        page.insert_text((50, 40), "Management Discussion and Analysis")
        page.insert_text((50, 70), "Revenue increased primarily due to new customers.")
        pdf.new_page().insert_text((50, 50), "Corporate addresses and contact details")
        return pdf.tobytes()


def question(
    number: int = 0, kind: str = "domain-relevant", doc: int = 0
) -> finance.FinanceQuestion:
    name = f"Company{doc}_2024_10K"
    return finance.FinanceQuestion(
        financebench_id=f"fb-{number:03d}",
        company=f"Company{doc}",
        doc_name=name,
        question="What was revenue?",
        answer="$1,250 million",
        question_type=kind,
        question_reasoning="information extraction",
        evidence=[finance.Evidence(evidence_page_num=0, doc_name=name, evidence_text="Cover")],
    )


def test_financebench_normalizes_page_origin_year_and_category() -> None:
    row = question()
    row.evidence.extend(
        [
            finance.Evidence(evidence_page_num=59, evidence_text="Revenue"),
            finance.Evidence(evidence_page_num=59, evidence_text="Revenue"),
        ]
    )
    info = finance.DocumentInfo(doc_name=row.doc_name, doc_period="2023-12-31")
    sample = finance.normalize(row, info, 60)
    assert sample.evidence_pages == [1, 60] and sample.evidence_text == "Cover\nRevenue"
    assert sample.source == "financebench" and sample.fiscal_year == 2023
    assert sample.category == Q.MULTI_HOP
    with pytest.raises(ValueError, match="outside"):
        finance.normalize(row, info, 59)
    row.evidence = row.evidence[:1]
    info.doc_period = None
    assert finance.normalize(row, info).fiscal_year == 2024
    assert finance.normalize(row, info).category == Q.DIRECT_LOOKUP
    row.question_type = "novel-generated"
    assert finance.normalize(row, info).category == Q.DIRECT_LOOKUP
    row.question = "Compare management's outlook with the disclosed segment results."
    assert finance.normalize(row, info).category == Q.MULTI_HOP
    for reason, expected in [
        ("logical reasoning", Q.MULTI_HOP),
        ("Numerical reasoning", Q.NUMERICAL_REASONING),
    ]:
        row.question_reasoning = reason
        assert finance.normalize(row, info).category == expected
    row.question_type = "metrics-generated"
    row.question_reasoning = "information extraction"
    assert finance.normalize(row, info).category == Q.NUMERICAL_REASONING
    row.evidence[0].evidence_page_num = -1
    with pytest.raises(ValueError, match="outside"):
        finance.normalize(row, info)


@pytest.mark.parametrize(
    ("answer", "value", "unit"),
    [
        ("$1577.00", 1577, "USD"),
        ("$1,250 million", 1250, "USD million"),
        ("($45.2 million)", -45.2, "USD million"),
        ("(24.8)", -24.8, None),
        ("12.5%", 12.5, "%"),
        ("1.45x", 1.45, "x"),
        ("25 bps", 25, "bps"),
        ("−7 basis points", -7, "bps"),
        ("9.2 percent", 9.2, "%"),
        ("HK$3.6 billion", 3.6, "HKD billion"),
        ("$-20.5", -20.5, "USD"),
        ("No, revenue declined in 2024.", None, None),
        ("20 to 30", None, None),
    ],
)
def test_numeric_normalization(answer: str, value: float | None, unit: str | None) -> None:
    assert finance.parse_numeric_answer(answer) == (value, unit)


def test_stratified_selection_is_stable_compact_and_balanced() -> None:
    types = ["metrics-generated", "domain-relevant", "novel-generated"]
    rows = [question(i, types[i % 3], i // 6) for i in range(150)]
    selected = finance.select_questions(rows, 60)
    assert selected == finance.select_questions(rows[::-1], 60)
    assert len({r.financebench_id for r in selected}) == 60
    assert Counter(r.question_type for r in selected) == {t: 20 for t in types}
    assert 15 <= len({r.doc_name for r in selected}) <= 20
    assert len({r.company for r in selected}) == len({r.doc_name for r in selected})
    assert len(finance.select_questions(rows, None)) == 150
    rare = [r for r in rows if r.question_type != types[0] or r.financebench_id == "fb-000"]
    counts = Counter(r.question_type for r in finance.select_questions(rare, 60))
    assert counts[types[0]] == 1 and sorted(counts.values()) == [1, 29, 30]


@pytest.mark.parametrize("media_succeeds", [True, False])
def test_download_fallback_and_warm_pdf_reuse(tmp_path: Path, media_succeeds: bool) -> None:
    row = question()
    info = finance.DocumentInfo(
        doc_name=row.doc_name, doc_period=2024, doc_link="https://filings.invalid/report.pdf"
    )
    pdf = financial_pdf()
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requests.append(url)
        if url.endswith("open_source.jsonl"):
            return httpx.Response(200, text=row.model_dump_json() + "\n")
        if url.endswith("document_information.jsonl"):
            return httpx.Response(200, text=info.model_dump_json() + "\n")
        if url.startswith(finance.RAW):
            return httpx.Response(
                200, content=b"version https://git-lfs.github.com/spec/v1\noid sha256:test\n"
            )
        if url.startswith(finance.MEDIA):
            return httpx.Response(
                200, content=pdf if media_succeeds else b"<html>unavailable</html>"
            )
        assert url == info.doc_link
        return httpx.Response(200, content=pdf)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        source = tmp_path / "pdfs"
        out = tmp_path / "bench" / "financebench_eval.jsonl"
        samples = finance.fetch(client, source, out, 60)
        assert validate.read_samples(out) == samples and samples[0].evidence_pages == [1]
        assert (source / f"{row.doc_name}.pdf").read_bytes() == pdf
        assert (info.doc_link in requests) != media_succeeds
        requests.clear()
        finance.fetch(client, source, out, None)
        assert len(requests) == 2 and all(url.endswith(".jsonl") for url in requests)


@pytest.mark.parametrize(
    ("name", "company", "ticker", "year"),
    [
        ("Alibaba-FY2026-EN.pdf", "Alibaba Group", "9988.HK", 2026),
        ("HSBC-FY2025-EN.pdf", "HSBC Holdings", "0005.HK", 2025),
        ("Meituan-FY2025-EN.pdf", "Meituan", "3690.HK", 2025),
        ("Tencent-FY2025-EN.pdf", "Tencent Holdings", "0700.HK", 2025),
        ("0700.HK_Tencent_Holdings_2024.pdf", "Tencent Holdings", "0700.HK", 2024),
        ("123_Sample_Company_2023.pdf", "Sample Company", "0123.HK", 2023),
        ("Example-Group-FY2024-EN.pdf", "Example Group", None, 2024),
    ],
)
def test_filename_conventions(name: str, company: str, ticker: str | None, year: int) -> None:
    assert extract.parse_filename(Path(name)) == (company, ticker, year)


def test_two_stage_extraction_preserves_pdf_pages_and_markdown(tmp_path: Path) -> None:
    path = tmp_path / "Tencent-FY2025-EN.pdf"
    path.write_bytes(financial_pdf())
    output = tmp_path / "parsed" / "pages.json"
    extract.main(
        [
            "--workers",
            "1",
            "--pdf-dir",
            str(tmp_path),
            "--pages-per-pdf",
            "2",
            "--output",
            str(output),
        ]
    )
    (report,) = extract.CoreIndex.model_validate_json(output.read_bytes()).documents
    assert report.page_count == 4 and report.company == "Tencent Holdings"
    table, narrative = report.pages
    assert (table.page_num, table.page_role, narrative.page_num, narrative.page_role) == (
        2,
        "table",
        3,
        "narrative",
    )
    assert (
        table.table_count == 1
        and "Revenue" in table.table_previews[0]
        and "| ---" in table.table_previews[0]
    )
    assert "Revenue increased primarily" in narrative.text
    assert table.score > extract.score_page(1, "Cover").score


def report(name: str) -> extract.ReportPages:
    return extract.ReportPages(
        doc_name=name,
        company=name,
        ticker=None,
        fiscal_year=2025,
        page_count=4,
        pages=[
            extract.score_page(
                2,
                "Consolidated Income Statement\nRevenue was 120 million. Prior revenue was 100 million.",
            ),
            extract.score_page(
                3,
                "Management Discussion and Analysis\nRevenue increased primarily due to new customers.",
            ),
        ],
    )


class FakeJudge:
    def __init__(self, bad_quote_once: bool = False) -> None:
        self.calls: list[tuple[str, str, int]] = []
        self.bad_quote_once = bad_quote_once

    def parse_structured(
        self,
        messages: Sequence[ChatCompletionMessageParam],
        response_model: type[generate.QABatch],
        *,
        model: str,
        temperature: float,
    ) -> StructuredResult[generate.QABatch]:
        assert response_model is generate.QABatch and temperature == 0
        task = json.loads(cast(str, messages[1]["content"]))
        category = Q(task["category"])
        self.calls.append((model, category.value, task["count"]))
        if category == Q.MULTI_HOP:
            assert task["table_narrative_pairs"] == [[2, 3]]
        items = []
        for i in range(task["first_item"], task["first_item"] + task["count"]):
            evidence = [generate.Quotation(page_num=2, quote="Revenue was 120 million.")]
            if category == Q.MULTI_HOP:
                evidence.append(
                    generate.Quotation(
                        page_num=3, quote="Revenue increased primarily due to new customers."
                    )
                )
            if category == Q.UNANSWERABLE:
                evidence = []
            if self.bad_quote_once:
                evidence = [generate.Quotation(page_num=99, quote="invented")]
                self.bad_quote_once = False
            numeric = category == Q.NUMERICAL_REASONING
            items.append(
                generate.Candidate(
                    question=f"{task['company']} FY{task['fiscal_year']} {category.value} question {i}?",
                    gold_answer="20%" if numeric else "Sample answer",
                    gold_numeric=20 if numeric else None,
                    unit="%" if numeric else None,
                    formula_expression="yoy_growth(120,100)" if numeric else None,
                    is_answerable=category != Q.UNANSWERABLE,
                    evidence=evidence,
                )
            )
        return StructuredResult[generate.QABatch](
            parsed=generate.QABatch(items=items), model=model, latency_ms=0, cache_hit=False
        )


@pytest.mark.parametrize("n", [3, 4])
def test_qa_allocation_batches_ids_and_paired_evidence(n: int) -> None:
    index = extract.CoreIndex(
        documents=[report(name) for name in ("Alpha", "Bravo", "Charlie", "Delta")[:n]]
    )
    client = FakeJudge()
    samples = generate.generate_questions(index, client, "configured-judge")
    assert len(samples) == len({s.id for s in samples}) == 80
    assert Counter(s.category for s in samples) == generate.TOTALS
    per_company = Counter(s.company for s in samples)
    assert max(per_company.values()) - min(per_company.values()) <= 1
    assert all(m == "configured-judge" and size <= 6 for m, _, size in client.calls)
    if n == 4:
        assert len(client.calls) == 16 and set(per_company.values()) == {20}
    assert samples[0].id == "hkex_alpha_direct_lookup_01"
    for s in samples:
        if s.category == Q.MULTI_HOP:
            assert s.evidence_pages == [2, 3] and "new customers." in s.evidence_text
        if not s.is_answerable:
            assert s.evidence_pages == [] and s.evidence_text == ""
    again = generate.generate_questions(
        extract.CoreIndex(documents=index.documents[::-1]), FakeJudge(), "configured-judge"
    )
    assert samples == again


def test_generator_repairs_invalid_citations_and_preflights_roles() -> None:
    index = extract.CoreIndex(documents=[report(name) for name in ("A", "B", "C", "D")])
    client = FakeJudge(bad_quote_once=True)
    assert (
        len(generate.generate_questions(index, client, "judge")) == 80 and len(client.calls) == 17
    )
    index.documents[-1].pages.pop()
    client.calls.clear()
    with pytest.raises(ValueError, match="both roles"):
        generate.generate_questions(index, client, "judge")
    assert not client.calls


def test_judge_batches_replay_from_sqlite_across_runs(tmp_path: Path) -> None:
    judge = FakeJudge()
    index = extract.CoreIndex(
        documents=[report(name) for name in ("Alpha", "Bravo", "Charlie", "Delta")]
    )

    def respond(
        *,
        model: str,
        messages: Sequence[ChatCompletionMessageParam],
        response_format: ResponseFormatJSONSchema,
        temperature: float,
    ) -> ChatCompletion:
        assert response_format["json_schema"]["strict"] is True
        result = judge.parse_structured(
            messages, generate.QABatch, model=model, temperature=temperature
        )
        return ChatCompletion.model_validate(
            {
                "id": "offline",
                "object": "chat.completion",
                "created": 1,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": result.parsed.model_dump_json(),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            }
        )

    sdk = MagicMock(spec=OpenAI)
    sdk.chat.completions.create.side_effect = respond
    db = tmp_path / "judge.db"
    with OpenAIClient(client=sdk, cache_path=db) as cold:
        samples = generate.generate_questions(index, cold, "offline-judge")
        assert cold.session_usage.api_calls == 16
    with OpenAIClient(client=sdk, cache_path=db) as warm:
        assert generate.generate_questions(index, warm, "offline-judge") == samples
        assert warm.session_usage.cache_hits == 16 and warm.session_usage.total_tokens == 0
    assert len(judge.calls) == 16


@pytest.mark.parametrize(
    ("formula", "expected"),
    [
        ("-2**2 + +5 * 8 / 2 - 3", 13),
        ("abs(-5) + round(1.6) + round(3.25, 1)", 10.2),
        ("min([5, 6]) + max(3, 4) + sum((1, 2), 3)", 15),
        ("yoy_growth(120,100)", 20),
        ("cagr(121,100,2)", 10),
        ("margin_pct(5,20)", 25),
    ],
)
def test_arithmetic(formula: str, expected: float) -> None:
    assert validate.evaluate_formula(formula) == pytest.approx(expected)


@pytest.mark.parametrize(
    "formula",
    [
        "unknown(2)",
        "x.real",
        "__import__('math')",
        "[x for x in (1,2)]",
        "2 // 1",
        "True + 2",
        "'4' * 3",
        "1/0",
        "10**999999",
        "round(2, ndigits=1)",
        "(1,2)[0]",
    ],
)
def test_arithmetic_rejects_non_whitelisted_and_nonfinite(formula: str) -> None:
    with pytest.raises(ValueError):
        validate.evaluate_formula(formula)


def sample(**updates: object) -> EvalSample:
    values = {
        "id": "hkex-test",
        "category": "direct_lookup",
        "source": "hkex",
        "doc_name": "Tencent-FY2025-EN",
        "company": "Tencent Holdings",
        "ticker": "0700.HK",
        "fiscal_year": 2025,
        "question": "What was Tencent's FY2025 revenue?",
        "gold_answer": "120 million",
        "evidence_pages": [2],
        "evidence_text": "Revenue was 120 million.",
    }
    return EvalSample.model_validate({**values, **updates})


def test_entity_math_and_grounding_checks() -> None:
    s = sample()
    pages = {2: s.evidence_text, 3: "New customers supported growth."}
    assert validate.validate_sample(s, pages).status == "pass"
    for q in (
        "0700.HK's 2025 revenue?",
        "Tencent Holdings in FY2025?",
        "Did Tencent grow in 2025?",
    ):
        assert validate.mentions_entity_year(q, s.company, s.ticker, s.fiscal_year)
    for q in (
        "Tencent in FY2026?",
        "Tencent in 20250?",
        "NotTencent in 2025?",
        "Someone else in 2025?",
    ):
        assert validate.validate_sample(sample(question=q), pages).checks["entity/year"] == "fail"
    math_fields = {
        "category": Q.NUMERICAL_REASONING,
        "formula_expression": "margin_pct(3, 10)",
        "unit": "%",
    }
    reviewed = validate.validate_sample(sample(**math_fields, gold_numeric=5), pages)
    assert reviewed.status == "auto_fixed" and reviewed.sample.gold_numeric == 30
    assert (
        reviewed.notes
        and validate.validate_sample(sample(**math_fields, gold_numeric=30.14), pages).status
        == "pass"
    )
    assert (
        validate.validate_sample(
            sample(**{**math_fields, "formula_expression": "price[0]"}, gold_numeric=1), pages
        ).status
        == "fail"
    )
    multi = sample(
        category=Q.MULTI_HOP, evidence_pages=[2, 3], evidence_text=s.evidence_text + "\n" + pages[3]
    )
    assert validate.validate_sample(multi, pages).status == "pass"
    assert (
        validate.validate_sample(multi.model_copy(update={"evidence_pages": [2, 2]}), pages).status
        == "fail"
    )
    assert validate.validate_sample(multi, {2: pages[2]}).status == "fail"
    words = [
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
        "twenty",
    ]
    for count, outcome in [(13, "pass"), (12, "fail")]:
        review = validate.validate_sample(
            sample(evidence_text=" ".join(words)), {2: " ".join(words[:count])}
        )
        assert review.checks["evidence"] == outcome


def test_review_and_finalize_apply_csv_edits_and_retain_draft_metadata(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "Tencent-FY2025-EN.pdf").write_bytes(financial_pdf())
    lookup = sample()
    numeric = sample(
        id="numeric",
        category=Q.NUMERICAL_REASONING,
        formula_expression="120 / 100",
        gold_numeric=15,
        unit="x",
    )
    rejected = sample(id="reject", evidence_pages=[99])
    trap = sample(
        id="trap",
        category=Q.UNANSWERABLE,
        is_answerable=False,
        evidence_text="",
        evidence_pages=[],
        gold_answer="Not disclosed.",
    )
    draft = tmp_path / "hkex_draft.jsonl"
    validate.write_samples(draft, [lookup, numeric, rejected, trap])
    args = ["--benchmark-dir", str(tmp_path), "--pdf-dir", str(tmp_path)]
    validate.main(args)
    output = capsys.readouterr().out
    assert "numeric [auto_fixed]" in output and "reject [fail]" in output and "evidence:" in output
    review = tmp_path / "hkex_review.csv"
    with review.open(newline="", encoding="utf-8") as src:
        reader = csv.DictReader(src)
        assert tuple(reader.fieldnames or ()) == validate.REVIEW_COLUMNS
        rows = list(reader)
    assert [r["status"] for r in rows] == ["pass", "auto_fixed", "fail", "pass"]
    rows[0].update(
        status="approved",
        question="What did 0700.HK disclose in 2025?",
        gold_answer="Edited",
        gold_numeric="123",
        unit="USD million",
        evidence_pages="2, 3",
    )
    with review.open("w", newline="", encoding="utf-8") as dest:
        writer = csv.DictWriter(dest, fieldnames=validate.REVIEW_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    validate.main([*args, "--finalize"])
    verified = tmp_path / "hkex_verified.jsonl"
    first, second, third = validate.read_samples(verified)
    assert (
        first.question,
        first.gold_answer,
        first.gold_numeric,
        first.unit,
        first.evidence_pages,
    ) == (rows[0]["question"], "Edited", 123, "USD million", [2, 3])
    assert (first.evidence_text, first.ticker, first.doc_name) == (
        lookup.evidence_text,
        lookup.ticker,
        lookup.doc_name,
    )
    assert (
        second.gold_numeric == 1.2 and third == trap and validate.read_samples(draft)[1] == numeric
    )
    before = verified.read_bytes()
    review.write_text(review.read_text().replace("2, 3", "0, 3"), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid reviewed row"):
        validate.main([*args, "--finalize"])
    assert verified.read_bytes() == before
