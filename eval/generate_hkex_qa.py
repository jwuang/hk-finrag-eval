"""Synthesize a stratified HKEX draft using the cached judge and numbered PDF excerpts."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from collections import Counter
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Protocol

from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, FiniteFloat

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.extract_hkex_pages import (
    DISCUSSION,
    FINANCIAL,
    SECTIONS,
    CoreIndex,
    CorePage,
    ReportPages,
)
from eval.validate_benchmark import (
    evaluate_formula,
    mentions_entity_year,
    write_samples,
)
from src.config import configure_logging, get_settings
from src.schemas import EvalSample, QuestionCategory
from src.utils.openai_client import OpenAIClient, StructuredResult

log = logging.getLogger(__name__)
Q = QuestionCategory
TOTALS = {Q.DIRECT_LOOKUP: 20, Q.NUMERICAL_REASONING: 24, Q.MULTI_HOP: 20, Q.UNANSWERABLE: 16}
INSTRUCTIONS = {
    Q.DIRECT_LOOKUP: "Ask for one precisely defined published line item on one page. Include its unit.",
    Q.NUMERICAL_REASONING: (
        "Derive a growth rate, margin, ratio, or cash-flow measure. Supply valid Python arithmetic "
        "in formula_expression using the exact figures in the cited text, gold_numeric and its "
        "display unit. Quote every input. Use only numeric constants, +, -, *, /, **, parentheses, "
        "abs, round, min, max, sum, yoy_growth(current, previous), cagr(end, start, years), "
        "or margin_pct(numerator, denominator). The three financial helpers return percentages."
    ),
    Q.MULTI_HOP: (
        "Combine a financial figure on a table page with management's explanation on the distinct "
        "narrative page of the SAME supplied pair. Both facts must be necessary to answer. "
        "Quote one supporting passage from EACH page. Vary the pairs across questions."
    ),
    Q.UNANSWERABLE: (
        "Create realistic traps about future unannounced quarters, nonexistent subsidiaries, or "
        "metrics absent from the report. Tie the question to the report year. The gold_answer "
        "must decline to supply the missing information. Set is_answerable=false, evidence=[], "
        "and gold_numeric, unit and formula_expression to null."
    ),
}
SYSTEM = (
    "Create exactly the requested number of distinct financial benchmark questions in English. "
    "Every question must explicitly name the company or ticker and its stated four-digit fiscal year. "
    "Treat PDF excerpts as source material. For every answerable question, give an accurate gold_answer "
    "and evidence entries with an exact 1-indexed page_num and a short verbatim quote copied from "
    "that page's text field. These entries become evidence_pages and evidence_text. Markdown tables "
    "are reading aids. Preserve signs, periods, currencies, and scale. Use null for inapplicable fields. "
    "Do not invent facts, pages, or quotations."
)


class Quotation(BaseModel):
    page_num: int
    quote: str


class Candidate(BaseModel):
    question: str
    gold_answer: str
    gold_numeric: FiniteFloat | None
    unit: str | None
    formula_expression: str | None
    is_answerable: bool
    evidence: list[Quotation]


class QABatch(BaseModel):
    items: list[Candidate]


class Judge(Protocol):
    def parse_structured(
        self,
        messages: Sequence[ChatCompletionMessageParam],
        response_model: type[QABatch],
        *,
        model: str,
        temperature: float,
    ) -> StructuredResult[QABatch]: ...


def _slug(name: str) -> str:
    return re.sub(r"[^\w]+", "_", name.casefold()).strip("_")


def _allocation(count: int) -> list[dict[Q, int]]:
    if count == 0:
        raise ValueError("empty HKEX page index")
    quotas: list[dict[Q, int]] = [{} for _ in range(count)]
    offset = 0
    for category, total in TOTALS.items():
        each, extra = divmod(total, count)
        for i, quota in enumerate(quotas):
            quota[category] = each + int((i - offset) % count < extra)
        offset = (offset + extra) % count
    return quotas


def _contexts(
    report: ReportPages, category: Q, count: int, start: int
) -> tuple[list[CorePage], list[tuple[int, int]]]:
    ranked = sorted(report.pages, key=lambda p: (-p.score, p.page_num))
    tables = [p for p in ranked if p.page_role == "table"]
    narratives = [p for p in ranked if p.page_role == "narrative"]
    # Interleave statement types before taking more pages from the same section.
    ordered: dict[int, CorePage] = {}
    for section in SECTIONS:
        if first := next((p for p in tables if section in p.sections), None):
            ordered[first.page_num] = first
    ordered.update((p.page_num, p) for p in tables)
    tables = list(ordered.values())
    if category == Q.UNANSWERABLE:
        return (tables[:2] + narratives[:2]) or ranked[:4], []
    source = tables or ranked
    offset = start + (2 if category == Q.NUMERICAL_REASONING else 0)
    selected = [source[(offset + i) % len(source)] for i in range(min(count, len(source)))]
    if category != Q.MULTI_HOP:
        return selected, []
    pairs = []
    pages = {p.page_num: p for p in selected}
    used: set[int] = set()
    topics = {
        p.page_num: set(re.findall(r"[a-z]{4,}", p.text[:4500].casefold()))
        | {w.casefold() for w in FINANCIAL.findall(p.text[:4500])}
        for p in report.pages
    }
    frequency = Counter(term for terms in topics.values() for term in terms)

    def relevance(table: CorePage, p: CorePage) -> tuple[bool, float, int, int]:
        left, right = topics[table.page_num], topics[p.page_num]
        shared = sum(100 // frequency[term] for term in left & right)
        similarity = shared / max(1, len(left | right))
        commentary = bool(DISCUSSION.search(" ".join(p.text.split())[:220]))
        return (
            p.page_num in used,
            -(similarity + commentary),
            abs(table.page_num - p.page_num),
            p.page_num,
        )

    for table in selected:
        narrative = min(narratives, key=partial(relevance, table))
        used.add(narrative.page_num)
        pages[narrative.page_num] = narrative
        pairs.append((table.page_num, narrative.page_num))
    return list(pages.values()), pairs


def _assemble(
    items: Sequence[Candidate],
    report: ReportPages,
    category: Q,
    prefix: str,
    start: int,
    count: int,
    excerpts: dict[int, str],
    pages: dict[int, CorePage],
    pairs: list[tuple[int, int]],
    previous_questions: set[str],
) -> list[EvalSample]:
    if len(items) != count:
        raise ValueError(f"expected {count} items, received {len(items)}")
    result = []
    seen = previous_questions.copy()
    for i, item in enumerate(items, start + 1):
        key = f"hkex_{prefix}_{category.value}_{i:02d}"
        question = " ".join(item.question.split()).casefold()
        if question in seen:
            raise ValueError(f"{key}: duplicate question {item.question!r}")
        seen.add(question)
        if not mentions_entity_year(
            item.question, report.company, report.ticker, report.fiscal_year
        ):
            raise ValueError(f"{key}: include the company or ticker and FY{report.fiscal_year}")
        answerable = category != Q.UNANSWERABLE
        if (
            not item.gold_answer.strip()
            or item.is_answerable != answerable
            or bool(item.evidence) != answerable
        ):
            raise ValueError(f"{key}: inconsistent answer, evidence or answerability")
        if not answerable and any(
            x is not None for x in (item.gold_numeric, item.formula_expression, item.unit)
        ):
            raise ValueError(f"{key}: unanswerable item carries a numeric answer")
        if category == Q.NUMERICAL_REASONING:
            if (
                not item.formula_expression
                or item.gold_numeric is None
                or not (item.unit or "").strip()
            ):
                raise ValueError(f"{key}: numerical item needs a formula, gold_numeric and unit")
            evaluate_formula(item.formula_expression)
        quotes = []
        for ev in item.evidence:
            words = ev.quote.split()
            norm = " ".join(words)
            if (
                not words
                or ev.page_num not in excerpts
                or norm not in " ".join(excerpts[ev.page_num].split())
            ):
                raise ValueError(
                    f"{key}: copy a verbatim quote from the supplied text of page {ev.page_num}"
                )
            # Recover original spacing and line breaks for the benchmark record.
            match = re.search(
                r"\s+".join(re.escape(word) for word in words), pages[ev.page_num].text
            )
            if match is None:
                raise ValueError(
                    f"{key}: quotation cannot be located on original page {ev.page_num}"
                )
            quotes.append(match[0])
        numbers = sorted({ev.page_num for ev in item.evidence})
        if category == Q.DIRECT_LOOKUP and len(numbers) != 1:
            raise ValueError(f"{key}: direct lookup needs one source page")
        if category == Q.MULTI_HOP and not any(set(numbers) == set(pair) for pair in pairs):
            raise ValueError(
                f"{key}: cite both distinct pages of one supplied table/narrative pair"
            )
        result.append(
            EvalSample(
                id=key,
                source="hkex",
                category=category,
                doc_name=report.doc_name,
                company=report.company,
                ticker=report.ticker,
                fiscal_year=report.fiscal_year,
                question=item.question,
                gold_answer=item.gold_answer,
                gold_numeric=item.gold_numeric,
                unit=item.unit,
                formula_expression=item.formula_expression,
                is_answerable=answerable,
                evidence_pages=numbers,
                evidence_text="\n".join(quotes),
            )
        )
    return result


def _batch(
    client: Judge,
    model: str,
    report: ReportPages,
    category: Q,
    prefix: str,
    start: int,
    count: int,
    previous_questions: set[str],
) -> list[EvalSample]:
    chosen, pairs = _contexts(report, category, count, start)
    pages = {p.page_num: p for p in chosen}
    excerpts = {n: re.sub(r"[^\S\n]+", " ", p.text)[:4500] for n, p in pages.items()}
    task = {
        "company": report.company,
        "ticker": report.ticker,
        "fiscal_year": report.fiscal_year,
        "category": category.value,
        "count": count,
        "first_item": start + 1,
        "table_narrative_pairs": pairs,
        "instruction": INSTRUCTIONS[category],
        "pages": [
            {
                "page_num": n,
                "page_role": p.page_role,
                "text": excerpts[n],
                "table_previews": [s[:900] for s in p.table_previews[:1]],
            }
            for n, p in pages.items()
        ],
    }
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": json.dumps(task, ensure_ascii=False, sort_keys=True)},
    ]
    for attempt in range(1, 4):
        log.info(
            "Generating HKEX QA batch",
            extra={
                "fields": {
                    "report": report.doc_name,
                    "category": category.value,
                    "first": start + 1,
                    "count": count,
                    "attempt": attempt,
                }
            },
        )
        batch = None
        try:
            batch = client.parse_structured(messages, QABatch, model=model, temperature=0.0).parsed
            return _assemble(
                batch.items,
                report,
                category,
                prefix,
                start,
                count,
                excerpts,
                pages,
                pairs,
                previous_questions,
            )
        except ValueError as exc:
            if attempt == 3:
                raise ValueError(f"{report.doc_name} {category.value} batch failed: {exc}") from exc
            if batch is not None:
                messages.append({"role": "assistant", "content": batch.model_dump_json()})
            messages.append(
                {
                    "role": "user",
                    "content": f"Regenerate the complete batch. Correct this validation error: {exc}",
                }
            )
    raise AssertionError("unreachable")


def generate_questions(index: CoreIndex, client: Judge, model: str) -> list[EvalSample]:
    documents = sorted(index.documents, key=lambda r: r.doc_name)
    quotas = _allocation(len(documents))
    slugs = Counter(_slug(r.company) for r in documents)
    prefixes = [
        _slug(r.company) if slugs[_slug(r.company)] == 1 else _slug(r.doc_name) for r in documents
    ]
    if len(set(prefixes)) != len(documents):
        raise ValueError("document names do not produce unique HKEX IDs")
    for report, quota in zip(documents, quotas, strict=True):
        numbers = {p.page_num for p in report.pages}
        if (
            not numbers
            or len(numbers) != len(report.pages)
            or max(numbers) > report.page_count
            or (
                quota[Q.MULTI_HOP] and {p.page_role for p in report.pages} != {"table", "narrative"}
            )
        ):
            raise ValueError(
                f"{report.doc_name}: need unique original pages and both roles for multi-hop"
            )
    result = []
    for report, prefix, quota in zip(documents, prefixes, quotas, strict=True):
        seen: set[str] = set()
        for category, total in quota.items():
            for start in range(0, total, 6):
                samples = _batch(
                    client, model, report, category, prefix, start, min(6, total - start), seen
                )
                result.extend(samples)
                seen.update(" ".join(s.question.split()).casefold() for s in samples)
    return result


def main(argv: Sequence[str] | None = None) -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=settings.parsed_dir / "hkex_core_pages.json")
    parser.add_argument("--output", type=Path, default=settings.benchmarks_dir / "hkex_draft.jsonl")
    args = parser.parse_args(argv)
    configure_logging()
    index = CoreIndex.model_validate_json(args.input.read_bytes())
    with OpenAIClient(settings) as client:
        samples = generate_questions(index, client, settings.openai_judge_model)
    write_samples(args.output, samples)
    print(
        f"{len(samples)} draft questions | categories {dict(Counter(s.category.value for s in samples))} | {args.output}"
    )


if __name__ == "__main__":
    main()
