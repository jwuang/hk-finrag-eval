"""Download FinanceBench filings and normalize a balanced subset or the complete dataset."""

from __future__ import annotations

import argparse
import math
import re
import sys
from collections import Counter, defaultdict, deque
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypeVar
from urllib.parse import quote

import httpx
import pymupdf
from pydantic import BaseModel

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.validate_benchmark import write_samples
from src.config import get_settings
from src.schemas import EvalSample, QuestionCategory

RAW = "https://raw.githubusercontent.com/patronus-ai/financebench/main"
MEDIA = "https://media.githubusercontent.com/media/patronus-ai/financebench/main"
T = TypeVar("T", bound=BaseModel)


class Evidence(BaseModel):
    doc_name: str | None = None
    evidence_page_num: int
    evidence_text: str | None = None
    evidence_text_full_page: str | None = None


class FinanceQuestion(BaseModel):
    financebench_id: str
    company: str
    doc_name: str
    question: str
    answer: str | float | int
    question_type: str
    question_reasoning: str | list[str] | None = None
    evidence: list[Evidence]


class DocumentInfo(BaseModel):
    doc_name: str
    doc_period: str | int | None = None
    doc_link: str | None = None


_CURRENCY = {"$": "USD", "us$": "USD", "hk$": "HKD", "£": "GBP", "€": "EUR", "¥": "JPY"}
_SCALE = {"k": "thousand", "m": "million", "mm": "million", "b": "billion", "bn": "billion"}
_AMOUNT = re.compile(
    r"(?P<sign>[+-]?)\s*(?P<currency>US\$|HK\$|[$£€¥]|USD|HKD|EUR|GBP|RMB|CNY|JPY)?"
    r"\s*(?P<inner>[+-]?)\s*(?P<amount>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
    r"\s*(?P<scale>thousands?|millions?|billions?|trillions?|mm|bn|[kmb])?"
    r"\s*(?P<unit>%|per\s*cent|percentage points?|basis points?|bps?|[x×]|times|USD|HKD|EUR|GBP|RMB|CNY|JPY|dollars?)?",
    re.IGNORECASE,
)


def parse_numeric_answer(answer: str) -> tuple[float | None, str | None]:
    """Keep the printed magnitude and its scale together, e.g. 1,250 and USD million."""
    text = answer.strip().replace("−", "-").rstrip(".").strip()
    negative = text.startswith("(") and text.endswith(")")
    match = _AMOUNT.fullmatch(text[1:-1].strip() if negative else text)
    if not match or (match["sign"] and match["inner"]):
        return None, None
    value = float(match["amount"].replace(",", ""))
    if not math.isfinite(value):
        return None, None
    if negative or "-" in (match["sign"], match["inner"]):
        value = -value
    currency = (match["currency"] or "").lower()
    currency = _CURRENCY.get(currency, currency.upper())
    scale = (match["scale"] or "").lower().rstrip("s")
    scale = _SCALE.get(scale, scale)
    suffix = (match["unit"] or "").lower()
    if suffix in {"%", "percent", "per cent"}:
        unit = "%"
    elif suffix.startswith("basis") or suffix in {"bp", "bps"}:
        unit = "bps"
    elif suffix.startswith("percentage point"):
        unit = "percentage points"
    elif suffix in {"x", "×", "times"}:
        unit = "x"
    else:
        currency = currency or ("USD" if suffix.startswith("dollar") else suffix.upper())
        unit = " ".join(filter(None, (currency, scale)))
    return value, unit or None


def select_questions(rows: Sequence[FinanceQuestion], limit: int | None) -> list[FinanceQuestion]:
    ordered = sorted(rows, key=lambda row: row.financebench_id)
    if len({r.financebench_id for r in rows}) != len(rows):
        raise ValueError("duplicate FinanceBench ID")
    if limit is not None and limit < 1:
        raise ValueError("--limit must be positive")
    if limit is None or limit >= len(rows):
        return ordered

    available = Counter(r.question_type for r in rows)
    quotas: Counter[str] = Counter()
    for _ in range(limit):
        kind = min((k for k in available if quotas[k] < available[k]), key=lambda k: (quotas[k], k))
        quotas[kind] += 1

    groups: dict[str, dict[str, deque[FinanceQuestion]]] = defaultdict(lambda: defaultdict(deque))
    companies = {}
    for row in ordered:
        groups[row.doc_name][row.question_type].append(row)
        companies[row.doc_name] = row.company
    # Select a compact pool of filings with enough capacity in every stratum.
    target = min(len(groups), math.ceil(0.30 * limit))
    pool: list[str] = []
    remaining = set(groups)
    represented: set[str] = set()
    capacity: Counter[str] = Counter()
    deficit = quotas.copy()

    def priority(doc: str) -> tuple[int, bool, int, int, int, str]:
        counts = groups[doc]
        coverage = sum(min(len(items), deficit[k]) for k, items in counts.items())
        diversify = len(pool) < target and companies[doc] not in represented
        return (
            -min(4, coverage),
            not diversify,
            -coverage,
            -len(counts),
            -sum(map(len, counts.values())),
            doc,
        )

    while len(pool) < target or deficit:
        doc = min(remaining, key=priority)
        remaining.remove(doc)
        pool.append(doc)
        represented.add(companies[doc])
        capacity.update({k: len(v) for k, v in groups[doc].items()})
        deficit = quotas - capacity

    selected = []
    for kind, count in sorted(quotas.items()):
        docs = deque(d for d in pool if groups[d].get(kind))
        for _ in range(count):
            doc = docs.popleft()
            selected.append(groups[doc][kind].popleft())
            if groups[doc][kind]:
                docs.append(doc)
    return sorted(selected, key=lambda row: row.financebench_id)


def normalize(
    row: FinanceQuestion, info: DocumentInfo, page_count: int | None = None
) -> EvalSample:
    year = re.search(r"(?<!\d)(\d{4})(?!\d)", str(info.doc_period or ""))
    if not year:
        year = re.search(r"(?<!\d)((?:19|20)\d{2})(?!\d)", row.doc_name)
    if not year:
        raise ValueError(f"{row.doc_name}: missing fiscal year")
    pages: set[int] = set()
    quotes = []
    for ev in sorted(row.evidence, key=lambda e: e.evidence_page_num):
        if ev.doc_name and ev.doc_name != row.doc_name:
            raise ValueError(
                f"{row.financebench_id}: evidence belongs to {ev.doc_name}, expected {row.doc_name}"
            )
        page = int(ev.evidence_page_num) + 1
        if page < 1 or (page_count is not None and page > page_count):
            raise ValueError(
                f"{row.financebench_id}: evidence page {page} outside {row.doc_name} ({page_count} pages)"
            )
        pages.add(page)
        excerpt = (ev.evidence_text or ev.evidence_text_full_page or "").strip()
        if excerpt and excerpt not in quotes:
            quotes.append(excerpt)
    reason = row.question_reasoning or ""
    reason = (" ".join(reason) if isinstance(reason, list) else reason).casefold()
    novel_comparison = row.question_type == "novel-generated" and re.search(
        r"\b(?:compare|contrast|trade.off|relationship between|factors (?:behind|driving)|how did .+ affect)\b",
        row.question,
        re.IGNORECASE,
    )
    if row.question_type == "metrics-generated" or re.search(r"numeri|arithmet|calculat", reason):
        category = QuestionCategory.NUMERICAL_REASONING
    elif (
        len(pages) > 1
        or novel_comparison
        or re.search(r"logical|multi[ -]?(?:hop|fact|step)|synthesi|comparative", reason)
    ):
        category = QuestionCategory.MULTI_HOP
    else:
        category = QuestionCategory.DIRECT_LOOKUP
    answer = str(row.answer)
    value, unit = parse_numeric_answer(answer)
    return EvalSample(
        id=row.financebench_id,
        source="financebench",
        category=category,
        doc_name=row.doc_name,
        company=row.company,
        fiscal_year=int(year[1]),
        question=row.question,
        gold_answer=answer,
        gold_numeric=value,
        unit=unit,
        evidence_pages=sorted(pages),
        evidence_text="\n".join(quotes),
    )


def _page_count(path: Path) -> int | None:
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        if stream.read(5) != b"%PDF-":
            return None
    try:
        with pymupdf.open(path) as pdf:
            return len(pdf) if pdf.is_pdf and not pdf.needs_pass and len(pdf) else None
    except (RuntimeError, ValueError):
        return None


def ensure_pdf(client: httpx.Client, info: DocumentInfo, directory: Path) -> tuple[int, bool]:
    name = info.doc_name
    if not name or Path(name).name != name or "\\" in name or name in {".", ".."}:
        raise ValueError(f"invalid FinanceBench document name {name!r}")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.pdf"
    if (pages := _page_count(path)) is not None:
        return pages, False
    relative = "pdfs/" + quote(path.name, safe="")
    urls = [f"{RAW}/{relative}", f"{MEDIA}/{relative}"]
    if info.doc_link and info.doc_link.startswith(("https://", "http://")):
        urls.append(info.doc_link)
    problems = []
    with TemporaryDirectory(dir=directory, prefix=".financebench-") as staging:
        temporary = Path(staging) / "download.part"
        for url in dict.fromkeys(urls):
            try:
                with client.stream("GET", url) as response:
                    response.raise_for_status()
                    with temporary.open("wb") as out:
                        for block in response.iter_bytes():
                            out.write(block)
                pages = _page_count(temporary)
                if pages is None:
                    problems.append(f"{url}: Git LFS pointer or invalid PDF")
                    continue
                temporary.replace(path)
                return pages, True
            except httpx.HTTPError as exc:
                problems.append(f"{url}: {exc}")
    raise ValueError(f"could not download {name}: " + " | ".join(problems))


def _metadata(client: httpx.Client, filename: str, model: type[T]) -> list[T]:
    response = client.get(f"{RAW}/data/{filename}.jsonl")
    response.raise_for_status()
    return [model.model_validate_json(line) for line in response.iter_lines() if line.strip()]


def fetch(client: httpx.Client, pdf_dir: Path, output: Path, limit: int | None) -> list[EvalSample]:
    rows = _metadata(client, "financebench_open_source", FinanceQuestion)
    docs = {
        d.doc_name: d for d in _metadata(client, "financebench_document_information", DocumentInfo)
    }
    selected = select_questions(rows, limit)
    if not selected:
        raise ValueError("empty FinanceBench dataset")
    counts: dict[str, int] = {}
    downloaded = 0
    for name in sorted({r.doc_name for r in selected}):
        if name not in docs:
            raise ValueError(f"missing document metadata for {name}")
        counts[name], new = ensure_pdf(client, docs[name], pdf_dir)
        downloaded += int(new)
    samples = [normalize(r, docs[r.doc_name], counts[r.doc_name]) for r in selected]
    write_samples(output, samples)
    print(
        f"{len(samples)} samples | categories {dict(Counter(s.category.value for s in samples))} | "
        f"question types {dict(Counter(r.question_type for r in selected))} | "
        f"{len(counts)} unique PDFs ({downloaded} downloaded, {len(counts) - downloaded} skipped) | {output}"
    )
    return samples


def main(argv: Sequence[str] | None = None) -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    limits = parser.add_mutually_exclusive_group()
    limits.add_argument("--limit", type=int, default=60)
    limits.add_argument("--all", action="store_true")
    args = parser.parse_args(argv)
    if args.limit < 1:
        parser.error("--limit must be positive")
    with httpx.Client(follow_redirects=True, timeout=90) as client:
        fetch(
            client,
            settings.raw_pdfs_dir / "financebench",
            settings.benchmarks_dir / "financebench_eval.jsonl",
            None if args.all else args.limit,
        )


if __name__ == "__main__":
    main()
