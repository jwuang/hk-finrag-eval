"""Select financial statements and management commentary from HKEX annual reports."""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Literal

import pdfplumber
import pymupdf
from pydantic import BaseModel, Field

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.validate_benchmark import atomic_text
from src.config import configure_logging, get_settings

log = logging.getLogger(__name__)
COMPANIES = {
    "alibaba": ("Alibaba Group", "9988.HK"),
    "hsbc": ("HSBC Holdings", "0005.HK"),
    "meituan": ("Meituan", "3690.HK"),
    "tencent": ("Tencent Holdings", "0700.HK"),
}
SECTIONS = {
    "income": r"(?:income statements?|statements? of (?:comprehensive income|income|operations|profit (?:or|and) loss))",
    "balance": r"(?:balance sheets?|statements? of financial position)",
    "cash_flow": r"(?:statements? of cash flows?|cash flow statements?)",
    "segment": r"(?:business segments?|segment (?:information|results|revenue|reporting|performance))",
    "highlights": r"(?:financial (?:highlights|summary)|five.year financial)",
}
TITLES = {
    name: re.compile(
        r"^(?:\d+[.)]?\s+)?(?:(?:condensed|consolidated|combined|summary|group|company|"
        r"hsbc holdings|five.year summary)\s+)*"
        + pattern
        + r"(?:\s+(?:\(continued\)|and (?:other comprehensive income|revenues?)|for the years? ended.*|as at .*))*$",
        re.IGNORECASE,
    )
    for name, pattern in SECTIONS.items()
}
FINANCIAL = re.compile(
    r"\b(?:revenue|cash flows?|segments?|gross profit|operating profit|profit for the year|"
    r"ebitda|earnings per share|income statements?|balance sheets?|financial position|financial highlights)\b",
    re.IGNORECASE,
)
DISCUSSION = re.compile(
    r"\b(?:md\s*&\s*a|management(?:['’]s)? discussion and analysis|management commentary|"
    r"business review|operating and financial review|results of operations|financial review|"
    r"(?:income statement|balance sheet) commentary|financial performance|performance across geographies)\b",
    re.IGNORECASE,
)
DRIVERS = re.compile(
    r"\b(?:driven by|primarily due to|due to|attributable to|reflecting|increased|decreased|grew|declined)\b",
    re.IGNORECASE,
)
NUMBERS = re.compile(r"(?<!\w)\(?[-−]?\d[\d,.]*(?:%|\))?")


class CorePage(BaseModel):
    page_num: int = Field(gt=0)
    page_role: Literal["table", "narrative"]
    score: float
    sections: list[str]
    text: str
    table_count: int = 0
    table_previews: list[str] = Field(default_factory=list)


class ReportPages(BaseModel):
    doc_name: str
    company: str
    ticker: str | None
    fiscal_year: int
    page_count: int
    pages: list[CorePage]


class CoreIndex(BaseModel):
    documents: list[ReportPages]


def parse_filename(path: Path) -> tuple[str, str | None, int]:
    stem = path.stem
    ticker: str | None = None
    match = re.fullmatch(r"(.+)-FY(\d{4})-EN", stem, re.IGNORECASE)
    if match:
        company, year = match.groups()
    else:
        match = re.fullmatch(r"([\w.:-]+?)_(.+)_(\d{4})", stem)
        if not match:
            raise ValueError(f"unrecognized HKEX report filename {path.name!r}")
        ticker, company, year = match.groups()
        numeric = re.fullmatch(r"(\d+)(?:\.HK)?", ticker, re.IGNORECASE)
        ticker = f"{int(numeric[1]):04d}.HK" if numeric else ticker.upper()
    company = " ".join(re.sub(r"[_-]+", " ", company).split())
    for alias, (official, known_ticker) in COMPANIES.items():
        if re.match(rf"^{alias}\b", company, re.IGNORECASE) or ticker == known_ticker:
            return official, ticker or known_ticker, int(year)
    return company, ticker, int(year)


def score_page(page_num: int, text: str) -> CorePage:
    plain = " ".join(text.split())
    head = plain[:620]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    titles = [line for line in lines[:15] if len(line) < 140]
    sections = [
        name for name, pattern in TITLES.items() if any(pattern.fullmatch(line) for line in titles)
    ]
    hits = list(FINANCIAL.finditer(plain))
    words = max(1, len(plain.split()))
    numbers = len(NUMBERS.findall(plain))
    density = min(1.0, numbers / words)
    numeric_rows = sum(len(NUMBERS.findall(line)) >= 2 for line in lines)
    drivers = len(DRIVERS.findall(plain))
    # HSBC repeats a navigation bar containing "Financial review" on every page.
    heading = DISCUSSION.search(head) is not None and not (
        "Governance Report" in head
        and "Financial review" in head
        and not DISCUSSION.search(head[200:])
    )
    narrative = 9 * heading + min(drivers, 6) + min(words / 150, 2)
    tabular = 15 * bool(sections) + 11 * density + min(numeric_rows / 2, 6)
    role: Literal["table", "narrative"] = "table" if tabular >= max(narrative, 3) else "narrative"
    density_score = 40 * len(hits) / max(80, words)
    score = (
        max(tabular, narrative)
        + min(density_score, 5)
        + min(len({hit[0].casefold() for hit in hits}), 6)
        + min(len(hits), 12) / 4
    )
    if (
        re.search(
            r"\b(?:contents|index to (?:the )?(?:consolidated )?financial statements)\b",
            head[:180],
            re.IGNORECASE,
        )
        or text.count(".....") >= 4
    ):
        score -= 15
    return CorePage(
        page_num=page_num, page_role=role, score=round(score, 3), sections=sections, text=text
    )


def balanced_pages(pages: Sequence[CorePage], count: int) -> list[CorePage]:
    if count < 1:
        raise ValueError("page count must be positive")
    ranked = sorted(pages, key=lambda p: (-p.score, p.page_num))
    if len(ranked) <= count:
        return ranked
    tables = [p for p in ranked if p.page_role == "table"]
    narratives = [p for p in ranked if p.page_role == "narrative"]
    narrative_slots = min(len(narratives), max(int(count >= 2), round(0.3 * count)))
    table_slots = min(len(tables), count - narrative_slots)
    chosen: dict[int, CorePage] = {}
    for section in SECTIONS:
        if len(chosen) >= table_slots:
            break
        first = next((p for p in tables if section in p.sections), None)
        if first:
            chosen[first.page_num] = first
    for page in tables:
        if len(chosen) >= table_slots:
            break
        chosen[page.page_num] = page
    for page in narratives[: count - len(chosen)]:
        chosen[page.page_num] = page
    return list(chosen.values())


def _shortlist(path: Path, count: int) -> ReportPages:
    company, ticker, year = parse_filename(path)
    with pymupdf.open(path) as pdf:
        pages = []
        for i, page in enumerate(pdf):
            text = page.get_text("text").strip()
            if text:
                pages.append(score_page(i + 1, text))
        selected = balanced_pages(pages, max(90, count))
        if not selected:
            raise ValueError(f"{path.name}: no extractable text")
        return ReportPages(
            doc_name=path.stem,
            company=company,
            ticker=ticker,
            fiscal_year=year,
            page_count=len(pdf),
            pages=selected,
        )


def _markdown(rows: Sequence[Sequence[str | None]]) -> str:
    cells = [
        [" ".join((cell or "").split()).replace("|", r"\|")[:120] for cell in row[:10]]
        for row in rows
        if any(cell and cell.strip() for cell in row)
    ][:9]
    if len(cells) < 2 or (width := max(map(len, cells))) < 2:
        return ""
    lines = ["| " + " | ".join(row + [""] * (width - len(row))) + " |" for row in cells]
    lines.insert(1, "| " + " | ".join(["---"] * width) + " |")
    return "\n".join(lines)


def _aligned_preview(text: str) -> str:
    # Borderless statements often preserve columns as runs of spaces in the sorted PDF text.
    rows = []
    for line in text.splitlines():
        cells = re.split(r"\s{2,}", line.strip())
        if len(cells) >= 2 and any(NUMBERS.search(cell) for cell in cells[1:]):
            rows.append(cells)
    return _markdown(rows)


def _table_batch(path: Path, numbers: list[int]) -> list[tuple[int, int, list[str]]]:
    results = []
    with pdfplumber.open(path, pages=numbers) as pdf:
        for page in pdf.pages:
            tables = page.find_tables()
            previews = [md for table in tables[:2] if (md := _markdown(table.extract()))]
            results.append((page.page_number, len(tables), previews))
            page.close()
    return results


def extract_reports(paths: Sequence[Path], pages_per_pdf: int = 40, workers: int = 1) -> CoreIndex:
    if not paths or pages_per_pdf < 1 or workers < 1:
        raise ValueError("expected PDFs, positive pages-per-pdf and positive workers")
    paths = sorted(paths)
    # Each worker opens and closes its own PDF handles. No document object crosses a process.
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        if pool:
            reports = list(pool.map(_shortlist, paths, [pages_per_pdf] * len(paths)))
        else:
            reports = [_shortlist(p, pages_per_pdf) for p in paths]
        jobs = []
        for index, (path, report) in enumerate(zip(paths, reports, strict=True)):
            nums = sorted(p.page_num for p in report.pages)
            for start in range(0, len(nums), 16):
                jobs.append((index, path, nums[start : start + 16]))
        log.info(
            "Refining shortlisted pages",
            extra={"fields": {"documents": len(paths), "pages": sum(len(j[2]) for j in jobs)}},
        )
        if pool:
            batches = pool.map(_table_batch, (j[1] for j in jobs), (j[2] for j in jobs))
        else:
            batches = (_table_batch(path, nums) for _, path, nums in jobs)
        indexed = [{p.page_num: p for p in r.pages} for r in reports]
        for (index, _, _), batch in zip(jobs, batches, strict=True):
            for number, count, previews in batch:
                page = indexed[index][number]
                page.table_count = count
                page.score = round(page.score + 2.5 * min(count, 3), 3)
                page.table_previews = previews
        for path, report in zip(paths, reports, strict=True):
            report.pages = sorted(
                balanced_pages(report.pages, pages_per_pdf), key=lambda p: p.page_num
            )
            with pymupdf.open(path) as pdf:
                for page in report.pages:
                    if page.page_role == "table" and not page.table_previews:
                        layout = pdf[page.page_num - 1].get_text("text", sort=True)
                        if preview := _aligned_preview(layout):
                            page.table_previews = [preview]
    finally:
        if pool:
            pool.shutdown()
    return CoreIndex(documents=reports)


def main(argv: Sequence[str] | None = None) -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages-per-pdf", type=int, default=40)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--pdf-dir", type=Path, default=settings.raw_pdfs_dir / "hkex")
    parser.add_argument("--output", type=Path, default=settings.parsed_dir / "hkex_core_pages.json")
    args = parser.parse_args(argv)
    configure_logging()
    paths = [p for p in args.pdf_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"]
    index = extract_reports(paths, args.pages_per_pdf, args.workers)
    with atomic_text(args.output) as out:
        out.write(index.model_dump_json() + "\n")
    for doc in index.documents:
        tables = sum(p.page_role == "table" for p in doc.pages)
        print(
            f"{doc.doc_name}: {len(doc.pages)}/{doc.page_count} pages ({tables} table, {len(doc.pages) - tables} narrative)"
        )
    print(args.output)


if __name__ == "__main__":
    main()
