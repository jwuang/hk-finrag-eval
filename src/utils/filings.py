"""Shared filing filename and benchmark JSONL helpers."""

from __future__ import annotations

import re
from pathlib import Path

from src.schemas import EvalSample

COMPANIES = {
    "alibaba": ("Alibaba Group", "9988.HK"),
    "hsbc": ("HSBC Holdings", "0005.HK"),
    "meituan": ("Meituan", "3690.HK"),
    "tencent": ("Tencent Holdings", "0700.HK"),
}


def parse_filename(path: Path) -> tuple[str, str | None, int]:
    """Extract (company, ticker, fiscal_year) from a standardized HKEX filing filename."""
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


def read_samples(path: Path) -> list[EvalSample]:
    """Load EvalSample records from a newline-delimited JSON file."""
    with path.open(encoding="utf-8") as data:
        return [EvalSample.model_validate_json(line) for line in data if line.strip()]
