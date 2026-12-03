"""Parse filing text with fixed character windows and write deterministic per-corpus JSONL."""

from __future__ import annotations

import argparse
import os
import re
import shutil
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Protocol

import pymupdf
from pydantic import BaseModel

from eval.extract_hkex_pages import parse_filename
from src.config import get_settings
from src.schemas import Chunk, FiscalYear, NonEmpty

CORPORA = ("financebench", "hkex")
FINANCE_NAME = re.compile(r"(.+?)_(\d{4})(?:Q[1-4])?_(.+)", re.IGNORECASE)


class DocumentMetadata(BaseModel):
    doc_name: NonEmpty
    company: NonEmpty
    fiscal_year: FiscalYear
    ticker: str | None = None

    def chunk_fields(self, path: Path) -> dict[str, Any]:
        if self.doc_name != path.stem:
            raise ValueError(f"metadata names {self.doc_name!r}, expected PDF stem {path.stem!r}")
        return self.model_dump()


def _finance_metadata(directory: Path) -> dict[str, DocumentMetadata]:
    path = directory / "financebench_eval.jsonl"
    index: dict[str, DocumentMetadata] = {}
    if path.is_file():
        with path.open(encoding="utf-8") as source:
            for line in source:
                if not line.strip():
                    continue
                doc = DocumentMetadata.model_validate_json(line)
                previous = index.get(doc.doc_name)
                if previous is not None:
                    if doc.ticker is None:
                        doc.ticker = previous.ticker
                    if (doc.company, doc.fiscal_year) != (
                        previous.company,
                        previous.fiscal_year,
                    ) or (previous.ticker and doc.ticker != previous.ticker):
                        raise ValueError(f"conflicting benchmark metadata for {doc.doc_name}")
                index[doc.doc_name] = doc
    return index


def _corpus(path: Path) -> str:
    if path.parent.name in CORPORA:
        return path.parent.name
    return "financebench" if FINANCE_NAME.fullmatch(path.stem) else "hkex"


def resolve_metadata(
    path: Path,
    corpus: str | None = None,
    *,
    benchmarks_dir: Path | None = None,
    finance_index: dict[str, DocumentMetadata] | None = None,
) -> DocumentMetadata:
    corpus = corpus or _corpus(path)
    if corpus == "hkex":
        company, ticker, year = parse_filename(path)
    elif corpus == "financebench":
        if finance_index is None:
            finance_index = _finance_metadata(benchmarks_dir or get_settings().benchmarks_dir)
        if path.stem in finance_index:
            return finance_index[path.stem]
        match = FINANCE_NAME.fullmatch(path.stem)
        if not match:
            raise ValueError(f"unrecognized FinanceBench report filename {path.name!r}")
        company, ticker, year = match[1].replace("_", " "), None, int(match[2])
    else:
        raise ValueError(f"unknown corpus {corpus!r}")
    return DocumentMetadata(doc_name=path.stem, company=company, fiscal_year=year, ticker=ticker)


def page_numbers(pdf: pymupdf.Document, pages: Sequence[int] | None) -> Sequence[int]:
    if pages is None:
        return range(1, len(pdf) + 1)
    selected = sorted(set(pages))
    if any(n < 1 or n > len(pdf) for n in selected):
        raise ValueError(f"page numbers must be between 1 and {len(pdf)}")
    return selected


def sliding_windows(text: str, chunk_size: int = 1000, overlap: int = 150) -> Iterator[str]:
    if not 0 <= overlap < chunk_size:
        raise ValueError("expected 0 <= overlap < chunk_size")
    for start in range(0, len(text), chunk_size - overlap):
        window = text[start : start + chunk_size]
        if window.strip():
            yield window
        if start + chunk_size >= len(text):
            break


def parse_pdf(
    path: Path,
    *,
    metadata: DocumentMetadata | None = None,
    pages: Sequence[int] | None = None,
    chunk_size: int = 1000,
    overlap: int = 150,
) -> Iterator[Chunk]:
    doc = metadata or resolve_metadata(path)
    fields = doc.chunk_fields(path)
    with pymupdf.open(path) as pdf:
        for number in page_numbers(pdf, pages):
            text = pdf[number - 1].get_text("text")
            for i, part in enumerate(sliding_windows(text, chunk_size, overlap)):
                yield Chunk(
                    **fields,
                    page_num=number,
                    chunk_type="text",
                    text=part,
                    chunk_id=f"v1:{doc.doc_name}:p{number}:c{i:03d}",
                )


class PDFParser(Protocol):
    def __call__(
        self,
        path: Path,
        *,
        metadata: DocumentMetadata,
        pages: Sequence[int] | None,
    ) -> Iterable[Chunk]: ...


def _write_document(
    job: tuple[Path, DocumentMetadata, Path],
    *,
    parse: PDFParser,
    pages: Sequence[int] | None,
) -> tuple[Path, int]:
    path, doc, shard = job
    count = 0
    with shard.open("w", encoding="utf-8", newline="\n") as out:
        for chunk in parse(path, metadata=doc, pages=pages):
            out.write(chunk.model_dump_json() + "\n")
            count += 1
    return shard, count


def _write_corpus(
    paths: Sequence[Path],
    corpus: str,
    output: Path,
    parse: PDFParser,
    workers: int,
    pages: Sequence[int] | None,
) -> int:
    """Workers stream to disk. Publish in filename order only after every PDF succeeds."""
    if not paths:
        raise FileNotFoundError(f"no PDFs for {corpus}")
    index = _finance_metadata(get_settings().benchmarks_dir) if corpus == "financebench" else {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".parse-") as staging:
        temp = Path(staging)
        jobs = [
            (path, resolve_metadata(path, corpus, finance_index=index), temp / f"{i}.jsonl")
            for i, path in enumerate(sorted(paths))
        ]
        write = partial(_write_document, parse=parse, pages=pages)
        pool_size = min(workers, len(jobs))
        pool = ProcessPoolExecutor(max_workers=pool_size) if pool_size > 1 else nullcontext()
        total = 0
        with pool as executor, (temp / "merged").open("wb") as merged:
            results = executor.map(write, jobs) if executor else map(write, jobs)
            for shard, count in results:
                with shard.open("rb") as source:
                    shutil.copyfileobj(source, merged)
                shard.unlink()
                total += count
        (temp / "merged").replace(output)
    return total


def run_cli(
    version: str,
    parse: PDFParser,
    argv: Sequence[str] | None,
    inspect: Callable[[Sequence[Path], int], None] | None = None,
) -> None:
    settings = get_settings()
    cli = argparse.ArgumentParser(description=f"Parse financial PDFs into {version} JSONL chunks")
    cli.add_argument("--corpus", choices=("all", *CORPORA), default="all")
    cli.add_argument("--pdf", type=Path, help="Parse a single PDF into its own JSONL file")
    cli.add_argument(
        "--page", action="append", type=int, help="One-based page of --pdf (repeatable)"
    )
    cli.add_argument("--output", type=Path, help="Output JSONL for a single PDF or corpus")
    cli.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2))
    if inspect is not None:
        cli.add_argument("--inspect-tables", type=int, default=0, metavar="N")
    args = cli.parse_args(argv)
    if args.workers < 1 or getattr(args, "inspect_tables", 0) < 0:
        cli.error("workers must be positive and inspect-tables must be nonnegative")
    if args.page and not args.pdf:
        cli.error("--page requires --pdf")
    if args.output and args.corpus == "all" and not args.pdf:
        cli.error("--output requires one corpus or --pdf")
    if args.pdf:
        corpora = [_corpus(args.pdf) if args.corpus == "all" else args.corpus]
    else:
        corpora = CORPORA if args.corpus == "all" else [args.corpus]
    outputs = []
    for corpus in corpora:
        paths = (
            [args.pdf]
            if args.pdf
            else [
                p
                for p in (settings.raw_pdfs_dir / corpus).iterdir()
                if p.is_file() and p.suffix.lower() == ".pdf"
            ]
        )
        name = args.pdf.stem if args.pdf else corpus
        output = args.output or settings.parsed_dir / f"{name}_{version}.jsonl"
        count = _write_corpus(paths, corpus, output, parse, args.workers, args.page)
        print(f"{corpus}: {len(paths)} PDFs, {count} chunks -> {output}")
        outputs.append(output)
    if inspect is not None and args.inspect_tables:
        inspect(outputs, args.inspect_tables)


def main(argv: Sequence[str] | None = None) -> None:
    run_cli("v1", parse_pdf, argv)


if __name__ == "__main__":
    main()
