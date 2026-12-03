"""Extract narrative and row-safe Markdown tables from SEC and HKEX filings."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterable, Iterator, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

import pdfplumber
import pymupdf
from pdfplumber.page import Page
from pdfplumber.table import Table
from pdfplumber.utils import geometry

from src.ingestion.naive_parser import DocumentMetadata, page_numbers, resolve_metadata, run_cli
from src.schemas import Chunk

Box = tuple[float, float, float, float]
NUMBER = re.compile(r"(?:[A-Z]{0,3}[$£€¥])?\(?[+−–-]?\d(?:[\d,.]*\d)?(?:%|\))?[*†]?", re.IGNORECASE)
YEAR = re.compile(r"(?:FY\s*)?(?:19|20)\d{2}(?:Q[1-4])?[*¹²³]?", re.IGNORECASE)
UNIT = re.compile(
    r"\b(?:thousands?|millions?|billions?|trillions?)\b|"
    r"(?:RMB|HKD|CNY|USD|US\$|HK\$|\$)[’'\s]*(?:000|mn?|bn?)\b",
    re.IGNORECASE,
)
PERIOD = re.compile(r"\b(?:years?|months?|quarter)\s+ended\b|\bas (?:at|of)\b", re.IGNORECASE)
INCOME = re.compile(
    r"\b(?:income statements?|statements? of (?:comprehensive income|income|operations|"
    r"earnings|profit (?:or|and) loss))\b",
    re.IGNORECASE,
)
TITLE = re.compile(
    r"\b(?:statements?|balance sheets?|summary|highlights|results|breakdown|cash flows?)\b",
    re.IGNORECASE,
)


class Span(NamedTuple):
    x0: float
    top: float
    x1: float
    bottom: float
    text: str


@dataclass
class Line:
    cells: list[Span]
    top: float
    bottom: float

    @property
    def text(self) -> str:
        return " ".join(cell.text for cell in self.cells)


def _lines(words: Iterable[Span]) -> list[Line]:
    """Group by baseline, then by horizontal whitespace between column runs."""
    bands: list[list[Span]] = []
    baseline = -float("inf")
    for word in sorted(words, key=lambda w: (w.top + w.bottom) / 2):
        center = (word.top + word.bottom) / 2
        if center - baseline > 3:
            bands.append([])
            baseline = center
        bands[-1].append(word)
    lines = []
    for band in bands:
        band.sort(key=lambda w: w.x0)
        gutters = {
            i
            for i, (a, b) in enumerate(pairwise(band), start=1)
            if b.x0 - a.x1 >= max(5, 0.65 * (b.bottom - b.top))
        }
        # Tightly typeset statements sometimes have only an ordinary space between amounts.
        tail = len(band)
        while tail and _number(band[tail - 1].text):
            tail -= 1
        if len(band) - tail >= 2:
            # A numeric suffix in a label (e.g. "Segment 01") precedes the first value gutter.
            first = min((i for i in gutters if i >= tail), default=tail)
            gutters.update(range(first, len(band)))
        cells: list[Span] = []
        for i, w in enumerate(band):
            if cells and i not in gutters:
                a = cells[-1]
                cells[-1] = Span(
                    a.x0,
                    min(a.top, w.top),
                    max(a.x1, w.x1),
                    max(a.bottom, w.bottom),
                    a.text + " " + w.text,
                )
            else:
                cells.append(w)
        lines.append(Line(cells, min(w.top for w in band), max(w.bottom for w in band)))
    return lines


def _number(text: str) -> bool:
    return NUMBER.fullmatch(text.replace(" ", "")) is not None


def _numeric_row(line: Line) -> bool:
    return any(_number(cell.text) for cell in line.cells[1:])


def _column_heading(lines: Sequence[Line], i: int) -> bool:
    if i == 0:
        return False
    previous = lines[i - 1]
    return (
        len(previous.cells) >= 2
        and lines[i].top - previous.bottom < 20
        and all(
            len(c.text) < 60 and (not _number(c.text) or YEAR.fullmatch(c.text))
            for c in previous.cells
        )
    )


def _has_rulings(page: pymupdf.Page) -> bool:
    horizontal: set[int] = set()
    vertical: set[int] = set()
    height = page.rect.height
    for path in page.get_cdrawings():
        for item in path["items"]:
            if item[0] == "l":
                (x0, y0), (x1, y1) = item[1:3]
                if abs(y1 - y0) < 1 and abs(x1 - x0) >= 12:
                    horizontal.add(round(y0))
                if abs(x1 - x0) < 1 and abs(y1 - y0) >= 8:
                    vertical.add(round(x0))
            elif item[0] == "re":
                x0, y0, x1, y1 = item[1]
                # Exclude page backgrounds. Cell fills and thin rules also delineate tables.
                if 12 <= x1 - x0 and 0 <= y1 - y0 < height / 2:
                    horizontal.add(round(y0))
                    if y1 - y0 >= 6:
                        vertical.add(round(x0))
                elif 0 <= x1 - x0 <= 3 and y1 - y0 >= 8:
                    vertical.add(round(x0))
            if len(vertical) >= 2 or (vertical and horizontal and item[0] == "l"):
                return True
    # Isolated masthead and footer rules are common on purely narrative pages.
    levels = sorted(horizontal)
    return any(b - a < height / 2 for a, b in pairwise(levels))


def _inside(w: Span, box: Box) -> bool:
    x, y = (w.x0 + w.x1) / 2, (w.top + w.bottom) / 2
    return box[0] <= x < box[2] and box[1] <= y < box[3]


def _numeric_groups(lines: Sequence[Line]) -> Iterator[tuple[int, int]]:
    first = last = -1
    for i, line in enumerate(lines):
        if not _numeric_row(line):
            continue
        if last >= 0 and (
            i - last > 4
            or line.top - lines[last].bottom > 55
            or any(len(row.text) > 120 or row.text.endswith(".") for row in lines[last + 1 : i])
        ):
            if first < last or _column_heading(lines, first):
                yield first, last
            first = -1
        if first < 0:
            first = i
        last = i
    if first >= 0 and (first < last or _column_heading(lines, first)):
        yield first, last


def _numeric_columns(lines: Sequence[Line]) -> list[tuple[float, float]]:
    """Find recurring numeric bands; numbers may be left- or right-aligned."""
    amounts = sorted(
        (cell.x0, cell.x1, i)
        for i, line in enumerate(lines)
        if _numeric_row(line)
        for cell in line.cells
        if _number(cell.text)
    )
    columns: list[tuple[float, float]] = []
    rows: set[int] = set()
    left = right = 0.0
    for x0, x1, i in amounts:
        if not rows or x0 > right + 3:
            if len(rows) >= min(2, len(lines)):
                columns.append((left, right))
            left, right, rows = x0, x1, set()
        right = max(right, x1)
        rows.add(i)
    if len(rows) >= min(2, len(lines)):
        columns.append((left, right))
    return columns


def _wrapped_label(a: Line, b: Line, values_start: float) -> bool:
    """A continuation of the line item shares a data row with its adjacent amounts."""
    if b.top - a.bottom > (a.bottom - a.top) * 0.6:
        return False
    left, continuation = a.cells[0], b.cells[0]
    if max(left.x1, continuation.x1) >= values_start or (_numeric_row(a) and _numeric_row(b)):
        return False
    return continuation.text[0].islower() or bool(
        re.search(r"(?:[-–]|\b(?:of|and|from|for|to|the|in))$", left.text, re.IGNORECASE)
    )


def _borderless_tables(page: Page, lines: Sequence[Line]) -> Iterator[Table]:
    for start, end in _numeric_groups(lines):
        core = lines[start : end + 1]
        columns = _numeric_columns(core)
        if not columns:
            continue
        # Pull adjacent multi-column headings into the grid. Single titles belong in its caption.
        while start and (
            _column_heading(lines, start)
            or _wrapped_label(lines[start - 1], lines[start], columns[0][0])
        ):
            if lines[start - 1].text.endswith(".") or len(lines[start - 1].text) > 120:
                break
            start -= 1
        while end + 1 < len(lines) and _wrapped_label(lines[end], lines[end + 1], columns[0][0]):
            end += 1
        rows = lines[start : end + 1]
        labels = [c for row in core for c in row.cells if c.x1 < columns[0][0] - 2]
        if len(columns) == 1 and not labels:
            continue
        xmin = min(c.x0 for row in rows for c in row.cells)
        xmax = max(c.x1 for row in rows for c in row.cells if c.x0 <= columns[-1][1] + 2)
        box = (
            max(page.bbox[0], xmin - 2),
            max(page.bbox[1], rows[0].top - 1),
            min(page.bbox[2], xmax + 2),
            min(page.bbox[3], rows[-1].bottom + 1),
        )
        if box[0] >= box[2] or box[1] >= box[3]:
            continue
        vertical = [box[0]]
        if labels:
            vertical.append((max(c.x1 for c in labels) + columns[0][0]) / 2)
        vertical.extend((a[1] + b[0]) / 2 for a, b in pairwise(columns))
        vertical.append(box[2])
        horizontal = [box[1]]
        horizontal.extend(
            (a.bottom + b.top) / 2
            for a, b in pairwise(rows)
            if not _wrapped_label(a, b, columns[0][0])
        )
        horizontal.append(box[3])
        # Ordinary text-strategy edges can bisect multi-word labels. Give find_tables the
        # observed whitespace gutters and baselines instead, confined to this table.
        yield from page.crop(box).find_tables(
            {
                "vertical_strategy": "explicit",
                "explicit_vertical_lines": vertical,
                "horizontal_strategy": "explicit",
                "explicit_horizontal_lines": horizontal,
                "snap_tolerance": 1,
                "join_tolerance": 1,
            }
        )


def _cell(value: str | None) -> str:
    return "<br>".join(" ".join(s.split()) for s in (value or "").splitlines() if s.strip())


def _md_row(cells: Sequence[str]) -> str:
    return "| " + " | ".join(c.replace("\\", "\\\\").replace("|", r"\|") for c in cells) + " |"


@dataclass
class MarkdownTable:
    box: Box
    caption: list[str]
    column_starts: list[float]
    headers: list[list[str]]
    rows: list[str]

    @property
    def header(self) -> str:
        return (
            _md_row(["<br>".join(col) for col in self.headers])
            + "\n"
            + _md_row(["---"] * len(self.headers))
        )


def _markdown(table: Table) -> MarkdownTable | None:
    columns = table.columns
    if len(columns) < 2 or len(table.rows) < 2:
        return None
    raw = [row for row in table.extract() if any(cell and cell.strip() for cell in row)]
    if len(raw) < 2:
        return None
    used = [i for i in range(len(raw[0])) if any((row[i] or "").strip() for row in raw)]
    if len(used) < 2 or not any(sum(bool(row[i]) for i in used) >= 2 for row in raw):
        return None
    caption: list[str] = []
    headers: list[list[str]] = [[] for _ in used]
    body = []
    for row in raw:
        cells = [_cell(row[i]) for i in used]
        filled = [c for c in cells if c]
        if not body:
            if len(filled) == 1 and (
                PERIOD.search(filled[0])
                or UNIT.search(filled[0])
                or TITLE.search(filled[0])
                or filled[0].startswith("(Note")
            ):
                caption.extend(filled)
                continue
            data = any(_number(c) and not YEAR.fullmatch(c) for c in filled)
            heading = (
                not any(headers)
                or not cells[0]
                or all(
                    YEAR.fullmatch(c)
                    or UNIT.search(c)
                    or c.lower() in {"notes", "note", "item", "metric"}
                    for c in filled
                )
            )
            if not data and heading:
                previous = ""
                for j, (i, cell) in enumerate(zip(used, cells, strict=True)):
                    # A merged year cell can cover both RMB and USD presentation columns.
                    if row[i] is None and YEAR.fullmatch(previous):
                        cell = previous
                    if cell:
                        headers[j].append(cell)
                    previous = cell
                continue
        body.append(_md_row(cells))
    if not body:
        return None
    return MarkdownTable(table.bbox, caption, [columns[i].bbox[0] for i in used], headers, body)


def _captions(
    table: MarkdownTable,
    words: Sequence[Span],
    table_boxes: Sequence[Box],
) -> list[Box]:
    box = table.box
    above = max(
        (b[3] for b in table_boxes if b[3] <= box[1] and b[0] < box[2] and b[2] > box[0]),
        default=box[1] - 135,
    )
    candidates = _lines(
        w
        for w in words
        if box[0] - 8 <= w.x0 < box[2] + 4
        and max(above, box[1] - 135) <= w.top
        and w.bottom <= box[1] + 1
        and not any(_inside(w, b) for b in table_boxes)
    )
    labels, boxes = [], []
    top = box[1]
    for line in reversed(candidates):
        text = line.text
        context = UNIT.search(text) or PERIOD.search(text) or TITLE.search(text)
        if len(text) > 135 or top - line.bottom > (65 if context else 24):
            break
        if text.endswith((".", "!", "?")):
            break
        # External year/unit rows use the same physical columns as the ruled data below.
        as_header = (
            len(line.cells) >= 2
            and top - line.bottom <= 24
            and all(not _number(c.text) or YEAR.fullmatch(c.text) for c in line.cells)
        )
        if as_header:
            values = [""] * len(table.headers)
            for cell in line.cells:
                j = max(0, bisect_right(table.column_starts, (cell.x0 + cell.x1) / 2) - 1)
                values[j] = (values[j] + " " + cell.text).strip()
            as_header = sum(bool(v) for v in values) >= 2
            if as_header:
                for header, value in zip(table.headers, values, strict=True):
                    if value:
                        header.insert(0, value)
        if not as_header:
            if _numeric_row(line):
                break
            labels.append(text)
        boxes.append((line.cells[0].x0 - 1, line.top - 1, line.cells[-1].x1 + 1, line.bottom + 1))
        top = line.top
        if not (as_header or UNIT.search(text) or PERIOD.search(text)):
            break
    table.caption = labels[::-1] + table.caption
    return boxes


def _missing_labels(table: MarkdownTable, layout: Sequence[Line]) -> bool:
    """A shaded grid can cover several value columns while leaving every line item outside."""
    detached = 0
    for line in layout:
        if not table.box[1] <= (line.top + line.bottom) / 2 < table.box[3]:
            continue
        inside = [c for c in line.cells if _inside(c, table.box)]
        if not any(_number(c.text) and not YEAR.fullmatch(c.text) for c in inside):
            continue
        if any(re.search("[a-z]", c.text, re.IGNORECASE) for c in inside if not _number(c.text)):
            return False
        if any(
            c.x1 < table.box[0] and re.search("[a-z]", c.text, re.IGNORECASE) for c in line.cells
        ):
            detached += 1
    return detached >= 2


def _extract(page: Page) -> tuple[list[MarkdownTable], str]:
    words = [Span(w["x0"], w["top"], w["x1"], w["bottom"], w["text"]) for w in page.extract_words()]
    layout = _lines(words)
    tables, partial = [], []
    for physical in page.find_tables():
        if (md := _markdown(physical)) is not None:
            if _missing_labels(md, layout):
                partial.append(md)
            else:
                tables.append(md)
    boxes = [t.box for t in tables]
    if boxes:
        layout = _lines(w for w in words if not any(_inside(w, box) for box in boxes))
    for table in _borderless_tables(page, layout):
        if any(geometry.get_bbox_overlap(table.bbox, box) for box in boxes):
            continue
        if (md := _markdown(table)) is not None:
            tables.append(md)
            boxes.append(md.box)
    if not tables and not partial:
        return [], ""
    for md in partial:
        if not any(geometry.get_bbox_overlap(md.box, box) for box in boxes):
            tables.append(md)
            boxes.append(md.box)
    tables.sort(key=lambda t: (t.box[1], t.box[0]))
    excluded = boxes.copy()
    for md in tables:
        excluded.extend(_captions(md, words, boxes))
    narrative = []
    bottom = 0.0
    for line in _lines(w for w in words if not any(_inside(w, box) for box in excluded)):
        if line.top - bottom > (line.bottom - line.top) * 0.6:
            narrative.append("")
        narrative.append(line.text)
        bottom = line.bottom
    return tables, "\n".join(narrative)


def narrative_chunks(text: str, chunk_size: int = 1200, overlap: int = 150) -> Iterator[str]:
    if not 0 <= overlap < chunk_size:
        raise ValueError("expected 0 <= overlap < chunk_size")
    text = re.sub(r"[ \t]+", " ", text).strip()
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            tail = text[start + chunk_size // 2 : end]
            boundaries = list(re.finditer(r"\n\s*\n|(?<=[.!?])\s+", tail))
            boundary = boundaries[-1].end() if boundaries else tail.rfind(" ") + 1
            if boundary:
                end = start + chunk_size // 2 + boundary
        if part := text[start:end].strip():
            yield part
        if end == len(text):
            break
        start = max(start + 1, end - overlap)
        if overlap and start and not text[start - 1].isspace():
            boundary = re.search(r"\s+", text[start:end])
            if boundary:
                start += boundary.end()


def _table_chunks(table: MarkdownTable, prefix: str, limit: int) -> Iterator[str]:
    heading = "\n".join([prefix, *table.caption, table.header])
    lines = [heading]
    length = len(heading)
    for row in table.rows:
        if len(lines) > 1 and length + 1 + len(row) > limit:
            yield "\n".join(lines)
            lines, length = [heading], len(heading)
        lines.append(row)
        length += 1 + len(row)
    yield "\n".join(lines)


def parse_pdf(
    path: Path,
    *,
    metadata: DocumentMetadata | None = None,
    pages: Sequence[int] | None = None,
    max_table_chars: int = 1800,
    chunk_size: int = 1200,
    overlap: int = 150,
) -> Iterator[Chunk]:
    if max_table_chars <= 0:
        raise ValueError("max_table_chars must be positive")
    doc = metadata or resolve_metadata(path)
    fields = doc.chunk_fields(path)
    with pymupdf.open(path) as pdf, ExitStack() as stack:
        numbers = page_numbers(pdf, pages)
        plumber_pages: dict[int, Page] | None = None
        for number in numbers:
            page = pdf[number - 1]
            textpage = page.get_textpage(flags=pymupdf.TEXTFLAGS_WORDS)
            fast_words = (Span(*w[:5]) for w in page.get_text("words", textpage=textpage))
            tables: list[MarkdownTable] = []
            narrative = ""
            layout = _lines(fast_words)
            numeric_layout = next(_numeric_groups(layout), None) is not None or any(
                sum(_number(c.text) and not YEAR.fullmatch(c.text) for c in row.cells) >= 2
                for row in layout
            )
            if numeric_layout or _has_rulings(page):
                if plumber_pages is None:
                    selected = list(numbers) if pages is not None else None
                    plumber = stack.enter_context(pdfplumber.open(path, pages=selected))
                    plumber_pages = {p.page_number: p for p in plumber.pages}
                detail = plumber_pages[number]
                try:
                    tables, narrative = _extract(detail)
                finally:
                    detail.close()
            if not tables:
                blocks = page.get_text("blocks", textpage=textpage, sort=True)
                narrative = "\n\n".join(b[4].strip() for b in blocks if b[6] == 0)
            prefix = (
                f"[Company: {doc.company} | Doc: {doc.doc_name} | Fiscal Year: {doc.fiscal_year}"
                f" | Page: {number} | Type: "
            )
            table_texts = (
                part
                for t in tables
                for part in _table_chunks(t, prefix + "table]", max_table_chars)
            )
            for i, part in enumerate(table_texts):
                yield Chunk(
                    **fields,
                    page_num=number,
                    chunk_type="table",
                    text=part,
                    chunk_id=f"v2:{doc.doc_name}:p{number}:table:{i:03d}",
                )
            for i, part in enumerate(narrative_chunks(narrative, chunk_size, overlap)):
                yield Chunk(
                    **fields,
                    page_num=number,
                    chunk_type="text",
                    text=prefix + "text]\n" + part,
                    chunk_id=f"v2:{doc.doc_name}:p{number}:text:{i:03d}",
                )


def inspect_tables(paths: Sequence[Path], count: int) -> None:
    printed = 0
    for path in paths:
        with path.open(encoding="utf-8") as source:
            for line in source:
                chunk = Chunk.model_validate_json(line)
                caption = chunk.text.partition("\n|")[0].partition("\n")[2]
                if chunk.chunk_type == "table" and INCOME.search(caption):
                    print(f"\n{chunk.chunk_id}\n{chunk.text}")
                    printed += 1
                    if printed == count:
                        return
    print(f"Found {printed} income-statement table chunks.")


def main(argv: Sequence[str] | None = None) -> None:
    run_cli("v2", parse_pdf, argv, inspect_tables)


if __name__ == "__main__":
    main()
