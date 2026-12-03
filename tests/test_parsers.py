"""Offline ingestion contracts, including two individually selected HKEX statement pages."""

import json
from pathlib import Path
from types import ModuleType

import pymupdf
import pytest

from src.config import Settings
from src.ingestion import naive_parser as naive
from src.ingestion import table_aware_parser as aware
from src.schemas import Chunk


def text_pdf(path: Path, pages: list[list[str]]) -> None:
    with pymupdf.open() as pdf:
        for lines in pages:
            page = pdf.new_page()
            for i, line in enumerate(lines):
                page.insert_text((36, 32 + i * 13), line, fontsize=9)
        pdf.save(path)


def financial_pdf(
    path: Path,
    *,
    ruled: bool = True,
    rows: int = 8,
    unit: str = "(in RMB millions)",
) -> list[str]:
    """Draw real text and optional vector rules. The second page carries a three-column table."""
    expected = []
    with pymupdf.open() as pdf:
        pdf.new_page()
        page = pdf.new_page(width=550, height=210 + rows * 17)
        page.insert_text(
            (40, 24), "Management considers the following trends material.", fontsize=10
        )
        page.insert_text((40, 55), "Consolidated Income Statement", fontsize=14)
        page.insert_text((40, 73), unit, fontsize=10)
        xs = [40, 257, 373, 504]
        top, first = 85, 119
        bottom = first + rows * 17
        if ruled:
            shape = page.new_shape()
            for x in xs:
                shape.draw_line((x, top), (x, bottom))
            for y in [top, *range(first, bottom + 1, 17)]:
                shape.draw_line((xs[0], y), (xs[-1], y))
            shape.finish(width=0.6)
            shape.commit()
        for x, label, year in zip(
            xs, ["Line item", "Year ended", "Year ended"], ["", "2025", "2024"]
        ):
            page.insert_text((x + 4, top + 13), label, fontsize=10)
            if year:
                page.insert_text((x + 4, top + 26), year, fontsize=10)
        for i in range(rows):
            name = f"Service line {i:02d}" if i else "Sales | domestic"
            values = [name, f"{2000 + i:,}", f"({1000 + i:,})"]
            for x, value in zip(xs, values):
                page.insert_text((x + 4, first + i * 17 + 12), value, fontsize=10)
            expected.append("| " + " | ".join(v.replace("|", r"\|") for v in values) + " |")
        page.insert_text((40, bottom + 28), "Demand improved after the year end.", fontsize=10)
        pdf.save(path)
    return expected


def read_chunks(path: Path) -> list[Chunk]:
    return [Chunk.model_validate_json(s) for s in path.read_text(encoding="utf-8").splitlines()]


def test_naive_fixed_windows_and_one_based_page_ids(tmp_path: Path) -> None:
    path = tmp_path / "3M_2018_10K.pdf"
    lines = [
        f"Line {i:02d} records financial information from the annual filing." for i in range(43)
    ]
    text_pdf(path, [[], lines, ["Last page."]])
    with pymupdf.open(path) as pdf:
        text = pdf[1].get_text("text")
    chunks = list(naive.parse_pdf(path))
    assert chunks == list(naive.parse_pdf(path))
    second = chunks[:-1]
    assert len(second) == 3
    assert [c.text for c in second] == [text[:1000], text[850:1850], text[1700:]]
    assert second[0].text[-150:] == second[1].text[:150]
    assert [c.chunk_id for c in second] == [f"v1:3M_2018_10K:p2:c{i:03d}" for i in range(3)]
    assert all(
        (c.doc_name, c.company, c.fiscal_year, c.page_num, c.chunk_type)
        == ("3M_2018_10K", "3M", 2018, 2, "text")
        for c in second
    )
    assert chunks[-1].chunk_id == "v1:3M_2018_10K:p3:c000"
    assert list(naive.parse_pdf(path, pages=[3, 1, 3])) == [chunks[-1]]
    assert list(naive.sliding_windows("a" * 1850)) == ["a" * 1000] * 2
    assert list(naive.sliding_windows(" \n " * 700)) == []
    with pytest.raises(ValueError, match="overlap"):
        list(naive.sliding_windows("abc", 10, 10))
    with pytest.raises(ValueError, match="page"):
        list(naive.parse_pdf(path, pages=[0]))


@pytest.mark.parametrize(
    ("filename", "company", "ticker", "year"),
    [
        ("Alibaba-FY2026-EN.pdf", "Alibaba Group", "9988.HK", 2026),
        ("HSBC-FY2025-EN.pdf", "HSBC Holdings", "0005.HK", 2025),
        ("Meituan-FY2025-EN.pdf", "Meituan", "3690.HK", 2025),
        ("Tencent-FY2025-EN.pdf", "Tencent Holdings", "0700.HK", 2025),
        ("Other-Group-FY2022-EN.pdf", "Other Group", None, 2022),
        ("700_Tencent_Holdings_2024.pdf", "Tencent Holdings", "0700.HK", 2024),
        ("0350.HK_Example_Group_2023.PDF", "Example Group", "0350.HK", 2023),
    ],
)
def test_hkex_metadata_uses_exact_stem(
    filename: str, company: str, ticker: str | None, year: int
) -> None:
    path = Path(filename)
    doc = naive.resolve_metadata(path)
    assert (doc.doc_name, doc.company, doc.ticker, doc.fiscal_year) == (
        path.stem,
        company,
        ticker,
        year,
    )


def test_financebench_metadata_precedence_and_fallback(tmp_path: Path) -> None:
    path = Path("EXAMPLE_INC_2023Q4_EARNINGS.pdf")
    doc = naive.resolve_metadata(path, benchmarks_dir=tmp_path)
    assert (doc.doc_name, doc.company, doc.fiscal_year, doc.ticker) == (
        path.stem,
        "EXAMPLE INC",
        2023,
        None,
    )
    record = {"doc_name": path.stem, "company": "Example, Inc.", "fiscal_year": 2022}
    bench = tmp_path / "financebench_eval.jsonl"
    bench.write_text("\n".join(json.dumps({**record, "ticker": t}) for t in [None, "EX", None]))
    actual = naive.resolve_metadata(path, benchmarks_dir=tmp_path)
    assert (actual.company, actual.fiscal_year, actual.ticker) == ("Example, Inc.", 2022, "EX")
    dated = Path("North_South_2023_8K" + "_dated-2023-08-30.pdf")
    assert naive.resolve_metadata(dated, benchmarks_dir=tmp_path).fiscal_year == 2023
    with bench.open("a") as out:
        out.write("\n" + json.dumps({**record, "fiscal_year": 2024}))
    with pytest.raises(ValueError, match="conflicting benchmark metadata"):
        naive.resolve_metadata(path, benchmarks_dir=tmp_path)


@pytest.mark.parametrize("ruled", [True, False], ids=["ruled", "borderless"])
def test_markdown_table_headers_rows_and_narrative_ownership(tmp_path: Path, ruled: bool) -> None:
    path = tmp_path / "Tencent-FY2025-EN.pdf"
    expected = financial_pdf(path, ruled=ruled)
    chunks = list(aware.parse_pdf(path, max_table_chars=320))
    assert chunks == list(aware.parse_pdf(path, pages=[2], max_table_chars=320))
    tables = [c for c in chunks if c.chunk_type == "table"]
    prose = [c for c in chunks if c.chunk_type == "text"]
    assert len(tables) > 1 and len(prose) == 1
    assert [c.chunk_id for c in tables] == [
        f"v2:{path.stem}:p2:table:{i:03d}" for i in range(len(tables))
    ]
    assert prose[0].chunk_id == f"v2:{path.stem}:p2:text:000"
    for c in chunks:
        assert c.text.splitlines()[0] == (
            f"[Company: Tencent Holdings | Doc: {path.stem} | Fiscal Year: 2025 | Page: 2 | Type: {c.chunk_type}]"
        )
        assert (c.doc_name, c.company, c.ticker, c.fiscal_year, c.page_num) == (
            path.stem,
            "Tencent Holdings",
            "0700.HK",
            2025,
            2,
        )
    actual_rows = []
    for c in tables:
        assert len(c.text) <= 320
        assert c.text.splitlines()[1:5] == [
            "Consolidated Income Statement",
            "(in RMB millions)",
            "| Line item | Year ended<br>2025 | Year ended<br>2024 |",
            "| --- | --- | --- |",
        ]
        actual_rows.extend(c.text.splitlines()[5:])
    assert actual_rows == expected
    assert "Management considers" in prose[0].text and "Demand improved" in prose[0].text
    for text in (
        "Service line",
        "Sales",
        "2,000",
        "Year ended",
        "Income Statement",
        "(in RMB millions)",
    ):
        assert text not in prose[0].text


@pytest.mark.parametrize("unit", ["(in millions of RMB)", "US$m", "RMB'000"])
def test_default_table_size_and_unit_repeated_on_every_chunk(tmp_path: Path, unit: str) -> None:
    path = tmp_path / "Example-FY2024-EN.pdf"
    expected = financial_pdf(path, rows=55, unit=unit)
    tables = [c for c in aware.parse_pdf(path) if c.chunk_type == "table"]
    assert len(tables) >= 2
    assert all(len(c.text) <= 1800 and f"\n{unit}\n" in c.text for c in tables)
    assert [row for c in tables for row in c.text.splitlines()[5:]] == expected


def test_oversize_indivisible_rows_stay_whole(tmp_path: Path) -> None:
    path = tmp_path / "Example-FY2025-EN.pdf"
    expected = financial_pdf(path, rows=3)
    tables = [c for c in aware.parse_pdf(path, max_table_chars=30) if c.chunk_type == "table"]
    assert [t.text.splitlines()[-1] for t in tables] == expected
    assert all("Year ended<br>2025" in c.text for c in tables)


def test_ruled_table_without_numeric_content(tmp_path: Path) -> None:
    path = tmp_path / "Example-FY2023-EN.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        for x in (40, 170, 300):
            page.draw_line((x, 50), (x, 130))
        for y in (50, 90, 130):
            page.draw_line((40, y), (300, y))
        page.insert_text((44, 70), "Operating segment")
        page.insert_text((174, 70), "Market")
        page.insert_text((44, 105), "Domestic")
        page.insert_text((44, 122), "services")
        page.insert_text((174, 118), "Retail")
        pdf.save(path)
    (table,) = aware.parse_pdf(path)
    assert table.chunk_type == "table"
    assert "| Operating segment | Market |" in table.text
    assert "| Domestic<br>services | Retail |" in table.text


def test_mismatched_metadata_rejected_for_both_parsers(tmp_path: Path) -> None:
    path = tmp_path / "Example-FY2023-EN.pdf"
    text_pdf(path, [["Filing text."]])
    wrong = naive.resolve_metadata(Path("Example-FY2024-EN.pdf"))
    for module in (naive, aware):
        with pytest.raises(ValueError, match="expected PDF stem"):
            list(module.parse_pdf(path, metadata=wrong))


def test_borderless_wrapped_line_item_stays_with_its_amounts(tmp_path: Path) -> None:
    path = tmp_path / "Example-FY2025-EN.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((40, 52), "Consolidated Income Statement")
        for y, cells in [
            (78, ("Item", "2025", "2024")),
            (98, ("Revenue from sale of", "", "")),
            (110, ("domestic goods", "120", "90")),
            (135, ("Other products", "75", "63")),
            (147, ("and services", "", "")),
        ]:
            for x, text in zip((40, 230, 320), cells, strict=True):
                if text:
                    page.insert_text((x, y), text, fontsize=10)
        pdf.save(path)
    chunks = list(aware.parse_pdf(path, max_table_chars=115))
    assert [c.text.splitlines()[-1] for c in chunks] == [
        "| Revenue from sale of<br>domestic goods | 120 | 90 |",
        "| Other products<br>and services | 75 | 63 |",
    ]
    assert all(c.chunk_type == "table" and "| Item | 2025 | 2024 |" in c.text for c in chunks)


def test_narrative_precheck_skips_pdfplumber(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("a narrative-only PDF opened pdfplumber")

    path = tmp_path / "Example-FY2024-EN.pdf"
    lines = [f"Management considered {i} proposals during the fiscal year." for i in range(32)]
    text_pdf(path, [lines, []])
    with pymupdf.open(path) as pdf:
        page = pdf[0]
        page.draw_line((36, 15), (550, 15))
        page.draw_line((36, 780), (550, 780))
        page.insert_text((36, 810), "Annual Report 2025")
        page.insert_text((530, 810), "129")
        pdf.saveIncr()
    monkeypatch.setattr(aware.pdfplumber, "open", unexpected)
    chunks = list(aware.parse_pdf(path))
    assert len(chunks) > 1
    assert all(c.chunk_type == "text" and c.page_num == 1 for c in chunks)
    bodies = [c.text.split("\n", 1)[1] for c in chunks]
    assert all(len(t) <= 1200 for t in bodies)
    assert bodies[0].endswith(".") and "129" in bodies[-1]
    assert any(line in bodies[0] and line in bodies[1] for line in lines)
    assert all(any(line in body for body in bodies) for line in lines)
    assert "".join(aware.narrative_chunks("x" * 3000, overlap=0)) == "x" * 3000


@pytest.mark.parametrize(
    "label_inside_grid", [True, False], ids=["external-header", "partial-rules"]
)
def test_external_headers_and_partially_ruled_value_columns(
    tmp_path: Path, label_inside_grid: bool
) -> None:
    path = tmp_path / "Mixed-FY2024-EN.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((40, 39), "Segment Results")
        page.insert_text((40, 57), "(in millions of RMB)")
        xs = [40, 170, 290, 410]
        for x, label in zip(xs, ["Line item", "2025", "2024"]):
            page.insert_text((x + 4, 78), label)
        left = xs[0] if label_inside_grid else xs[1]
        for x in xs:
            if x >= left:
                page.draw_line((x, 86), (x, 146))
        for y in [86, 106, 126, 146]:
            page.draw_line((left, y), (xs[-1], y))
        for i, name in enumerate(["Domestic", "International", "Other"]):
            for x, value in zip(xs, [name, str(320 + i), str(214 + i)]):
                page.insert_text((x + 4, 101 + 20 * i), value)
        pdf.save(path)
    chunks = list(aware.parse_pdf(path))
    assert len(chunks) == 1
    table = chunks[0]
    assert table.chunk_type == "table"
    assert table.text.splitlines()[1:] == [
        "Segment Results",
        "(in millions of RMB)",
        "| Line item | 2025 | 2024 |",
        "| --- | --- | --- |",
        "| Domestic | 320 | 214 |",
        "| International | 321 | 215 |",
        "| Other | 322 | 216 |",
    ]


def test_ruled_text_only_table_and_separate_borderless_table(tmp_path: Path) -> None:
    path = tmp_path / "Example-FY2023-EN.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        for x in [40, 160, 280]:
            page.draw_line((x, 60), (x, 120))
        for y in [60, 80, 100, 120]:
            page.draw_line((40, y), (280, y))
        for i, row in enumerate([("Market", "Channel"), ("East", "Retail"), ("West", "Wholesale")]):
            for x, cell in zip([45, 165], row):
                page.insert_text((x, 75 + 20 * i), cell)
        page.insert_text((40, 170), "Segment revenue")
        for i, row in enumerate([("Product", "2025"), ("Online", "1,010"), ("Stores", "2,200")]):
            for x, cell in zip([40, 165], row):
                page.insert_text((x, 195 + 15 * i), cell)
        pdf.save(path)
    chunks = list(aware.parse_pdf(path))
    tables = [c.text for c in chunks if c.chunk_type == "table"]
    assert len(tables) == 2
    assert "| Market | Channel |" in tables[0] and "| East | Retail |" in tables[0]
    assert "Segment revenue" in tables[1] and "| Stores | 2,200 |" in tables[1]
    assert all(
        "Wholesale" not in c.text and "1,010" not in c.text
        for c in chunks
        if c.chunk_type == "text"
    )


@pytest.mark.parametrize(("module", "version"), [(naive, "v1"), (aware, "v2")])
def test_corpus_and_single_pdf_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    module: ModuleType,
    version: str,
) -> None:
    raw, parsed, bench = tmp_path / "pdfs", tmp_path / "parsed", tmp_path / "benchmarks"
    monkeypatch.setattr(Settings, "raw_pdfs_dir", raw)
    monkeypatch.setattr(Settings, "parsed_dir", parsed)
    monkeypatch.setattr(Settings, "benchmarks_dir", bench)
    for corpus in naive.CORPORA:
        (raw / corpus).mkdir(parents=True)
    single = raw / "hkex" / "Tencent-FY2025-EN.pdf"
    financial_pdf(single)
    text_pdf(raw / "hkex" / "Alibaba-FY2026-EN.pdf", [["A financial report."]])
    text_pdf(raw / "financebench" / "3M_2018_10K.pdf", [["Financial results."]])
    inspect = ["--inspect-tables", "1"] if version == "v2" else []
    module.main(["--corpus", "all", "--workers", "2", *inspect])
    log = capsys.readouterr().out
    if inspect:
        assert "Consolidated Income Statement" in log and "| --- |" in log
    output = parsed / f"hkex_{version}.jsonl"
    aggregate = output.read_bytes()
    chunks = read_chunks(output)
    assert [c.doc_name for c in chunks] == sorted(c.doc_name for c in chunks)
    assert chunks[0].doc_name == "Alibaba-FY2026-EN" and chunks[-1].doc_name == single.stem
    assert read_chunks(parsed / f"financebench_{version}.jsonl")[0].doc_name == "3M_2018_10K"
    module.main(["--corpus", "hkex", "--workers", "1"])
    assert output.read_bytes() == aggregate
    module.main(["--pdf", str(single), "--page", "2"])
    assert read_chunks(parsed / f"{single.stem}_{version}.jsonl") == [
        c for c in chunks if c.doc_name == single.stem
    ]
    assert output.read_bytes() == aggregate
    (raw / "hkex" / "Broken-FY2023-EN.pdf").write_bytes(b"invalid pdf")
    with pytest.raises(pymupdf.FileDataError):
        module.main(["--corpus", "hkex", "--workers", "2"])
    assert output.read_bytes() == aggregate


@pytest.mark.parametrize(
    ("stem", "number", "header", "row"),
    [
        (
            "Tencent-FY2025-EN",
            130,
            "|  | Note | 2025<br>RMB’Million | 2024<br>RMB’Million |",
            "| Gross profit |  | 422,593 | 349,246 |",
        ),
        (
            "Alibaba-FY2026-EN",
            183,
            "|  | Notes | 2024<br>RMB | 2025<br>RMB | 2026<br>RMB | 2026<br>US$ |",
            "| Revenue | 5, 25 | 941,168 | 996,347 | 1,023,670 | 148,401 |",
        ),
    ],
)
def test_actual_income_statement_page(stem: str, number: int, header: str, row: str) -> None:
    path = Settings.raw_pdfs_dir / "hkex" / f"{stem}.pdf"
    if not path.is_file():
        pytest.skip(f"{path.name} is not installed")
    chunks = list(aware.parse_pdf(path, pages=[number]))
    tables = [c for c in chunks if c.chunk_type == "table"]
    assert tables and all(c.doc_name == stem and c.page_num == number for c in chunks)
    assert all(header in t.text and "Consolidated Income Statement" in t.text for t in tables)
    assert sum(row in t.text.splitlines() for t in tables) == 1
    assert all(row.split(" | ")[-2] not in c.text for c in chunks if c.chunk_type == "text")
