"""Check draft HKEX questions against the original reports and finalize a reviewed CSV."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import operator
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TextIO

import pymupdf

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import get_settings
from src.schemas import EvalSample, QuestionCategory

REVIEW_COLUMNS = (
    "id",
    "category",
    "company",
    "question",
    "gold_answer",
    "gold_numeric",
    "unit",
    "formula_expression",
    "evidence_pages",
    "is_answerable",
    "status",
)
ACCEPTED = {"pass", "auto_fixed", "approved"}


@contextmanager
def atomic_text(path: Path) -> Iterator[TextIO]:
    """Publish a complete benchmark artifact, including when replacing a previous run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".benchmark-") as staging:
        temporary = Path(staging) / "pending"
        with temporary.open("w", encoding="utf-8", newline="") as out:
            yield out
        temporary.replace(path)


def write_samples(path: Path, samples: Iterable[EvalSample]) -> None:
    with atomic_text(path) as out:
        for sample in samples:
            out.write(sample.model_dump_json() + "\n")


def read_samples(path: Path) -> list[EvalSample]:
    with path.open(encoding="utf-8") as data:
        return [EvalSample.model_validate_json(line) for line in data if line.strip()]


def mentions_entity_year(question: str, company: str, ticker: str | None, year: int) -> bool:
    if not re.search(rf"(?<!\d){year}(?!\d)", question):
        return False
    short = re.sub(
        r"(?:[ ,]+(?:holdings?|group|limited|ltd\.?|inc\.?|plc))+$",
        "",
        company,
        flags=re.IGNORECASE,
    )
    aliases = {company, short}
    if ticker:
        aliases.update((ticker, ticker.split(".")[0]))
    for alias in filter(None, aliases):
        words = r"\s+".join(map(re.escape, alias.split()))
        if re.search(rf"(?<!\w){words}(?!\w)", question, re.IGNORECASE):
            return True
    return False


def _round(value: float, digits: float = 0.0) -> float:
    if int(digits) != digits:
        raise ValueError("round precision must be an integer")
    return round(value, int(digits))


def _cagr(end: float, start: float, years: float) -> float:
    if years <= 0:
        raise ValueError("CAGR years must be positive")
    return (math.pow(end / start, 1 / years) - 1) * 100


_BINARY: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: math.pow,
}
_FUNCTIONS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": _round,
    "cagr": _cagr,
    "yoy_growth": lambda curr, prev: (curr - prev) / prev * 100,
    "margin_pct": lambda num, denom: num / denom * 100,
}


def evaluate_formula(expression: str) -> float:
    """Interpret finite scalar arithmetic. Growth rates and margins are percentages."""
    if not expression.strip() or len(expression) > 1024:
        raise ValueError("formula is empty or longer than 1024 characters")

    def visit(node: ast.expr) -> float:
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
        ):
            value = float(node.value)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = visit(node.operand)
            value = -operand if isinstance(node.op, ast.USub) else operand
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            value = _BINARY[type(node.op)](visit(node.left), visit(node.right))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            args = node.args
            if name in {"sum", "min", "max"}:
                if args and isinstance(args[0], (ast.Tuple, ast.List)):
                    values = [visit(arg) for arg in args[0].elts]
                    if name == "sum" and len(args) in (1, 2):
                        value = sum(values, visit(args[1]) if len(args) == 2 else 0.0)
                    elif name != "sum" and len(args) == 1:
                        value = (min if name == "min" else max)(values)
                    else:
                        raise ValueError(f"invalid {name} arguments")
                elif name in {"min", "max"} and len(args) >= 2:
                    value = (min if name == "min" else max)(visit(arg) for arg in args)
                else:
                    raise ValueError(f"invalid {name} arguments")
            elif name in _FUNCTIONS:
                value = _FUNCTIONS[name](*(visit(arg) for arg in args))
            else:
                raise ValueError(f"unsupported function {name}")
        else:
            raise ValueError(f"unsupported arithmetic syntax {type(node).__name__}")
        if not math.isfinite(value):
            raise ValueError("non-finite arithmetic result")
        return value

    try:
        tree = ast.parse(expression.strip(), mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 128:
            raise ValueError("formula exceeds 128 syntax nodes")
        return visit(tree.body)
    except (ArithmeticError, SyntaxError, TypeError, RecursionError) as exc:
        raise ValueError(f"invalid formula ({exc})") from exc


def _tokens(text: str) -> Counter[str]:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return Counter(re.findall(r"\d+(?:\.\d+)?|[^\W\d_]+", text))


def token_overlap(quote: str, pages: str) -> float:
    tokens = _tokens(quote)
    return (tokens & _tokens(pages)).total() / tokens.total() if tokens else 0.0


@dataclass
class Review:
    sample: EvalSample
    status: str
    checks: dict[str, str]
    notes: list[str]


def validate_sample(sample: EvalSample, page_texts: Mapping[int, str]) -> Review:
    checks = {"entity/year": "pass", "math": "skip", "evidence": "pass"}
    notes: list[str] = []
    if not mentions_entity_year(sample.question, sample.company, sample.ticker, sample.fiscal_year):
        checks["entity/year"] = "fail"
        notes.append(f"missing company/ticker or fiscal year {sample.fiscal_year}")
    numerical = sample.category == QuestionCategory.NUMERICAL_REASONING
    if sample.formula_expression or numerical:
        try:
            if (
                not sample.formula_expression
                or sample.gold_numeric is None
                or (numerical and not sample.unit)
            ):
                raise ValueError("missing formula, numeric answer or numerical unit")
            computed = evaluate_formula(sample.formula_expression)
            gold = sample.gold_numeric
            if abs(computed - gold) > max(1e-2, 0.005 * abs(gold)):
                notes.append(f"gold_numeric {gold:g} -> {computed:g}")
                sample = sample.model_copy(update={"gold_numeric": computed})
                checks["math"] = "auto_fixed"
            else:
                checks["math"] = "pass"
        except ValueError as exc:
            notes.append(str(exc))
            checks["math"] = "fail"
    pages = set(sample.evidence_pages)
    if sample.is_answerable != (sample.category != QuestionCategory.UNANSWERABLE):
        checks["evidence"] = "fail"
        notes.append("category and answerability disagree")
    if sample.is_answerable:
        missing = sorted(pages - page_texts.keys())
        if not pages or missing:
            checks["evidence"] = "fail"
            notes.append(f"missing source pages {missing or '(no citation)'}")
        if sample.category == QuestionCategory.MULTI_HOP and len(pages) < 2:
            checks["evidence"] = "fail"
            notes.append("multi-hop needs two distinct pages")
        overlap = token_overlap(
            sample.evidence_text, "\n".join(page_texts.get(p, "") for p in sorted(pages))
        )
        if overlap < 0.65:
            checks["evidence"] = "fail"
            notes.append(f"evidence token overlap {overlap:.1%} < 65%")
    elif pages or sample.evidence_text:
        checks["evidence"] = "fail"
        notes.append("unanswerable question contains evidence")
    status = "auto_fixed" if checks["math"] == "auto_fixed" else "pass"
    if "fail" in checks.values():
        status = "fail"
    return Review(sample, status, checks, notes)


def _source_pages(samples: Sequence[EvalSample], pdf_dir: Path) -> dict[str, dict[int, str]]:
    needed: dict[str, set[int]] = defaultdict(set)
    for sample in samples:
        if sample.is_answerable:
            needed[sample.doc_name].update(sample.evidence_pages)
    sources: dict[str, dict[int, str]] = {}
    for name, pages in needed.items():
        if Path(name).name != name or "\\" in name:
            raise ValueError(f"invalid PDF document name {name!r}")
        path = pdf_dir / (name if name.lower().endswith(".pdf") else name + ".pdf")
        try:
            with pymupdf.open(path) as pdf:
                sources[name] = {
                    n: pdf[n - 1].get_text("text") for n in pages if 1 <= n <= len(pdf)
                }
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Unavailable source {path.name}: {exc}", file=sys.stderr)
            sources[name] = {}
    return sources


def review_draft(draft: Path, pdf_dir: Path, review_csv: Path) -> list[Review]:
    samples = read_samples(draft)
    sources = _source_pages(samples, pdf_dir)
    reviews = [validate_sample(s, sources.get(s.doc_name, {})) for s in samples]
    with atomic_text(review_csv) as out:
        writer = csv.DictWriter(out, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        for result in reviews:
            row = result.sample.model_dump(mode="json", include=set(REVIEW_COLUMNS))
            row.update(evidence_pages=json.dumps(row["evidence_pages"]), status=result.status)
            writer.writerow(row)
            if result.notes:
                print(f"{result.sample.id} [{result.status}] " + "; ".join(result.notes))
    print(
        f"{len(reviews)} review rows in {review_csv} | categories {dict(Counter(s.category.value for s in samples))}"
    )
    for check in ("entity/year", "math", "evidence"):
        counts = Counter(r.checks[check] for r in reviews)
        applicable = len(reviews) - counts["skip"]
        rate = f"{counts['pass'] / applicable:.1%}" if applicable else "n/a"
        print(
            f"{check}: {counts['pass']}/{applicable} passed as submitted ({rate}), {counts['auto_fixed']} auto-fixed"
        )
    return reviews


def _edited_pages(cell: str) -> list[int]:
    if not cell.strip():
        return []
    if cell.lstrip().startswith("["):
        pages = json.loads(cell)
        if not isinstance(pages, list):
            raise ValueError("expected a list of page numbers")
        return pages
    return [int(p.strip()) for p in cell.split(",")]


def finalize(review_csv: Path, draft: Path, verified: Path) -> list[EvalSample]:
    samples = read_samples(draft)
    original = {s.id: s for s in samples}
    if len(original) != len(samples):
        raise ValueError("duplicate ID in draft")
    accepted: list[EvalSample] = []
    seen: set[str] = set()
    with review_csv.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if set(reader.fieldnames or ()) != set(REVIEW_COLUMNS):
            raise ValueError("review CSV must contain the Phase 1 review columns")
        for row in reader:
            key = row["id"].strip()
            if key in seen or key not in original:
                raise ValueError(f"duplicate or unknown review ID {key!r}")
            seen.add(key)
            if row["status"].strip().lower() not in ACCEPTED:
                continue
            try:
                values = original[key].model_dump()
                values.update({k: row[k] for k in REVIEW_COLUMNS if k not in {"status", "id"}})
                values["evidence_pages"] = _edited_pages(row["evidence_pages"])
                for k in ("gold_numeric", "unit", "formula_expression"):
                    values[k] = row[k].strip() or None
                sample = EvalSample.model_validate(values)
                if not sample.is_answerable:
                    sample = sample.model_copy(update={"evidence_text": ""})
                accepted.append(sample)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"invalid reviewed row {key}: {exc}") from exc
    write_samples(verified, accepted)
    print(f"Finalized {len(accepted)} accepted rows in {verified}")
    return accepted


def main(argv: Sequence[str] | None = None) -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--benchmark-dir", type=Path, default=settings.benchmarks_dir)
    parser.add_argument("--pdf-dir", type=Path, default=settings.raw_pdfs_dir / "hkex")
    args = parser.parse_args(argv)
    draft = args.benchmark_dir / "hkex_draft.jsonl"
    review = args.benchmark_dir / "hkex_review.csv"
    if args.finalize:
        finalize(review, draft, args.benchmark_dir / "hkex_verified.jsonl")
    else:
        review_draft(draft, args.pdf_dir, review)


if __name__ == "__main__":
    main()
