"""Summarize the cold v4 judge taxonomy and show representative errors with filing evidence."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.run_ablation import BENCHMARKS, TraceRow, read_traces
from eval.validate_benchmark import atomic_text
from src.config import Settings
from src.schemas import FailureCategory


def _severity(row: TraceRow) -> tuple[float, float, str, str]:
    return row.judge.answer_correctness, row.judge.faithfulness, row.benchmark, row.sample_id


def representative_cases(rows: Sequence[TraceRow], top_k: int) -> list[TraceRow]:
    remaining = sorted(
        (r for r in rows if r.judge.failure_category != FailureCategory.NONE), key=_severity
    )
    categories: set[FailureCategory] = set()
    benchmarks: set[str] = set()
    selected = []
    while remaining and len(selected) < top_k:
        # The initial severity order breaks ties between equally diverse choices.
        index = min(
            range(len(remaining)),
            key=lambda i: (
                remaining[i].benchmark in benchmarks,
                remaining[i].judge.failure_category in categories,
            ),
        )
        row = remaining.pop(index)
        categories.add(row.judge.failure_category)
        benchmarks.add(row.benchmark)
        selected.append(row)
    return sorted(selected, key=_severity)


def _count_cell(count: int, total: int) -> str:
    return f"{count} ({100 * count / total:.1f}%)" if total else "0 (N/A)"


def write_error_analysis(traces_dir: Path, output: Path, top_k: int = 5) -> None:
    if top_k < 0:
        raise ValueError("top_k must be nonnegative")
    rows = [
        row for name in BENCHMARKS for row in read_traces(traces_dir / f"{name}_v4.jsonl").values()
    ]
    counts = {"combined": Counter(r.judge.failure_category for r in rows)}
    counts.update(
        {
            name: Counter(r.judge.failure_category for r in rows if r.benchmark == name)
            for name in BENCHMARKS
        }
    )
    lines = [
        "# V4 error analysis",
        "",
        f"{len(rows)} cold answers. Percentages use all judged answers in each column.",
        "",
        "| Failure category | Combined | FinanceBench | HKEX |",
        "|---|---:|---:|---:|",
    ]
    for category in FailureCategory:
        cells = [_count_cell(c[category], c.total()) for c in counts.values()]
        lines.append("| " + " | ".join([category.value, *cells]) + " |")
    lines.extend(("", "## Representative failures", ""))
    cases = representative_cases(rows, top_k)
    if cases:
        lines.append(
            "Cases span failure categories and benchmarks. Lower correctness ranks first, followed by lower faithfulness."
        )
    elif not any(r.judge.failure_category != FailureCategory.NONE for r in rows):
        lines.append("The available traces contain no judged failures.")
    for row in cases:
        pages = ", ".join(str(p) for p in row.evidence_pages)
        retrieved = "; ".join(f"{p.doc_name}, p. {p.page_num}" for p in row.retrieved_pages)
        numeric = "N/A" if row.numeric_accuracy is None else f"{row.numeric_accuracy:.3f}"
        fields = {
            "Benchmark": row.benchmark,
            "Category": row.category.value,
            "Failure category": row.judge.failure_category.value,
            "Question": row.question,
            "Gold pages": f"{row.doc_name}, pp. {pages}" if pages else "N/A",
            "Retrieved pages in rank order": retrieved or "None",
            "Predicted answer": row.response.answer,
            "Gold answer": row.gold_answer,
            "Numeric accuracy": numeric,
            "Faithfulness": f"{row.judge.faithfulness:.3f}",
            "Answer correctness": f"{row.judge.answer_correctness:.3f}",
            "Judge reasoning": row.judge.reason,
        }
        lines.extend(("", f"### {row.sample_id}", ""))
        for label, value in fields.items():
            lines.append(f"- **{label}** — {' '.join(value.split())}")
    with atomic_text(output) as out:
        out.write("\n".join(lines) + "\n")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces-dir", type=Path, default=Settings.results_dir / "traces")
    parser.add_argument("--output", type=Path, default=Settings.results_dir / "error_analysis.md")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args(argv)
    write_error_analysis(args.traces_dir, args.output, args.top_k)


if __name__ == "__main__":
    main()
