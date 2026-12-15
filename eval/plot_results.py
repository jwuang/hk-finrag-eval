"""Render three publication figures from the ablation summary with a headless backend."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, PercentFormatter

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Settings
from src.schemas import PipelineVersion, QuestionCategory

Index = dict[tuple[str, str, str, str], dict[str, str]]
VERSIONS = tuple(v.value for v in PipelineVersion)
COLORS = ("#0072B2", "#E69F00", "#009E73", "#AA4499")
# PNG stores resolution in whole pixels per metre. Round up to meet the 300 DPI minimum.
DPI = math.ceil(300 / 0.0254) * 0.0254


def _value(
    index: Index, metric: str, version: str, *, benchmark: str = "combined", category: str = "all"
) -> float | None:
    scope = "overall" if category == "all" else "category"
    cell = index.get((scope, benchmark, category, version), {}).get(metric)
    if cell in (None, "", "N/A"):
        return None
    value = float(cell)
    return value if math.isfinite(value) else None


def _score_axis(ax: Axes, label: str) -> None:
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_ylabel(label)
    ax.grid(axis="y")
    ax.set_axisbelow(True)


def _score_bars(
    ax: Axes,
    centers: Sequence[float],
    values: Sequence[float | None],
    width: float,
    color: str,
    label: str,
) -> None:
    present = [(x, v) for x, v in zip(centers, values, strict=True) if v is not None]
    bars = ax.bar([x for x, _ in present], [v for _, v in present], width, color=color, label=label)
    ax.bar_label(bars, labels=[f"{v:.1%}" for _, v in present], padding=3, fontsize=8)
    for x, value in zip(centers, values, strict=True):
        if value is None:
            ax.text(x, 0.025, "N/A", ha="center", fontsize=8, color="#555555")


def _progression(index: Index) -> Figure:
    fig, ax = plt.subplots(figsize=(12, 5.3), layout="constrained")
    metrics = (
        "page_recall_at_5",
        "mrr_at_5",
        "numeric_accuracy",
        "faithfulness",
        "refusal_accuracy",
    )
    centers = np.arange(len(metrics))
    for i, version in enumerate(VERSIONS):
        values = [_value(index, m, version) for m in metrics[:-1]]
        values.append(
            _value(index, "refusal_accuracy", version, benchmark="hkex", category="unanswerable")
        )
        _score_bars(ax, centers + (i - 1.5) * 0.21, values, 0.20, COLORS[i], version)
    _score_axis(ax, "Mean score")
    ax.set_xticks(
        centers, ["Page recall@5", "MRR@5", "Numeric accuracy", "Faithfulness", "Refusal accuracy"]
    )
    fig.suptitle(
        "Retrieval and answer quality across four stages", x=0.02, ha="left", weight="bold"
    )
    ax.set_title(
        "Combined benchmarks · Refusal accuracy uses HKEX unanswerable questions",
        loc="left",
        fontsize=10,
        pad=13,
    )
    ax.legend(ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.10))
    return fig


def _categories(index: Index) -> Figure:
    fig, axes = plt.subplots(2, 1, figsize=(10.2, 7.1), sharex=True, layout="constrained")
    categories = list(QuestionCategory)
    centers = np.arange(len(categories))
    for ax, deterministic in zip(axes, (False, True), strict=True):
        for i, (version, color) in enumerate((("v1", COLORS[0]), ("v4", COLORS[3]))):
            values = []
            for cat in categories:
                metric = "answer_correctness"
                if deterministic:
                    metric = (
                        "refusal_accuracy"
                        if cat == QuestionCategory.UNANSWERABLE
                        else "numeric_accuracy"
                    )
                values.append(_value(index, metric, version, category=cat))
            _score_bars(ax, centers + (i - 0.5) * 0.29, values, 0.28, color, version)
        _score_axis(ax, "Accuracy")
    fig.suptitle("Baseline and v4 accuracy by question category", x=0.02, ha="left", weight="bold")
    axes[0].set_title("Judge answer correctness · Combined benchmarks", loc="left", fontsize=11)
    axes[1].set_title(
        "Numeric accuracy for answerable categories · Refusal accuracy for unanswerable questions",
        loc="left",
        fontsize=11,
    )
    axes[1].set_xticks(
        centers, ["Direct lookup", "Numerical reasoning", "Multi-hop", "Unanswerable"]
    )
    axes[1].legend(ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    return fig


def _latency(index: Index) -> Figure:
    fig, (ax, table_ax) = plt.subplots(
        2, 1, figsize=(10.5, 6), layout="constrained", gridspec_kw={"height_ratios": [4, 1]}
    )
    stages = (*VERSIONS, "v4_warm")
    labels = ["v1", "v2", "v3", "v4 cold", "v4 warm cache"]
    centers = np.arange(len(stages))
    data = [[_value(index, metric, stage) for stage in stages] for metric in ("p50_ms", "p95_ms")]
    positive = [value for values in data for value in values if value is not None and value > 0]
    if positive:
        low, high = min(positive) / 1.7, max(positive) * 1.7
        ax.set_yscale("log")
        ax.set_ylim(low, high)
    for values, label, color, marker in zip(
        data, ("P50", "P95"), COLORS[:2], ("o", "D"), strict=True
    ):
        # Missing and zero observations have exact labels in the table below the log plot.
        visible = [float("nan") if v is None or v <= 0 else v for v in values]
        ax.plot(centers, visible, marker=marker, markersize=7, color=color, label=label, lw=2)
    ax.set_xticks(centers, labels)
    ax.set_xlim(-0.35, len(stages) - 0.65)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.6g}"))
    ax.set_ylabel("Latency (ms, log scale)" if positive else "Latency (ms)")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(ncols=2, loc="best")
    fig.suptitle("End-to-end query latency", x=0.02, ha="left", weight="bold")
    cold, warm = data[0][-2:]
    subtitle = "Combined benchmarks"
    if cold is not None and warm is not None and warm > 0:
        subtitle += f" · {cold / warm:,.2f}× v4 median speedup with warm cache"
    ax.set_title(subtitle, loc="left", fontsize=11, pad=10)
    table_ax.set_axis_off()
    table = table_ax.table(
        cellText=[["N/A" if v is None else f"{v:,.2f}" for v in values] for values in data],
        rowLabels=["P50 ms", "P95 ms"],
        colLabels=labels,
        cellLoc="center",
        bbox=[0.10, 0.05, 0.90, 0.90],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("#d9dfe3")
        cell.set_linewidth(0.6)
        if row == 0:
            cell.set_facecolor("#edf2f4")
    return fig


_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "figure.titlesize": 16,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#9fa9b0",
    "axes.labelcolor": "#233444",
    "grid.color": "#d9dfe3",
    "grid.linewidth": 0.7,
    "legend.frameon": False,
    "savefig.facecolor": "white",
}


def _load_index(path: Path, key_fields: tuple[str, ...]) -> dict[tuple[str, ...], dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as source:
        return {tuple(r[field] for field in key_fields): r for r in csv.DictReader(source)}


def _gpu_followup(gpu_index: Index, load_index: dict[tuple[str], dict[str, str]]) -> Figure:
    fig, (ax_left, ax_right) = plt.subplots(
        1,
        2,
        figsize=(13.6, 5.4),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.35, 1.0]},
    )

    variants = (
        ("v2", "v2 (CPU hybrid RRF)", COLORS[1]),
        ("v3_base", "v3_base (512 tok)", COLORS[2]),
        ("v3_m3", "v3_m3 (8,192 tok)", COLORS[0]),
    )
    metrics = (
        ("Page R@5", "page_recall_at_5", "all"),
        ("Page R@10", "page_recall_at_10", "all"),
        ("MRR@5", "mrr_at_5", "all"),
        ("NDCG@5", "ndcg_at_5", "all"),
        ("Num. R@5", "page_recall_at_5", "numerical_reasoning"),
    )
    centers = np.arange(len(metrics))
    for i, (variant, label, color) in enumerate(variants):
        values = [
            _value(gpu_index, metric, variant, category=category) for _, metric, category in metrics
        ]
        present = [(x, v) for x, v in zip(centers + (i - 1) * 0.26, values, strict=True) if v is not None]
        bars = ax_left.bar(
            [x for x, _ in present], [v for _, v in present], 0.25, color=color, label=label
        )
        ax_left.bar_label(bars, labels=[f"{v:.1%}" for _, v in present], padding=2, fontsize=7.5)
    _score_axis(ax_left, "Mean score")
    ax_left.set_xticks(centers, [label for label, _, _ in metrics])
    ax_left.set_title("Long-context reranker ablation (Layer 1 · 140 queries)", loc="left", fontsize=11)
    ax_left.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.11))

    modes = (
        ("v4_uncached", "CPU\nuncached", "#94A3B8"),
        ("v4_cached", "CPU\nfakeredis", COLORS[1]),
        ("v4_gpu_uncached", "RTX 4060\nuncached", COLORS[2]),
        ("v4_gpu_cached", "RTX 4060\nRedis 7", COLORS[0]),
    )
    present_modes = [
        (mode, label, color, load_index[(mode,)])
        for mode, label, color in modes
        if (mode,) in load_index
    ]
    x_pos = np.arange(len(present_modes))
    p50_values = [float(row["p50_ms"]) for _, _, _, row in present_modes]
    rps_values = [float(row["rps"]) for _, _, _, row in present_modes]
    bars = ax_right.bar(
        x_pos,
        p50_values,
        0.54,
        color=[color for _, _, color, _ in present_modes],
    )
    ax_right.bar_label(
        bars,
        labels=[f"{p50:,.0f} ms\n{rps:.3f} req/s" for p50, rps in zip(p50_values, rps_values, strict=True)],
        padding=3,
        fontsize=8.5,
    )
    if p50_values:
        ax_right.set_ylim(0, max(p50_values) * 1.24)
    ax_right.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax_right.set_ylabel("P50 latency (ms)")
    ax_right.set_xticks(x_pos, [label for _, label, _, _ in present_modes])
    ax_right.grid(axis="y")
    ax_right.set_axisbelow(True)
    ax_right.set_title("Concurrent v4 serving (-u 10 -r 2 -t 60s)", loc="left", fontsize=11)

    fig.suptitle("GPU follow-up: long-context reranking and Redis 7 serving", x=0.02, ha="left", weight="bold")
    return fig


def plot_gpu_followup(gpu_csv: Path, load_csv: Path, charts_dir: Path) -> Path:
    gpu_index = _load_index(gpu_csv, ("scope", "benchmark", "category", "variant"))
    load_index = _load_index(load_csv, ("mode",))
    charts_dir.mkdir(parents=True, exist_ok=True)
    output = charts_dir / "gpu_followup_comparison.png"
    with plt.rc_context(_STYLE):
        fig = _gpu_followup(gpu_index, load_index)
        try:
            fig.savefig(output, dpi=DPI)
        finally:
            plt.close(fig)
    return output


def plot_results(summary_csv: Path, charts_dir: Path) -> None:
    index = _load_index(summary_csv, ("scope", "benchmark", "category", "version"))
    charts_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(_STYLE):
        for name, draw in (
            ("ablation_progression", _progression),
            ("category_breakdown", _categories),
            ("latency_cache_comparison", _latency),
        ):
            fig = draw(index)
            try:
                fig.savefig(charts_dir / f"{name}.png", dpi=DPI)
            finally:
                plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary-csv", type=Path, default=Settings.results_dir / "ablation_summary.csv"
    )
    parser.add_argument("--charts-dir", type=Path, default=Settings.results_dir / "charts")
    parser.add_argument("--gpu-comparison-csv", type=Path, default=None)
    parser.add_argument("--load-test-csv", type=Path, default=None)
    args = parser.parse_args(argv)
    if bool(args.gpu_comparison_csv) != bool(args.load_test_csv):
        parser.error("--gpu-comparison-csv and --load-test-csv must be provided together")
    plot_results(args.summary_csv, args.charts_dir)
    if args.gpu_comparison_csv is not None and args.load_test_csv is not None:
        plot_gpu_followup(args.gpu_comparison_csv, args.load_test_csv, args.charts_dir)


if __name__ == "__main__":
    main()
