from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from hailo_benchmark.models import BenchmarkResult, ModelSummary, PromptWinnerRecord


def bar_chart(
    labels: list[str],
    values: list[float],
    title: str,
    ylabel: str,
    output_path: Path,
) -> None:
    plt.figure(figsize=(11, 6))
    plt.bar(labels, values)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def scatter_latency_vs_quality(
    labels: list[str],
    latency: list[float],
    quality: list[float],
    output_path: Path,
    *,
    title: str = "Latency vs Quality",
    xlabel: str = "Average Wall Time (s)",
) -> None:
    plt.figure(figsize=(10, 7))
    plt.scatter(latency, quality)

    for x, y, label in zip(latency, quality, labels, strict=True):
        plt.annotate(label, (x, y), textcoords="offset points", xytext=(5, 5))

    plt.xlabel(xlabel)
    plt.ylabel("Average Quality Score")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def grouped_wall_server_time_chart(
    labels: list[str],
    wall_seconds: list[float],
    server_seconds: list[float],
    title: str,
    output_path: Path,
) -> None:
    """Side-by-side mean wall vs server duration per model (summary-level)."""
    x = np.arange(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(x - w / 2, wall_seconds, w, label="Wall (s)")
    ax.bar(x + w / 2, server_seconds, w, label="Server (s)")
    ax.set_ylabel("Seconds")
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def heatmap_matrix(
    labels: list[str],
    matrix: list[list[float]],
    title: str,
    output_path: Path,
    *,
    cmap: str = "RdBu_r",
    center: float | None = 0.0,
    cell_fmt: str = "{:.2f}",
) -> None:
    data = np.array(matrix, dtype=float)
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.6), max(6, len(labels) * 0.5)))
    if center is not None:
        vmax = max(np.abs(data).max(), 1e-9)
        im = ax.imshow(data, cmap=cmap, aspect="auto", vmin=-vmax, vmax=vmax)
    else:
        im = ax.imshow(data, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_title(title)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, cell_fmt.format(data[i, j]), ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def grouped_cold_warm_time_chart(
    results: list[BenchmarkResult],
    summaries: list[ModelSummary],
    output_path: Path,
) -> None:
    """Grouped bars: cold vs warm mean wall time per model (skipped if no warm runs)."""
    models = [s.model for s in summaries]
    cold: dict[str, list[float]] = defaultdict(list)
    warm: dict[str, list[float]] = defaultdict(list)
    for r in results:
        if r.is_warmup:
            continue
        if r.is_cold_run:
            cold[r.model].append(r.wall_time)
        elif r.is_warm_run:
            warm[r.model].append(r.wall_time)
    if not any(warm.values()):
        return

    x = np.arange(len(models))
    w = 0.35
    cold_means = [float(np.mean(cold[m])) if cold[m] else 0.0 for m in models]
    warm_means = [float(np.mean(warm[m])) if warm[m] else 0.0 for m in models]

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(x - w / 2, cold_means, w, label="Cold (first scored run / prompt)")
    ax.bar(x + w / 2, warm_means, w, label="Warm (subsequent repeats)")
    ax.set_ylabel("Mean wall time (s)")
    ax.set_title("Cold vs warm mean wall time by model")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def stacked_category_wins_chart(
    winners: list[PromptWinnerRecord],
    output_path: Path,
) -> None:
    """Stacked bar: wins per model split by category."""
    categories = sorted({w.category for w in winners})
    models = sorted({w.winner for w in winners})
    if not categories or not models:
        return
    data = np.zeros((len(models), len(categories)))
    cat_idx = {c: i for i, c in enumerate(categories)}
    mod_idx = {m: i for i, m in enumerate(models)}
    for w in winners:
        if w.is_tie:
            continue
        data[mod_idx[w.winner], cat_idx[w.category]] += float(w.prompt_weight)

    fig, ax = plt.subplots(figsize=(11, 6))
    bottom = np.zeros(len(models))
    for ci, cat in enumerate(categories):
        heights = data[:, ci]
        ax.bar(models, heights, bottom=bottom, label=cat)
        bottom = bottom + heights
    ax.set_ylabel("Weighted win mass")
    ax.set_title("Prompt wins by model (weighted, stacked by category)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()
