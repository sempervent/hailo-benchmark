from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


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
) -> None:
    plt.figure(figsize=(10, 7))
    plt.scatter(latency, quality)

    for x, y, label in zip(latency, quality, labels):
        plt.annotate(label, (x, y), textcoords="offset points", xytext=(5, 5))

    plt.xlabel("Average Wall Time (s)")
    plt.ylabel("Average Quality Score")
    plt.title("Latency vs Quality")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()
