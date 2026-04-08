from __future__ import annotations

from enum import StrEnum

from hailo_benchmark.models import BenchmarkResult
from hailo_benchmark.prompt_weights import prompt_weight_by_key, weighted_mean


class AggregationMode(StrEnum):
    per_row = "per_row"
    per_prompt = "per_prompt"


def prompt_key(r: BenchmarkResult) -> tuple[str, str]:
    return (r.prompt_name, r.prompt_category)


def iter_models(results: list[BenchmarkResult]) -> list[str]:
    return sorted({r.model for r in results})


def per_prompt_means_for_model(
    results: list[BenchmarkResult],
    model: str,
) -> dict[tuple[str, str], dict[str, float]]:
    """
    For one model, map each prompt to mean metrics across repeats (scored rows only).
    """
    from collections import defaultdict

    acc: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(
        lambda: {
            "composite": [],
            "quality": [],
            "wall_time": [],
            "server_time": [],
            "wall_tps": [],
            "server_tps": [],
            "latency_score": [],
        }
    )
    for r in results:
        if r.model != model:
            continue
        k = prompt_key(r)
        acc[k]["composite"].append(r.composite_score)
        acc[k]["quality"].append(r.quality_score_total)
        acc[k]["wall_time"].append(r.wall_time)
        acc[k]["server_time"].append(r.server_time)
        acc[k]["wall_tps"].append(r.wall_tokens_per_second)
        acc[k]["server_tps"].append(r.server_tokens_per_second)
        acc[k]["latency_score"].append(r.latency_score)

    out: dict[tuple[str, str], dict[str, float]] = {}
    for k, buckets in acc.items():
        out[k] = {
            "composite": _mean(buckets["composite"]),
            "quality": _mean(buckets["quality"]),
            "wall_time": _mean(buckets["wall_time"]),
            "server_time": _mean(buckets["server_time"]),
            "wall_tokens_per_second": _mean(buckets["wall_tps"]),
            "server_tokens_per_second": _mean(buckets["server_tps"]),
            "latency_score": _mean(buckets["latency_score"]),
        }
    return out


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def aggregate_global_means(
    results: list[BenchmarkResult],
    mode: AggregationMode,
    *,
    category: str | None = None,
) -> dict[str, dict[str, float]]:
    """
    Per-model aggregate means for pairwise and summary.

    ``per_row``: mean over all scored rows (optionally filtered by category).
    ``per_prompt``: weighted mean of per-prompt means (``prompt_weight`` on each row).
    ``per_row``: weighted mean over scored rows using each row's ``prompt_weight``.
    """
    rows = [r for r in results if category is None or r.prompt_category == category]
    models = iter_models(rows)
    if mode == AggregationMode.per_row:
        return _aggregate_per_row(rows, models)
    return _aggregate_per_prompt(rows, models)


def _aggregate_per_row(
    rows: list[BenchmarkResult],
    models: list[str],
) -> dict[str, dict[str, float]]:
    sums: dict[str, dict[str, float]] = {m: {"wsum": 0.0} for m in models}
    metrics = [
        "wall_time",
        "server_time",
        "quality_score_total",
        "composite_score",
        "wall_tokens_per_second",
        "server_tokens_per_second",
        "tokens_per_second",
    ]
    for m in models:
        for k in metrics:
            sums[m][k] = 0.0

    for r in rows:
        m = r.model
        w = float(r.prompt_weight)
        sums[m]["wsum"] += w
        sums[m]["wall_time"] += r.wall_time * w
        sums[m]["server_time"] += r.server_time * w
        sums[m]["quality_score_total"] += r.quality_score_total * w
        sums[m]["composite_score"] += r.composite_score * w
        sums[m]["wall_tokens_per_second"] += r.wall_tokens_per_second * w
        sums[m]["server_tokens_per_second"] += r.server_tokens_per_second * w
        sums[m]["tokens_per_second"] += r.tokens_per_second * w

    out: dict[str, dict[str, float]] = {}
    for m in models:
        ws = max(sums[m]["wsum"], 1e-9)
        out[m] = {k: sums[m][k] / ws for k in sums[m] if k != "wsum"}
    return out


def _aggregate_per_prompt(
    rows: list[BenchmarkResult],
    models: list[str],
) -> dict[str, dict[str, float]]:
    wmap = prompt_weight_by_key(rows)
    out: dict[str, dict[str, float]] = {}
    for m in models:
        ppm = per_prompt_means_for_model(rows, m)
        if not ppm:
            out[m] = {
                "wall_time": 0.0,
                "server_time": 0.0,
                "quality_score_total": 0.0,
                "composite_score": 0.0,
                "wall_tokens_per_second": 0.0,
                "server_tokens_per_second": 0.0,
                "tokens_per_second": 0.0,
            }
            continue
        keys = sorted(ppm.keys(), key=lambda k: (k[1], k[0]))
        ws = [wmap.get(k, 1.0) for k in keys]
        composites = [ppm[k]["composite"] for k in keys]
        qualities = [ppm[k]["quality"] for k in keys]
        walls = [ppm[k]["wall_time"] for k in keys]
        servers = [ppm[k]["server_time"] for k in keys]
        wtps = [ppm[k]["wall_tokens_per_second"] for k in keys]
        stps = [ppm[k]["server_tokens_per_second"] for k in keys]
        out[m] = {
            "composite_score": weighted_mean(composites, ws),
            "quality_score_total": weighted_mean(qualities, ws),
            "wall_time": weighted_mean(walls, ws),
            "server_time": weighted_mean(servers, ws),
            "wall_tokens_per_second": weighted_mean(wtps, ws),
            "server_tokens_per_second": weighted_mean(stps, ws),
            "tokens_per_second": weighted_mean(stps, ws),
        }
    return out


def _mean_list(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def per_prompt_composite_matrix(
    results: list[BenchmarkResult],
    *,
    category: str | None = None,
) -> dict[tuple[str, str], dict[str, float]]:
    """(prompt_name, category) -> model -> mean composite (for winners / pairwise per-prompt)."""
    from collections import defaultdict

    acc: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in results:
        if category is not None and r.prompt_category != category:
            continue
        key = prompt_key(r)
        acc[key][r.model].append(r.composite_score)
    out: dict[tuple[str, str], dict[str, float]] = {}
    for key, by_model in acc.items():
        out[key] = {m: _mean_list(vs) for m, vs in by_model.items()}
    return out


def prompt_level_composite_series(
    results: list[BenchmarkResult],
    model: str,
) -> list[float]:
    """Mean composite per prompt for one model (order stable by sorted prompt keys)."""
    vals, _w = prompt_level_composite_series_and_weights(results, model)
    return vals


def prompt_level_composite_series_and_weights(
    results: list[BenchmarkResult],
    model: str,
) -> tuple[list[float], list[float]]:
    """Parallel composite means and prompt weights (same key order) for bootstrap / CIs."""
    ppm = per_prompt_means_for_model(results, model)
    wmap = prompt_weight_by_key(results)
    keys = sorted(ppm.keys(), key=lambda k: (k[1], k[0]))
    return [ppm[k]["composite"] for k in keys], [wmap.get(k, 1.0) for k in keys]


def model_category_composite_means(
    results: list[BenchmarkResult],
    model: str,
    mode: AggregationMode,
) -> dict[str, float]:
    """Category -> mean composite for one model (used for ``recommended_for``)."""
    cats = sorted({r.prompt_category for r in results if r.model == model})
    out: dict[str, float] = {}
    for cat in cats:
        subset = [r for r in results if r.model == model and r.prompt_category == cat]
        if mode == AggregationMode.per_row:
            scores = [r.composite_score for r in subset]
            ws = [float(r.prompt_weight) for r in subset]
            out[cat] = round(weighted_mean(scores, ws), 4) if scores else 0.0
        else:
            ppm = per_prompt_means_for_model(subset, model)
            wmap = prompt_weight_by_key(subset)
            keys = sorted(ppm.keys(), key=lambda k: (k[1], k[0]))
            comps = [ppm[k]["composite"] for k in keys]
            ws = [wmap.get(k, 1.0) for k in keys]
            out[cat] = round(weighted_mean(comps, ws), 4) if comps else 0.0
    return out
