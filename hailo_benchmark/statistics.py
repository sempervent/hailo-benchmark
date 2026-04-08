from __future__ import annotations

import math
import statistics
from collections.abc import Sequence

from hailo_benchmark.prompt_weights import weighted_mean


def mean_median_stdev(values: Sequence[float]) -> tuple[float | None, float | None, float | None]:
    xs = [float(x) for x in values if x is not None]
    if not xs:
        return None, None, None
    mean_v = statistics.mean(xs)
    med = statistics.median(xs)
    if len(xs) < 2:
        return mean_v, med, None
    return mean_v, med, statistics.stdev(xs)


def ci95_mean(values: Sequence[float]) -> tuple[float | None, float | None]:
    """Normal approximation 95% CI for the mean; None if sample too small."""
    xs = [float(x) for x in values if x is not None]
    n = len(xs)
    if n < 2:
        return None, None
    m = statistics.mean(xs)
    s = statistics.stdev(xs)
    half = 1.96 * s / math.sqrt(n)
    return m - half, m + half


def ci95_weighted_mean(
    values: Sequence[float],
    weights: Sequence[float],
) -> tuple[float | None, float | None]:
    """
    Normal-approx 95% CI around the weighted mean of prompt-level units.

    Uses effective sample size n_eff = (sum w)^2 / sum(w^2) for the standard error divisor.
    """
    xs = [float(x) for x in values if x is not None]
    ws = [float(w) for w in weights if w is not None]
    if len(xs) != len(ws) or len(xs) < 2:
        return None, None
    sw = sum(ws)
    if sw <= 0:
        return None, None
    mu = weighted_mean(xs, ws)
    var_between = sum(w * (x - mu) ** 2 for x, w in zip(xs, ws, strict=True)) / sw
    if var_between < 0:
        var_between = 0.0
    denom_sq = sum(w * w for w in ws)
    neff = (sw * sw) / denom_sq if denom_sq > 0 else 0.0
    if neff < 1:
        return None, None
    se = math.sqrt(var_between / max(neff, 1e-9))
    half = 1.96 * se
    return mu - half, mu + half


def weighted_stddev_prompts(values: Sequence[float], weights: Sequence[float]) -> float | None:
    """Population-style weighted spread across prompts (for summary std_composite)."""
    xs = [float(x) for x in values if x is not None]
    ws = [float(w) for w in weights if w is not None]
    if len(xs) != len(ws) or not xs:
        return None
    sw = sum(ws)
    if sw <= 0:
        return None
    mu = weighted_mean(xs, ws)
    var_between = sum(w * (x - mu) ** 2 for x, w in zip(xs, ws, strict=True)) / sw
    if var_between < 0:
        return 0.0
    return math.sqrt(var_between)
