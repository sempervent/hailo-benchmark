from __future__ import annotations

import random
from dataclasses import dataclass

from hailo_benchmark.prompt_weights import weighted_mean


@dataclass(frozen=True)
class BootstrapConfig:
    """Bootstrap over prompt-level means (one aggregate per prompt)."""

    n_resamples: int = 2000
    random_seed: int = 42
    min_prompts_for_interval: int = 3
    enabled: bool = True


def bootstrap_mean_ci(
    prompt_means: list[float],
    config: BootstrapConfig,
) -> tuple[float | None, float | None, int]:
    """
    Percentile bootstrap 95% CI for the mean of prompt-level composite scores.

    Returns (low, high, samples_used). None, None if disabled or too few prompts.
    """
    if not config.enabled or len(prompt_means) < config.min_prompts_for_interval:
        return None, None, 0

    rng = random.Random(config.random_seed)
    n = len(prompt_means)
    means: list[float] = []
    for _ in range(config.n_resamples):
        sample = [prompt_means[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / len(sample))
    means.sort()
    lo_i = int(0.025 * (len(means) - 1))
    hi_i = int(0.975 * (len(means) - 1))
    return means[lo_i], means[hi_i], config.n_resamples


def bootstrap_weighted_mean_ci(
    values: list[float],
    weights: list[float],
    config: BootstrapConfig,
) -> tuple[float | None, float | None, int]:
    """
    Percentile bootstrap (95%) for the weighted mean estimand Σ w_i x_i / Σ w_i.

    Each resample draws n prompt indices with replacement (uniform over prompts),
    then recomputes the weighted mean using the corresponding (x_i, w_i) pairs
    (duplicated prompts contribute duplicated weights).
    """
    if not config.enabled or len(values) < config.min_prompts_for_interval:
        return None, None, 0
    if len(values) != len(weights) or not values:
        return None, None, 0

    rng = random.Random(config.random_seed)
    n = len(values)
    means: list[float] = []
    for _ in range(config.n_resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        vs = [values[i] for i in idxs]
        ws = [weights[i] for i in idxs]
        means.append(weighted_mean(vs, ws))
    means.sort()
    lo_i = int(0.025 * (len(means) - 1))
    hi_i = int(0.975 * (len(means) - 1))
    return means[lo_i], means[hi_i], config.n_resamples
