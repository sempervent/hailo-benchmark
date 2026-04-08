from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

MetricDirection = Literal["higher", "lower"]


@dataclass(frozen=True)
class TiePolicy:
    """Thresholds for declaring ties and meaningful margins (same units as each metric)."""

    epsilon_composite: float = 0.75
    epsilon_quality: float = 0.75
    epsilon_wall_s: float = 0.05
    epsilon_server_s: float = 0.05
    epsilon_tps: float = 0.5


def metric_direction(metric: str) -> MetricDirection:
    if metric in ("wall_time", "server_time"):
        return "lower"
    return "higher"


def compare_values(
    model_a: str,
    model_b: str,
    val_a: float,
    val_b: float,
    *,
    metric: str,
    policy: TiePolicy,
) -> tuple[str | None, str | None, float, bool, bool]:
    """
    Returns (winner, loser, margin, is_tie, margin_is_meaningful).

    On tie, winner and loser are None. Margin is always non-negative advantage magnitude
    in the natural direction (higher better: winner - loser; lower better: loser - winner).
    """
    direction = metric_direction(metric)
    eps = _epsilon_for_metric(metric, policy)

    if abs(val_a - val_b) <= eps:
        return None, None, abs(val_a - val_b), True, False

    if direction == "higher":
        if val_a > val_b:
            margin = val_a - val_b
            return model_a, model_b, margin, False, margin > eps
        margin = val_b - val_a
        return model_b, model_a, margin, False, margin > eps

    # lower is better
    if val_a < val_b:
        margin = val_b - val_a
        return model_a, model_b, margin, False, margin > eps
    margin = val_a - val_b
    return model_b, model_a, margin, False, margin > eps


def _epsilon_for_metric(metric: str, policy: TiePolicy) -> float:
    if metric == "composite_score":
        return policy.epsilon_composite
    if metric == "quality_score_total":
        return policy.epsilon_quality
    if metric == "wall_time":
        return policy.epsilon_wall_s
    if metric == "server_time":
        return policy.epsilon_server_s
    if metric in ("tokens_per_second", "wall_tokens_per_second", "server_tokens_per_second"):
        return policy.epsilon_tps
    return policy.epsilon_composite


def composite_margin_meaningful(margin: float, policy: TiePolicy) -> bool:
    return abs(margin) > policy.epsilon_composite
