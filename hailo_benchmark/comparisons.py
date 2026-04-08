from __future__ import annotations

import csv
import json
from itertools import combinations
from pathlib import Path

from hailo_benchmark.aggregation import (
    AggregationMode,
    aggregate_global_means,
    per_prompt_composite_matrix,
)
from hailo_benchmark.models import (
    BenchmarkResult,
    PairwiseComparisonRecord,
    PairwiseMetricCompare,
)
from hailo_benchmark.prompt_weights import prompt_weight_by_key
from hailo_benchmark.ties import TiePolicy, compare_values


def _metric_compare_row(
    model_a: str,
    model_b: str,
    val_a: float,
    val_b: float,
    metric: str,
    policy: TiePolicy,
) -> PairwiseMetricCompare:
    winner, loser, margin, is_tie, margin_is_meaningful = compare_values(
        model_a, model_b, val_a, val_b, metric=metric, policy=policy
    )
    return PairwiseMetricCompare(
        metric=metric,
        winner=winner,
        loser=loser,
        margin=round(margin, 4),
        is_tie=is_tie,
        margin_is_meaningful=margin_is_meaningful,
        model_a_value=round(val_a, 4),
        model_b_value=round(val_b, 4),
    )


def build_pairwise_records(
    results: list[BenchmarkResult],
    *,
    mode: AggregationMode,
    scope_category: str | None = None,
    policy: TiePolicy,
) -> list[PairwiseComparisonRecord]:
    means = aggregate_global_means(results, mode, category=scope_category)
    models = sorted(means.keys())

    per_prompt = per_prompt_composite_matrix(results, category=scope_category)
    wmap = prompt_weight_by_key(results)
    records: list[PairwiseComparisonRecord] = []

    metrics_order = [
        "wall_time",
        "server_time",
        "wall_tokens_per_second",
        "server_tokens_per_second",
        "quality_score_total",
        "composite_score",
    ]

    for a, b in combinations(models, 2):
        va = means[a]
        vb = means[b]
        comps: list[PairwiseMetricCompare] = []
        for metric in metrics_order:
            comps.append(
                _metric_compare_row(a, b, va[metric], vb[metric], metric, policy)
            )

        comp_c = comps[-1]
        cw = comp_c.winner
        c_tie = comp_c.is_tie

        wins_a = wins_b = ties = 0.0
        mw_a = mw_b = 0.0
        for pk, scores in per_prompt.items():
            ca = scores.get(a)
            cb = scores.get(b)
            if ca is None or cb is None:
                continue
            pw = float(wmap.get(pk, 1.0))
            w, _, margin, is_tie, meaningful = compare_values(
                a, b, ca, cb, metric="composite_score", policy=policy
            )
            if is_tie:
                ties += pw
            elif w == a:
                wins_a += pw
                if meaningful:
                    mw_a += pw
            elif w == b:
                wins_b += pw
                if meaningful:
                    mw_b += pw

        records.append(
            PairwiseComparisonRecord(
                model_a=a,
                model_b=b,
                scope="category" if scope_category else "overall",
                category=scope_category,
                comparisons=comps,
                composite_winner=cw,
                composite_is_tie=c_tie,
                per_prompt_wins_a=wins_a,
                per_prompt_wins_b=wins_b,
                per_prompt_ties=ties,
                per_prompt_meaningful_wins_a=mw_a,
                per_prompt_meaningful_wins_b=mw_b,
            )
        )
    return records


def build_all_pairwise(
    results: list[BenchmarkResult],
    *,
    mode: AggregationMode,
    policy: TiePolicy,
) -> list[PairwiseComparisonRecord]:
    all_recs = build_pairwise_records(results, mode=mode, scope_category=None, policy=policy)
    categories = sorted({r.prompt_category for r in results})
    for cat in categories:
        subset = [r for r in results if r.prompt_category == cat]
        if len({r.model for r in subset}) < 2:
            continue
        all_recs.extend(
            build_pairwise_records(subset, mode=mode, scope_category=cat, policy=policy)
        )
    return all_recs


def save_pairwise_artifacts(output_dir: Path, records: list[PairwiseComparisonRecord]) -> None:
    payload = [r.model_dump() for r in records]
    (output_dir / "pairwise_comparisons.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    path_csv = output_dir / "pairwise_comparisons.csv"
    with path_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "model_a",
                "model_b",
                "scope",
                "category",
                "metric",
                "winner",
                "is_tie",
                "margin_is_meaningful",
                "margin",
                "model_a_value",
                "model_b_value",
                "composite_winner",
                "composite_is_tie",
                "per_prompt_wins_a",
                "per_prompt_wins_b",
                "per_prompt_ties",
                "per_prompt_meaningful_wins_a",
                "per_prompt_meaningful_wins_b",
            ]
        )
        for rec in records:
            for c in rec.comparisons:
                w.writerow(
                    [
                        rec.model_a,
                        rec.model_b,
                        rec.scope,
                        rec.category or "",
                        c.metric,
                        c.winner or "",
                        c.is_tie,
                        c.margin_is_meaningful,
                        c.margin,
                        c.model_a_value,
                        c.model_b_value,
                        rec.composite_winner or "",
                        rec.composite_is_tie,
                        rec.per_prompt_wins_a,
                        rec.per_prompt_wins_b,
                        rec.per_prompt_ties,
                        rec.per_prompt_meaningful_wins_a,
                        rec.per_prompt_meaningful_wins_b,
                    ]
                )


def pairwise_composite_margin_matrix(
    results: list[BenchmarkResult],
    *,
    mode: AggregationMode,
) -> tuple[list[str], list[list[float]]]:
    means = aggregate_global_means(results, mode, category=None)
    models = sorted(means.keys())
    n = len(models)
    mat = [[0.0] * n for _ in range(n)]
    for i, mi in enumerate(models):
        for j, mj in enumerate(models):
            mat[i][j] = means[mi]["composite_score"] - means[mj]["composite_score"]
    return models, mat


def pairwise_win_matrices(
    results: list[BenchmarkResult],
    policy: TiePolicy,
) -> tuple[list[str], list[list[float]], list[list[float]], list[list[float]]]:
    """
    Directed weighted mass: cell[i][j] = sum of prompt weights where model i beats model j.

    - ``epsilon``: uses ``compare_values`` / tie epsilon on composite (matches pairwise JSON).
    - ``strict``: raw ``>`` on mean composite (legacy strict wins).
    - ``meaningful``: epsilon-aware wins where the margin is above epsilon (non-tie branch).
    """
    per_prompt = per_prompt_composite_matrix(results, category=None)
    wmap = prompt_weight_by_key(results)
    models = sorted({r.model for r in results})
    n = len(models)
    mat_eps = [[0.0] * n for _ in range(n)]
    mat_strict = [[0.0] * n for _ in range(n)]
    mat_meaningful = [[0.0] * n for _ in range(n)]
    idx = {m: i for i, m in enumerate(models)}
    for pk, scores in per_prompt.items():
        pw = float(wmap.get(pk, 1.0))
        mlist = list(scores.keys())
        for i, mi in enumerate(mlist):
            for mj in mlist[i + 1 :]:
                vi, vj = scores[mi], scores[mj]
                w, _, _margin, is_tie, meaningful = compare_values(
                    mi, mj, vi, vj, metric="composite_score", policy=policy
                )
                if not is_tie:
                    if w == mi:
                        mat_eps[idx[mi]][idx[mj]] += pw
                    elif w == mj:
                        mat_eps[idx[mj]][idx[mi]] += pw
                if vi > vj:
                    mat_strict[idx[mi]][idx[mj]] += pw
                elif vj > vi:
                    mat_strict[idx[mj]][idx[mi]] += pw
                if not is_tie:
                    if meaningful and w == mi:
                        mat_meaningful[idx[mi]][idx[mj]] += pw
                    elif meaningful and w == mj:
                        mat_meaningful[idx[mj]][idx[mi]] += pw
    return models, mat_eps, mat_strict, mat_meaningful


def save_pairwise_win_matrices(
    output_dir: Path,
    models: list[str],
    epsilon_wins: list[list[float]],
    strict_wins: list[list[float]],
    meaningful_wins: list[list[float]],
    policy: TiePolicy,
) -> None:
    payload = {
        "models": models,
        "epsilon_composite": policy.epsilon_composite,
        "epsilon_wins": epsilon_wins,
        "strict_wins": strict_wins,
        "meaningful_wins": meaningful_wins,
        "notes": (
            "epsilon_wins matches pairwise_comparisons.json per_prompt_wins_* weighted sums "
            "(tie-aware). strict_wins uses raw composite ordering only."
        ),
    }
    (output_dir / "pairwise_win_matrices.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
