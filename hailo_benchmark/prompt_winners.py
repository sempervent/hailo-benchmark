from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from hailo_benchmark.models import BenchmarkResult, PromptWinnerRecord, RankingEntry
from hailo_benchmark.ties import TiePolicy, compare_values


def _agg_per_model_for_prompt(
    results: list[BenchmarkResult],
) -> dict[tuple[str, str], dict[str, dict[str, float]]]:
    acc: dict[tuple[str, str], dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(
            lambda: {
                "composite": [],
                "quality": [],
                "wall_time": [],
                "server_time": [],
            }
        )
    )
    for r in results:
        key = (r.prompt_name, r.prompt_category)
        m = acc[key][r.model]
        m["composite"].append(r.composite_score)
        m["quality"].append(r.quality_score_total)
        m["wall_time"].append(r.wall_time)
        m["server_time"].append(r.server_time)

    out: dict[tuple[str, str], dict[str, dict[str, float]]] = {}
    for key, by_model in acc.items():
        out[key] = {}
        for model, buckets in by_model.items():
            n = len(buckets["composite"])
            out[key][model] = {
                "composite": sum(buckets["composite"]) / n,
                "quality": sum(buckets["quality"]) / n,
                "wall_time": sum(buckets["wall_time"]) / n,
                "server_time": sum(buckets["server_time"]) / n,
            }
    return out


def _sort_key(model_metrics: dict[str, float]) -> tuple[float, float, float]:
    return (
        model_metrics["composite"],
        model_metrics["quality"],
        -model_metrics["wall_time"],
    )


def _first_row_by_prompt(
    results: list[BenchmarkResult],
) -> dict[tuple[str, str], BenchmarkResult]:
    out: dict[tuple[str, str], BenchmarkResult] = {}
    for r in results:
        k = (r.prompt_name, r.prompt_category)
        if k not in out:
            out[k] = r
    return out


def compute_prompt_winners(
    results: list[BenchmarkResult],
    *,
    policy: TiePolicy,
) -> list[PromptWinnerRecord]:
    grouped = _agg_per_model_for_prompt(results)
    row0 = _first_row_by_prompt(results)
    records: list[PromptWinnerRecord] = []
    for (pname, pcat), by_model in sorted(grouped.items()):
        ranked = sorted(
            by_model.items(),
            key=lambda item: _sort_key(
                {
                    "composite": item[1]["composite"],
                    "quality": item[1]["quality"],
                    "wall_time": item[1]["wall_time"],
                }
            ),
            reverse=True,
        )
        winner_name, winner_m = ranked[0]
        runner_name = ranked[1][0] if len(ranked) > 1 else None
        runner_m = ranked[1][1] if len(ranked) > 1 else None

        margin = 0.0
        is_tie = False
        margin_meaningful = False
        if runner_m is not None and runner_name is not None:
            _, _, _margin, is_tie, margin_meaningful = compare_values(
                winner_name,
                runner_name,
                winner_m["composite"],
                runner_m["composite"],
                metric="composite_score",
                policy=policy,
            )
            margin = abs(winner_m["composite"] - runner_m["composite"])
            if not is_tie:
                margin_meaningful = margin > policy.epsilon_composite

        ranking = [RankingEntry(model=m, score=round(v["composite"], 4)) for m, v in ranked]
        meta_r = row0.get((pname, pcat))
        pw = float(meta_r.prompt_weight) if meta_r is not None else 1.0
        db = meta_r.difficulty_band if meta_r is not None else "medium"
        sb = meta_r.signal_band if meta_r is not None else "medium"
        css = meta_r.computed_signal_score if meta_r is not None else None
        records.append(
            PromptWinnerRecord(
                prompt_name=pname,
                category=pcat,
                winner=winner_name,
                runner_up=runner_name,
                winning_score=round(winner_m["composite"], 4),
                margin_over_runner_up=round(margin, 4),
                is_tie=is_tie,
                margin_is_meaningful=margin_meaningful,
                ranking=ranking,
                prompt_weight=pw,
                difficulty_band=db,
                signal_band=sb,
                computed_signal_score=css,
            )
        )
    return records


def aggregate_win_counts(
    winners: list[PromptWinnerRecord],
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    by_model: dict[str, float] = defaultdict(float)
    by_model_cat: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for w in winners:
        if not w.is_tie:
            wt = float(w.prompt_weight)
            by_model[w.winner] += wt
            by_model_cat[w.winner][w.category] += wt
    return dict(by_model), {m: dict(cats) for m, cats in by_model_cat.items()}


def save_prompt_winner_artifacts(
    output_dir: Path,
    winners: list[PromptWinnerRecord],
) -> None:
    wc_model, wc_mc = aggregate_win_counts(winners)
    doc = {
        "prompt_winners": [w.model_dump() for w in winners],
        "win_counts_by_model": wc_model,
        "win_counts_by_model_category": wc_mc,
    }
    (output_dir / "prompt_winners.json").write_text(
        json.dumps(doc, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with (output_dir / "prompt_winners.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "prompt_name",
                "category",
                "winner",
                "runner_up",
                "winning_score",
                "margin_over_runner_up",
                "is_tie",
                "margin_is_meaningful",
                "prompt_weight",
                "difficulty_band",
                "signal_band",
                "computed_signal_score",
                "ranking",
            ]
        )
        for rec in winners:
            w.writerow(
                [
                    rec.prompt_name,
                    rec.category,
                    rec.winner,
                    rec.runner_up or "",
                    rec.winning_score,
                    rec.margin_over_runner_up,
                    rec.is_tie,
                    rec.margin_is_meaningful,
                    rec.prompt_weight,
                    rec.difficulty_band,
                    rec.signal_band,
                    rec.computed_signal_score,
                    ";".join(f"{e.model}:{e.score}" for e in rec.ranking),
                ]
            )
