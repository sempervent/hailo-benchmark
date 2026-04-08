from __future__ import annotations

import json
from pathlib import Path

from hailo_benchmark.aggregation import AggregationMode, per_prompt_means_for_model
from hailo_benchmark.models import (
    BenchmarkResult,
    ExecutiveSummaryLines,
    ModelSummary,
    TaskRecommendation,
)
from hailo_benchmark.prompt_weights import prompt_weight_by_key, weighted_mean


def task_bucket_for_result(r: BenchmarkResult) -> str:
    return r.prompt_category


def aggregate_task_stats(
    results: list[BenchmarkResult],
    *,
    mode: AggregationMode,
) -> dict[str, dict[str, dict[str, float]]]:
    """task (category) -> model -> task-local aggregates."""
    tasks = sorted({r.prompt_category for r in results})
    out: dict[str, dict[str, dict[str, float]]] = {}
    for task in tasks:
        out[task] = {}
        models = sorted({r.model for r in results if r.prompt_category == task})
        for model in models:
            subset = [r for r in results if r.prompt_category == task and r.model == model]
            if not subset:
                continue
            if mode == AggregationMode.per_row:
                rw = [float(r.prompt_weight) for r in subset]
                out[task][model] = {
                    "avg_composite": weighted_mean(
                        [r.composite_score for r in subset], rw
                    ),
                    "avg_quality": weighted_mean(
                        [r.quality_score_total for r in subset], rw
                    ),
                    "avg_wall_time": weighted_mean([r.wall_time for r in subset], rw),
                    "avg_server_time": weighted_mean([r.server_time for r in subset], rw),
                    "avg_wall_tps": weighted_mean(
                        [r.wall_tokens_per_second for r in subset], rw
                    ),
                    "avg_server_tps": weighted_mean(
                        [r.server_tokens_per_second for r in subset], rw
                    ),
                }
            else:
                ppm = per_prompt_means_for_model(subset, model)
                if not ppm:
                    continue
                wmap = prompt_weight_by_key(subset)
                keys = sorted(ppm.keys(), key=lambda k: (k[1], k[0]))
                ws = [wmap.get(k, 1.0) for k in keys]
                comps = [ppm[k]["composite"] for k in keys]
                quals = [ppm[k]["quality"] for k in keys]
                walls = [ppm[k]["wall_time"] for k in keys]
                servers = [ppm[k]["server_time"] for k in keys]
                wtps = [ppm[k]["wall_tokens_per_second"] for k in keys]
                stps = [ppm[k]["server_tokens_per_second"] for k in keys]
                out[task][model] = {
                    "avg_composite": weighted_mean(comps, ws),
                    "avg_quality": weighted_mean(quals, ws),
                    "avg_wall_time": weighted_mean(walls, ws),
                    "avg_server_time": weighted_mean(servers, ws),
                    "avg_wall_tps": weighted_mean(wtps, ws),
                    "avg_server_tps": weighted_mean(stps, ws),
                }
    return out


def _note_for_task(
    task: str,
    best: str,
    runner: str | None,
    stats: dict[str, dict[str, float]],
) -> str:
    parts: list[str] = []
    b = stats[best]
    if runner and runner in stats:
        r = stats[runner]
        if b["avg_composite"] > r["avg_composite"]:
            parts.append(
                "Highest task-local mean composite "
                f"({b['avg_composite']:.2f} vs {r['avg_composite']:.2f})."
            )
        if b["avg_wall_time"] < r["avg_wall_time"]:
            parts.append(
                "Lower task-local mean wall time than runner-up "
                f"({b['avg_wall_time']:.2f}s vs {r['avg_wall_time']:.2f}s)."
            )
        elif b["avg_wall_time"] > r["avg_wall_time"]:
            parts.append(
                "Higher task-local mean wall time than runner-up "
                f"({b['avg_wall_time']:.2f}s vs {r['avg_wall_time']:.2f}s)."
            )
        if b["avg_server_tps"] > r["avg_server_tps"]:
            parts.append(
                "Higher task-local mean server TPS than runner-up "
                f"({b['avg_server_tps']:.1f} vs {r['avg_server_tps']:.1f})."
            )
        elif b["avg_server_tps"] < r["avg_server_tps"]:
            parts.append(
                "Lower task-local mean server TPS than runner-up "
                f"({b['avg_server_tps']:.1f} vs {r['avg_server_tps']:.1f})."
            )
    else:
        parts.append(f"Highest task-local mean composite ({b['avg_composite']:.2f}).")

    return " ".join(parts) if parts else f"Best task-local mean composite in '{task}'."


def build_task_recommendations(
    results: list[BenchmarkResult],
    summaries: list[ModelSummary],
    *,
    mode: AggregationMode,
) -> list[TaskRecommendation]:
    del summaries
    agg = aggregate_task_stats(results, mode=mode)
    recs: list[TaskRecommendation] = []
    for task in sorted(agg.keys()):
        by_m = agg[task]
        ranked = sorted(by_m.items(), key=lambda x: x[1]["avg_composite"], reverse=True)
        best_m, best_s = ranked[0]
        runner_m = ranked[1][0] if len(ranked) > 1 else None
        note = _note_for_task(task, best_m, runner_m, by_m)
        recs.append(
            TaskRecommendation(
                task=task,
                best_model=best_m,
                runner_up=runner_m,
                avg_composite=round(best_s["avg_composite"], 4),
                avg_quality=round(best_s["avg_quality"], 4),
                avg_wall_time=round(best_s["avg_wall_time"], 4),
                avg_server_time=round(best_s["avg_server_time"], 4),
                avg_wall_tokens_per_second=round(best_s["avg_wall_tps"], 4),
                avg_server_tokens_per_second=round(best_s["avg_server_tps"], 4),
                notes=note,
            )
        )
    return recs


def build_executive_summary(
    summaries: list[ModelSummary],
    task_recs: list[TaskRecommendation],
    results: list[BenchmarkResult],
) -> ExecutiveSummaryLines:
    del results
    if not summaries:
        return ExecutiveSummaryLines(
            deploy_one="No models in summary.",
            best_coding="N/A",
            best_writing="N/A",
            best_balanced="N/A",
            fastest_acceptable="N/A",
        )
    top = summaries[0]
    by_task = {t.task: t for t in task_recs}
    code = by_task.get("code")
    writing = by_task.get("writing")
    fastest = min(summaries, key=lambda s: s.avg_wall_time)
    acceptable = [s for s in summaries if s.avg_composite_score >= top.avg_composite_score * 0.9]
    fast_accept = min(acceptable, key=lambda s: s.avg_wall_time) if acceptable else top

    deploy_one = (
        f"If you only deploy one model, {top.model} leads on summary aggregate composite "
        f"({top.avg_composite_score:.2f}) with mean quality {top.avg_quality:.2f} and "
        f"mean wall time {top.avg_wall_time:.2f}s (aggregation: {top.aggregation_mode})."
    )
    best_coding = (
        f"Best task-local coding bucket: {code.best_model} (composite {code.avg_composite:.2f})."
        if code
        else "No code-category prompts in this run."
    )
    best_writing = (
        f"Best task-local writing bucket: {writing.best_model} "
        f"(composite {writing.avg_composite:.2f})."
        if writing
        else "No writing-category prompts in this run."
    )
    best_balanced = (
        f"Best balanced (overall summary rank): {top.model} "
        f"(composite {top.avg_composite_score:.2f})."
    )
    fastest_accept = (
        f"Fastest among models within ~10% of top composite: {fast_accept.model} "
        f"(mean wall {fast_accept.avg_wall_time:.2f}s); raw fastest wall: {fastest.model} "
        f"({fastest.avg_wall_time:.2f}s)."
    )
    return ExecutiveSummaryLines(
        deploy_one=deploy_one,
        best_coding=best_coding,
        best_writing=best_writing,
        best_balanced=best_balanced,
        fastest_acceptable=fastest_accept,
    )


def save_best_model_by_task(
    output_dir: Path,
    recs: list[TaskRecommendation],
    executive: ExecutiveSummaryLines,
) -> None:
    doc = {
        "tasks": [r.model_dump() for r in recs],
        "executive_summary": executive.model_dump(),
    }
    (output_dir / "best_model_by_task.json").write_text(
        json.dumps(doc, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
