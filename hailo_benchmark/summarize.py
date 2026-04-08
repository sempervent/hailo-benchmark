from __future__ import annotations

import statistics
from typing import Literal

from hailo_benchmark.aggregation import (
    AggregationMode,
    model_category_composite_means,
    per_prompt_means_for_model,
    prompt_level_composite_series_and_weights,
)
from hailo_benchmark.models import BenchmarkResult, ModelSummary
from hailo_benchmark.prompt_weights import prompt_weight_by_key, weighted_mean
from hailo_benchmark.statistics import (
    ci95_weighted_mean,
    mean_median_stdev,
    weighted_stddev_prompts,
)
from hailo_benchmark.ties import TiePolicy
from hailo_benchmark.uncertainty import BootstrapConfig, bootstrap_weighted_mean_ci


def infer_recommended_tasks(category_scores: dict[str, float]) -> list[str]:
    ranked = sorted(category_scores.items(), key=lambda x: x[1], reverse=True)
    return [name for name, _ in ranked[:2]]


def build_uncertainty_provenance_document(
    *,
    mode: AggregationMode,
    bootstrap_config: BootstrapConfig,
    tie_policy: TiePolicy,
    max_n_prompt_units_for_bootstrap: int,
    row_dataset_source: str = "raw",
    raw_sha256: str = "",
    scoring_code_hash: str = "",
    combined_scoring_hash: str = "",
) -> dict:
    """Single-run JSON describing how CIs relate to the reported composite mean."""
    if mode == AggregationMode.per_prompt:
        mean_estimand = (
            "Weighted mean of per-prompt mean composite scores (weights from prompt metadata / "
            "run profile; repeats averaged within prompt first)."
        )
        if not bootstrap_config.enabled:
            boot_note = "Bootstrap inferential CI disabled in configuration."
            boot_applicable = False
        elif max_n_prompt_units_for_bootstrap < bootstrap_config.min_prompts_for_interval:
            boot_note = (
                f"Bootstrap omitted: fewer than min_prompts_for_interval="
                f"{bootstrap_config.min_prompts_for_interval} prompt-level units "
                f"(observed max {max_n_prompt_units_for_bootstrap})."
            )
            boot_applicable = False
        else:
            boot_note = (
                "Percentile bootstrap (95%) over prompt-level mean composites for each model "
                "(weighted-mean estimand resampled by prompt index; same as avg_composite_score "
                "under per_prompt aggregation)."
            )
            boot_applicable = True
        row_pooled = (
            "Normal-approx interval over per-prompt composite units matching the weighted point "
            "estimate; descriptive spread across prompts, not a cluster-aware inferential CI."
        )
    else:
        mean_estimand = (
            "Weighted mean composite over scored rows (each row weighted by its prompt_weight; "
            "repeats for the same prompt share that weight)."
        )
        boot_note = (
            "Inferential bootstrap CI for composite is not reported for per_row aggregation: "
            "the implemented prompt-block bootstrap targets the per_prompt mean-of-prompt-means "
            "estimand only. Row_pooled columns are descriptive spread across dependent rows only."
        )
        boot_applicable = False
        row_pooled = (
            "Normal-approx interval over scored row composites; rows are not independent "
            "(repeats, shared prompts), not a defensible inferential CI for the row mean."
        )

    return {
        "schema_version": "2",
        "aggregation_mode": mode.value,
        "row_dataset_source": row_dataset_source,
        "raw_sha256": raw_sha256,
        "scoring_code_hash": scoring_code_hash,
        "combined_scoring_hash": combined_scoring_hash,
        "reported_composite_mean_estimand": mean_estimand,
        "inferential_bootstrap_ci": {
            "applicable": boot_applicable,
            "method": "prompt_block_bootstrap_of_prompt_mean_composites"
            if boot_applicable
            else None,
            "notes": boot_note,
            "n_resamples": bootstrap_config.n_resamples,
            "random_seed": bootstrap_config.random_seed,
            "min_prompts_for_interval": bootstrap_config.min_prompts_for_interval,
        },
        "row_pooled_ci": {"role": "descriptive_normal_approx", "notes": row_pooled},
        "tie_policy_epsilon_composite": tie_policy.epsilon_composite,
    }


def build_model_summaries(
    results: list[BenchmarkResult],
    *,
    mode: AggregationMode,
    separate_cold_warm: bool,
    latency_basis: str,
    bootstrap_config: BootstrapConfig,
    row_dataset_source: str = "raw",
) -> list[ModelSummary]:
    ds: Literal["raw", "derived"] = "derived" if row_dataset_source == "derived" else "raw"
    grouped: dict[str, list[BenchmarkResult]] = {}
    for result in results:
        grouped.setdefault(result.model, []).append(result)

    summaries: list[ModelSummary] = []
    for model, items in grouped.items():
        cat_scores = model_category_composite_means(results, model, mode)
        prompt_keys = {(r.prompt_name, r.prompt_category) for r in items}
        n_prompts = len(prompt_keys)

        if mode == AggregationMode.per_prompt:
            ppm = per_prompt_means_for_model(items, model)
            wmap = prompt_weight_by_key(results)
            keys = sorted(ppm.keys(), key=lambda k: (k[1], k[0]))
            ws = [wmap.get(k, 1.0) for k in keys]
            composites = [ppm[k]["composite"] for k in keys]
            qualities = [ppm[k]["quality"] for k in keys]
            walls = [ppm[k]["wall_time"] for k in keys]
            servers = [ppm[k]["server_time"] for k in keys]
            wtps = [ppm[k]["wall_tokens_per_second"] for k in keys]
            stps = [ppm[k]["server_tokens_per_second"] for k in keys]
            lat_scores = [ppm[k]["latency_score"] for k in keys]

            avg_c = weighted_mean(composites, ws) if composites else 0.0
            avg_q = weighted_mean(qualities, ws) if qualities else 0.0
            avg_w = weighted_mean(walls, ws) if walls else 0.0
            avg_s = weighted_mean(servers, ws) if servers else 0.0
            avg_wtps = weighted_mean(wtps, ws) if wtps else 0.0
            avg_stps = weighted_mean(stps, ws) if stps else 0.0
            avg_lsc = weighted_mean(lat_scores, ws) if lat_scores else 0.0

            wall_list = walls
            comp_list = composites
            comp_weights = ws
        else:
            rw = [float(x.prompt_weight) for x in items]
            avg_c = weighted_mean([x.composite_score for x in items], rw) if items else 0.0
            avg_q = weighted_mean([x.quality_score_total for x in items], rw) if items else 0.0
            avg_w = weighted_mean([x.wall_time for x in items], rw) if items else 0.0
            avg_s = weighted_mean([x.server_time for x in items], rw) if items else 0.0
            wtps_r = [x.wall_tokens_per_second for x in items]
            stps_r = [x.server_tokens_per_second for x in items]
            avg_wtps = weighted_mean(wtps_r, rw) if items else 0.0
            avg_stps = weighted_mean(stps_r, rw) if items else 0.0
            avg_lsc = weighted_mean([x.latency_score for x in items], rw) if items else 0.0
            wall_list = [x.wall_time for x in items]
            comp_list = [x.composite_score for x in items]
            comp_weights = rw

        med_w = statistics.median(wall_list) if wall_list else 0.0
        if mode == AggregationMode.per_prompt:
            med_s = statistics.median(servers) if servers else 0.0
        else:
            med_s = statistics.median([x.server_time for x in items]) if items else 0.0

        _, _, std_w = mean_median_stdev(wall_list)
        if mode == AggregationMode.per_prompt:
            std_c_val = weighted_stddev_prompts(comp_list, comp_weights)
        else:
            std_c_val = weighted_stddev_prompts(comp_list, comp_weights)
            if std_c_val is None:
                _, _, std_c_val = mean_median_stdev(comp_list)

        row_lo, row_hi = ci95_weighted_mean(comp_list, comp_weights)

        pl_vals, pl_w = prompt_level_composite_series_and_weights(results, model)
        b_lo, b_hi, b_n = bootstrap_weighted_mean_ci(pl_vals, pl_w, bootstrap_config)
        if mode != AggregationMode.per_prompt:
            b_lo, b_hi, b_n = None, None, 0

        if mode == AggregationMode.per_prompt:
            inferential_estimand = (
                "Weighted mean of per-prompt mean composite scores (prompt_weight per prompt)."
            )
            row_scope = (
                "Descriptive normal approx over per-prompt composite means (weighted estimand "
                "when aggregation_mode=per_prompt)."
            )
            if not bootstrap_config.enabled:
                boot_applicable = False
                boot_omit = "Bootstrap disabled in configuration."
            elif len(pl_vals) < bootstrap_config.min_prompts_for_interval:
                boot_applicable = False
                boot_omit = (
                    f"Insufficient prompt-level units for bootstrap "
                    f"(n={len(pl_vals)}, min={bootstrap_config.min_prompts_for_interval})."
                )
            else:
                boot_applicable = b_lo is not None and b_hi is not None
                boot_omit = None if boot_applicable else "Bootstrap returned no interval."
        else:
            inferential_estimand = None
            boot_applicable = False
            boot_omit = (
                "Inferential bootstrap CI is only defined for per_prompt aggregation "
                "(prompt-block resampling for the mean of prompt means)."
            )
            row_scope = (
                "Descriptive normal approx over scored row composites; rows are not independent."
            )

        cold_times = [x.wall_time for x in items if x.is_cold_run]
        warm_times = [x.wall_time for x in items if x.is_warm_run]

        avg_time_cold = median_time_cold = avg_time_warm = median_time_warm = None
        if separate_cold_warm and cold_times:
            avg_time_cold = round(statistics.mean(cold_times), 4)
            median_time_cold = round(statistics.median(cold_times), 4)
        if separate_cold_warm and warm_times:
            avg_time_warm = round(statistics.mean(warm_times), 4)
            median_time_warm = round(statistics.median(warm_times), 4)

        summary = ModelSummary(
            model=model,
            aggregation_mode=mode.value,
            n_prompts=n_prompts,
            avg_wall_time=round(avg_w, 4),
            median_wall_time=round(med_w, 4),
            min_wall_time=round(min(wall_list), 4) if wall_list else 0.0,
            max_wall_time=round(max(wall_list), 4) if wall_list else 0.0,
            avg_server_time=round(avg_s, 4),
            median_server_time=round(med_s, 4),
            avg_wall_tokens_per_second=round(avg_wtps, 4),
            avg_server_tokens_per_second=round(avg_stps, 4),
            avg_tps=round(avg_stps, 2),
            avg_quality=round(avg_q, 4),
            avg_latency_score=round(avg_lsc, 4),
            avg_composite_score=round(avg_c, 4),
            prompt_category_scores={k: round(v, 2) for k, v in cat_scores.items()},
            recommended_for=infer_recommended_tasks(cat_scores),
            avg_time_cold=avg_time_cold,
            median_time_cold=median_time_cold,
            avg_time_warm=avg_time_warm,
            median_time_warm=median_time_warm,
            std_wall_time=round(std_w, 4) if std_w is not None else None,
            std_composite=round(std_c_val, 4) if std_c_val is not None else None,
            row_pooled_ci95_composite_low=round(row_lo, 4) if row_lo is not None else None,
            row_pooled_ci95_composite_high=round(row_hi, 4) if row_hi is not None else None,
            bootstrap_ci95_composite_low=round(b_lo, 4) if b_lo is not None else None,
            bootstrap_ci95_composite_high=round(b_hi, 4) if b_hi is not None else None,
            bootstrap_samples_used=b_n,
            latency_basis=latency_basis,
            inferential_bootstrap_ci_applicable=boot_applicable,
            inferential_bootstrap_ci_estimand=inferential_estimand,
            inferential_bootstrap_ci_omitted_reason=boot_omit,
            row_pooled_ci_scope_note=row_scope,
            row_dataset_source=ds,
        )
        summaries.append(summary)

    summaries.sort(key=lambda x: x.avg_composite_score, reverse=True)
    return summaries
