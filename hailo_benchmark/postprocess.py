from __future__ import annotations

from itertools import combinations
from pathlib import Path

from hailo_benchmark.aggregation import AggregationMode
from hailo_benchmark.charts import (
    bar_chart,
    grouped_cold_warm_time_chart,
    heatmap_matrix,
    stacked_category_wins_chart,
)
from hailo_benchmark.comparisons import (
    build_all_pairwise,
    pairwise_composite_margin_matrix,
    pairwise_win_matrices,
    save_pairwise_artifacts,
    save_pairwise_win_matrices,
)
from hailo_benchmark.models import BenchmarkResult, ModelSummary
from hailo_benchmark.output_diffs import build_output_diffs_document, save_output_diffs
from hailo_benchmark.prompt_winners import (
    aggregate_win_counts,
    compute_prompt_winners,
    save_prompt_winner_artifacts,
)
from hailo_benchmark.recommendations import (
    build_executive_summary,
    build_task_recommendations,
    save_best_model_by_task,
)
from hailo_benchmark.ties import TiePolicy
from hailo_benchmark.uncertainty import BootstrapConfig
from hailo_benchmark.utils import ensure_dir


def default_model_pairs(summaries: list[ModelSummary], max_pairs: int = 3) -> list[tuple[str, str]]:
    models = [s.model for s in summaries[:6]]
    pairs = list(combinations(models, 2))[:max_pairs]
    return pairs


def write_extended_artifacts(
    output_dir: Path,
    results_for_analysis: list[BenchmarkResult],
    summaries: list[ModelSummary],
    *,
    all_results: list[BenchmarkResult] | None = None,
    max_diff_examples: int = 8,
    max_diff_per_category: int = 2,
    max_diff_model_pairs: int = 3,
    aggregation_mode: AggregationMode = AggregationMode.per_prompt,
    tie_policy: TiePolicy | None = None,
    bootstrap_config: BootstrapConfig | None = None,
) -> None:
    """Compute comparisons, winners, diffs, recommendations, charts; write JSON/CSV."""
    del bootstrap_config
    policy = tie_policy or TiePolicy()
    charts_dir = output_dir / "charts"
    ensure_dir(charts_dir)
    full = all_results if all_results is not None else results_for_analysis

    pairwise = build_all_pairwise(results_for_analysis, mode=aggregation_mode, policy=policy)
    save_pairwise_artifacts(output_dir, pairwise)

    labels_m, mat_margin = pairwise_composite_margin_matrix(
        results_for_analysis,
        mode=aggregation_mode,
    )
    if len(labels_m) >= 2:
        heatmap_matrix(
            labels_m,
            mat_margin,
            f"Pairwise mean composite margin (row − col); aggregation={aggregation_mode.value}",
            charts_dir / "pairwise_composite_margin.png",
            cmap="RdBu_r",
            center=0.0,
        )

    labels_w, mat_eps, mat_strict, mat_mw = pairwise_win_matrices(
        results_for_analysis,
        policy,
    )
    if len(labels_w) >= 2:
        save_pairwise_win_matrices(
            output_dir,
            labels_w,
            mat_eps,
            mat_strict,
            mat_mw,
            policy,
        )
        eps_t = policy.epsilon_composite
        heatmap_matrix(
            labels_w,
            [[float(x) for x in row] for row in mat_eps],
            f"Per-prompt composite wins (ε-tie-aware, ε={eps_t}; row beats col)",
            charts_dir / "pairwise_prompt_wins.png",
            cmap="Blues",
            center=None,
            cell_fmt="{:.2f}",
        )
        heatmap_matrix(
            labels_w,
            [[float(x) for x in row] for row in mat_strict],
            "Per-prompt strict composite wins (raw >; row beats col)",
            charts_dir / "pairwise_prompt_wins_strict.png",
            cmap="Blues",
            center=None,
            cell_fmt="{:.2f}",
        )
        heatmap_matrix(
            labels_w,
            [[float(x) for x in row] for row in mat_mw],
            f"Per-prompt meaningful composite wins (margin > ε={eps_t})",
            charts_dir / "pairwise_prompt_wins_meaningful.png",
            cmap="Blues",
            center=None,
            cell_fmt="{:.2f}",
        )

    winners = compute_prompt_winners(results_for_analysis, policy=policy)
    save_prompt_winner_artifacts(output_dir, winners)

    wc_model, _ = aggregate_win_counts(winners)
    if wc_model:
        bar_chart(
            list(wc_model.keys()),
            [float(wc_model[k]) for k in wc_model],
            "Prompt wins by model (non-tie, weighted)",
            "Weighted mass",
            charts_dir / "prompt_wins_by_model.png",
        )
        stacked_category_wins_chart(
            winners,
            charts_dir / "prompt_wins_stacked_by_category.png",
        )

    pairs = default_model_pairs(summaries, max_pairs=max_diff_model_pairs)
    diff_doc = build_output_diffs_document(
        full,
        model_pairs=pairs,
        max_prompts_total=max_diff_examples,
        max_per_category=max_diff_per_category,
    )
    save_output_diffs(output_dir, diff_doc)

    task_recs = build_task_recommendations(
        results_for_analysis,
        summaries,
        mode=aggregation_mode,
    )
    exec_lines = build_executive_summary(summaries, task_recs, results_for_analysis)
    save_best_model_by_task(output_dir, task_recs, exec_lines)

    grouped_cold_warm_time_chart(full, summaries, charts_dir / "cold_warm_wall_time.png")
