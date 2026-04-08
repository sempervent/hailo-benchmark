from __future__ import annotations

from hailo_benchmark.aggregation import AggregationMode, aggregate_global_means
from hailo_benchmark.models import BenchmarkResult, PromptCase
from hailo_benchmark.prompt_weights import (
    compute_prompt_signal_diagnostics,
    prompt_weight_digest,
    weighted_mean,
)
from hailo_benchmark.summarize import build_model_summaries
from hailo_benchmark.uncertainty import BootstrapConfig, bootstrap_weighted_mean_ci


def _row(
    *,
    model: str,
    prompt_name: str,
    prompt_category: str = "code",
    composite_score: float = 50.0,
    prompt_weight: float = 1.0,
    quality_score_total: float = 50.0,
    wall_time: float = 1.0,
    server_time: float = 1.0,
    difficulty_band: str = "medium",
    signal_band: str = "medium",
    output_preview: str = "out",
) -> BenchmarkResult:
    return BenchmarkResult.model_validate(
        {
            "model": model,
            "prompt_name": prompt_name,
            "prompt_category": prompt_category,
            "prompt_text": "x",
            "repeat_index": 1,
            "wall_time": wall_time,
            "server_time": server_time,
            "eval_count": 10,
            "tokens_per_second": 10.0,
            "wall_tokens_per_second": 10.0,
            "server_tokens_per_second": 10.0,
            "output_text": "",
            "output_preview": output_preview,
            "quality_scores": {},
            "quality_score_total": quality_score_total,
            "latency_score": 0.5,
            "composite_score": composite_score,
            "is_warmup": False,
            "is_cold_run": True,
            "is_warm_run": False,
            "latency_basis": "wall",
            "prompt_weight": prompt_weight,
            "difficulty_band": difficulty_band,
            "signal_band": signal_band,
        }
    )


def test_prompt_case_effective_weight_grid() -> None:
    easy_low = PromptCase(name="a", prompt="p", difficulty_band="easy", signal_band="low")
    assert easy_low.effective_weight() == 0.5
    hard_high = PromptCase(name="b", prompt="p", difficulty_band="hard", signal_band="high")
    assert hard_high.effective_weight() == 2.0
    explicit = PromptCase(name="c", prompt="p", weight=3.0)
    assert explicit.effective_weight() == 3.0


def test_weighting_changes_model_ranking() -> None:
    """Equal unweighted means swap when a heavy prompt favors the other model."""
    # Two prompts A (low weight) and B (high weight). M1 wins A, M2 wins B.
    a = [
        _row(model="M1", prompt_name="pA", composite_score=100.0, prompt_weight=0.5),
        _row(model="M2", prompt_name="pA", composite_score=0.0, prompt_weight=0.5),
        _row(model="M1", prompt_name="pB", composite_score=0.0, prompt_weight=2.0),
        _row(model="M2", prompt_name="pB", composite_score=100.0, prompt_weight=2.0),
    ]
    # per_prompt weighted: M1 = (100*0.5 + 0*2)/(0.5+2) = 20, M2 = 80
    means = aggregate_global_means(a, AggregationMode.per_prompt)
    assert means["M2"]["composite_score"] > means["M1"]["composite_score"]

    # Flip weights: heavy prompt now favors M1
    b = [
        _row(model="M1", prompt_name="pA", composite_score=100.0, prompt_weight=2.0),
        _row(model="M2", prompt_name="pA", composite_score=0.0, prompt_weight=2.0),
        _row(model="M1", prompt_name="pB", composite_score=100.0, prompt_weight=0.5),
        _row(model="M2", prompt_name="pB", composite_score=0.0, prompt_weight=0.5),
    ]
    means2 = aggregate_global_means(b, AggregationMode.per_prompt)
    assert means2["M1"]["composite_score"] > means2["M2"]["composite_score"]


def test_high_weight_prompt_dominates_aggregate() -> None:
    rows = [
        _row(model="M", prompt_name="light", composite_score=0.0, prompt_weight=0.1),
        _row(model="M", prompt_name="heavy", composite_score=100.0, prompt_weight=10.0),
    ]
    m = aggregate_global_means(rows, AggregationMode.per_prompt)
    expected = weighted_mean([0.0, 100.0], [0.1, 10.0])
    assert abs(m["M"]["composite_score"] - expected) < 1e-6


def test_compute_signal_low_when_outputs_identical() -> None:
    rows = [
        _row(model="A", prompt_name="p", composite_score=50.0, output_preview="same"),
        _row(model="B", prompt_name="p", composite_score=50.0, output_preview="same"),
    ]
    diag = compute_prompt_signal_diagnostics(rows)
    score = diag[("p", "code")]["computed_signal_score"]
    assert score < 0.5


def test_bootstrap_weighted_runs() -> None:
    vals = [10.0, 20.0, 30.0]
    ws = [1.0, 2.0, 3.0]
    cfg = BootstrapConfig(n_resamples=500, random_seed=7, min_prompts_for_interval=2, enabled=True)
    lo, hi, n = bootstrap_weighted_mean_ci(vals, ws, cfg)
    assert n == 500
    assert lo is not None and hi is not None
    assert lo <= weighted_mean(vals, ws) <= hi


def test_summaries_rank_by_weighted_composite() -> None:
    data = [
        _row(model="M1", prompt_name="heavy", composite_score=100.0, prompt_weight=10.0),
        _row(model="M2", prompt_name="heavy", composite_score=0.0, prompt_weight=10.0),
        _row(model="M1", prompt_name="light", composite_score=0.0, prompt_weight=1.0),
        _row(model="M2", prompt_name="light", composite_score=100.0, prompt_weight=1.0),
    ]
    summaries = build_model_summaries(
        data,
        mode=AggregationMode.per_prompt,
        separate_cold_warm=False,
        latency_basis="wall",
        bootstrap_config=BootstrapConfig(enabled=False),
    )
    assert summaries[0].model == "M1"


def test_prompt_weight_digest_ignores_computed_signal() -> None:
    a = [
        {
            "name": "p",
            "category": "c",
            "explicit_weight": None,
            "effective_weight": 1.0,
            "difficulty_band": "medium",
            "signal_band": "medium",
            "computed_signal_score": 0.1,
        }
    ]
    b = [
        {
            "name": "p",
            "category": "c",
            "explicit_weight": None,
            "effective_weight": 1.0,
            "difficulty_band": "medium",
            "signal_band": "medium",
            "computed_signal_score": 0.9,
        }
    ]
    assert prompt_weight_digest(a) == prompt_weight_digest(b)
