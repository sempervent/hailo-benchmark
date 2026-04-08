from __future__ import annotations

from hailo_benchmark.aggregation import AggregationMode
from hailo_benchmark.comparisons import build_pairwise_records, pairwise_win_matrices
from hailo_benchmark.models import BenchmarkResult
from hailo_benchmark.ties import TiePolicy


def _row(
    model: str,
    prompt_name: str,
    prompt_category: str,
    composite: float,
) -> BenchmarkResult:
    return BenchmarkResult(
        model=model,
        prompt_name=prompt_name,
        prompt_category=prompt_category,
        prompt_text="t",
        repeat_index=1,
        wall_time=1.0,
        server_time=1.0,
        eval_count=10,
        tokens_per_second=10.0,
        wall_tokens_per_second=10.0,
        server_tokens_per_second=10.0,
        output_text="o",
        output_preview="o",
        quality_scores={},
        quality_score_total=1.0,
        latency_score=0.5,
        composite_score=composite,
        is_warmup=False,
        is_cold_run=True,
        is_warm_run=False,
    )


def test_epsilon_matrix_matches_pairwise_json_counts() -> None:
    policy = TiePolicy(epsilon_composite=0.5)
    rows = [
        _row("a", "p", "g", 10.0),
        _row("b", "p", "g", 10.4),
    ]
    _, eps, strict, _mw = pairwise_win_matrices(rows, policy)
    assert eps[0][1] == 0 and eps[1][0] == 0
    assert strict[1][0] == 1

    recs = build_pairwise_records(rows, mode=AggregationMode.per_prompt, policy=policy)
    overall = next(r for r in recs if r.scope == "overall")
    assert overall.per_prompt_ties == 1
    assert overall.per_prompt_wins_a == 0
    assert overall.per_prompt_wins_b == 0


def test_non_tie_pairwise_agrees() -> None:
    policy = TiePolicy(epsilon_composite=0.5)
    rows = [
        _row("a", "p", "g", 10.0),
        _row("b", "p", "g", 11.0),
    ]
    _, eps, _, _ = pairwise_win_matrices(rows, policy)
    assert eps[1][0] == 1

    recs = build_pairwise_records(rows, mode=AggregationMode.per_prompt, policy=policy)
    overall = next(r for r in recs if r.scope == "overall")
    assert overall.per_prompt_wins_b == 1
    assert overall.per_prompt_ties == 0
