from __future__ import annotations

import json
from pathlib import Path

import pytest

from hailo_benchmark.analysis import (
    regenerate_benchmark_artifacts,
    rescore_benchmark_results,
)
from hailo_benchmark.models import BenchmarkResult, PromptCase
from hailo_benchmark.run_metadata import RunMetadata, save_run_metadata


def _result(
    model: str,
    prompt_name: str,
    prompt_category: str,
    *,
    quality: float = 1.0,
    composite: float = 5.0,
) -> BenchmarkResult:
    return BenchmarkResult(
        model=model,
        prompt_name=prompt_name,
        prompt_category=prompt_category,
        prompt_text="hello",
        repeat_index=1,
        wall_time=1.0,
        server_time=1.0,
        eval_count=10,
        tokens_per_second=10.0,
        wall_tokens_per_second=10.0,
        server_tokens_per_second=10.0,
        output_text="short",
        output_preview="short",
        quality_scores={"total": quality},
        quality_score_total=quality,
        latency_score=0.5,
        composite_score=composite,
        is_warmup=False,
        is_cold_run=True,
        is_warm_run=False,
    )


def test_rescore_updates_only_matching_rows() -> None:
    prompts = [
        PromptCase(name="p1", category="c", prompt="hello"),
    ]
    rows = [
        _result("m", "p1", "c", quality=1.0, composite=1.0),
        _result("m", "p2", "c", quality=9.0, composite=9.0),
    ]
    out, stats = rescore_benchmark_results(rows, prompts, "wall")
    assert stats["total_rows"] == 2
    assert stats["rescored_rows"] == 1
    assert stats["skipped_rows"] == 1
    assert stats["skipped_reason_counts"].get("no_matching_prompt") == 1
    assert out[1] is rows[1]
    assert out[0] is not rows[0]


def test_strict_repro_rejects_metadata_overrides() -> None:
    with pytest.raises(SystemExit, match="strict-repro"):
        regenerate_benchmark_artifacts(
            Path("/tmp/should-not-be-read"),
            strict_repro=True,
            exclude_warmup_from_scoring=False,
        )


def test_regenerate_default_leaves_raw_bytes_unchanged(tmp_path: Path) -> None:
    row = {
        "model": "m1",
        "prompt_name": "p1",
        "prompt_category": "g",
        "prompt_text": "t",
        "repeat_index": 1,
        "wall_time": 1.0,
        "server_time": 1.0,
        "eval_count": 10,
        "tokens_per_second": 10.0,
        "wall_tokens_per_second": 10.0,
        "server_tokens_per_second": 10.0,
        "output_text": "x",
        "output_preview": "x",
        "quality_scores": {},
        "quality_score_total": 1.0,
        "latency_score": 0.1,
        "composite_score": 2.0,
        "is_warmup": False,
        "is_cold_run": True,
        "is_warm_run": False,
        "latency_basis": "wall",
    }
    raw_line = json.dumps(row) + "\n"
    raw_path = tmp_path / "raw_results.jsonl"
    raw_path.write_text(raw_line)
    before = raw_path.read_bytes()

    meta = RunMetadata(
        timestamp="test",
        host="h",
        models=["m1"],
        aggregation_mode="per_prompt",
        latency_basis="wall",
        bootstrap={
            "n_resamples": 5,
            "random_seed": 1,
            "min_prompts_for_interval": 3,
            "enabled": False,
        },
        tie_policy={
            "epsilon_composite": 0.75,
            "epsilon_quality": 0.75,
            "epsilon_wall_s": 0.05,
            "epsilon_server_s": 0.05,
            "epsilon_tps": 0.5,
        },
        prompt_hashes={},
        scoring_hash="",
    )
    save_run_metadata(tmp_path / "run_metadata.json", meta)

    regenerate_benchmark_artifacts(tmp_path, write_raw_on_regenerate=False)

    assert raw_path.read_bytes() == before
    assert (tmp_path / "derived_results.jsonl").is_file()


def test_load_run_dataset_prefers_derived(tmp_path: Path) -> None:
    from hailo_benchmark.utils import load_run_dataset_jsonl

    raw_path = tmp_path / "raw_results.jsonl"
    raw_path.write_text('{"model":"m","prompt_name":"p","prompt_category":"g","prompt_text":"x","repeat_index":1,"wall_time":1,"server_time":1,"eval_count":1,"tokens_per_second":1,"wall_tokens_per_second":1,"server_tokens_per_second":1,"output_text":"","output_preview":"","quality_scores":{},"quality_score_total":0,"latency_score":0,"composite_score":1,"is_warmup":false,"is_cold_run":true,"is_warm_run":false}\n')
    (tmp_path / "derived_results.jsonl").write_text(
        raw_path.read_text().replace('"composite_score":1', '"composite_score":99')
    )
    rows = load_run_dataset_jsonl(tmp_path)
    assert rows[0].composite_score == 99.0
