from __future__ import annotations

import json
from pathlib import Path

import pytest

from hailo_benchmark.analysis import (
    duplicate_prompt_key_messages,
    load_prompt_cases_for_rescore,
    regenerate_benchmark_artifacts,
)
from hailo_benchmark.provenance import (
    audit_benchmark_provenance,
    combined_scoring_hash,
    hash_file_sha256,
    hash_scoring_module,
    scoring_config_fingerprint,
    verify_scoring_provenance,
)
from hailo_benchmark.run_metadata import RunMetadata, save_run_metadata
from hailo_benchmark.ties import TiePolicy
from hailo_benchmark.uncertainty import BootstrapConfig


def _minimal_row_jsonl() -> str:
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
    return json.dumps(row) + "\n"


def test_audit_detects_raw_tamper(tmp_path: Path) -> None:
    raw_path = tmp_path / "raw_results.jsonl"
    raw_path.write_text(_minimal_row_jsonl())
    raw_sha = hash_file_sha256(raw_path) or ""
    tie = TiePolicy()
    boot = BootstrapConfig(enabled=False)
    cfg = scoring_config_fingerprint(
        tie_policy=tie,
        bootstrap_config=boot,
        scoring_version="1",
        num_predict=128,
        temperature=0.2,
    )
    code = hash_scoring_module()
    comb = combined_scoring_hash(cfg, code, "")
    meta = RunMetadata(
        timestamp="t",
        host="h",
        models=["m1"],
        aggregation_mode="per_prompt",
        latency_basis="wall",
        bootstrap={
            "n_resamples": boot.n_resamples,
            "random_seed": boot.random_seed,
            "min_prompts_for_interval": boot.min_prompts_for_interval,
            "enabled": boot.enabled,
        },
        tie_policy={
            "epsilon_composite": 0.75,
            "epsilon_quality": 0.75,
            "epsilon_wall_s": 0.05,
            "epsilon_server_s": 0.05,
            "epsilon_tps": 0.5,
        },
        prompt_hashes={},
        scoring_hash=comb,
        scoring_code_hash=code,
        raw_sha256=raw_sha,
        shape_weight=0.0,
        correctness_weight=0.0,
        quality_weight=0.0,
    )
    save_run_metadata(tmp_path / "run_metadata.json", meta)
    raw_path.write_text(
        _minimal_row_jsonl().replace('"composite_score": 2.0', '"composite_score": 2.01')
    )
    mm, _ii = audit_benchmark_provenance(output_dir=tmp_path, meta=meta, cwd=tmp_path)
    assert any("Raw dataset integrity mismatch" in m for m in mm)


def test_require_clean_provenance_exits_on_raw_tamper(tmp_path: Path) -> None:
    raw_path = tmp_path / "raw_results.jsonl"
    raw_path.write_text(_minimal_row_jsonl())
    raw_sha = hash_file_sha256(raw_path) or ""
    tie = TiePolicy()
    boot = BootstrapConfig(enabled=False)
    cfg = scoring_config_fingerprint(
        tie_policy=tie,
        bootstrap_config=boot,
        scoring_version="1",
        num_predict=128,
        temperature=0.2,
    )
    code = hash_scoring_module()
    comb = combined_scoring_hash(cfg, code, "")
    meta = RunMetadata(
        timestamp="t",
        host="h",
        models=["m1"],
        aggregation_mode="per_prompt",
        latency_basis="wall",
        bootstrap={
            "n_resamples": boot.n_resamples,
            "random_seed": boot.random_seed,
            "min_prompts_for_interval": boot.min_prompts_for_interval,
            "enabled": boot.enabled,
        },
        tie_policy={
            "epsilon_composite": 0.75,
            "epsilon_quality": 0.75,
            "epsilon_wall_s": 0.05,
            "epsilon_server_s": 0.05,
            "epsilon_tps": 0.5,
        },
        prompt_hashes={},
        scoring_hash=comb,
        scoring_code_hash=code,
        raw_sha256=raw_sha,
        shape_weight=0.0,
        correctness_weight=0.0,
        quality_weight=0.0,
    )
    save_run_metadata(tmp_path / "run_metadata.json", meta)
    raw_path.write_text(
        _minimal_row_jsonl().replace('"composite_score": 2.0', '"composite_score": 3.0')
    )
    with pytest.raises(SystemExit):
        regenerate_benchmark_artifacts(tmp_path, require_clean_provenance=True)


def test_verify_scoring_detects_code_hash_mismatch() -> None:
    tie = TiePolicy()
    boot = BootstrapConfig(enabled=False)
    cfg = scoring_config_fingerprint(
        tie_policy=tie,
        bootstrap_config=boot,
        scoring_version="1",
        num_predict=128,
        temperature=0.2,
    )
    code = hash_scoring_module()
    comb = combined_scoring_hash(cfg, code, "")
    mm, _ii = verify_scoring_provenance(
        stored_scoring_hash=comb,
        stored_scoring_code_hash="0" * 64,
        stored_ruleset_id="",
        tie_policy=tie,
        bootstrap_config=boot,
        scoring_version="1",
        num_predict=128,
        temperature=0.2,
    )
    assert any("Scoring logic changed" in m for m in mm)


def test_strict_prompts_rescore_fails_on_duplicates(tmp_path: Path) -> None:
    dup_file = tmp_path / "d.json"
    dup_file.write_text(
        '[{"name":"x","category":"g","prompt":"a"},{"name":"x","category":"g","prompt":"b"}]'
    )
    with pytest.raises(SystemExit, match="strict-prompts"):
        load_prompt_cases_for_rescore(
            [str(dup_file)],
            cwd=tmp_path,
            output_dir=tmp_path,
            strict_prompts=True,
        )


def test_duplicate_prompt_key_messages_non_strict() -> None:
    from hailo_benchmark.models import PromptCase

    cases = [
        PromptCase(name="a", category="g", prompt="1"),
        PromptCase(name="a", category="g", prompt="2"),
    ]
    assert duplicate_prompt_key_messages(cases)
