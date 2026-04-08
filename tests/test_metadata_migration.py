from __future__ import annotations

import json
from pathlib import Path

from hailo_benchmark.provenance import (
    compute_prompt_file_hashes,
    hash_file_sha256,
    scoring_config_fingerprint,
    verify_provenance_against_current,
)
from hailo_benchmark.run_metadata import load_run_metadata, migrate_run_metadata_dict
from hailo_benchmark.ties import TiePolicy
from hailo_benchmark.uncertainty import BootstrapConfig


def test_migrate_v1_to_current_has_integrity_fields() -> None:
    raw = {
        "schema_version": "1",
        "timestamp": "x",
        "host": "h",
        "models": ["a"],
        "prompt_files": [],
        "aggregation_mode": "per_prompt",
        "latency_basis": "wall",
    }
    m = migrate_run_metadata_dict(raw)
    assert m["schema_version"] == "5"
    assert "prompt_hashes" in m
    assert "scoring_hash" in m
    assert "scoring_code_hash" in m
    assert "raw_sha256" in m
    assert "system_prompt_hash" in m


def test_load_run_metadata_roundtrip(tmp_path: Path) -> None:
    p = tmp_path / "run_metadata.json"
    p.write_text(
        json.dumps(
            {
                "schema_version": "1",
                "timestamp": "t",
                "host": "h",
                "models": ["m"],
                "prompt_files": [],
                "repeats": 1,
                "warmup": 0,
                "exclude_warmup_from_scoring": True,
                "separate_cold_warm": False,
                "aggregation_mode": "per_row",
                "latency_basis": "server",
                "tie_policy": {
                    "epsilon_composite": 0.75,
                    "epsilon_quality": 0.75,
                    "epsilon_wall_s": 0.05,
                    "epsilon_server_s": 0.05,
                    "epsilon_tps": 0.5,
                },
                "bootstrap": {
                    "n_resamples": 100,
                    "random_seed": 1,
                    "min_prompts_for_interval": 3,
                    "enabled": True,
                },
                "report_title": "",
                "num_predict": 128,
                "temperature": 0.2,
            }
        )
    )
    meta = load_run_metadata(p)
    assert meta is not None
    assert meta.schema_version == "5"
    assert meta.aggregation_mode.value == "per_row"
    assert meta.latency_basis == "server"


def test_verify_detects_prompt_content_change(tmp_path: Path) -> None:
    f = tmp_path / "prompts.json"
    f.write_text('[{"name":"n","category":"c","prompt":"p"}]')
    rel = "prompts.json"
    h0 = compute_prompt_file_hashes([rel], cwd=tmp_path, extra_roots=[])
    assert rel in h0
    f.write_text('[{"name":"n","category":"c","prompt":"changed"}]')
    tie = TiePolicy()
    boot = BootstrapConfig(enabled=False)
    sh = scoring_config_fingerprint(
        tie_policy=tie,
        bootstrap_config=boot,
        scoring_version="1",
        num_predict=128,
        temperature=0.2,
    )
    warnings = verify_provenance_against_current(
        prompt_files=[rel],
        stored_prompt_hashes=h0,
        stored_scoring_hash=sh,
        stored_system_prompt_hash=None,
        tie_policy=tie,
        bootstrap_config=boot,
        scoring_version="1",
        num_predict=128,
        temperature=0.2,
        system_prompts_file=None,
        cwd=tmp_path,
        extra_roots=[],
    )
    assert any("prompt file content changed" in w for w in warnings)


def test_hash_file_sha256_stable(tmp_path: Path) -> None:
    p = tmp_path / "a.bin"
    p.write_bytes(b"x")
    assert hash_file_sha256(p) == hash_file_sha256(p)
