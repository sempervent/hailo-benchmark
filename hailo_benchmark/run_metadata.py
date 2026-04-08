from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from hailo_benchmark.aggregation import AggregationMode
from hailo_benchmark.ties import TiePolicy
from hailo_benchmark.uncertainty import BootstrapConfig

LatencyBasis = Literal["wall", "server"]

CURRENT_RUN_METADATA_SCHEMA_VERSION = "5"


def migrate_run_metadata_dict(data: dict[str, Any]) -> dict[str, Any]:
    """Apply in-place forward migrations so older runs still load and regenerate."""
    out = dict(data)
    ver = str(out.get("schema_version", "1"))
    if ver == "1":
        out.setdefault("package_version", "unknown")
        out.setdefault("git_commit", None)
        out["schema_version"] = "2"
        ver = "2"
    out.setdefault("package_version", "unknown")
    out.setdefault("git_commit", None)
    if ver == "2":
        out.setdefault("prompt_hashes", {})
        out.setdefault("scoring_hash", "")
        out.setdefault("system_prompt_hash", None)
        out["schema_version"] = "3"
        ver = "3"
    out.setdefault("prompt_hashes", {})
    out.setdefault("scoring_hash", "")
    out.setdefault("system_prompt_hash", None)
    if ver == "3":
        out.setdefault("scoring_code_hash", "")
        out.setdefault("raw_sha256", "")
        out.setdefault("scoring_ruleset_id", "")
        out["schema_version"] = "4"
        ver = "4"
    out.setdefault("scoring_code_hash", "")
    out.setdefault("raw_sha256", "")
    out.setdefault("scoring_ruleset_id", "")
    if ver == "4":
        out.setdefault("prompt_weight_profiles", [])
        out.setdefault("prompt_weight_profile_digest", "")
        out["schema_version"] = "5"
    out.setdefault("prompt_weight_profiles", [])
    out.setdefault("prompt_weight_profile_digest", "")
    out.setdefault("validation_weight", 0.0)
    # Legacy single blend: validation_weight meant "correctness share"; shape was implicit (1-vw).
    if "shape_weight" not in out:
        vw = float(out.get("validation_weight", 0.0))
        out["shape_weight"] = round(1.0 - vw, 4)
        out["correctness_weight"] = round(vw, 4)
        out["quality_weight"] = float(out.get("quality_weight", 0.0))
    out.setdefault("shape_weight", 0.4)
    out.setdefault("correctness_weight", 0.4)
    out.setdefault("quality_weight", 0.2)
    return out


class RunMetadata(BaseModel):
    """Serialized benchmark configuration for reproducibility and regenerate parity."""

    schema_version: str = CURRENT_RUN_METADATA_SCHEMA_VERSION
    timestamp: str = ""
    host: str = ""
    models: list[str] = Field(default_factory=list)
    prompt_files: list[str] = Field(default_factory=list)
    system_prompts_file: str | None = None
    repeats: int = 1
    warmup: int = 0
    exclude_warmup_from_scoring: bool = True
    separate_cold_warm: bool = False
    aggregation_mode: AggregationMode = AggregationMode.per_prompt
    latency_basis: LatencyBasis = "wall"
    tie_policy: dict[str, float] = Field(default_factory=dict)
    bootstrap: dict[str, Any] = Field(default_factory=dict)
    report_title: str = ""
    num_predict: int = 128
    temperature: float = 0.2
    scoring_version: str = "1"
    package_version: str = "unknown"
    git_commit: str | None = None
    prompt_hashes: dict[str, str] = Field(default_factory=dict)
    scoring_hash: str = ""
    scoring_code_hash: str = ""
    scoring_ruleset_id: str = ""
    raw_sha256: str = ""
    system_prompt_hash: str | None = None
    shape_weight: float = 0.4
    correctness_weight: float = 0.4
    quality_weight: float = 0.2
    prompt_weight_profiles: list[dict[str, Any]] = Field(default_factory=list)
    prompt_weight_profile_digest: str = ""

    def tie_policy_obj(self) -> TiePolicy:
        d = self.tie_policy or {}
        return TiePolicy(
            epsilon_composite=float(d.get("epsilon_composite", 0.75)),
            epsilon_quality=float(d.get("epsilon_quality", 0.75)),
            epsilon_wall_s=float(d.get("epsilon_wall_s", 0.05)),
            epsilon_server_s=float(d.get("epsilon_server_s", 0.05)),
            epsilon_tps=float(d.get("epsilon_tps", 0.5)),
        )

    def bootstrap_config(self) -> BootstrapConfig:
        d = self.bootstrap or {}
        return BootstrapConfig(
            n_resamples=int(d.get("n_resamples", 2000)),
            random_seed=int(d.get("random_seed", 42)),
            min_prompts_for_interval=int(d.get("min_prompts_for_interval", 3)),
            enabled=bool(d.get("enabled", True)),
        )


def save_run_metadata(path: Path, meta: RunMetadata) -> None:
    path.write_text(
        json.dumps(meta.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def load_run_metadata(path: Path) -> RunMetadata | None:
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    data = migrate_run_metadata_dict(raw)
    if isinstance(data.get("aggregation_mode"), str):
        data["aggregation_mode"] = AggregationMode(data["aggregation_mode"])
    return RunMetadata.model_validate(data)
