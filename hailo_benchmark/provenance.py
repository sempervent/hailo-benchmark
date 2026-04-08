from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from hailo_benchmark.ties import TiePolicy
from hailo_benchmark.uncertainty import BootstrapConfig


def package_version_str() -> str:
    try:
        from importlib.metadata import PackageNotFoundError, version

        return version("hailo-benchmark")
    except (PackageNotFoundError, OSError, ValueError):
        return "unknown"


def optional_git_commit(*, cwd: Path | None = None) -> str | None:
    """Best-effort short git SHA; never raises; returns None if git is unavailable."""
    try:
        root = cwd if cwd is not None else Path(__file__).resolve().parents[1]
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if out.returncode != 0:
            return None
        s = (out.stdout or "").strip()
        return s or None
    except (OSError, subprocess.SubprocessError):
        return None


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    return sha256_bytes(path.read_bytes())


def resolve_prompt_path(rel: str, *, cwd: Path, extra_roots: list[Path]) -> Path | None:
    p = Path(rel)
    if p.is_file():
        return p.resolve()
    for base in [cwd.resolve(), *extra_roots]:
        cand = (base / rel).resolve()
        if cand.is_file():
            return cand
    return None


def compute_prompt_file_hashes(
    prompt_files: list[str],
    *,
    cwd: Path,
    extra_roots: list[Path] | None = None,
) -> dict[str, str]:
    """Map each prompt file path string (as recorded) to sha256 of file contents."""
    roots = [r.resolve() for r in (extra_roots or [])]
    out: dict[str, str] = {}
    for rel in sorted(set(prompt_files)):
        resolved = resolve_prompt_path(rel, cwd=cwd, extra_roots=roots)
        if resolved is None:
            continue
        h = hash_file_sha256(resolved)
        if h is not None:
            out[rel] = h
    return out


def scoring_module_path() -> Path:
    return Path(__file__).resolve().parent / "scoring.py"


def hash_scoring_module() -> str:
    """SHA-256 of scoring.py source (empty string if file missing)."""
    p = scoring_module_path()
    h = hash_file_sha256(p)
    return h or ""


def combined_scoring_hash(
    config_fingerprint: str,
    code_hash: str,
    ruleset_id: str,
) -> str:
    """Single fingerprint binding config, implementation, and optional ruleset label."""
    blob = json.dumps(
        {
            "code": code_hash,
            "config": config_fingerprint,
            "ruleset_id": ruleset_id,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return sha256_bytes(blob.encode())


def short_hash(hex_digest: str, *, n: int = 10) -> str:
    if not hex_digest:
        return "—"
    return hex_digest[:n]


def scoring_config_fingerprint(
    *,
    tie_policy: TiePolicy,
    bootstrap_config: BootstrapConfig,
    scoring_version: str,
    num_predict: int,
    temperature: float,
    shape_weight: float = 0.0,
    correctness_weight: float = 0.0,
    quality_weight: float = 0.0,
    prompt_weight_profile_digest: str = "",
) -> str:
    """Stable hash of parameters that affect scoring and composite (excluding prompt text)."""
    payload: dict[str, Any] = {
        "bootstrap": {
            "enabled": bootstrap_config.enabled,
            "min_prompts_for_interval": bootstrap_config.min_prompts_for_interval,
            "n_resamples": bootstrap_config.n_resamples,
            "random_seed": bootstrap_config.random_seed,
        },
        "num_predict": num_predict,
        "scoring_version": scoring_version,
        "temperature": temperature,
        "tie_policy": {
            "epsilon_composite": tie_policy.epsilon_composite,
            "epsilon_quality": tie_policy.epsilon_quality,
            "epsilon_server_s": tie_policy.epsilon_server_s,
            "epsilon_tps": tie_policy.epsilon_tps,
            "epsilon_wall_s": tie_policy.epsilon_wall_s,
        },
    }
    blend: dict[str, float] = {}
    if abs(float(shape_weight)) > 1e-9:
        blend["shape"] = round(float(shape_weight), 4)
    if abs(float(correctness_weight)) > 1e-9:
        blend["correctness"] = round(float(correctness_weight), 4)
    if abs(float(quality_weight)) > 1e-9:
        blend["quality"] = round(float(quality_weight), 4)
    if blend:
        payload["scoring_blend"] = blend
    pwd = (prompt_weight_profile_digest or "").strip()
    if pwd:
        payload["prompt_weight_profile_digest"] = pwd
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return sha256_bytes(canonical.encode("utf-8"))


def verify_prompt_and_system_provenance(
    *,
    prompt_files: list[str],
    stored_prompt_hashes: dict[str, str],
    stored_system_prompt_hash: str | None,
    system_prompts_file: str | None,
    cwd: Path,
    extra_roots: list[Path],
) -> tuple[list[str], list[str]]:
    """Returns (mismatch_messages, info_messages)."""
    mismatches: list[str] = []
    infos: list[str] = []
    current_prompt = compute_prompt_file_hashes(
        prompt_files, cwd=cwd, extra_roots=extra_roots
    )
    if prompt_files and not stored_prompt_hashes:
        infos.append(
            "Provenance: prompt_file_hashes were not recorded for this run; "
            "cannot verify prompt files."
        )
    elif stored_prompt_hashes:
        for rel, want in sorted(stored_prompt_hashes.items()):
            got = current_prompt.get(rel)
            if got is None:
                mismatches.append(
                    f"Provenance mismatch: prompt file missing or unreadable for hash check: {rel}"
                )
            elif got != want:
                mismatches.append(
                    f"Provenance mismatch: prompt file content changed since original run: {rel}"
                )

    sys_path: Path | None = None
    if system_prompts_file:
        sys_path = resolve_prompt_path(system_prompts_file, cwd=cwd, extra_roots=extra_roots)
    current_sys = hash_file_sha256(sys_path) if sys_path else None
    if system_prompts_file and stored_system_prompt_hash is None:
        infos.append(
            "Provenance: system_prompts_file was set but system_prompts_file_hash was not recorded."
        )
    elif stored_system_prompt_hash and not system_prompts_file:
        mismatches.append(
            "Provenance mismatch: run had a system prompts hash but metadata no longer "
            "references system_prompts_file."
        )
    elif stored_system_prompt_hash and system_prompts_file and current_sys is None:
        mismatches.append(
            "Provenance mismatch: system prompts file missing or unreadable for hash check."
        )
    elif (
        stored_system_prompt_hash
        and system_prompts_file
        and current_sys
        and current_sys != stored_system_prompt_hash
    ):
        mismatches.append(
            "Provenance mismatch: system prompts file content changed since original run."
        )
    return mismatches, infos


def verify_scoring_provenance(
    *,
    stored_scoring_hash: str,
    stored_scoring_code_hash: str,
    stored_ruleset_id: str,
    tie_policy: TiePolicy,
    bootstrap_config: BootstrapConfig,
    scoring_version: str,
    num_predict: int,
    temperature: float,
    shape_weight: float = 0.0,
    correctness_weight: float = 0.0,
    quality_weight: float = 0.0,
    prompt_weight_profile_digest: str = "",
) -> tuple[list[str], list[str]]:
    """Returns (mismatch_messages, info_messages)."""
    mismatches: list[str] = []
    infos: list[str] = []
    config_now = scoring_config_fingerprint(
        tie_policy=tie_policy,
        bootstrap_config=bootstrap_config,
        scoring_version=scoring_version,
        num_predict=num_predict,
        temperature=temperature,
        shape_weight=shape_weight,
        correctness_weight=correctness_weight,
        quality_weight=quality_weight,
        prompt_weight_profile_digest=prompt_weight_profile_digest,
    )
    code_now = hash_scoring_module()
    ruleset = stored_ruleset_id or ""

    if not stored_scoring_code_hash:
        infos.append(
            "Provenance: scoring_code_hash not recorded; scoring.py drift is not verified "
            "for this run."
        )
        if not stored_scoring_hash:
            infos.append("Provenance: scoring_hash not recorded; cannot verify scoring settings.")
        elif config_now != stored_scoring_hash:
            mismatches.append(
                "Provenance mismatch: scoring configuration changed since original run "
                "(tie_policy, bootstrap, num_predict, temperature, scoring_version, or "
            "scoring blend weights, or prompt weight profile digest)."
            )
        return mismatches, infos

    if code_now != stored_scoring_code_hash:
        mismatches.append(
            "Scoring logic changed since benchmark run (hailo_benchmark/scoring.py hash mismatch)."
        )

    combined_now = combined_scoring_hash(config_now, code_now, ruleset)
    if combined_now != stored_scoring_hash and not mismatches:
        mismatches.append(
            "Provenance mismatch: aggregate scoring fingerprint does not match "
            "(config, code, or ruleset_id)."
        )
    elif combined_now != stored_scoring_hash:
        pass
    return mismatches, infos


def verify_raw_dataset_integrity(
    raw_path: Path,
    stored_raw_sha256: str,
) -> tuple[list[str], list[str]]:
    """Returns (mismatch_messages, info_messages)."""
    mismatches: list[str] = []
    infos: list[str] = []
    if not stored_raw_sha256:
        infos.append(
            "Provenance: raw_sha256 not recorded; raw_results.jsonl integrity not verified."
        )
        return mismatches, infos
    if not raw_path.is_file():
        mismatches.append("Raw dataset integrity mismatch: raw_results.jsonl is missing.")
        return mismatches, infos
    current = hash_file_sha256(raw_path)
    if not current:
        mismatches.append("Raw dataset integrity mismatch: could not read raw_results.jsonl.")
    elif current != stored_raw_sha256:
        mismatches.append(
            "Raw dataset integrity mismatch: raw_results.jsonl content does not match "
            "stored raw_sha256."
        )
    return mismatches, infos


def verify_provenance_against_current(
    *,
    prompt_files: list[str],
    stored_prompt_hashes: dict[str, str],
    stored_scoring_hash: str,
    stored_system_prompt_hash: str | None = None,
    tie_policy: TiePolicy,
    bootstrap_config: BootstrapConfig,
    scoring_version: str,
    num_predict: int,
    temperature: float,
    system_prompts_file: str | None,
    cwd: Path,
    extra_roots: list[Path],
    stored_scoring_code_hash: str = "",
    stored_ruleset_id: str = "",
    raw_path: Path | None = None,
    stored_raw_sha256: str = "",
    shape_weight: float = 0.0,
    correctness_weight: float = 0.0,
    quality_weight: float = 0.0,
    prompt_weight_profile_digest: str = "",
) -> list[str]:
    """
    Flat list of all provenance messages (backward compatible for logging).
    Prefer audit_benchmark_provenance for structured mismatch vs info.
    """
    m1, i1 = verify_prompt_and_system_provenance(
        prompt_files=prompt_files,
        stored_prompt_hashes=stored_prompt_hashes,
        stored_system_prompt_hash=stored_system_prompt_hash,
        system_prompts_file=system_prompts_file,
        cwd=cwd,
        extra_roots=extra_roots,
    )
    m2, i2 = verify_scoring_provenance(
        stored_scoring_hash=stored_scoring_hash,
        stored_scoring_code_hash=stored_scoring_code_hash,
        stored_ruleset_id=stored_ruleset_id,
        tie_policy=tie_policy,
        bootstrap_config=bootstrap_config,
        scoring_version=scoring_version,
        num_predict=num_predict,
        temperature=temperature,
        shape_weight=shape_weight,
        correctness_weight=correctness_weight,
        quality_weight=quality_weight,
        prompt_weight_profile_digest=prompt_weight_profile_digest,
    )
    m3: list[str] = []
    i3: list[str] = []
    if raw_path is not None:
        m3, i3 = verify_raw_dataset_integrity(raw_path, stored_raw_sha256)
    return m1 + m2 + m3 + i1 + i2 + i3


def audit_benchmark_provenance(
    *,
    output_dir: Path,
    meta: Any,
    cwd: Path,
) -> tuple[list[str], list[str]]:
    """
    Structured audit: (mismatches, infos). Mismatches should fail --require-clean-provenance.
    """
    if meta is None:
        return (
            [],
            ["Provenance: no run_metadata.json; audit skipped for structured checks."],
        )
    roots = [output_dir.resolve(), output_dir.parent.resolve()]
    mp, ip = verify_prompt_and_system_provenance(
        prompt_files=list(meta.prompt_files),
        stored_prompt_hashes=dict(meta.prompt_hashes),
        stored_system_prompt_hash=meta.system_prompt_hash,
        system_prompts_file=meta.system_prompts_file,
        cwd=cwd,
        extra_roots=roots,
    )
    ms, is_ = verify_scoring_provenance(
        stored_scoring_hash=meta.scoring_hash,
        stored_scoring_code_hash=meta.scoring_code_hash,
        stored_ruleset_id=meta.scoring_ruleset_id,
        tie_policy=meta.tie_policy_obj(),
        bootstrap_config=meta.bootstrap_config(),
        scoring_version=meta.scoring_version,
        num_predict=meta.num_predict,
        temperature=meta.temperature,
        shape_weight=meta.shape_weight,
        correctness_weight=meta.correctness_weight,
        quality_weight=meta.quality_weight,
        prompt_weight_profile_digest=getattr(meta, "prompt_weight_profile_digest", "") or "",
    )
    raw_path = output_dir / "raw_results.jsonl"
    mr, ir = verify_raw_dataset_integrity(raw_path, meta.raw_sha256)
    return (mp + ms + mr, ip + is_ + ir)
