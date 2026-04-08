"""
Prompt importance: explicit weights, difficulty/signal bands, and computed diagnostics.

All deterministic; no ML. Weights feed weighted means across aggregation paths.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from difflib import SequenceMatcher
from typing import Any, Literal

from hailo_benchmark.models import BenchmarkResult, PromptCase

DifficultyBand = Literal["easy", "medium", "hard"]
SignalBand = Literal["low", "medium", "high"]


def effective_prompt_weight(pc: PromptCase) -> float:
    """Delegate to PromptCase.effective_weight()."""
    return pc.effective_weight()


def weighted_mean(values: list[float], weights: list[float]) -> float:
    if not values or not weights or len(values) != len(weights):
        return 0.0
    sw = sum(weights)
    if sw <= 0:
        return 0.0
    return sum(v * w for v, w in zip(values, weights, strict=True)) / sw


def prompt_weight_by_key(results: list[BenchmarkResult]) -> dict[tuple[str, str], float]:
    """First-seen row per prompt defines weight (same for repeats/models on that prompt)."""
    out: dict[tuple[str, str], float] = {}
    for r in results:
        k = (r.prompt_name, r.prompt_category)
        if k not in out:
            out[k] = float(r.prompt_weight)
    return out


def prompt_weight_digest(profile: list[dict[str, Any]]) -> str:
    """Stable hash for provenance: weight-defining fields only (excludes computed diagnostics)."""
    slim = [
        {
            "name": x.get("name"),
            "category": x.get("category"),
            "explicit_weight": x.get("explicit_weight"),
            "effective_weight": x.get("effective_weight"),
            "difficulty_band": x.get("difficulty_band"),
            "signal_band": x.get("signal_band"),
        }
        for x in profile
    ]
    canon = json.dumps(
        sorted(slim, key=lambda x: (x.get("category", ""), x.get("name", ""))),
        sort_keys=True,
    )
    return hashlib.sha256(canon.encode()).hexdigest()


def compute_prompt_signal_diagnostics(
    results: list[BenchmarkResult],
) -> dict[tuple[str, str], dict[str, Any]]:
    """
    Per-prompt diagnostics: computed_signal_score in [0, 1] (higher = more discriminative).

    Heuristics:
    - Higher variance of mean composite across models → more signal.
    - Very similar outputs across models → less signal.
    - Very fast median wall time → likely trivial (down-weight signal estimate).
    """
    from collections import defaultdict

    by_prompt: dict[tuple[str, str], dict[str, list[Any]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in results:
        k = (r.prompt_name, r.prompt_category)
        by_prompt[k]["model_composite"].append((r.model, r.composite_score))
        by_prompt[k]["wall"].append(r.wall_time)
        by_prompt[k]["preview"].append((r.model, r.output_preview or ""))

    # Global scales for normalization
    all_vars: list[float] = []
    prelims: dict[tuple[str, str], dict[str, float]] = {}
    for key, buckets in by_prompt.items():
        comp_by_m: dict[str, list[float]] = defaultdict(list)
        for m, c in buckets["model_composite"]:
            comp_by_m[m].append(c)
        means = [sum(v) / len(v) for v in comp_by_m.values() if v]
        if len(means) >= 2:
            all_vars.append(statistics.pvariance(means))
        med_w = statistics.median(buckets["wall"]) if buckets["wall"] else 0.0
        previews = buckets["preview"]
        models = sorted({m for m, _ in previews})
        sims: list[float] = []
        for i, mi in enumerate(models):
            for mj in models[i + 1 :]:
                ta = next((p for m, p in previews if m == mi), "")
                tb = next((p for m, p in previews if m == mj), "")
                if ta and tb:
                    sims.append(SequenceMatcher(None, ta, tb).ratio())
        mean_sim = sum(sims) / len(sims) if sims else 0.0
        prelims[key] = {
            "var_means": statistics.pvariance(means) if len(means) >= 2 else 0.0,
            "median_wall": med_w,
            "mean_similarity": mean_sim,
        }

    max_var = max(all_vars) if all_vars else 1.0
    if max_var <= 0:
        max_var = 1.0

    out: dict[tuple[str, str], dict[str, Any]] = {}
    for key, p in prelims.items():
        var_norm = min(1.0, p["var_means"] / max_var)
        sim_penalty = p["mean_similarity"]  # 1 = identical
        trivial = 1.0 if p["median_wall"] < 0.12 else 0.0  # seconds — noisy but simple
        # High score = more signal
        score = 0.45 * var_norm + 0.35 * (1.0 - sim_penalty) + 0.2 * (1.0 - trivial * 0.85)
        score = max(0.0, min(1.0, score))
        out[key] = {
            "computed_signal_score": round(score, 4),
            "cross_model_composite_variance": round(p["var_means"], 6),
            "output_similarity_mean": round(p["mean_similarity"], 4),
            "median_wall_s": round(p["median_wall"], 4),
            "likely_trivial_speed": bool(trivial > 0),
        }
    return out


def build_prompt_weight_profiles(
    prompts: list[PromptCase],
    diagnostics: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Serializable rows for run_metadata + PDF."""
    rows: list[dict[str, Any]] = []
    for pc in sorted(prompts, key=lambda p: (p.category, p.name)):
        k = (pc.name, pc.category)
        diag = diagnostics.get(k, {})
        w_eff = effective_prompt_weight(pc)
        rows.append(
            {
                "name": pc.name,
                "category": pc.category,
                "explicit_weight": pc.weight,
                "effective_weight": round(w_eff, 4),
                "difficulty_band": pc.difficulty_band,
                "signal_band": pc.signal_band,
                "computed_signal_score": diag.get("computed_signal_score"),
                "cross_model_composite_variance": diag.get("cross_model_composite_variance"),
                "output_similarity_mean": diag.get("output_similarity_mean"),
                "median_wall_s": diag.get("median_wall_s"),
                "likely_trivial_speed": diag.get("likely_trivial_speed"),
            }
        )
    return rows


def resolve_prompt_weights_from_sources(
    results: list[BenchmarkResult],
    *,
    prompt_cases: list[PromptCase] | None = None,
    frozen_profiles: list[dict[str, Any]] | None = None,
    prioritize_prompt_files: bool = False,
) -> list[BenchmarkResult]:
    """
    Refresh row-level weights/bands from prompt JSON (after rescore) or frozen metadata profiles.
    If neither applies, rows are returned unchanged (e.g. weights already in JSONL).
    """
    updates_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    if prioritize_prompt_files and prompt_cases:
        for pc in prompt_cases:
            updates_by_key[(pc.name, pc.category)] = {
                "prompt_weight": pc.effective_weight(),
                "difficulty_band": pc.difficulty_band,
                "signal_band": pc.signal_band,
            }
    elif frozen_profiles:
        for row in frozen_profiles:
            k = (str(row["name"]), str(row["category"]))
            updates_by_key[k] = {
                "prompt_weight": float(row.get("effective_weight", 1.0)),
                "difficulty_band": row.get("difficulty_band", "medium"),
                "signal_band": row.get("signal_band", "medium"),
            }
    if not updates_by_key:
        return list(results)
    out: list[BenchmarkResult] = []
    for r in results:
        u = updates_by_key.get((r.prompt_name, r.prompt_category))
        if u:
            out.append(r.model_copy(update=u))
        else:
            out.append(r)
    return out


def propagate_computed_signal_scores(
    all_rows: list[BenchmarkResult],
    *,
    scoring_rows: list[BenchmarkResult],
) -> tuple[list[BenchmarkResult], dict[tuple[str, str], dict[str, Any]]]:
    """
    Compute diagnostics on ``scoring_rows`` only (excludes warmup when provided), then copy
    ``computed_signal_score`` onto every row in ``all_rows`` by prompt key.
    """
    diag = compute_prompt_signal_diagnostics(scoring_rows)
    out: list[BenchmarkResult] = []
    for r in all_rows:
        k = (r.prompt_name, r.prompt_category)
        entry = diag.get(k, {})
        score = entry.get("computed_signal_score")
        out.append(
            r.model_copy(
                update={
                    "computed_signal_score": float(score) if score is not None else None,
                }
            )
        )
    return out, diag


def refresh_profiles_with_diagnostics(
    profiles: list[dict[str, Any]],
    diagnostics: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep frozen weight fields; refresh computed diagnostic columns from a new run."""
    out: list[dict[str, Any]] = []
    for row in sorted(profiles, key=lambda x: (x.get("category", ""), x.get("name", ""))):
        k = (str(row["name"]), str(row["category"]))
        d = diagnostics.get(k, {})
        merged = dict(row)
        merged["computed_signal_score"] = d.get("computed_signal_score")
        merged["cross_model_composite_variance"] = d.get("cross_model_composite_variance")
        merged["output_similarity_mean"] = d.get("output_similarity_mean")
        merged["median_wall_s"] = d.get("median_wall_s")
        merged["likely_trivial_speed"] = d.get("likely_trivial_speed")
        out.append(merged)
    return out


def synthetic_prompt_profiles_from_results(
    results: list[BenchmarkResult],
    diagnostics: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Derive a profile row per scored prompt key when no JSON or stored profiles exist."""
    seen: set[tuple[str, str]] = set()
    rows: list[dict[str, Any]] = []
    for r in results:
        k = (r.prompt_name, r.prompt_category)
        if k in seen:
            continue
        seen.add(k)
        d = diagnostics.get(k, {})
        rows.append(
            {
                "name": r.prompt_name,
                "category": r.prompt_category,
                "explicit_weight": None,
                "effective_weight": round(float(r.prompt_weight), 4),
                "difficulty_band": r.difficulty_band,
                "signal_band": r.signal_band,
                "computed_signal_score": d.get("computed_signal_score"),
                "cross_model_composite_variance": d.get("cross_model_composite_variance"),
                "output_similarity_mean": d.get("output_similarity_mean"),
                "median_wall_s": d.get("median_wall_s"),
                "likely_trivial_speed": d.get("likely_trivial_speed"),
            }
        )
    return sorted(rows, key=lambda x: (x["category"], x["name"]))
