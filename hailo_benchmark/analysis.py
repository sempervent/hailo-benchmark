from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from hailo_benchmark.aggregation import AggregationMode
from hailo_benchmark.charts import (
    bar_chart,
    grouped_wall_server_time_chart,
    scatter_latency_vs_quality,
)
from hailo_benchmark.client import chat, get_models, pull_model
from hailo_benchmark.models import BenchmarkResult, ModelSummary, PromptCase
from hailo_benchmark.postprocess import write_extended_artifacts
from hailo_benchmark.prompt_templates import load_system_prompts_config, resolve_system_prompt
from hailo_benchmark.prompt_weights import (
    build_prompt_weight_profiles,
    prompt_weight_digest,
    propagate_computed_signal_scores,
    refresh_profiles_with_diagnostics,
    resolve_prompt_weights_from_sources,
    synthetic_prompt_profiles_from_results,
)
from hailo_benchmark.provenance import (
    audit_benchmark_provenance,
    combined_scoring_hash,
    compute_prompt_file_hashes,
    hash_file_sha256,
    hash_scoring_module,
    optional_git_commit,
    package_version_str,
    scoring_config_fingerprint,
)
from hailo_benchmark.run_metadata import (
    CURRENT_RUN_METADATA_SCHEMA_VERSION,
    LatencyBasis,
    RunMetadata,
    load_run_metadata,
    save_run_metadata,
)
from hailo_benchmark.scoring import (
    composite_score,
    latency_score,
    latency_seconds_for_basis,
    score_output,
)
from hailo_benchmark.summarize import (
    build_model_summaries,
    build_uncertainty_provenance_document,
)
from hailo_benchmark.ties import TiePolicy
from hailo_benchmark.uncertainty import BootstrapConfig
from hailo_benchmark.utils import (
    ensure_dir,
    jsonl_write,
    load_benchmark_results_jsonl,
    load_prompt_file,
    load_prompt_files,
)


def _tokens_per_sec(eval_count: int, denom_s: float) -> float:
    return round((eval_count / denom_s) if denom_s > 0 else 0.0, 4)


def scoring_subset(
    results: list[BenchmarkResult],
    *,
    exclude_warmup_from_scoring: bool,
) -> list[BenchmarkResult]:
    if exclude_warmup_from_scoring:
        return [r for r in results if not r.is_warmup]
    return list(results)


def duplicate_prompt_key_messages(cases: list[PromptCase]) -> list[str]:
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for p in cases:
        counts[(p.name, p.category)] += 1
    dups = [f"{n}/{c} (×{k})" for (n, c), k in counts.items() if k > 1]
    if not dups:
        return []
    return [f"duplicate prompt keys (name/category): {', '.join(dups)}"]


def load_prompt_cases_for_rescore(
    prompt_files: list[str],
    *,
    cwd: Path,
    output_dir: Path,
    strict_prompts: bool = False,
) -> tuple[list[PromptCase], list[str]]:
    """Resolve prompt JSON paths; return (cases, warnings for missing paths)."""
    warnings: list[str] = []
    cases: list[PromptCase] = []
    roots = [cwd.resolve(), output_dir.resolve(), output_dir.parent.resolve()]
    for rel in prompt_files:
        p = Path(rel)
        resolved: Path | None = None
        if p.is_file():
            resolved = p.resolve()
        else:
            for base in roots:
                cand = (base / rel).resolve()
                if cand.is_file():
                    resolved = cand
                    break
        if resolved is None:
            warnings.append(f"prompt file not found for rescore: {rel}")
            continue
        cases.extend(load_prompt_file(resolved))
    dup_msgs = duplicate_prompt_key_messages(cases)
    if strict_prompts and dup_msgs:
        raise SystemExit(f"strict-prompts: {dup_msgs[0]}")
    warnings.extend(dup_msgs)
    return cases, warnings


def rescore_benchmark_results(
    results: list[BenchmarkResult],
    prompts: list[PromptCase],
    basis: LatencyBasis,
    *,
    shape_weight: float = 0.4,
    correctness_weight: float = 0.4,
    quality_weight: float = 0.2,
) -> tuple[list[BenchmarkResult], dict[str, int | dict[str, int]]]:
    """Re-run heuristic scoring on stored outputs; recompute latency/composite for each row."""
    key: dict[tuple[str, str], PromptCase] = {}
    for p in prompts:
        key[(p.name, p.category)] = p
    out: list[BenchmarkResult] = []
    skipped_reasons: dict[str, int] = defaultdict(int)
    rescored_rows = 0
    for r in results:
        pc = key.get((r.prompt_name, r.prompt_category))
        if pc is None:
            skipped_reasons["no_matching_prompt"] += 1
            out.append(r)
            continue
        rescored_rows += 1
        quality_scores = score_output(
            pc.category,
            pc.prompt,
            r.output_text,
            scoring_hints=pc.scoring_hints,
            prompt=pc,
            shape_weight=shape_weight,
            correctness_weight=correctness_weight,
            quality_weight=quality_weight,
        )
        quality_total = float(quality_scores["total"])
        lat_sec = latency_seconds_for_basis(r.wall_time, r.server_time, basis)
        lscore = latency_score(lat_sec)
        cscore = composite_score(quality_total, lat_sec)
        out.append(
            r.model_copy(
                update={
                    "quality_scores": quality_scores,
                    "quality_score_total": quality_total,
                    "latency_score": lscore,
                    "composite_score": cscore,
                    "latency_basis": basis,
                    "prompt_weight": pc.effective_weight(),
                    "difficulty_band": pc.difficulty_band,
                    "signal_band": pc.signal_band,
                }
            )
        )
    total_rows = len(results)
    skipped_rows = total_rows - rescored_rows
    stats: dict[str, int | dict[str, int]] = {
        "total_rows": total_rows,
        "rescored_rows": rescored_rows,
        "skipped_rows": skipped_rows,
        "skipped_reason_counts": dict(skipped_reasons),
    }
    return out, stats


def apply_latency_basis_to_results(
    results: list[BenchmarkResult],
    basis: LatencyBasis,
) -> list[BenchmarkResult]:
    """Recompute latency_score and composite_score from stored quality and times."""
    out: list[BenchmarkResult] = []
    for r in results:
        lat = latency_seconds_for_basis(r.wall_time, r.server_time, basis)
        ls = latency_score(lat)
        cs = composite_score(r.quality_score_total, lat)
        out.append(
            r.model_copy(
                update={
                    "latency_score": ls,
                    "composite_score": cs,
                    "latency_basis": basis,
                }
            )
        )
    return out


def save_results(
    output_dir: Path,
    results: list[BenchmarkResult],
    summaries: list[ModelSummary],
    *,
    aggregation_mode: AggregationMode,
    tie_policy: TiePolicy,
    bootstrap_config: BootstrapConfig,
    persist_mode: Literal["raw", "derived", "raw_overwrite"] = "raw",
    row_dataset_source: str = "raw",
    combined_scoring_for_uncertainty: str = "",
) -> None:
    ensure_dir(output_dir)

    raw_path = output_dir / "raw_results.jsonl"
    derived_path = output_dir / "derived_results.jsonl"
    rows_payload = [r.model_dump() for r in results]

    if persist_mode == "raw":
        derived_path.unlink(missing_ok=True)
        jsonl_write(raw_path, rows_payload)
    elif persist_mode == "derived":
        jsonl_write(derived_path, rows_payload)
    else:
        print(
            "[regenerate] WARNING: --write-raw-on-regenerate is enabled; "
            "overwriting raw_results.jsonl (raw is no longer immutable)."
        )
        jsonl_write(raw_path, rows_payload)

    (output_dir / "summary.json").write_text(
        json.dumps([s.model_dump() for s in summaries], indent=2),
        encoding="utf-8",
    )

    max_units = max((s.n_prompts for s in summaries), default=0)
    raw_h = hash_file_sha256(raw_path) or ""
    code_h = hash_scoring_module()
    unc_doc = build_uncertainty_provenance_document(
        mode=aggregation_mode,
        bootstrap_config=bootstrap_config,
        tie_policy=tie_policy,
        max_n_prompt_units_for_bootstrap=max_units,
        row_dataset_source=row_dataset_source,
        raw_sha256=raw_h,
        scoring_code_hash=code_h,
        combined_scoring_hash=combined_scoring_for_uncertainty,
    )
    (output_dir / "uncertainty_provenance.json").write_text(
        json.dumps(unc_doc, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "model",
                "aggregation_mode",
                "n_prompts",
                "avg_wall_time",
                "avg_server_time",
                "avg_wall_tps",
                "avg_server_tps",
                "avg_quality",
                "avg_composite_score",
                "latency_basis",
                "bootstrap_ci95_composite_low",
                "bootstrap_ci95_composite_high",
                "bootstrap_samples_used",
                "row_pooled_ci95_composite_low",
                "row_pooled_ci95_composite_high",
                "recommended_for",
                "row_dataset_source",
            ]
        )
        for s in summaries:
            writer.writerow(
                [
                    s.model,
                    s.aggregation_mode,
                    s.n_prompts,
                    s.avg_wall_time,
                    s.avg_server_time,
                    s.avg_wall_tokens_per_second,
                    s.avg_server_tokens_per_second,
                    s.avg_quality,
                    s.avg_composite_score,
                    s.latency_basis,
                    s.bootstrap_ci95_composite_low,
                    s.bootstrap_ci95_composite_high,
                    s.bootstrap_samples_used,
                    s.row_pooled_ci95_composite_low,
                    s.row_pooled_ci95_composite_high,
                    ";".join(s.recommended_for),
                    s.row_dataset_source,
                ]
            )

    summary_md = ["# Benchmark Summary", ""]
    for idx, s in enumerate(summaries, start=1):
        summary_md.extend(
            [
                f"## {idx}. {s.model}",
                f"- aggregation: {s.aggregation_mode}, prompts: {s.n_prompts}",
                f"- avg_wall_time: {s.avg_wall_time}s, avg_server_time: {s.avg_server_time}s",
                f"- avg_server_tps: {s.avg_server_tokens_per_second}, "
                f"avg_wall_tps: {s.avg_wall_tokens_per_second}",
                f"- avg_quality: {s.avg_quality}",
                f"- avg_composite_score: {s.avg_composite_score}",
                f"- latency_basis: {s.latency_basis}",
                f"- row_dataset_source: {s.row_dataset_source}",
                f"- recommended_for: {', '.join(s.recommended_for)}",
                "",
            ]
        )
        if s.inferential_bootstrap_ci_applicable and s.bootstrap_ci95_composite_low is not None:
            summary_md.append(
                f"- inferential bootstrap 95% CI (mean of per-prompt composites): "
                f"{s.bootstrap_ci95_composite_low} .. {s.bootstrap_ci95_composite_high} "
                f"(samples={s.bootstrap_samples_used})"
            )
        elif s.inferential_bootstrap_ci_omitted_reason:
            reason = s.inferential_bootstrap_ci_omitted_reason
            summary_md.append(f"- inferential bootstrap CI: not applicable — {reason}")
        if s.row_pooled_ci_scope_note:
            summary_md.append(f"- row-pooled interval: {s.row_pooled_ci_scope_note}")
        summary_md.append("")
    (output_dir / "SUMMARY.md").write_text("\n".join(summary_md), encoding="utf-8")


def generate_basic_charts(output_dir: Path, summaries: list[ModelSummary]) -> None:
    labels = [s.model for s in summaries]
    avg_wall = [s.avg_wall_time for s in summaries]
    avg_server = [s.avg_server_time for s in summaries]
    avg_quality = [s.avg_quality for s in summaries]
    avg_composite = [s.avg_composite_score for s in summaries]
    basis = summaries[0].latency_basis if summaries else "wall"

    charts_dir = output_dir / "charts"
    ensure_dir(charts_dir)

    grouped_wall_server_time_chart(
        labels,
        avg_wall,
        avg_server,
        f"Mean wall vs server time by model (latency basis for scoring: {basis})",
        charts_dir / "avg_wall_vs_server_time.png",
    )

    bar_chart(
        labels,
        avg_wall,
        f"Mean wall time by model (summary aggregate; scoring latency basis={basis})",
        "Seconds (wall)",
        charts_dir / "avg_time.png",
    )
    bar_chart(
        labels,
        avg_quality,
        "Average quality score by model",
        "Quality Score",
        charts_dir / "avg_quality.png",
    )
    bar_chart(
        labels,
        avg_composite,
        f"Composite score by model (latency basis={basis})",
        "Composite Score",
        charts_dir / "avg_composite.png",
    )
    scatter_latency_vs_quality(
        labels,
        avg_wall,
        avg_quality,
        charts_dir / "latency_vs_quality.png",
        title=f"Latency vs quality (wall time; scoring latency basis={basis})",
        xlabel="Average wall time (s)",
    )


def run_benchmark(
    *,
    host: str,
    models: list[str],
    prompts: list[PromptCase],
    repeats: int,
    cli_system_prompt: str | None,
    system_prompts_config_path: Path | None,
    num_predict: int,
    temperature: float,
    warmup: int,
    exclude_warmup_from_scoring: bool,
    separate_cold_warm: bool,
    max_diff_examples: int,
    max_diff_per_category: int,
    max_diff_model_pairs: int,
    aggregation_mode: AggregationMode,
    latency_basis: LatencyBasis,
    tie_policy: TiePolicy,
    bootstrap_config: BootstrapConfig,
    report_title: str,
    prompt_files: list[str],
    scoring_ruleset_id: str = "",
    shape_weight: float = 0.4,
    correctness_weight: float = 0.4,
    quality_weight: float = 0.2,
) -> tuple[list[BenchmarkResult], list[ModelSummary], Path]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("benchmarks") / timestamp
    ensure_dir(output_dir)

    config = None
    if system_prompts_config_path is not None:
        config = load_system_prompts_config(system_prompts_config_path)

    results: list[BenchmarkResult] = []

    for model in models:
        print(f"\n=== {model} ===")
        for prompt_case in prompts:
            resolved = resolve_system_prompt(
                prompt_case,
                config,
                cli_system_prompt=cli_system_prompt,
            )

            for w in range(warmup):
                print(f"[{prompt_case.category}/{prompt_case.name}] warmup {w + 1}/{warmup}")
                start = time.time()
                response = chat(
                    host=host,
                    model=model,
                    prompt=prompt_case.prompt,
                    system_prompt=resolved,
                    stream=False,
                    options={"num_predict": num_predict, "temperature": temperature},
                )
                end = time.time()
                output_text = response.get("message", {}).get("content", "")
                eval_count = int(response.get("eval_count", 0))
                server_time = float(response.get("total_duration", 0)) / 1e9
                wall_time = round(end - start, 4)
                quality_scores = score_output(
                    prompt_case.category,
                    prompt_case.prompt,
                    output_text,
                    scoring_hints=prompt_case.scoring_hints,
                    prompt=prompt_case,
                    shape_weight=shape_weight,
                    correctness_weight=correctness_weight,
                    quality_weight=quality_weight,
                )
                quality_total = float(quality_scores["total"])
                lat_sec = latency_seconds_for_basis(wall_time, server_time, latency_basis)
                lscore = latency_score(lat_sec)
                cscore = composite_score(quality_total, lat_sec)
                w_tps = _tokens_per_sec(eval_count, wall_time)
                s_tps = _tokens_per_sec(eval_count, server_time)
                result = BenchmarkResult(
                    model=model,
                    prompt_name=prompt_case.name,
                    prompt_category=prompt_case.category,
                    prompt_text=prompt_case.prompt,
                    repeat_index=0,
                    wall_time=wall_time,
                    server_time=round(server_time, 4),
                    eval_count=eval_count,
                    tokens_per_second=s_tps,
                    wall_tokens_per_second=w_tps,
                    server_tokens_per_second=s_tps,
                    output_text=output_text,
                    output_preview=output_text[:240],
                    done=bool(response.get("done", True)),
                    done_reason=response.get("done_reason"),
                    response_json=response,
                    quality_scores=quality_scores,
                    quality_score_total=quality_total,
                    latency_score=lscore,
                    composite_score=cscore,
                    is_warmup=True,
                    is_cold_run=False,
                    is_warm_run=False,
                    resolved_system_prompt=resolved,
                    latency_basis=latency_basis,
                    prompt_weight=prompt_case.effective_weight(),
                    difficulty_band=prompt_case.difficulty_band,
                    signal_band=prompt_case.signal_band,
                )
                results.append(result)
                print(
                    f"  (warmup) -> {result.wall_time:.2f}s | server_tps={s_tps:.2f} "
                    f"| composite={cscore:.2f}"
                )

            for repeat_idx in range(1, repeats + 1):
                is_cold = repeat_idx == 1
                print(f"[{prompt_case.category}/{prompt_case.name}] run {repeat_idx}")
                start = time.time()
                response = chat(
                    host=host,
                    model=model,
                    prompt=prompt_case.prompt,
                    system_prompt=resolved,
                    stream=False,
                    options={"num_predict": num_predict, "temperature": temperature},
                )
                end = time.time()

                output_text = response.get("message", {}).get("content", "")
                eval_count = int(response.get("eval_count", 0))
                server_time = float(response.get("total_duration", 0)) / 1e9
                wall_time = round(end - start, 4)
                quality_scores = score_output(
                    prompt_case.category,
                    prompt_case.prompt,
                    output_text,
                    scoring_hints=prompt_case.scoring_hints,
                    prompt=prompt_case,
                    shape_weight=shape_weight,
                    correctness_weight=correctness_weight,
                    quality_weight=quality_weight,
                )
                quality_total = float(quality_scores["total"])
                lat_sec = latency_seconds_for_basis(wall_time, server_time, latency_basis)
                lscore = latency_score(lat_sec)
                cscore = composite_score(quality_total, lat_sec)
                w_tps = _tokens_per_sec(eval_count, wall_time)
                s_tps = _tokens_per_sec(eval_count, server_time)

                result = BenchmarkResult(
                    model=model,
                    prompt_name=prompt_case.name,
                    prompt_category=prompt_case.category,
                    prompt_text=prompt_case.prompt,
                    repeat_index=repeat_idx,
                    wall_time=wall_time,
                    server_time=round(server_time, 4),
                    eval_count=eval_count,
                    tokens_per_second=s_tps,
                    wall_tokens_per_second=w_tps,
                    server_tokens_per_second=s_tps,
                    output_text=output_text,
                    output_preview=output_text[:240],
                    done=bool(response.get("done", True)),
                    done_reason=response.get("done_reason"),
                    response_json=response,
                    quality_scores=quality_scores,
                    quality_score_total=quality_total,
                    latency_score=lscore,
                    composite_score=cscore,
                    is_warmup=False,
                    is_cold_run=is_cold,
                    is_warm_run=not is_cold,
                    resolved_system_prompt=resolved,
                    latency_basis=latency_basis,
                    prompt_weight=prompt_case.effective_weight(),
                    difficulty_band=prompt_case.difficulty_band,
                    signal_band=prompt_case.signal_band,
                )
                print(
                    f"  -> {result.wall_time:.2f}s | server_tps={s_tps:.2f} "
                    f"| quality={quality_total:.2f} | composite={cscore:.2f}"
                )
                results.append(result)

    scored_for_signal = scoring_subset(
        results, exclude_warmup_from_scoring=exclude_warmup_from_scoring
    )
    results, pw_diag = propagate_computed_signal_scores(
        results, scoring_rows=scored_for_signal
    )
    prompt_weight_profiles = build_prompt_weight_profiles(prompts, pw_diag)
    pw_digest = prompt_weight_digest(prompt_weight_profiles)

    scoring_ver = "1"
    roots_for_hash = [output_dir.parent.resolve()]
    prompt_hashes = compute_prompt_file_hashes(
        list(prompt_files),
        cwd=Path.cwd(),
        extra_roots=roots_for_hash,
    )
    sys_prompt_hash: str | None = None
    if system_prompts_config_path is not None:
        sys_prompt_hash = hash_file_sha256(system_prompts_config_path.resolve())

    summaries = build_model_summaries(
        scoring_subset(results, exclude_warmup_from_scoring=exclude_warmup_from_scoring),
        mode=aggregation_mode,
        separate_cold_warm=separate_cold_warm,
        latency_basis=latency_basis,
        bootstrap_config=bootstrap_config,
        row_dataset_source="raw",
    )
    cfg_fp = scoring_config_fingerprint(
        tie_policy=tie_policy,
        bootstrap_config=bootstrap_config,
        scoring_version=scoring_ver,
        num_predict=num_predict,
        temperature=temperature,
        shape_weight=shape_weight,
        correctness_weight=correctness_weight,
        quality_weight=quality_weight,
        prompt_weight_profile_digest=pw_digest,
    )
    code_h = hash_scoring_module()
    comb = combined_scoring_hash(cfg_fp, code_h, scoring_ruleset_id)
    save_results(
        output_dir,
        results,
        summaries,
        aggregation_mode=aggregation_mode,
        tie_policy=tie_policy,
        bootstrap_config=bootstrap_config,
        persist_mode="raw",
        row_dataset_source="raw",
        combined_scoring_for_uncertainty=comb,
    )
    raw_sha = hash_file_sha256(output_dir / "raw_results.jsonl") or ""
    meta = RunMetadata(
        timestamp=timestamp,
        host=host,
        models=models,
        prompt_files=list(prompt_files),
        system_prompts_file=str(system_prompts_config_path) if system_prompts_config_path else None,
        repeats=repeats,
        warmup=warmup,
        exclude_warmup_from_scoring=exclude_warmup_from_scoring,
        separate_cold_warm=separate_cold_warm,
        aggregation_mode=aggregation_mode,
        latency_basis=latency_basis,
        tie_policy={
            "epsilon_composite": tie_policy.epsilon_composite,
            "epsilon_quality": tie_policy.epsilon_quality,
            "epsilon_wall_s": tie_policy.epsilon_wall_s,
            "epsilon_server_s": tie_policy.epsilon_server_s,
            "epsilon_tps": tie_policy.epsilon_tps,
        },
        bootstrap={
            "n_resamples": bootstrap_config.n_resamples,
            "random_seed": bootstrap_config.random_seed,
            "min_prompts_for_interval": bootstrap_config.min_prompts_for_interval,
            "enabled": bootstrap_config.enabled,
        },
        report_title=report_title,
        num_predict=num_predict,
        temperature=temperature,
        scoring_version=scoring_ver,
        package_version=package_version_str(),
        git_commit=optional_git_commit(cwd=Path.cwd()),
        prompt_hashes=prompt_hashes,
        scoring_hash=comb,
        scoring_code_hash=code_h,
        scoring_ruleset_id=scoring_ruleset_id,
        raw_sha256=raw_sha,
        system_prompt_hash=sys_prompt_hash,
        shape_weight=shape_weight,
        correctness_weight=correctness_weight,
        quality_weight=quality_weight,
        prompt_weight_profiles=prompt_weight_profiles,
        prompt_weight_profile_digest=pw_digest,
    )
    save_run_metadata(output_dir / "run_metadata.json", meta)
    generate_basic_charts(output_dir, summaries)
    scoring_results = scoring_subset(
        results,
        exclude_warmup_from_scoring=exclude_warmup_from_scoring,
    )
    write_extended_artifacts(
        output_dir,
        results_for_analysis=scoring_results,
        summaries=summaries,
        all_results=results,
        max_diff_examples=max_diff_examples,
        max_diff_per_category=max_diff_per_category,
        max_diff_model_pairs=max_diff_model_pairs,
        aggregation_mode=aggregation_mode,
        tie_policy=tie_policy,
        bootstrap_config=bootstrap_config,
    )
    return results, summaries, output_dir


def run_benchmark_cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark Hailo Ollama models")
    parser.add_argument("--host", required=True)
    parser.add_argument("--models", nargs="*", default=[])
    parser.add_argument("--all-models", action="store_true")
    parser.add_argument("--prompts-file", action="append", default=[])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--num-predict", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--system-prompt", default=None)
    parser.add_argument("--system-prompts-file", default=None)
    parser.add_argument("--pull-missing", action="store_true")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--exclude-warmup-from-scoring", action="store_true")
    parser.add_argument("--separate-cold-warm", action="store_true")
    parser.add_argument("--max-diff-examples", type=int, default=8)
    parser.add_argument("--max-diff-per-category", type=int, default=2)
    parser.add_argument("--max-diff-model-pairs", type=int, default=3)
    parser.add_argument(
        "--aggregate",
        choices=["per_row", "per_prompt"],
        default="per_prompt",
        help="How to aggregate metrics across prompts (default: per_prompt).",
    )
    parser.add_argument(
        "--latency-basis",
        choices=["wall", "server"],
        default="wall",
        help="Which duration feeds latency score and composite (default: wall).",
    )
    parser.add_argument(
        "--tie-epsilon-composite",
        type=float,
        default=0.75,
        help="Abs composite difference below this counts as a tie.",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=2000,
        help="Bootstrap resamples for prompt-level composite CI.",
    )
    parser.add_argument(
        "--no-bootstrap",
        action="store_true",
        help="Disable bootstrap uncertainty intervals.",
    )
    parser.add_argument(
        "--report-title",
        default="",
        help="Title stored in run_metadata.json for PDF provenance.",
    )
    parser.add_argument(
        "--scoring-ruleset-id",
        default="",
        help="Optional label folded into scoring fingerprint (for comparability across runs).",
    )
    parser.add_argument(
        "--strict-prompts",
        action="store_true",
        help="Fail if duplicate (name, category) keys exist in loaded prompt files.",
    )
    parser.add_argument(
        "--shape-weight",
        type=float,
        default=0.4,
        help="Blend weight for heuristic shape score (normalized with other weights).",
    )
    parser.add_argument(
        "--correctness-weight",
        type=float,
        default=0.4,
        help="Blend weight for validation correctness (task requirements).",
    )
    parser.add_argument(
        "--quality-weight",
        type=float,
        default=0.2,
        help="Blend weight for validation quality (how well requirements are met).",
    )
    args = parser.parse_args(argv)

    if args.all_models:
        models = get_models(args.host)
    else:
        models = list(args.models)

    if not models:
        raise SystemExit("No models selected. Use --all-models or --models ...")

    prompts = load_prompt_files(args.prompts_file)
    if not prompts:
        raise SystemExit("No prompts loaded. Use --prompts-file one or more times.")

    dup_msgs = duplicate_prompt_key_messages(prompts)
    if args.strict_prompts and dup_msgs:
        raise SystemExit(f"strict-prompts: {dup_msgs[0]}")
    for dm in dup_msgs:
        print(f"[benchmark] WARNING: {dm}")

    if args.pull_missing:
        for model in models:
            print(f"Pulling {model} ...")
            pull_model(args.host, model)

    sys_path = Path(args.system_prompts_file) if args.system_prompts_file else None
    exclude_warm = args.exclude_warmup_from_scoring or (args.warmup > 0)
    mode = AggregationMode(args.aggregate)
    tie_policy = TiePolicy(epsilon_composite=args.tie_epsilon_composite)
    bootstrap_config = BootstrapConfig(
        n_resamples=args.bootstrap_samples,
        enabled=not args.no_bootstrap,
    )

    _, summaries, output_dir = run_benchmark(
        host=args.host,
        models=models,
        prompts=prompts,
        repeats=args.repeats,
        cli_system_prompt=args.system_prompt,
        system_prompts_config_path=sys_path,
        num_predict=args.num_predict,
        temperature=args.temperature,
        warmup=max(0, args.warmup),
        exclude_warmup_from_scoring=exclude_warm,
        separate_cold_warm=args.separate_cold_warm,
        max_diff_examples=args.max_diff_examples,
        max_diff_per_category=args.max_diff_per_category,
        max_diff_model_pairs=args.max_diff_model_pairs,
        aggregation_mode=mode,
        latency_basis=args.latency_basis,
        tie_policy=tie_policy,
        bootstrap_config=bootstrap_config,
        report_title=args.report_title or "",
        prompt_files=list(args.prompts_file),
        scoring_ruleset_id=(args.scoring_ruleset_id or "").strip(),
        shape_weight=max(0.0, float(args.shape_weight)),
        correctness_weight=max(0.0, float(args.correctness_weight)),
        quality_weight=max(0.0, float(args.quality_weight)),
    )

    print("\n=== RANKING ===")
    for idx, summary in enumerate(summaries, start=1):
        print(
            f"{idx}. {summary.model} | composite={summary.avg_composite_score:.2f} "
            f"| quality={summary.avg_quality:.2f} | avg_wall={summary.avg_wall_time:.2f}s "
            f"| mode={summary.aggregation_mode}"
        )
    print(f"\nResults saved to: {output_dir}")


def regenerate_benchmark_artifacts(
    output_dir: Path,
    *,
    exclude_warmup_from_scoring: bool | None = None,
    separate_cold_warm: bool | None = None,
    max_diff_examples: int | None = None,
    max_diff_per_category: int | None = None,
    max_diff_model_pairs: int | None = None,
    aggregation_mode: AggregationMode | None = None,
    latency_basis: LatencyBasis | None = None,
    tie_policy: TiePolicy | None = None,
    bootstrap_config: BootstrapConfig | None = None,
    rescore_on_regenerate: bool = False,
    rescore_search_cwd: Path | None = None,
    write_raw_on_regenerate: bool = False,
    strict_repro: bool = False,
    require_clean_provenance: bool = False,
    strict_prompts: bool = False,
    shape_weight: float | None = None,
    correctness_weight: float | None = None,
    quality_weight: float | None = None,
) -> None:
    """Recompute summary, charts, and extended artifacts from raw + run_metadata."""
    if strict_repro:
        if rescore_on_regenerate or write_raw_on_regenerate:
            raise SystemExit(
                "strict-repro: incompatible with rescore_on_regenerate or write_raw_on_regenerate"
            )
        if exclude_warmup_from_scoring is not None:
            raise SystemExit(
                "strict-repro: do not pass exclude_warmup_from_scoring (use metadata only)"
            )
        if separate_cold_warm is not None:
            raise SystemExit("strict-repro: do not pass separate_cold_warm (use metadata only)")
        if aggregation_mode is not None:
            raise SystemExit("strict-repro: do not pass aggregation_mode (use metadata only)")
        if latency_basis is not None:
            raise SystemExit("strict-repro: do not pass latency_basis (use metadata only)")
        if tie_policy is not None:
            raise SystemExit("strict-repro: do not pass tie_policy (use metadata only)")
        if bootstrap_config is not None:
            raise SystemExit("strict-repro: do not pass bootstrap_config (use metadata only)")
        if (
            max_diff_examples is not None
            or max_diff_per_category is not None
            or max_diff_model_pairs is not None
        ):
            raise SystemExit("strict-repro: do not override max_diff_* (use defaults)")

    meta_path = output_dir / "run_metadata.json"
    meta = load_run_metadata(meta_path)

    results = load_benchmark_results_jsonl(output_dir / "raw_results.jsonl")
    cwd = rescore_search_cwd if rescore_search_cwd is not None else Path.cwd()

    prov_mismatches, prov_infos = audit_benchmark_provenance(
        output_dir=output_dir,
        meta=meta,
        cwd=cwd,
    )
    for line in prov_infos:
        print(f"[regenerate] {line}")
    if prov_mismatches:
        print(
            "[regenerate] Provenance mismatch: prompts, scoring, and/or raw integrity "
            "do not match stored run_metadata (details below)."
        )
        for line in prov_mismatches:
            print(f"[regenerate] {line}")
        if require_clean_provenance:
            raise SystemExit(1)

    eff_exclude = (
        exclude_warmup_from_scoring
        if exclude_warmup_from_scoring is not None
        else (meta.exclude_warmup_from_scoring if meta else True)
    )
    if separate_cold_warm is not None:
        eff_separate = separate_cold_warm
    else:
        eff_separate = meta.separate_cold_warm if meta else False
    eff_mode = aggregation_mode or (meta.aggregation_mode if meta else AggregationMode.per_prompt)
    eff_basis: LatencyBasis = latency_basis or (meta.latency_basis if meta else "wall")
    eff_tie = tie_policy or (meta.tie_policy_obj() if meta else TiePolicy())
    eff_boot = bootstrap_config or (meta.bootstrap_config() if meta else BootstrapConfig())
    eff_shape_w = (
        shape_weight if shape_weight is not None else (meta.shape_weight if meta else 0.4)
    )
    eff_corr_w = (
        correctness_weight
        if correctness_weight is not None
        else (meta.correctness_weight if meta else 0.4)
    )
    eff_qual_w = (
        quality_weight if quality_weight is not None else (meta.quality_weight if meta else 0.2)
    )
    eff_shape_w = max(0.0, float(eff_shape_w))
    eff_corr_w = max(0.0, float(eff_corr_w))
    eff_qual_w = max(0.0, float(eff_qual_w))

    rescore_warnings: list[str] = []
    rescore_applied = False
    loaded_cases: list[PromptCase] | None = None
    total_rows = len(results)
    rescore_stats: dict[str, int | dict[str, int]] = {
        "total_rows": total_rows,
        "rescored_rows": 0,
        "skipped_rows": 0,
        "skipped_reason_counts": {},
    }

    if rescore_on_regenerate:
        pfiles = list(meta.prompt_files) if meta and meta.prompt_files else []
        if not pfiles:
            rescore_warnings.append(
                "rescore_on_regenerate: no prompt_files in run_metadata; skipping rescore."
            )
            rescore_stats = {
                "total_rows": total_rows,
                "rescored_rows": 0,
                "skipped_rows": 0,
                "skipped_reason_counts": {},
            }
        else:
            cases, w = load_prompt_cases_for_rescore(
                pfiles,
                cwd=cwd,
                output_dir=output_dir,
                strict_prompts=strict_prompts,
            )
            rescore_warnings.extend(w)
            if not cases:
                rescore_warnings.append(
                    "rescore_on_regenerate: no prompt cases loaded; skipping rescore."
                )
                rescore_stats = {
                    "total_rows": total_rows,
                    "rescored_rows": 0,
                    "skipped_rows": total_rows,
                    "skipped_reason_counts": {"rescore_aborted_no_prompts": total_rows},
                }
            else:
                results, rescore_stats = rescore_benchmark_results(
                    results,
                    cases,
                    eff_basis,
                    shape_weight=eff_shape_w,
                    correctness_weight=eff_corr_w,
                    quality_weight=eff_qual_w,
                )
                rescore_applied = True
                loaded_cases = cases

    results = apply_latency_basis_to_results(results, eff_basis)

    frozen_prof = (
        list(meta.prompt_weight_profiles)
        if (meta and getattr(meta, "prompt_weight_profiles", None))
        else None
    )
    results = resolve_prompt_weights_from_sources(
        results,
        prompt_cases=loaded_cases,
        frozen_profiles=frozen_prof,
        prioritize_prompt_files=rescore_applied,
    )
    results, pw_diag = propagate_computed_signal_scores(
        results,
        scoring_rows=scoring_subset(results, exclude_warmup_from_scoring=eff_exclude),
    )
    if meta is not None:
        if loaded_cases:
            new_profiles = build_prompt_weight_profiles(loaded_cases, pw_diag)
        elif meta.prompt_weight_profiles:
            new_profiles = refresh_profiles_with_diagnostics(
                list(meta.prompt_weight_profiles), pw_diag
            )
        else:
            new_profiles = synthetic_prompt_profiles_from_results(
                scoring_subset(results, exclude_warmup_from_scoring=eff_exclude),
                pw_diag,
            )
        new_digest = prompt_weight_digest(new_profiles)
        meta = meta.model_copy(
            update={
                "prompt_weight_profiles": new_profiles,
                "prompt_weight_profile_digest": new_digest,
                "schema_version": CURRENT_RUN_METADATA_SCHEMA_VERSION,
            }
        )
        save_run_metadata(meta_path, meta)

    persist_mode: Literal["derived", "raw_overwrite"] = (
        "raw_overwrite" if write_raw_on_regenerate else "derived"
    )
    persisted_dataset = "raw" if write_raw_on_regenerate else "derived"

    log_payload = {
        "utc_timestamp": datetime.now(UTC).isoformat(),
        "strict_repro": strict_repro,
        "write_raw_on_regenerate": write_raw_on_regenerate,
        "persisted_dataset": persisted_dataset,
        "rescore_on_regenerate_requested": rescore_on_regenerate,
        "rescore_applied": rescore_applied,
        "total_rows": rescore_stats["total_rows"],
        "rescored_rows": rescore_stats["rescored_rows"],
        "skipped_rows": rescore_stats["skipped_rows"],
        "skipped_reason_counts": rescore_stats["skipped_reason_counts"],
        "provenance_mismatch_warnings": prov_mismatches,
        "provenance_info_messages": prov_infos,
        "warnings": rescore_warnings,
    }
    (output_dir / "last_regenerate.json").write_text(
        json.dumps(log_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if rescore_warnings:
        for line in rescore_warnings:
            print(f"[regenerate] {line}")
    if rescore_on_regenerate:
        tr = int(rescore_stats["total_rows"])
        rr = int(rescore_stats["rescored_rows"])
        sr = int(rescore_stats["skipped_rows"])
        print(f"[regenerate] Rescore applied to {rr}/{tr} rows ({sr} skipped)")

    print(
        f"[regenerate] aggregation_mode={eff_mode.value} latency_basis={eff_basis} "
        f"bootstrap_enabled={eff_boot.enabled}"
    )

    subset = scoring_subset(results, exclude_warmup_from_scoring=eff_exclude)
    row_src: str = "raw" if write_raw_on_regenerate else "derived"
    pw_prof_digest = (
        (getattr(meta, "prompt_weight_profile_digest", "") or "") if meta is not None else ""
    )
    cfg_now = scoring_config_fingerprint(
        tie_policy=eff_tie,
        bootstrap_config=eff_boot,
        scoring_version=meta.scoring_version if meta else "1",
        num_predict=meta.num_predict if meta else 128,
        temperature=meta.temperature if meta else 0.2,
        shape_weight=eff_shape_w,
        correctness_weight=eff_corr_w,
        quality_weight=eff_qual_w,
        prompt_weight_profile_digest=pw_prof_digest,
    )
    comb_unc = combined_scoring_hash(
        cfg_now,
        hash_scoring_module(),
        meta.scoring_ruleset_id if meta else "",
    )
    summaries = build_model_summaries(
        subset,
        mode=eff_mode,
        separate_cold_warm=eff_separate,
        latency_basis=eff_basis,
        bootstrap_config=eff_boot,
        row_dataset_source=row_src,
    )
    save_results(
        output_dir,
        results,
        summaries,
        aggregation_mode=eff_mode,
        tie_policy=eff_tie,
        bootstrap_config=eff_boot,
        persist_mode=persist_mode,
        row_dataset_source=row_src,
        combined_scoring_for_uncertainty=comb_unc,
    )
    generate_basic_charts(output_dir, summaries)
    scoring_results = scoring_subset(results, exclude_warmup_from_scoring=eff_exclude)
    write_extended_artifacts(
        output_dir,
        results_for_analysis=scoring_results,
        summaries=summaries,
        all_results=results,
        max_diff_examples=max_diff_examples if max_diff_examples is not None else 8,
        max_diff_per_category=max_diff_per_category if max_diff_per_category is not None else 2,
        max_diff_model_pairs=max_diff_model_pairs if max_diff_model_pairs is not None else 3,
        aggregation_mode=eff_mode,
        tie_policy=eff_tie,
        bootstrap_config=eff_boot,
    )
