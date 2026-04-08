from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from hailo_benchmark.models import BenchmarkResult, PromptCase


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_prompt_file(path: Path) -> list[PromptCase]:
    data = json.loads(path.read_text())
    return [PromptCase.model_validate(item) for item in data]


def load_prompt_files(paths: Iterable[str]) -> list[PromptCase]:
    prompts: list[PromptCase] = []
    for path in paths:
        prompts.extend(load_prompt_file(Path(path)))
    return prompts


def jsonl_write(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def enrich_benchmark_tokens(data: dict) -> dict:
    """Ensure wall/server TPS and latency_basis exist (for loaded raw rows)."""
    out = dict(data)
    wt = float(out.get("wall_time") or 0)
    st = float(out.get("server_time") or 0)
    ev = int(out.get("eval_count") or 0)
    w_tps = (ev / wt) if wt > 0 else 0.0
    s_tps = (ev / st) if st > 0 else 0.0
    out.setdefault("wall_tokens_per_second", round(w_tps, 4))
    out.setdefault("server_tokens_per_second", round(s_tps, 4))
    if "tokens_per_second" not in out or out.get("tokens_per_second") is None:
        out["tokens_per_second"] = round(s_tps, 4)
    out.setdefault("latency_basis", "wall")
    out.setdefault("prompt_weight", 1.0)
    out.setdefault("computed_signal_score", None)
    out.setdefault("difficulty_band", "medium")
    out.setdefault("signal_band", "medium")
    return out


def normalize_legacy_benchmark_row(data: dict) -> dict:
    """Map legacy raw JSONL rows into the current BenchmarkResult shape."""
    if "prompt_name" in data and "wall_time" in data:
        out = dict(data)
        out.setdefault("is_warmup", False)
        out.setdefault("is_cold_run", True)
        out.setdefault("is_warm_run", False)
        out.setdefault("resolved_system_prompt", None)
        return enrich_benchmark_tokens(out)
    out = dict(data)
    out.setdefault("prompt_name", "legacy")
    out.setdefault("prompt_text", out.get("prompt", ""))
    out.setdefault("prompt_category", "general")
    out.setdefault("repeat_index", 1)
    out.setdefault("eval_count", int(out.get("tokens", 0)))
    out.setdefault("server_time", float(out.get("server_time", 0.0)))
    out.setdefault("tokens_per_second", float(out.get("tps", 0.0)))
    out.setdefault("output_text", "")
    out.setdefault("output_preview", str(out.get("response_preview", "")))
    out.setdefault("done", True)
    out.setdefault("done_reason", None)
    out.setdefault("response_json", {})
    out.setdefault("quality_scores", {})
    out.setdefault("quality_score_total", 0.0)
    out.setdefault("latency_score", 0.0)
    out.setdefault("composite_score", 0.0)
    out.setdefault("is_warmup", False)
    out.setdefault("is_cold_run", True)
    out.setdefault("is_warm_run", False)
    out.setdefault("resolved_system_prompt", None)
    out.setdefault("prompt_weight", 1.0)
    out.setdefault("computed_signal_score", None)
    out.setdefault("difficulty_band", "medium")
    out.setdefault("signal_band", "medium")
    return enrich_benchmark_tokens(out)


def load_run_dataset_jsonl(output_dir: Path) -> list[BenchmarkResult]:
    """
    Load row-level results for reporting: prefer derived_results.jsonl (post-regenerate)
    when present, else raw_results.jsonl (immutable capture).
    """
    derived = output_dir / "derived_results.jsonl"
    if derived.is_file():
        return load_benchmark_results_jsonl(derived)
    return load_benchmark_results_jsonl(output_dir / "raw_results.jsonl")


def load_benchmark_results_jsonl(path: Path) -> list[BenchmarkResult]:
    results: list[BenchmarkResult] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = normalize_legacy_benchmark_row(json.loads(line))
            results.append(BenchmarkResult.model_validate(data))
    return results


def safe_slug(text: str) -> str:
    out = []
    for ch in text.lower():
        if ch.isalnum():
            out.append(ch)
        elif ch in {"-", "_"}:
            out.append(ch)
        else:
            out.append("-")
    return "".join(out).strip("-")
