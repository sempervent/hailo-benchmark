from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from pathlib import Path

from hailo_benchmark.models import BenchmarkResult, OutputPairDiff, PromptOutputDiffs


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def _lines(text: str) -> set[str]:
    return {ln.strip() for ln in text.splitlines() if ln.strip()}


def text_similarity_ratio(a: str, b: str) -> float:
    return round(SequenceMatcher(None, a, b).ratio(), 4)


def token_overlap(a: str, b: str) -> float:
    ta, tb = _tokenize(a), _tokenize(b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    union = len(ta | tb)
    return round(inter / union, 4) if union else 0.0


def line_overlap(a: str, b: str) -> float:
    la, lb = _lines(a), _lines(b)
    if not la and not lb:
        return 1.0
    if not la or not lb:
        return 0.0
    inter = len(la & lb)
    union = len(la | lb)
    return round(inter / union, 4) if union else 0.0


def interpret_similarity(ratio: float, token_o: float) -> str:
    if ratio >= 0.85 and token_o >= 0.5:
        return "Outputs are highly similar; models likely converged on a shared answer shape."
    if ratio >= 0.55:
        return (
            "Moderate similarity; shared themes with noticeable differences "
            "in wording or structure."
        )
    if ratio >= 0.25:
        return "Low similarity; models diverged substantially on content or organization."
    return "Very low similarity; different approaches or failure modes."


def _pick_output_for_prompt(
    results: list[BenchmarkResult],
    model: str,
    prompt_name: str,
    category: str,
) -> str:
    """Use first matching result's output (repeat 1 preferred)."""
    matches = [
        r
        for r in results
        if r.model == model and r.prompt_name == prompt_name and r.prompt_category == category
    ]
    if not matches:
        return ""
    matches.sort(key=lambda r: (r.repeat_index, r.is_warmup))
    return matches[0].output_text


def build_output_diffs_for_prompt(
    results: list[BenchmarkResult],
    prompt_name: str,
    category: str,
    model_pairs: list[tuple[str, str]],
) -> PromptOutputDiffs:
    pairs_out: list[OutputPairDiff] = []
    for ma, mb in model_pairs:
        oa = _pick_output_for_prompt(results, ma, prompt_name, category)
        ob = _pick_output_for_prompt(results, mb, prompt_name, category)
        sim = text_similarity_ratio(oa, ob)
        to = token_overlap(oa, ob)
        lo = line_overlap(oa, ob)
        pairs_out.append(
            OutputPairDiff(
                model_a=ma,
                model_b=mb,
                similarity_ratio=sim,
                token_overlap=to,
                line_overlap=lo,
                interpretation=interpret_similarity(sim, to),
            )
        )
    return PromptOutputDiffs(prompt_name=prompt_name, category=category, pairs=pairs_out)


def select_representative_prompts(
    results: list[BenchmarkResult],
    *,
    max_per_category: int,
) -> list[tuple[str, str]]:
    """Return (prompt_name, category) up to max_per_category each category."""
    by_cat: dict[str, list[tuple[str, str]]] = {}
    seen: set[tuple[str, str]] = set()
    for r in sorted(results, key=lambda x: (x.prompt_category, x.prompt_name)):
        key = (r.prompt_name, r.prompt_category)
        if key in seen:
            continue
        seen.add(key)
        by_cat.setdefault(r.prompt_category, []).append(key)
    out: list[tuple[str, str]] = []
    for cat in sorted(by_cat.keys()):
        out.extend(by_cat[cat][:max_per_category])
    return out


def build_output_diffs_document(
    results: list[BenchmarkResult],
    *,
    model_pairs: list[tuple[str, str]],
    max_prompts_total: int,
    max_per_category: int,
) -> dict:
    reps = select_representative_prompts(
        results,
        max_per_category=max_per_category,
    )[:max_prompts_total]
    entries: list[dict] = []
    for pname, pcat in reps:
        pod = build_output_diffs_for_prompt(results, pname, pcat, model_pairs)
        entries.append(pod.model_dump())
    return {"diffs": entries, "model_pairs": [list(p) for p in model_pairs]}


def save_output_diffs(output_dir: Path, doc: dict) -> None:
    (output_dir / "output_diffs.json").write_text(
        json.dumps(doc, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
