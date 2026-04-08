from __future__ import annotations

import math
import re
from typing import Any

from hailo_benchmark.models import PromptCase
from hailo_benchmark.validation import validate_output


def _line_count(text: str) -> int:
    return len([line for line in text.splitlines() if line.strip()])


def _bullet_count(text: str) -> int:
    return len(re.findall(r"(?m)^\s*[-*•]\s+", text))


def _word_count(text: str) -> int:
    return len(text.split())


def _code_signal_score(text: str) -> float:
    signals = [
        "def ",
        "class ",
        "import ",
        "return ",
        "```",
        "if __name__",
        "try:",
        "except",
    ]
    hits = sum(1 for s in signals if s in text)
    return min(1.0, hits / 4.0)


def _markdown_signal_score(text: str) -> float:
    signals = [
        r"(?m)^#",
        r"(?m)^\s*[-*•]\s+",
        r"\*\*.+?\*\*",
        r"\*.+?\*",
        r"```",
    ]
    hits = sum(1 for pattern in signals if re.search(pattern, text))
    return min(1.0, hits / 4.0)


def _verbosity_score(text: str, target_words: int = 80) -> float:
    words = len(text.split())
    if words == 0:
        return 0.0
    ratio = min(words, target_words) / target_words
    return float(ratio)


def _structure_score(text: str) -> float:
    lines = _line_count(text)
    bullets = _bullet_count(text)
    score = 0.0
    if lines >= 2:
        score += 0.4
    if bullets >= 2:
        score += 0.4
    if "\n\n" in text:
        score += 0.2
    return min(1.0, score)


def _anti_garbage_score(text: str) -> float:
    if not text.strip():
        return 0.0
    bad_markers = [
        "i'm not entirely sure",
        "maybe it has something to do with",
        "wait, let me break this down",
        "not sure about all the terms",
    ]
    penalty = sum(1 for m in bad_markers if m.lower() in text.lower()) * 0.2
    return max(0.0, 1.0 - penalty)


def _merge_hints(
    prompt_category: str,
    scoring_hints: dict[str, Any] | None,
) -> dict[str, Any]:
    defaults: dict[str, dict[str, Any]] = {
        "code": {"require_fenced_code": True},
        "writing": {"require_headers": False, "min_words": 40},
        "reasoning": {"min_words": 30, "require_bullets": False},
        "general": {},
    }
    base = dict(defaults.get(prompt_category, {}))
    if scoring_hints:
        base.update(scoring_hints)
    return base


def _apply_scoring_hints(text: str, hints: dict[str, Any]) -> tuple[float, dict[str, float]]:
    """
    Returns (multiplier in [0,1] applied to raw total scale), detail scores for JSON.
    Heuristic only: instruction-shape and keyword checks, not semantic correctness.
    """
    if not hints:
        return 1.0, {}
    detail: dict[str, float] = {}
    words = _word_count(text)
    lower = text.lower()
    mult = 1.0

    mn = hints.get("min_words")
    if mn is not None and words < int(mn):
        mult *= 0.85
        detail["min_words_ok"] = 0.0
    else:
        detail["min_words_ok"] = 1.0

    mx = hints.get("max_words")
    if mx is not None and words > int(mx):
        mult *= 0.9
        detail["max_words_ok"] = 0.0
    else:
        detail["max_words_ok"] = 1.0

    if hints.get("require_bullets"):
        ok = 1.0 if _bullet_count(text) >= 2 else 0.0
        detail["require_bullets"] = ok
        if ok < 1.0:
            mult *= 0.88

    if hints.get("require_fenced_code"):
        ok = 1.0 if "```" in text else 0.0
        detail["require_fenced_code"] = ok
        if ok < 1.0:
            mult *= 0.8

    if hints.get("require_headers"):
        ok = 1.0 if re.search(r"(?m)^#+\s", text) else 0.0
        detail["require_headers"] = ok
        if ok < 1.0:
            mult *= 0.9

    keywords = hints.get("required_keywords") or []
    if isinstance(keywords, str):
        keywords = [keywords]
    for kw in keywords:
        if kw.lower() not in lower:
            mult *= 0.92
    detail["required_keywords_fraction"] = 1.0

    banned = hints.get("forbidden_phrases") or []
    if isinstance(banned, str):
        banned = [banned]
    for phrase in banned:
        if phrase.lower() in lower:
            mult *= 0.85

    pref = hints.get("preferred_words") or []
    if isinstance(pref, str):
        pref = [pref]
    hits = sum(1 for w in pref if w.lower() in lower)
    if pref:
        bonus = min(0.06, 0.02 * hits)
        mult = min(1.06, mult + bonus)
        detail["preferred_hits"] = float(hits)

    return max(0.5, min(1.0, mult)), detail


def _shape_quality_raw(
    prompt_category: str,
    output_text: str,
    *,
    scoring_hints: dict[str, Any] | None,
) -> tuple[float, dict[str, float]]:
    """Heuristic shape score in [0,1] before validation blend, plus component dict."""
    text = output_text.strip()
    hints = _merge_hints(prompt_category, scoring_hints)
    hint_mult, hint_detail = _apply_scoring_hints(text, hints)

    common: dict[str, float] = {
        "nonempty": 1.0 if text else 0.0,
        "verbosity": _verbosity_score(text),
        "structure": _structure_score(text),
        "anti_garbage": _anti_garbage_score(text),
        "markdown_preservation": _markdown_signal_score(text),
    }

    if prompt_category == "code":
        common["code_signal"] = _code_signal_score(text)
        raw = (
            0.20 * common["nonempty"]
            + 0.15 * common["verbosity"]
            + 0.15 * common["structure"]
            + 0.20 * common["anti_garbage"]
            + 0.30 * common["code_signal"]
        )
    elif prompt_category == "writing":
        common["style_signal"] = _markdown_signal_score(text)
        raw = (
            0.20 * common["nonempty"]
            + 0.20 * common["verbosity"]
            + 0.20 * common["structure"]
            + 0.20 * common["anti_garbage"]
            + 0.20 * common["style_signal"]
        )
    elif prompt_category == "reasoning":
        common["reasoning_structure"] = (
            _structure_score(text) * 0.7 + _markdown_signal_score(text) * 0.3
        )
        raw = (
            0.20 * common["nonempty"]
            + 0.15 * common["verbosity"]
            + 0.25 * common["structure"]
            + 0.20 * common["anti_garbage"]
            + 0.20 * common["reasoning_structure"]
        )
    else:
        raw = (
            0.25 * common["nonempty"]
            + 0.20 * common["verbosity"]
            + 0.20 * common["structure"]
            + 0.25 * common["anti_garbage"]
            + 0.10 * common["markdown_preservation"]
        )

    adjusted = max(0.0, min(1.0, raw * hint_mult))
    common["hint_multiplier"] = round(hint_mult, 4)
    common.update({f"hint_{k}": float(v) for k, v in hint_detail.items()})
    return adjusted, common


def _normalize_blend_weights(a: float, b: float, c: float) -> tuple[float, float, float]:
    """Normalize three non-negative blend weights to sum to 1."""
    x, y, z = max(0.0, float(a)), max(0.0, float(b)), max(0.0, float(c))
    s = x + y + z
    if s <= 1e-12:
        return 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0
    return x / s, y / s, z / s


def score_output(
    prompt_category: str,
    prompt_text: str,
    output_text: str,
    *,
    scoring_hints: dict[str, Any] | None = None,
    prompt: PromptCase | None = None,
    shape_weight: float = 0.4,
    correctness_weight: float = 0.4,
    quality_weight: float = 0.2,
) -> dict[str, Any]:
    """
    Blend shape heuristics, validation correctness, and validation quality.

    Default weights: 0.4 shape, 0.4 correctness, 0.2 quality (normalized to sum to 1).

    Pass ``prompt`` so validators can target the task; if omitted, a synthetic PromptCase is used.
    """
    pc = prompt or PromptCase(name="", prompt=prompt_text, category=prompt_category)
    shape_01, common = _shape_quality_raw(
        prompt_category, output_text, scoring_hints=scoring_hints
    )

    sw, cw, qw = _normalize_blend_weights(shape_weight, correctness_weight, quality_weight)
    vres = validate_output(pc, output_text)
    corr_01 = max(0.0, min(1.0, float(vres.correctness_score)))
    qual_01 = max(0.0, min(1.0, float(vres.quality_score)))

    blended_01 = sw * shape_01 + cw * corr_01 + qw * qual_01

    common["shape_total"] = round(shape_01 * 100.0, 2)
    common["validation_correctness"] = round(corr_01 * 100.0, 2)
    common["validation_quality"] = round(qual_01 * 100.0, 2)
    common["shape_weight_used"] = round(sw, 4)
    common["correctness_weight_used"] = round(cw, 4)
    common["quality_weight_used"] = round(qw, 4)
    common["total"] = round(blended_01 * 100.0, 2)
    out: dict[str, Any] = dict(common)
    out["validation_issues"] = list(vres.issues)
    out["validation_quality_notes"] = list(vres.quality_notes)
    out["validation_signals"] = dict(vres.signals)
    return out


def latency_score(seconds: float) -> float:
    if seconds <= 0:
        return 0.0
    score = 100.0 / (1.0 + math.log1p(seconds))
    return round(score, 2)


def composite_score(
    quality_total: float,
    latency_seconds: float,
    quality_weight: float = 0.7,
) -> float:
    latency_component = latency_score(latency_seconds)
    total = (quality_weight * quality_total) + ((1.0 - quality_weight) * latency_component)
    return round(total, 2)


def latency_seconds_for_basis(
    wall_time: float,
    server_time: float,
    basis: str,
) -> float:
    if basis == "server" and server_time > 0:
        return server_time
    return wall_time if wall_time > 0 else server_time
