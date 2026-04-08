from __future__ import annotations

import math
import re


def _line_count(text: str) -> int:
    return len([line for line in text.splitlines() if line.strip()])


def _bullet_count(text: str) -> int:
    return len(re.findall(r"(?m)^\s*[-*•]\s+", text))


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


def score_output(prompt_category: str, prompt_text: str, output_text: str) -> dict[str, float]:
    text = output_text.strip()

    common = {
        "nonempty": 1.0 if text else 0.0,
        "verbosity": _verbosity_score(text),
        "structure": _structure_score(text),
        "anti_garbage": _anti_garbage_score(text),
        "markdown_preservation": _markdown_signal_score(text),
    }

    if prompt_category == "code":
        common["code_signal"] = _code_signal_score(text)
        total = (
            0.20 * common["nonempty"]
            + 0.15 * common["verbosity"]
            + 0.15 * common["structure"]
            + 0.20 * common["anti_garbage"]
            + 0.30 * common["code_signal"]
        )
    elif prompt_category == "writing":
        common["style_signal"] = _markdown_signal_score(text)
        total = (
            0.20 * common["nonempty"]
            + 0.20 * common["verbosity"]
            + 0.20 * common["structure"]
            + 0.20 * common["anti_garbage"]
            + 0.20 * common["style_signal"]
        )
    else:
        total = (
            0.25 * common["nonempty"]
            + 0.20 * common["verbosity"]
            + 0.20 * common["structure"]
            + 0.25 * common["anti_garbage"]
            + 0.10 * common["markdown_preservation"]
        )

    common["total"] = round(total * 100.0, 2)
    return common


def latency_score(seconds: float) -> float:
    if seconds <= 0:
        return 0.0
    score = 100.0 / (1.0 + math.log1p(seconds))
    return round(score, 2)


def composite_score(quality_total: float, latency: float, quality_weight: float = 0.7) -> float:
    latency_component = latency_score(latency)
    total = (quality_weight * quality_total) + ((1.0 - quality_weight) * latency_component)
    return round(total, 2)
