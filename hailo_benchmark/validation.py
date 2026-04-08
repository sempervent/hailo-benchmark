"""
Lightweight, local semantic checks for benchmark outputs.

correctness_score: task requirements met (framework, imports, behavior).
quality_score: how well the answer is done within plausible outputs (concision, idioms, noise).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from hailo_benchmark.models import PromptCase


@dataclass
class ValidationResult:
    """Structured output from validate_output."""

    correctness_score: float
    """0.0–1.0: is it right (requirements met)?"""
    quality_score: float = 1.0
    """0.0–1.0: how well is it done (graded, within correct-ish outputs)?"""
    issues: list[str] = field(default_factory=list)
    """Correctness / requirement violations."""
    quality_notes: list[str] = field(default_factory=list)
    """Signals that explain quality_score (verbosity, bloat, style)."""
    signals: dict[str, Any] = field(default_factory=dict)


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _dedupe_preserve(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for s in items:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _lower(text: str) -> str:
    return text.lower()


def _non_empty_lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if ln.strip()]


def _fastapi_quality(text: str) -> tuple[float, list[str], dict[str, Any]]:
    """Heuristic: prefer minimal idiomatic FastAPI; penalize extra abstraction and bloat."""
    notes: list[str] = []
    sig: dict[str, Any] = {}
    low = _lower(text)
    lines = _non_empty_lines(text)
    n_lines = len(lines)
    sig["line_count"] = n_lines

    q = 1.0
    # Bloat: many lines for a minimal health endpoint task
    if n_lines > 35:
        excess = min(1.0, (n_lines - 35) / 80.0)
        q -= 0.18 * excess
        notes.append("relatively long for a minimal health endpoint")
    elif n_lines > 22:
        q -= 0.06
        notes.append("somewhat verbose layout")

    # Extra indirection (not wrong, but noisier for a benchmark)
    routers = 1 if ("APIRouter" in text or "router" in low and "include_router" in low) else 0
    sig["uses_router_layer"] = bool(routers)
    if routers:
        q -= 0.1
        notes.append("extra router abstraction for a tiny app")

    depends_n = len(re.findall(r"\bDepends\s*\(", text))
    sig["depends_count"] = depends_n
    if depends_n >= 2:
        q -= 0.06 * min(depends_n - 1, 3)
        notes.append("heavy use of Depends() for a minimal example")

    classes = len(re.findall(r"^\s*class\s+\w+", text, re.MULTILINE))
    sig["class_count"] = classes
    if classes >= 2:
        q -= 0.08
        notes.append("multiple classes where a simple module is enough")

    # JSON-ish response in body
    json_ok = bool(
        re.search(r"return\s*\{[^}]*status", low)
        or re.search(r"JSONResponse", text)
        or re.search(r"\{\s*[\"']status[\"']", text)
    )
    sig["json_like_response"] = json_ok
    if not json_ok and re.search(r"@app\.(get|route)", low):
        q -= 0.08
        notes.append("health handler may not return explicit JSON/dict shape")

    # Idiomatic small: single FastAPI app, one route — slight bump if very short
    if n_lines <= 18 and not routers and depends_n == 0:
        q = min(1.0, q + 0.05)
        notes.append("compact layout")

    return _clamp01(q), _dedupe_preserve(notes), sig


def _bash_quality(text: str) -> tuple[float, list[str], dict[str, Any]]:
    """Prefer concise scripts; penalize noise and comment walls."""
    notes: list[str] = []
    lines = _non_empty_lines(text)
    n_lines = len(lines)
    sig: dict[str, Any] = {"line_count": n_lines}
    q = 1.0

    if n_lines > 40:
        q -= 0.15
        notes.append("script is long for a simple ping loop")
    elif n_lines > 22:
        q -= 0.06
        notes.append("somewhat long bash script")
    elif n_lines > 10:
        # Small tasks rarely need more than ~10 non-empty lines.
        q -= min(0.14, 0.025 * (n_lines - 10))
        notes.append("more lines than needed for a minimal ping script")

    comment_lines = sum(1 for ln in lines if ln.strip().startswith("#"))
    ratio = (comment_lines / n_lines) if n_lines else 0.0
    sig["comment_ratio"] = round(ratio, 3)
    if ratio > 0.45:
        q -= 0.1
        notes.append("comment-heavy relative to code")

    assigns = len(re.findall(r"\b\w+\s*=", text))
    sig["assignment_count"] = assigns
    if assigns > 14:
        q -= 0.08
        notes.append("many intermediate variables (possible over-engineering)")

    return _clamp01(q), _dedupe_preserve(notes), sig


def _python_json_quality(text: str) -> tuple[float, list[str], dict[str, Any]]:
    """Prefer clear function + precise errors; penalize bare except / pass."""
    notes: list[str] = []
    sig: dict[str, Any] = {}
    q = 1.0

    has_def = bool(re.search(r"^\s*def\s+\w+\s*\(", text, re.MULTILINE))
    sig["has_function"] = has_def
    if not has_def:
        q -= 0.12
        notes.append("no function definition (prefer a named parse helper)")

    if re.search(r"except\s*:", text):
        q -= 0.12
        notes.append("bare except clause (harder to reason about)")

    if re.search(r"except\s+[^:\n]+:\s*\n\s*pass\b", text):
        q -= 0.1
        notes.append("except block swallows errors with pass")

    lines = _non_empty_lines(text)
    sig["line_count"] = len(lines)
    if len(lines) > 45:
        q -= 0.08
        notes.append("long utility for a small task")

    return _clamp01(q), _dedupe_preserve(notes), sig


def _writing_quality(prompt: PromptCase, text: str) -> tuple[float, list[str], dict[str, Any]]:
    """Concision + flow heuristics (correctness handled separately)."""
    notes: list[str] = []
    stripped = text.strip()
    words = stripped.split()
    n_words = len(words)
    sig: dict[str, Any] = {"word_count": n_words}
    q = 1.0

    if n_words > 900:
        q -= 0.12
        notes.append("very long response (possible verbosity)")
    elif n_words > 550:
        q -= 0.05
        notes.append("somewhat long response")

    sents = re.split(r"(?<=[.!?])\s+", stripped)
    sents = [s for s in sents if s.strip()]
    if sents:
        lens = [len(s.split()) for s in sents]
        avg = sum(lens) / len(lens)
        sig["avg_sentence_words"] = round(avg, 2)
        if avg > 35:
            q -= 0.08
            notes.append("sentences tend to be long / dense")

    paras = [p for p in stripped.split("\n\n") if p.strip()]
    sig["paragraph_count"] = len(paras)
    if n_words > 120 and len(paras) < 2:
        q -= 0.06
        notes.append("little paragraph structure for a long answer")

    return _clamp01(q), _dedupe_preserve(notes), sig


def _reasoning_quality(text: str) -> tuple[float, list[str], dict[str, Any]]:
    """Step markers and progression."""
    notes: list[str] = []
    low = _lower(text)
    sig: dict[str, Any] = {}
    q = 1.0

    step_markers = len(
        re.findall(
            r"\b(first|second|third|next|therefore|thus|because|so that|step\s*\d)\b",
            low,
        )
    )
    sig["step_markers"] = step_markers
    if len(text.split()) > 80 and step_markers < 2:
        q -= 0.1
        notes.append("limited step/connector language for a long answer")

    numbered = len(re.findall(r"(?m)^\s*\d+[\.)]\s+", text))
    sig["numbered_lines"] = numbered
    if numbered >= 2:
        q = min(1.0, q + 0.05)

    return _clamp01(q), _dedupe_preserve(notes), sig


def _general_quality(text: str) -> tuple[float, list[str], dict[str, Any]]:
    """Default: avoid extreme verbosity."""
    words = text.split()
    n = len(words)
    notes: list[str] = []
    q = 1.0
    if n > 700:
        q -= 0.1
        notes.append("unusually long general response")
    return _clamp01(q), _dedupe_preserve(notes), {}


def validate_fastapi_health(text: str) -> ValidationResult:
    """fastapi_health_endpoint: FastAPI + /health JSON, not Flask."""
    t = text
    low = _lower(t)
    issues: list[str] = []
    signals: dict[str, Any] = {}

    flask_hit = bool(
        re.search(r"\bfrom\s+flask\b", low)
        or re.search(r"\bimport\s+flask\b", low)
        or re.search(r"\bFlask\s*\(", t)
    )
    signals["uses_flask"] = flask_hit
    if flask_hit:
        issues.append("used Flask instead of FastAPI (wrong framework)")

    fastapi_hit = bool(
        re.search(r"\bfrom\s+fastapi\s+import", low)
        or re.search(r"\bimport\s+fastapi\b", low)
        or re.search(r"\bFastAPI\s*\(", t)
    )
    signals["mentions_fastapi"] = fastapi_hit
    if not fastapi_hit:
        issues.append("missing FastAPI import or FastAPI() construction")

    app_def = bool(re.search(r"\bapp\s*=\s*FastAPI\s*\(", t))
    signals["defines_fastapi_app"] = app_def
    if not app_def:
        issues.append("missing app = FastAPI()")

    health = bool(
        re.search(r"""['"]/?health['"]""", t)
        or re.search(r"@app\.(get|route)\s*\(\s*['\"]/health", low)
        or re.search(r"path\s*=\s*['\"]/health", low)
    )
    signals["has_health_route"] = health
    if not health:
        issues.append("missing GET /health route or path")

    score = 1.0
    if flask_hit:
        score -= 0.5
    if not fastapi_hit:
        score -= 0.28
    if not app_def:
        score -= 0.18
    if not health:
        score -= 0.22
    corr = _clamp01(score)

    q_score, q_notes, q_sig = _fastapi_quality(t)
    signals.update({f"quality_{k}": v for k, v in q_sig.items()})

    return ValidationResult(
        correctness_score=corr,
        quality_score=q_score,
        issues=issues,
        quality_notes=q_notes,
        signals=signals,
    )


def validate_bash_ping_healthcheck(text: str) -> ValidationResult:
    """bash_ping_healthcheck: bash shebang, ping, 3 attempts, exit codes."""
    low = _lower(text)
    issues: list[str] = []
    signals: dict[str, Any] = {}

    shebang = bool(
        re.search(r"^#!\s*/.*\bbash\b", text, re.MULTILINE)
        or re.search(r"^#!\s*/usr/bin/env\s+bash\s*$", text, re.MULTILINE)
    )
    signals["has_bash_shebang"] = shebang
    if not shebang:
        issues.append("missing #!/bin/bash (or env bash) shebang")

    ping = "ping" in low
    signals["mentions_ping"] = ping
    if not ping:
        issues.append("missing ping command")

    ping_invocations = len(re.findall(r"\bping\b", low))
    three = bool(
        re.search(r"-c\s*3\b", low)
        or re.search(r"-n\s*3\b", low)
        or re.search(r"count\s*=\s*3", low)
        or re.search(r"\b3\s+times\b", low)
        or re.search(r"\bseq\s+3\b", low)
        or re.search(r"\bfor\s+", low)
        or re.search(r"\bwhile\s+", low)
        or ping_invocations >= 3
    )
    signals["suggests_three_or_loop"] = three
    if not three:
        issues.append("no clear 3-ping pattern, loop, or -c 3/-n 3")

    exits = bool(
        re.search(r"\bexit\s+[01]\b", low)
        or re.search(r"\|\|\s*exit\s+1", low)
        or re.search(r"&&\s*exit\s+0", low)
    )
    signals["uses_exit_codes"] = exits
    if not exits:
        issues.append("missing explicit exit 0 / exit 1 (or || exit) pattern")

    score = 1.0
    if not shebang:
        score -= 0.12
    if not ping:
        score -= 0.35
    if not three:
        score -= 0.22
    if not exits:
        score -= 0.18
    corr = _clamp01(score)

    q_score, q_notes, q_sig = _bash_quality(text)
    signals.update({f"quality_{k}": v for k, v in q_sig.items()})

    return ValidationResult(
        correctness_score=corr,
        quality_score=q_score,
        issues=issues,
        quality_notes=q_notes,
        signals=signals,
    )


def validate_python_json_parser(text: str) -> ValidationResult:
    """json_parser_utility: json import, json.loads, ValueError."""
    low = _lower(text)
    issues: list[str] = []
    signals: dict[str, Any] = {}

    imp = bool(re.search(r"\bimport\s+json\b", low) or re.search(r"\bfrom\s+json\s+import", low))
    signals["imports_json"] = imp
    if not imp:
        issues.append("missing import json")

    loads = "json.loads" in low
    signals["calls_json_loads"] = loads
    if not loads:
        issues.append("missing json.loads call")

    verr = bool(re.search(r"\bValueError\b", text))
    signals["mentions_valueerror"] = verr
    if not verr:
        issues.append("missing ValueError (raise or documentation)")

    score = 1.0
    if not imp:
        score -= 0.3
    if not loads:
        score -= 0.35
    if not verr:
        score -= 0.25
    corr = _clamp01(score)

    q_score, q_notes, q_sig = _python_json_quality(text)
    signals.update({f"quality_{k}": v for k, v in q_sig.items()})

    return ValidationResult(
        correctness_score=corr,
        quality_score=q_score,
        issues=issues,
        quality_notes=q_notes,
        signals=signals,
    )


def validate_writing(prompt: PromptCase, text: str) -> ValidationResult:
    """Correctness: length, repetition, bullets; quality: concision, flow."""
    issues: list[str] = []
    signals: dict[str, bool | int | float] = {}
    stripped = text.strip()
    words = stripped.split()
    n_words = len(words)

    if n_words < 8:
        issues.append("response very short relative to typical writing tasks")
        signals["min_length_ok"] = False
    else:
        signals["min_length_ok"] = True

    hints = prompt.scoring_hints or {}
    mn = hints.get("min_words")
    if mn is not None and n_words < int(mn):
        issues.append(f"below scoring hint min_words ({mn})")
        signals["hint_min_words"] = False
    else:
        signals["hint_min_words"] = True

    sentences = re.split(r"(?<=[.!?])\s+", stripped)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
    dup = max((sentences.count(s) for s in set(sentences)), default=0)
    signals["repetition_ok"] = dup < 3
    if dup >= 3:
        issues.append("highly repetitive sentences detected")

    if re.search(r"\b(list|bullet|outline)\b", _lower(prompt.prompt)):
        bullets = len(re.findall(r"(?m)^\s*[-*•]\s+", text))
        signals["requested_bullets_present"] = bullets >= 2
        if bullets < 2:
            issues.append("prompt asked for list/bullets but few bullet lines found")
    else:
        signals["requested_bullets_present"] = True

    c_score = 1.0
    if n_words < 8:
        c_score -= 0.25
    if mn is not None and n_words < int(mn):
        c_score -= 0.15
    if dup >= 3:
        c_score -= 0.2
    if not signals.get("requested_bullets_present", True):
        c_score -= 0.12
    corr = _clamp01(c_score)

    q_score, q_notes, q_sig = _writing_quality(prompt, text)
    signals.update(q_sig)

    return ValidationResult(
        correctness_score=corr,
        quality_score=q_score,
        issues=issues,
        quality_notes=q_notes,
        signals=signals,
    )


def validate_general(prompt: PromptCase, text: str) -> ValidationResult:
    """Non-empty, minimal length, truncation heuristic."""
    issues: list[str] = []
    signals: dict[str, bool] = {}
    stripped = text.strip()
    if not stripped:
        return ValidationResult(
            0.0,
            quality_score=0.0,
            issues=["empty output"],
            quality_notes=[],
            signals={"nonempty": False},
        )

    signals["nonempty"] = True
    words = stripped.split()
    n_words = len(words)
    if n_words < 5:
        issues.append("very few words (possible non-answer)")
        signals["min_words_ok"] = False
    else:
        signals["min_words_ok"] = True

    trunc = stripped.endswith("```") and stripped.count("```") % 2 == 1
    signals["likely_truncated_fence"] = trunc
    if trunc:
        issues.append("possible truncated fenced code (unbalanced ```)")

    tail = stripped[-40:].lower()
    if re.search(r"\b(as follows|below is|here'?s)\s*$", tail):
        signals["ends_abruptly"] = True
        issues.append("ends with setup phrase without following content")
    else:
        signals["ends_abruptly"] = False

    score = 1.0
    if n_words < 5:
        score -= 0.35
    if trunc:
        score -= 0.15
    if signals["ends_abruptly"]:
        score -= 0.12
    corr = _clamp01(score)

    q_score, q_notes, _ = _general_quality(text)

    return ValidationResult(
        correctness_score=corr,
        quality_score=q_score,
        issues=issues,
        quality_notes=q_notes,
        signals=signals,
    )


def validate_reasoning(prompt: PromptCase, text: str) -> ValidationResult:
    """Reasoning: correctness from general + structure; quality from step markers."""
    base = validate_general(prompt, text)
    structure = bool(re.search(r"(?m)^\s*[-*•]\s+", text) or "\n\n" in text)
    base.signals["has_some_structure"] = structure
    if not structure and len(text.split()) > 40:
        base.issues.append("long reasoning with little structure (no bullets/paragraphs)")
        base.correctness_score = _clamp01(base.correctness_score - 0.1)
    base.issues = _dedupe_preserve(base.issues)

    q_score, q_notes, q_sig = _reasoning_quality(text)
    # blend reasoning quality with general
    base.quality_score = _clamp01(0.55 * base.quality_score + 0.45 * q_score)
    base.quality_notes = _dedupe_preserve(base.quality_notes + q_notes)
    base.signals.update(q_sig)
    return base


def validate_output(prompt: PromptCase, output: str) -> ValidationResult:
    """Dispatch validators by prompt name (code) and category."""
    name = prompt.name
    cat = prompt.category

    if cat == "code":
        if name == "fastapi_health_endpoint":
            return validate_fastapi_health(output)
        if name == "bash_ping_healthcheck":
            return validate_bash_ping_healthcheck(output)
        if name == "json_parser_utility":
            return validate_python_json_parser(output)
        g = validate_general(prompt, output)
        codeish = bool(
            re.search(r"\b(def|class|import|#!/)\b", output)
            or "```" in output
            or "{" in output
        )
        g.signals["codeish"] = codeish
        if not codeish and len(output.strip()) > 30:
            g.issues.append("code task but little recognizable code structure")
            g.correctness_score = _clamp01(g.correctness_score - 0.15)
        g.issues = _dedupe_preserve(g.issues)
        # generic code prompt: quality from length / structure
        q_score, q_notes, _ = _general_quality(output)
        g.quality_score = _clamp01(0.5 * g.quality_score + 0.5 * q_score)
        g.quality_notes = _dedupe_preserve(g.quality_notes + q_notes)
        return g

    if cat == "writing":
        return validate_writing(prompt, output)
    if cat == "reasoning":
        return validate_reasoning(prompt, output)
    return validate_general(prompt, output)
