from __future__ import annotations

from hailo_benchmark.models import PromptCase
from hailo_benchmark.scoring import score_output
from hailo_benchmark.validation import (
    validate_bash_ping_healthcheck,
    validate_fastapi_health,
    validate_output,
)


def _fp_prompt() -> PromptCase:
    return PromptCase(
        name="fastapi_health_endpoint",
        category="code",
        prompt="Write a minimal FastAPI app with GET /health returning JSON status and service.",
    )


def test_flask_detected_and_penalized_vs_fastapi() -> None:
    flask_wrong = """
from flask import Flask
app = Flask(__name__)

@app.get("/health")
def health():
    return {"status": "ok", "service": "test"}
"""
    fastapi_ok = """
from fastapi import FastAPI
app = FastAPI()

@app.get("/health")
def health():
    return {"status": "ok", "service": "test"}
"""
    p = _fp_prompt()
    bad = validate_fastapi_health(flask_wrong)
    good = validate_fastapi_health(fastapi_ok)
    assert bad.signals["uses_flask"] is True
    assert good.signals["uses_flask"] is False
    assert bad.correctness_score < good.correctness_score
    assert any("Flask" in i for i in bad.issues)

    s_bad = score_output(p.category, p.prompt, flask_wrong, prompt=p)
    s_ok = score_output(p.category, p.prompt, fastapi_ok, prompt=p)
    assert s_bad["total"] < s_ok["total"]
    assert s_bad["validation_correctness"] < s_ok["validation_correctness"]


def test_bash_incomplete_scores_lower_than_complete() -> None:
    p = PromptCase(
        name="bash_ping_healthcheck",
        category="code",
        prompt="Ping 3 times, exit 0/1.",
    )
    weak = "echo hello\n"
    strong = """#!/bin/bash
for i in 1 2 3; do ping -c 1 127.0.0.1 || exit 1; done
exit 0
"""
    assert validate_bash_ping_healthcheck(weak).correctness_score < validate_bash_ping_healthcheck(
        strong
    ).correctness_score
    s_w = score_output(p.category, p.prompt, weak, prompt=p)
    s_s = score_output(p.category, p.prompt, strong, prompt=p)
    assert s_w["total"] < s_s["total"]


def test_json_parser_validator_expectations() -> None:
    p = PromptCase(
        name="json_parser_utility",
        category="code",
        prompt="Parse JSON string, raise ValueError on bad input.",
    )
    good = """
import json
def parse(s: str) -> dict:
    try:
        return json.loads(s)
    except json.JSONDecodeError as e:
        raise ValueError(f"bad json: {e}") from e
"""
    bad = "def parse(s):\n    return {}\n"
    vg = validate_output(p, good)
    vb = validate_output(p, bad)
    assert vg.correctness_score > vb.correctness_score


def test_shape_only_blend_matches_shape_total() -> None:
    p = _fp_prompt()
    flask_out = "from flask import Flask\napp=Flask(__name__)\n"
    s = score_output(
        p.category,
        p.prompt,
        flask_out,
        prompt=p,
        shape_weight=1.0,
        correctness_weight=0.0,
        quality_weight=0.0,
    )
    assert s["validation_correctness"] < 80.0
    assert abs(s["total"] - s["shape_total"]) < 1e-6


def test_score_output_includes_issues_list() -> None:
    p = _fp_prompt()
    out = score_output(p.category, p.prompt, "from flask import Flask", prompt=p)
    assert isinstance(out["validation_issues"], list)
    assert "total" in out and "shape_total" in out
