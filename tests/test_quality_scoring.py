"""Graded quality_score vs correctness within validation; three-way blend."""

from __future__ import annotations

from hailo_benchmark.models import PromptCase
from hailo_benchmark.scoring import score_output
from hailo_benchmark.validation import validate_bash_ping_healthcheck, validate_fastapi_health


def _fp() -> PromptCase:
    return PromptCase(
        name="fastapi_health_endpoint",
        category="code",
        prompt="Minimal FastAPI GET /health JSON.",
    )


def test_two_correct_fastapi_minimal_beats_bloated() -> None:
    minimal = """
from fastapi import FastAPI
app = FastAPI()

@app.get("/health")
def health():
    return {"status": "ok", "service": "api"}
"""
    bloated = """
from fastapi import FastAPI, Depends
from fastapi import APIRouter

router = APIRouter()

def get_settings():
    return {}

@router.get("/health")
def health(settings: dict = Depends(get_settings)):
    return {"status": "ok", "service": "api"}

app = FastAPI()
app.include_router(router)
"""
    p = _fp()
    vm = validate_fastapi_health(minimal)
    vb = validate_fastapi_health(bloated)
    assert vm.correctness_score >= 0.99
    assert vb.correctness_score >= 0.99
    assert vm.quality_score > vb.quality_score

    sm = score_output(p.category, p.prompt, minimal, prompt=p)
    sb = score_output(p.category, p.prompt, bloated, prompt=p)
    assert sm["validation_quality"] > sb["validation_quality"]
    assert sm["total"] > sb["total"]


def test_two_correct_bash_concise_beats_verbose() -> None:
    concise = """#!/bin/bash
for i in 1 2 3; do ping -c 1 127.0.0.1 || exit 1; done
exit 0
"""
    verbose = """#!/bin/bash
# This script pings three times
# Author: bench
# Step one
x=1
y=2
z=3
ping -c 1 127.0.0.1 || exit 1
ping -c 1 127.0.0.1 || exit 1
ping -c 1 127.0.0.1 || exit 1
exit 0
"""
    p = PromptCase(name="bash_ping_healthcheck", category="code", prompt="ping x3")
    vc = validate_bash_ping_healthcheck(concise)
    vv = validate_bash_ping_healthcheck(verbose)
    assert vc.correctness_score >= 0.9
    assert vv.correctness_score >= 0.9
    assert vc.quality_score > vv.quality_score

    sc = score_output(
        p.category,
        p.prompt,
        concise,
        prompt=p,
        shape_weight=0.25,
        correctness_weight=0.25,
        quality_weight=0.5,
    )
    sv = score_output(
        p.category,
        p.prompt,
        verbose,
        prompt=p,
        shape_weight=0.25,
        correctness_weight=0.25,
        quality_weight=0.5,
    )
    assert sc["validation_quality"] > sv["validation_quality"]
    assert sc["total"] > sv["total"]


def test_incorrect_flask_below_both_correct_fastapi() -> None:
    p = _fp()
    wrong = """
from flask import Flask
app = Flask(__name__)
@app.get("/health")
def h():
    return {"status": "ok", "service": "x"}
"""
    right_min = """
from fastapi import FastAPI
app = FastAPI()
@app.get("/health")
def h():
    return {"status": "ok", "service": "x"}
"""
    sw = score_output(p.category, p.prompt, wrong, prompt=p)
    sr = score_output(p.category, p.prompt, right_min, prompt=p)
    assert sw["total"] < sr["total"]
    assert sw["validation_correctness"] < sr["validation_correctness"]


def test_quality_notes_populated_for_bloated_fastapi() -> None:
    bloated = """
from fastapi import FastAPI, Depends
from fastapi import APIRouter
router = APIRouter()
@router.get("/health")
def h(x: dict = Depends(lambda: {})):
    return {"status": "ok", "service": "api"}
app = FastAPI()
app.include_router(router)
"""
    v = validate_fastapi_health(bloated)
    assert v.quality_notes
