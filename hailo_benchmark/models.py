from __future__ import annotations

from pydantic import BaseModel, Field
from typing import Any


class PromptCase(BaseModel):
    name: str
    prompt: str
    category: str = "general"
    difficulty: float = 1.0
    tags: list[str] = Field(default_factory=list)
    scoring_hints: dict[str, Any] = Field(default_factory=dict)


class BenchmarkResult(BaseModel):
    model: str
    prompt_name: str
    prompt_category: str
    prompt_text: str
    repeat_index: int
    wall_time: float
    server_time: float
    eval_count: int
    tokens_per_second: float
    output_text: str
    output_preview: str
    done: bool = True
    done_reason: str | None = None
    response_json: dict[str, Any] = Field(default_factory=dict)
    quality_scores: dict[str, float] = Field(default_factory=dict)
    quality_score_total: float = 0.0
    latency_score: float = 0.0
    composite_score: float = 0.0


class ModelSummary(BaseModel):
    model: str
    avg_time: float
    median_time: float
    min_time: float
    max_time: float
    avg_tps: float
    avg_quality: float
    avg_latency_score: float
    avg_composite_score: float
    prompt_category_scores: dict[str, float] = Field(default_factory=dict)
    recommended_for: list[str] = Field(default_factory=list)
