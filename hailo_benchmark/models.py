from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator


class SystemPromptsConfig(BaseModel):
    default: str = ""
    categories: dict[str, str] = Field(default_factory=dict)


class PromptCase(BaseModel):
    name: str
    prompt: str
    category: str = "general"
    difficulty: float = 1.0
    """Legacy numeric difficulty (0–1-ish); used to infer ``difficulty_band`` when unset."""
    difficulty_band: Literal["easy", "medium", "hard"] = "medium"
    signal_band: Literal["low", "medium", "high"] = "medium"
    weight: float | None = None
    """If set, used as prompt weight; if None, derived from difficulty_band × signal_band."""
    tags: list[str] = Field(default_factory=list)
    scoring_hints: dict[str, Any] = Field(default_factory=dict)
    system_prompt: str | None = None
    template_vars: dict[str, Any] = Field(default_factory=dict)

    def effective_weight(self) -> float:
        if self.weight is not None:
            return max(1e-6, float(self.weight))
        grid: dict[tuple[str, str], float] = {
            ("easy", "low"): 0.5,
            ("easy", "medium"): 0.65,
            ("easy", "high"): 0.85,
            ("medium", "low"): 0.65,
            ("medium", "medium"): 1.0,
            ("medium", "high"): 1.35,
            ("hard", "low"): 0.85,
            ("hard", "medium"): 1.35,
            ("hard", "high"): 2.0,
        }
        return float(grid.get((self.difficulty_band, self.signal_band), 1.0))

    @model_validator(mode="after")
    def _infer_difficulty_band_from_legacy_float(self) -> PromptCase:
        if self.difficulty_band != "medium":
            return self
        if self.difficulty == 1.0:
            return self
        if self.difficulty < 0.45:
            return self.model_copy(update={"difficulty_band": "easy"})
        if self.difficulty > 0.75:
            return self.model_copy(update={"difficulty_band": "hard"})
        return self


class BenchmarkResult(BaseModel):
    model: str
    prompt_name: str
    prompt_category: str
    prompt_text: str
    repeat_index: int
    wall_time: float
    server_time: float
    eval_count: int
    """Server-side tokens/sec (eval_count / server_time)."""
    tokens_per_second: float
    wall_tokens_per_second: float = 0.0
    server_tokens_per_second: float = 0.0
    output_text: str
    output_preview: str
    done: bool = True
    done_reason: str | None = None
    response_json: dict[str, Any] = Field(default_factory=dict)
    quality_scores: dict[str, Any] = Field(default_factory=dict)
    quality_score_total: float = 0.0
    latency_score: float = 0.0
    composite_score: float = 0.0
    is_warmup: bool = False
    is_cold_run: bool = True
    is_warm_run: bool = False
    resolved_system_prompt: str | None = None
    latency_basis: Literal["wall", "server"] = "wall"
    prompt_weight: float = 1.0
    computed_signal_score: float | None = None
    difficulty_band: Literal["easy", "medium", "hard"] = "medium"
    signal_band: Literal["low", "medium", "high"] = "medium"


class ModelSummary(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str
    aggregation_mode: str = "per_prompt"
    n_prompts: int = 0
    avg_wall_time: float = 0.0
    median_wall_time: float = 0.0
    min_wall_time: float = 0.0
    max_wall_time: float = 0.0
    avg_server_time: float = 0.0
    median_server_time: float = 0.0
    avg_wall_tokens_per_second: float = 0.0
    avg_server_tokens_per_second: float = 0.0
    avg_tps: float = 0.0
    avg_quality: float = 0.0
    avg_latency_score: float = 0.0
    avg_composite_score: float = 0.0
    prompt_category_scores: dict[str, float] = Field(default_factory=dict)
    recommended_for: list[str] = Field(default_factory=list)
    avg_time_cold: float | None = None
    median_time_cold: float | None = None
    avg_time_warm: float | None = None
    median_time_warm: float | None = None
    std_wall_time: float | None = None
    std_composite: float | None = None
    row_pooled_ci95_composite_low: float | None = None
    row_pooled_ci95_composite_high: float | None = None
    bootstrap_ci95_composite_low: float | None = None
    bootstrap_ci95_composite_high: float | None = None
    bootstrap_samples_used: int = 0
    latency_basis: str = "wall"
    inferential_bootstrap_ci_applicable: bool = False
    inferential_bootstrap_ci_estimand: str | None = None
    inferential_bootstrap_ci_omitted_reason: str | None = None
    row_pooled_ci_scope_note: str = ""
    row_dataset_source: Literal["raw", "derived"] = "raw"

    @computed_field
    @property
    def avg_time(self) -> float:
        return self.avg_wall_time

    @computed_field
    @property
    def median_time(self) -> float:
        return self.median_wall_time

    @computed_field
    @property
    def min_time(self) -> float:
        return self.min_wall_time

    @computed_field
    @property
    def max_time(self) -> float:
        return self.max_wall_time

    @computed_field
    @property
    def std_time(self) -> float | None:
        return self.std_wall_time

    @computed_field
    @property
    def ci95_composite_low(self) -> float | None:
        return self.bootstrap_ci95_composite_low

    @computed_field
    @property
    def ci95_composite_high(self) -> float | None:
        return self.bootstrap_ci95_composite_high


class PairwiseMetricCompare(BaseModel):
    metric: str
    winner: str | None = None
    loser: str | None = None
    margin: float = 0.0
    is_tie: bool = False
    margin_is_meaningful: bool = False
    model_a_value: float = 0.0
    model_b_value: float = 0.0


class PairwiseComparisonRecord(BaseModel):
    model_a: str
    model_b: str
    scope: Literal["overall", "category"]
    category: str | None = None
    comparisons: list[PairwiseMetricCompare] = Field(default_factory=list)
    composite_winner: str | None = None
    composite_is_tie: bool = False
    per_prompt_wins_a: float = 0.0
    per_prompt_wins_b: float = 0.0
    per_prompt_ties: float = 0.0
    per_prompt_meaningful_wins_a: float = 0.0
    per_prompt_meaningful_wins_b: float = 0.0


class RankingEntry(BaseModel):
    model: str
    score: float


class PromptWinnerRecord(BaseModel):
    prompt_name: str
    category: str
    winner: str
    runner_up: str | None = None
    winning_score: float
    margin_over_runner_up: float
    is_tie: bool = False
    margin_is_meaningful: bool = False
    ranking: list[RankingEntry] = Field(default_factory=list)
    prompt_weight: float = 1.0
    difficulty_band: str = "medium"
    signal_band: str = "medium"
    computed_signal_score: float | None = None


class OutputPairDiff(BaseModel):
    model_a: str
    model_b: str
    similarity_ratio: float
    token_overlap: float
    line_overlap: float
    interpretation: str


class PromptOutputDiffs(BaseModel):
    prompt_name: str
    category: str
    pairs: list[OutputPairDiff] = Field(default_factory=list)


class TaskRecommendation(BaseModel):
    task: str
    best_model: str
    runner_up: str | None
    avg_composite: float
    avg_quality: float
    avg_wall_time: float
    avg_server_time: float
    avg_wall_tokens_per_second: float
    avg_server_tokens_per_second: float
    notes: str


class ExecutiveSummaryLines(BaseModel):
    deploy_one: str
    best_coding: str
    best_writing: str
    best_balanced: str
    fastest_acceptable: str
