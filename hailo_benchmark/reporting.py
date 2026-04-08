from __future__ import annotations

import json
from pathlib import Path

from jinja2 import Template
from weasyprint import HTML

from hailo_benchmark.models import ModelSummary
from hailo_benchmark.provenance import short_hash
from hailo_benchmark.rendering import render_markdown_fragment, render_output_block
from hailo_benchmark.utils import load_run_dataset_jsonl

REPORT_TEMPLATE = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <style>
    @page { size: A4; margin: 18mm; }
    body { font-family: sans-serif; font-size: 10.5pt; color: #111; }
    h1, h2, h3 { margin-bottom: 0.2em; }
    h1 { font-size: 22pt; }
    h2 { font-size: 16pt; border-bottom: 1px solid #ccc; padding-bottom: 4px; margin-top: 24px; }
    h3 { font-size: 13pt; margin-top: 20px; }
    table { border-collapse: collapse; width: 100%; margin: 8px 0 16px 0; font-size: 9.5pt; }
    th, td { border: 1px solid #ccc; padding: 5px 7px; vertical-align: top; }
    th { background: #efefef; text-align: left; }
    .small { color: #555; font-size: 9pt; }
    .chart { margin: 10px 0 18px 0; page-break-inside: avoid; }
    .chart img { width: 100%; max-width: 700px; }
    .output-block { border: 1px solid #ddd; padding: 10px; margin: 10px 0 18px 0; background: #fafafa; page-break-inside: avoid; }
    code, pre { font-family: monospace; }
    pre {
      white-space: pre-wrap;
      word-wrap: break-word;
      font-size: 9pt;
      line-height: 1.35;
      overflow-wrap: anywhere;
      margin: 0.6em 0;
    }
    .markdown-body { font-size: 10.5pt; }
    .markdown-body p { margin: 0.35em 0; }
    .markdown-body pre code { font-size: inherit; background: transparent; padding: 0; }
    /* Downgrade accidental ATX headings inside model/prompt HTML (defense in depth). */
    .markdown-body h1 { font-size: 12pt; font-weight: 600; margin: 0.4em 0; border: none; }
    .markdown-body h2 { font-size: 11pt; font-weight: 600; margin: 0.35em 0; border: none; padding: 0; }
    .markdown-body h3 { font-size: 10.5pt; font-weight: 600; margin: 0.3em 0; }
    .markdown-body h4 { font-size: 10pt; font-weight: 600; margin: 0.25em 0; }
    .markdown-body ul, .markdown-body ol { margin: 0.35em 0 0.5em 1.2em; }
    .markdown-body table { font-size: 9.5pt; }
    .exec { background: #f6f8fa; border-left: 4px solid #0366d6; padding: 10px 12px; margin: 12px 0; }
  </style>
</head>
<body>
  <h1>{{ report_title }}</h1>
  <p class="small">Generated from {{ input_dir }}</p>
  {% if provenance_hash_summary %}
  <p class="small"><strong>Provenance hashes (abbrev.):</strong> {{ provenance_hash_summary }}</p>
  {% endif %}
  {% if rescore_note %}
  <p class="small"><strong>Rescore:</strong> {{ rescore_note }}</p>
  {% endif %}
  {% if audit_trail_summary %}
  <p class="small"><strong>Audit trail (summary):</strong> {{ audit_trail_summary }}</p>
  {% endif %}

  <h2>Run provenance</h2>
  <p class="small">{{ provenance_text }}</p>

  <h2>Executive summary</h2>
  <div class="exec">
    <p>{{ executive.deploy_one }}</p>
    <p><strong>Best for coding:</strong> {{ executive.best_coding }}</p>
    <p><strong>Best for writing:</strong> {{ executive.best_writing }}</p>
    <p><strong>Best balanced:</strong> {{ executive.best_balanced }}</p>
    <p><strong>Fastest acceptable:</strong> {{ executive.fastest_acceptable }}</p>
  </div>

  <h2>Methodology (scoring)</h2>
  <p class="small">
    Quality scores blend heuristic shape (format signals) with lightweight task validation
    (see Semantic validation below); they are not full correctness proofs (see README).
    Composite blends quality (default 70%) with log-scaled latency (30%) using the
    <strong>latency basis</strong> from run metadata (wall clock vs server-reported duration).
    <strong>Aggregation:</strong> summaries use weighted means: each scored row carries a
    <code>prompt_weight</code> (explicit or derived from difficulty/signal bands). Per-prompt mode
    averages repeats within a prompt, then combines prompts with those weights; per-row mode weights
    each row by its prompt&rsquo;s weight.
    <strong>Ties:</strong> within epsilon on composite; wins and pairwise highlights distinguish ties
    from meaningful margins.
    <strong>Row dataset:</strong> summaries are computed from <code>row_dataset_source</code> in
    summary.json (<code>raw</code> = immutable capture; <code>derived</code> = post-regenerate
    scored rows in derived_results.jsonl when present).
  </p>
  <p class="small"><strong>Row dataset for this report:</strong> {{ row_dataset_methodology }}</p>
  <p class="small"><strong>Uncertainty (composite):</strong> {{ methodology_uncertainty }}</p>
  <p class="small">
    <strong>Semantic validation:</strong> quality blends heuristic shape, task correctness
    (requirements), and graded quality (how cleanly met). Weights:
    <code>shape_weight</code>, <code>correctness_weight</code>, <code>quality_weight</code>
    (CLI <code>--shape-weight</code>, <code>--correctness-weight</code>, <code>--quality-weight</code>).
    Per-output Validation lists correctness, quality, blend weights, issues, and quality notes.
  </p>

  <h2>Warm vs cold runs</h2>
  <p class="small">
    Cold = first scored repeat per model/prompt; warm = later repeats. Wall times are client-side;
    server duration may differ. Warmup runs may be excluded from aggregates per metadata.
  </p>

  <h2>Prompt importance &amp; signal</h2>
  <p class="small">
    Each prompt has a weight (importance), optional <code>difficulty_band</code> /
    <code>signal_band</code> in prompt JSON, and a deterministic <em>computed_signal_score</em>
    (cross-model spread, output similarity, speed heuristic). Low score = little discrimination
    across models on this run (surfaced only; prompts are not dropped).
    {% if prompt_weight_profile_digest %}
    <strong>Weight profile digest (provenance):</strong> <code>{{ prompt_weight_profile_digest }}</code>
    {% endif %}
  </p>
  {% if top_contributing_prompts %}
  <h3>Highest-weight prompts (top {{ top_contributing_prompts|length }})</h3>
  <table>
    <thead>
      <tr>
        <th>Prompt</th>
        <th>Category</th>
        <th>Weight</th>
        <th>Difficulty</th>
        <th>Signal</th>
        <th>Comp. signal</th>
      </tr>
    </thead>
    <tbody>
      {% for p in top_contributing_prompts %}
      <tr>
        <td>{{ p.name }}</td>
        <td>{{ p.category }}</td>
        <td>{{ p.effective_weight }}</td>
        <td>{{ p.difficulty_band }}</td>
        <td>{{ p.signal_band }}</td>
        <td>{{ p.computed_signal_score if p.computed_signal_score is not none else "—" }}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>
  {% endif %}
  {% if lowest_signal_prompts %}
  <h3>Lowest computed-signal prompts (bottom {{ lowest_signal_prompts|length }})</h3>
  <table>
    <thead>
      <tr>
        <th>Prompt</th>
        <th>Category</th>
        <th>Weight</th>
        <th>Comp. signal</th>
      </tr>
    </thead>
    <tbody>
      {% for p in lowest_signal_prompts %}
      <tr>
        <td>{{ p.name }}</td>
        <td>{{ p.category }}</td>
        <td>{{ p.effective_weight }}</td>
        <td>{{ p.computed_signal_score if p.computed_signal_score is not none else "—" }}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>
  {% endif %}
  {% if not top_contributing_prompts and not lowest_signal_prompts %}
  <p class="small">No prompt weight profiles in run_metadata for this directory.</p>
  {% endif %}

  <h2>Overall ranking</h2>
  <table>
    <thead>
      <tr>
        <th>Rank</th>
        <th>Model</th>
        <th>Composite</th>
        <th>Quality</th>
        <th>Wall (s)</th>
        <th>Server (s)</th>
        <th>srv TPS</th>
        <th>Aggr.</th>
        <th>#P</th>
        <th>Cold</th>
        <th>Warm</th>
        <th>σ comp</th>
        <th>Inf. boot CI</th>
        <th>Rec.</th>
      </tr>
    </thead>
    <tbody>
      {% for s in summaries %}
      <tr>
        <td>{{ loop.index }}</td>
        <td>{{ s.model }}</td>
        <td>{{ "%.2f"|format(s.avg_composite_score) }}</td>
        <td>{{ "%.2f"|format(s.avg_quality) }}</td>
        <td>{{ "%.2f"|format(s.avg_wall_time) }}</td>
        <td>{{ "%.2f"|format(s.avg_server_time) }}</td>
        <td>{{ "%.2f"|format(s.avg_server_tokens_per_second) }}</td>
        <td>{{ s.aggregation_mode }}</td>
        <td>{{ s.n_prompts }}</td>
        <td>{{ s.avg_time_cold if s.avg_time_cold is not none else "—" }}</td>
        <td>{{ s.avg_time_warm if s.avg_time_warm is not none else "—" }}</td>
        <td>{{ s.std_composite if s.std_composite is not none else "—" }}</td>
        <td>
          {% if s.inferential_bootstrap_ci_applicable and s.bootstrap_ci95_composite_low is not none %}
            {{ "%.2f"|format(s.bootstrap_ci95_composite_low) }}–{{ "%.2f"|format(s.bootstrap_ci95_composite_high) }}
          {% else %}
            —
          {% endif %}
        </td>
        <td>{{ ", ".join(s.recommended_for) }}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>

  <h2>Best model by task</h2>
  <table>
    <thead>
      <tr>
        <th>Task</th>
        <th>Best</th>
        <th>Runner-up</th>
        <th>Avg composite</th>
        <th>Avg quality</th>
        <th>Wall (s)</th>
        <th>Server (s)</th>
        <th>srv TPS</th>
        <th>Notes</th>
      </tr>
    </thead>
    <tbody>
      {% for t in task_recs %}
      <tr>
        <td>{{ t.task }}</td>
        <td>{{ t.best_model }}</td>
        <td>{{ t.runner_up or "—" }}</td>
        <td>{{ "%.2f"|format(t.avg_composite) }}</td>
        <td>{{ "%.2f"|format(t.avg_quality) }}</td>
        <td>{{ "%.2f"|format(t.avg_wall_time) }}</td>
        <td>{{ "%.2f"|format(t.avg_server_time) }}</td>
        <td>{{ "%.2f"|format(t.avg_server_tokens_per_second) }}</td>
        <td class="small">{{ t.notes }}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>

  <h2>Head-to-head comparisons</h2>
  <p class="small">
    Aggregates follow the run&rsquo;s aggregation mode (weighted). Per-prompt win columns sum
    <code>prompt_weight</code> per prompt won (not integer counts). Ties use epsilon thresholds;
    meaningful wins exceed epsilon on composite. See JSON for per-metric breakdown.
  </p>
  <table>
    <thead>
      <tr>
        <th>Model A</th>
        <th>Model B</th>
        <th>Scope</th>
        <th>Category</th>
        <th>Comp. winner</th>
        <th>Comp tie</th>
        <th>Wgt wins A/B</th>
        <th>Wgt ties</th>
        <th>Wgt mean. A/B</th>
      </tr>
    </thead>
    <tbody>
      {% for p in pairwise_compact %}
      <tr>
        <td>{{ p.model_a }}</td>
        <td>{{ p.model_b }}</td>
        <td>{{ p.scope }}</td>
        <td>{{ p.category or "—" }}</td>
        <td>{{ p.composite_winner or "—" }}</td>
        <td>{{ p.composite_is_tie }}</td>
        <td>{{ p.per_prompt_wins_a }} / {{ p.per_prompt_wins_b }}</td>
        <td>{{ p.per_prompt_ties }}</td>
        <td>{{ p.per_prompt_meaningful_wins_a }} / {{ p.per_prompt_meaningful_wins_b }}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>

  <h2>Per-prompt winners</h2>
  <p class="small">Winner rule: highest mean composite; tie-break quality, then lower wall time.</p>
  <table>
    <thead>
      <tr>
        <th>Prompt</th>
        <th>Category</th>
        <th>Weight</th>
        <th>Diff.</th>
        <th>Sig.</th>
        <th>Comp.sig.</th>
        <th>Winner</th>
        <th>Runner-up</th>
        <th>Score</th>
        <th>Margin</th>
        <th>Tie</th>
        <th>Mean.</th>
      </tr>
    </thead>
    <tbody>
      {% for w in prompt_winners_rows %}
      <tr>
        <td>{{ w.prompt_name }}</td>
        <td>{{ w.category }}</td>
        <td>{{ "%.2f"|format(w.get("prompt_weight", 1.0)|float) }}</td>
        <td>{{ w.get("difficulty_band", "—") }}</td>
        <td>{{ w.get("signal_band", "—") }}</td>
        <td>
          {% if w.get("computed_signal_score") is not none %}
            {{ "%.2f"|format(w.get("computed_signal_score")|float) }}
          {% else %}
            —
          {% endif %}
        </td>
        <td>{{ w.winner }}</td>
        <td>{{ w.runner_up or "—" }}</td>
        <td>{{ "%.2f"|format(w.winning_score) }}</td>
        <td>{{ "%.2f"|format(w.margin_over_runner_up) }}</td>
        <td>{{ w.is_tie }}</td>
        <td>{{ w.margin_is_meaningful }}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>
  <p class="small">Total prompt wins by model: {{ win_counts_text }}</p>

  <h2>Output diff summaries</h2>
  <p class="small">
    Similarity uses Python <code>difflib.SequenceMatcher</code> plus token/line overlap on full text;
    shown prompts are a small sample. See <code>output_diffs.json</code> for the full sampled set.
  </p>
  {% for block in diff_blocks %}
    <h3>{{ block.prompt_name }} ({{ block.category }})</h3>
    {% for pair in block.pairs %}
      <p class="small">
        <strong>{{ pair.model_a }}</strong> vs <strong>{{ pair.model_b }}</strong>:
        similarity={{ "%.2f"|format(pair.similarity_ratio) }},
        token overlap={{ "%.2f"|format(pair.token_overlap) }},
        line overlap={{ "%.2f"|format(pair.line_overlap) }}.
        {{ pair.interpretation }}
      </p>
    {% endfor %}
  {% endfor %}

  <h2>Charts</h2>
  {% for chart in charts %}
  <div class="chart">
    <h3>{{ chart.title }}</h3>
    <p class="small">{{ chart.caption }}</p>
    <img src="{{ chart.path }}" alt="{{ chart.title }}">
  </div>
  {% endfor %}

  <h2>Model details</h2>
  {% for s in summaries %}
    <h3>{{ s.model }}</h3>
    <table>
      <tr><th>Average Time</th><td>{{ s.avg_time }}s</td></tr>
      <tr><th>Median Time</th><td>{{ s.median_time }}s</td></tr>
      <tr><th>Average TPS</th><td>{{ s.avg_tps }}</td></tr>
      <tr><th>Average Quality</th><td>{{ s.avg_quality }}</td></tr>
      <tr><th>Average Composite</th><td>{{ s.avg_composite_score }}</td></tr>
      <tr><th>Recommended For</th><td>{{ ", ".join(s.recommended_for) }}</td></tr>
      <tr><th>Category Scores</th><td>{{ s.prompt_category_scores }}</td></tr>
    </table>

    {% for result in grouped_results[s.model][:max_output_examples] %}
      <div class="output-block">
        <strong>Prompt:</strong> {{ result.prompt_name }} ({{ result.prompt_category }})<br>
        <span class="small">
          weight={{ "%.2f"|format(result.get("prompt_weight", 1.0)|float) }},
          difficulty={{ result.get("difficulty_band", "—") }},
          signal={{ result.get("signal_band", "—") }},
          comp_signal={% if result.get("computed_signal_score") is not none %}{{ "%.2f"|format(result.get("computed_signal_score")|float) }}{% else %}—{% endif %};
          wall_time={{ "%.2f"|format(result.wall_time) }}s,
          tps={{ "%.2f"|format(result.tokens_per_second) }},
          quality={{ "%.2f"|format(result.quality_score_total) }},
          composite={{ "%.2f"|format(result.composite_score) }},
          cold={{ result.is_cold_run }}, warm={{ result.is_warm_run }}, warmup={{ result.is_warmup }}
        </span>
        {% if result.resolved_system_prompt %}
        <h4>Resolved system prompt</h4>
        <div class="small markdown-body">{{ result.system_prompt_html | safe }}</div>
        {% endif %}
        <h4>Prompt Text</h4>
        <div class="markdown-body">{{ result.prompt_html | safe }}</div>
        <h4>Model Output</h4>
        <div class="markdown-body">{{ result.output_html | safe }}</div>
        {% set qs = result.quality_scores if result.quality_scores is mapping else {} %}
        <h4>Validation</h4>
        <ul class="small validation-list">
          <li><strong>Correctness:</strong> {{ qs.get("validation_correctness", "—") }} / 100</li>
          <li><strong>Quality (graded):</strong> {{ qs.get("validation_quality", "—") }} / 100</li>
          <li><strong>Shape (heuristic):</strong> {{ qs.get("shape_total", "—") }} / 100</li>
          <li><strong>Blend weights</strong> (shape / correctness / quality):
            {{ qs.get("shape_weight_used", "—") }} /
            {{ qs.get("correctness_weight_used", "—") }} /
            {{ qs.get("quality_weight_used", "—") }}
          </li>
          {% if qs.get("validation_issues") %}
          <li><strong>Correctness issues:</strong>
            <ul>
              {% for issue in qs["validation_issues"] %}
              <li>{{ issue | e }}</li>
              {% endfor %}
            </ul>
          </li>
          {% else %}
          <li><strong>Correctness issues:</strong> none flagged (or not recorded)</li>
          {% endif %}
          {% if qs.get("validation_quality_notes") %}
          <li><strong>Quality notes:</strong>
            <ul>
              {% for note in qs["validation_quality_notes"] %}
              <li>{{ note | e }}</li>
              {% endfor %}
            </ul>
          </li>
          {% endif %}
        </ul>
      </div>
    {% endfor %}
  {% endfor %}
</body>
</html>
"""


def _coerce_summary_item(item: dict) -> dict:
    if "avg_wall_time" in item:
        return item
    at = float(item.get("avg_time", 0.0))
    mt = float(item.get("median_time", at))
    return {
        "model": item["model"],
        "aggregation_mode": item.get("aggregation_mode", "per_row"),
        "n_prompts": int(item.get("n_prompts", 0)),
        "avg_wall_time": at,
        "median_wall_time": mt,
        "min_wall_time": float(item.get("min_time", 0.0)),
        "max_wall_time": float(item.get("max_time", 0.0)),
        "avg_server_time": float(item.get("avg_server_time", 0.0)),
        "median_server_time": float(item.get("median_server_time", 0.0)),
        "avg_wall_tokens_per_second": float(item.get("avg_wall_tokens_per_second", 0.0)),
        "avg_server_tokens_per_second": float(
            item.get("avg_server_tokens_per_second", item.get("avg_tps", 0.0))
        ),
        "avg_tps": float(item.get("avg_tps", 0.0)),
        "avg_quality": float(item.get("avg_quality", 0.0)),
        "avg_latency_score": float(item.get("avg_latency_score", 0.0)),
        "avg_composite_score": float(item.get("avg_composite_score", 0.0)),
        "prompt_category_scores": dict(item.get("prompt_category_scores", {})),
        "recommended_for": list(item.get("recommended_for", [])),
        "avg_time_cold": item.get("avg_time_cold"),
        "median_time_cold": item.get("median_time_cold"),
        "avg_time_warm": item.get("avg_time_warm"),
        "median_time_warm": item.get("median_time_warm"),
        "std_wall_time": item.get("std_time"),
        "std_composite": item.get("std_composite"),
        "row_pooled_ci95_composite_low": item.get("row_pooled_ci95_composite_low")
        or item.get("ci95_composite_low"),
        "row_pooled_ci95_composite_high": item.get("row_pooled_ci95_composite_high")
        or item.get("ci95_composite_high"),
        "bootstrap_ci95_composite_low": item.get("bootstrap_ci95_composite_low"),
        "bootstrap_ci95_composite_high": item.get("bootstrap_ci95_composite_high"),
        "bootstrap_samples_used": int(item.get("bootstrap_samples_used", 0)),
        "latency_basis": item.get("latency_basis", "wall"),
        "inferential_bootstrap_ci_applicable": bool(
            item.get("inferential_bootstrap_ci_applicable", False)
        ),
        "inferential_bootstrap_ci_estimand": item.get("inferential_bootstrap_ci_estimand"),
        "inferential_bootstrap_ci_omitted_reason": item.get(
            "inferential_bootstrap_ci_omitted_reason"
        ),
        "row_pooled_ci_scope_note": item.get("row_pooled_ci_scope_note", ""),
        "row_dataset_source": item.get("row_dataset_source", "raw"),
    }


def _profile_contribution_lists(
    profiles: list[dict],
) -> tuple[list[dict], list[dict]]:
    rows = [p for p in profiles if isinstance(p, dict)]
    if not rows:
        return [], []
    top = sorted(
        rows,
        key=lambda p: float(p.get("effective_weight", 0) or 0),
        reverse=True,
    )[:10]
    low = sorted(
        rows,
        key=lambda p: (
            float("inf")
            if p.get("computed_signal_score") is None
            else float(p["computed_signal_score"]),
            str(p.get("name", "")),
        ),
    )[:10]
    return top, low


def _load_summaries(input_dir: Path) -> list[ModelSummary]:
    raw = json.loads((input_dir / "summary.json").read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return [ModelSummary.model_validate(_coerce_summary_item(item)) for item in raw]
    if isinstance(raw, dict):
        out: list[ModelSummary] = []
        for model, v in raw.items():
            if not isinstance(v, dict):
                continue
            base = dict(v)
            base["model"] = model
            out.append(ModelSummary.model_validate(_coerce_summary_item(base)))
        return sorted(out, key=lambda s: s.avg_composite_score, reverse=True)
    raise ValueError("summary.json must be a list or object of model summaries")


def _provenance_hash_summary(meta: dict) -> str:
    if not meta:
        return ""
    parts: list[str] = []
    ph = meta.get("prompt_hashes") or {}
    if isinstance(ph, dict) and ph:
        parts.append(f"n_prompt_files={len(ph)}")
    sh = meta.get("scoring_hash") or ""
    if sh:
        parts.append(f"scoring_fp={short_hash(sh, n=10)}")
    sch = meta.get("scoring_code_hash") or ""
    if sch:
        parts.append(f"scoring_code={short_hash(sch, n=10)}")
    rh = meta.get("raw_sha256") or ""
    if rh:
        parts.append(f"raw={short_hash(rh, n=10)}")
    sy = meta.get("system_prompt_hash")
    if sy:
        parts.append(f"system_prompt={short_hash(sy, n=10)}")
    pwd = meta.get("prompt_weight_profile_digest") or ""
    if pwd:
        parts.append(f"prompt_weights={short_hash(pwd, n=10)}")
    return ", ".join(parts)


def _audit_trail_summary(meta: dict, summaries: list[ModelSummary]) -> str:
    parts: list[str] = []
    if summaries:
        parts.append(f"row_dataset_source={summaries[0].row_dataset_source}")
    if meta:
        parts.append(f"aggregation={meta.get('aggregation_mode')}")
        parts.append(f"latency_basis={meta.get('latency_basis')}")
        sh = meta.get("scoring_hash") or ""
        if sh:
            parts.append(f"scoring_fp={short_hash(sh, n=10)}")
        sch = meta.get("scoring_code_hash") or ""
        if sch:
            parts.append(f"scoring_code={short_hash(sch, n=10)}")
        rh = meta.get("raw_sha256") or ""
        if rh:
            parts.append(f"raw_sha256={short_hash(rh, n=10)}")
    return "; ".join(parts) if parts else ""


def _rescore_note_for_pdf(input_dir: Path) -> str:
    doc = _load_json(input_dir / "last_regenerate.json", None)
    if not isinstance(doc, dict) or not doc.get("rescore_applied"):
        return ""
    return (
        "Rescore was applied on the last regenerate; row-level scores may reflect re-run "
        "heuristic scoring. See last_regenerate.json for rescored vs skipped counts."
    )


def _provenance_text(meta: dict) -> str:
    if not meta:
        return (
            "No run_metadata.json (legacy directory). "
            "Regenerate artifacts from a run produced by the current harness for full provenance."
        )
    tp = meta.get("tie_policy") or {}
    bs = meta.get("bootstrap") or {}
    pf = meta.get("prompt_files") or []
    gc = meta.get("git_commit")
    return (
        f"schema_version={meta.get('schema_version', '?')}; "
        f"timestamp={meta.get('timestamp', '?')}; "
        f"package_version={meta.get('package_version', '?')}; "
        f"git_commit={gc or 'n/a'}; "
        f"aggregation={meta.get('aggregation_mode')}; "
        f"latency_basis={meta.get('latency_basis')}; "
        f"tie_ε_composite={tp.get('epsilon_composite')}; "
        f"bootstrap_enabled={bs.get('enabled')}; "
        f"prompt_files={pf}"
    )


def _methodology_uncertainty_text(input_dir: Path) -> str:
    path = input_dir / "uncertainty_provenance.json"
    if not path.is_file():
        return (
            "Inferential bootstrap CI is reported only when aggregation_mode is per_prompt, "
            "bootstrap is enabled, and enough prompt-level units exist; see inferential_bootstrap_ci_* "
            "in summary.json. Row-pooled intervals are descriptive. Regenerate artifacts to emit "
            "uncertainty_provenance.json."
        )
    doc = json.loads(path.read_text(encoding="utf-8"))
    parts = [
        str(doc.get("reported_composite_mean_estimand", "")),
        str((doc.get("inferential_bootstrap_ci") or {}).get("notes", "")),
        str((doc.get("row_pooled_ci") or {}).get("notes", "")),
    ]
    return " ".join(p for p in parts if p)


def _default_executive() -> dict:
    return {
        "deploy_one": "Run extended analysis to populate executive summary.",
        "best_coding": "N/A",
        "best_writing": "N/A",
        "best_balanced": "N/A",
        "fastest_acceptable": "N/A",
    }


def _load_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _chart_specs(input_dir: Path) -> list[dict]:
    specs = [
        ("Mean wall vs server time", "avg_wall_vs_server_time.png", "Summary means; scoring uses latency basis in title."),
        ("Average Wall Time", "avg_time.png", "Mean wall time over scored runs (basis noted in title)."),
        ("Average Quality", "avg_quality.png", "Heuristic quality score by model."),
        ("Composite Score", "avg_composite.png", "Combined quality/latency composite (basis in title)."),
        ("Latency vs Quality", "latency_vs_quality.png", "Scatter of mean wall time vs quality (basis in title)."),
        ("Pairwise composite margin", "pairwise_composite_margin.png", "Row minus column: mean composite advantage."),
        (
            "Pairwise prompt wins (ε-tie-aware)",
            "pairwise_prompt_wins.png",
            "Matches pairwise_win_matrices.json epsilon_wins and pairwise JSON win counts.",
        ),
        (
            "Pairwise prompt wins (strict >)",
            "pairwise_prompt_wins_strict.png",
            "Raw composite ordering without tie epsilon.",
        ),
        (
            "Pairwise meaningful wins",
            "pairwise_prompt_wins_meaningful.png",
            "Wins where composite margin exceeds epsilon.",
        ),
        ("Prompt wins by model", "prompt_wins_by_model.png", "Total prompts won per model."),
        ("Wins by category (stacked)", "prompt_wins_stacked_by_category.png", "Win counts stacked by prompt category."),
        ("Cold vs warm wall time", "cold_warm_wall_time.png", "Grouped means for cold first run vs warm repeats."),
    ]
    out: list[dict] = []
    for title, fn, caption in specs:
        p = input_dir / "charts" / fn
        if p.is_file():
            out.append({"title": title, "path": str(p.resolve()), "caption": caption})
    return out


def build_pdf_report(
    input_dir: Path,
    output_pdf: Path,
    *,
    report_title: str = "Hailo Benchmark Report",
    max_diff_examples: int = 8,
    max_output_examples_per_model: int = 6,
) -> None:
    results = load_run_dataset_jsonl(input_dir)
    summaries = _load_summaries(input_dir)
    meta = _load_json(input_dir / "run_metadata.json", {})
    provenance_text = _provenance_text(meta)
    methodology_uncertainty = _methodology_uncertainty_text(input_dir)
    provenance_hash_summary = _provenance_hash_summary(meta)
    rescore_note = _rescore_note_for_pdf(input_dir)
    audit_trail_summary = _audit_trail_summary(meta, summaries)
    row_dataset_methodology = (
        summaries[0].row_dataset_source if summaries else "unknown (no summary.json)"
    )

    best_doc = _load_json(input_dir / "best_model_by_task.json", {})
    task_recs = best_doc.get("tasks", [])
    for t in task_recs:
        if isinstance(t, dict):
            t.setdefault("avg_wall_time", float(t.get("avg_latency", t.get("avg_wall_time", 0))))
            t.setdefault("avg_server_time", float(t.get("avg_server_time", 0)))
            t.setdefault(
                "avg_server_tokens_per_second",
                float(t.get("avg_server_tokens_per_second", t.get("avg_tps", 0))),
            )
            t.setdefault("avg_wall_tokens_per_second", float(t.get("avg_wall_tokens_per_second", 0)))
    executive = best_doc.get("executive_summary", _default_executive())

    pw_doc = _load_json(input_dir / "prompt_winners.json", {})
    if isinstance(pw_doc, list):
        prompt_rows = pw_doc[:50]
        win_counts = {}
    else:
        prompt_rows = pw_doc.get("prompt_winners", [])[:50]
        win_counts = pw_doc.get("win_counts_by_model", {})

    pairwise_all = _load_json(input_dir / "pairwise_comparisons.json", [])
    pairwise_compact = [p for p in pairwise_all if p.get("scope") == "overall"][:40]

    diff_doc = _load_json(input_dir / "output_diffs.json", {})
    diff_entries = diff_doc.get("diffs", [])[:max_diff_examples]
    diff_blocks = []
    for d in diff_entries:
        diff_blocks.append(
            {
                "prompt_name": d.get("prompt_name", ""),
                "category": d.get("category", ""),
                "pairs": d.get("pairs", []),
            }
        )

    win_counts_text = ", ".join(f"{k}: {v}" for k, v in sorted(win_counts.items())) or "—"

    profiles_raw = meta.get("prompt_weight_profiles") if isinstance(meta, dict) else []
    profiles_list = profiles_raw if isinstance(profiles_raw, list) else []
    top_contributing_prompts, lowest_signal_prompts = _profile_contribution_lists(profiles_list)
    prompt_weight_profile_digest = (
        str(meta.get("prompt_weight_profile_digest") or "")
        if isinstance(meta, dict)
        else ""
    )

    grouped_results: dict[str, list[dict]] = {}
    for result in results:
        slim = result.model_dump()
        slim.pop("response_json", None)
        slim["prompt_html"] = render_markdown_fragment(result.prompt_text)
        slim["output_html"] = render_output_block(result.output_text)
        sp = result.resolved_system_prompt or ""
        slim["system_prompt_html"] = render_markdown_fragment(sp) if sp else ""
        grouped_results.setdefault(result.model, []).append(slim)

    for model in grouped_results:
        grouped_results[model].sort(key=lambda x: (x["prompt_category"], x["prompt_name"], x["repeat_index"]))

    html = Template(REPORT_TEMPLATE).render(
        input_dir=str(input_dir),
        report_title=report_title,
        provenance_text=provenance_text,
        provenance_hash_summary=provenance_hash_summary,
        rescore_note=rescore_note,
        audit_trail_summary=audit_trail_summary,
        row_dataset_methodology=row_dataset_methodology,
        methodology_uncertainty=methodology_uncertainty,
        executive=executive,
        summaries=[s.model_dump() for s in summaries],
        task_recs=task_recs,
        pairwise_compact=pairwise_compact,
        prompt_winners_rows=prompt_rows,
        win_counts_text=win_counts_text,
        diff_blocks=diff_blocks,
        charts=_chart_specs(input_dir),
        grouped_results=grouped_results,
        max_output_examples=max_output_examples_per_model,
        top_contributing_prompts=top_contributing_prompts,
        lowest_signal_prompts=lowest_signal_prompts,
        prompt_weight_profile_digest=prompt_weight_profile_digest,
    )
    HTML(string=html, base_url=str(input_dir.resolve())).write_pdf(str(output_pdf))
