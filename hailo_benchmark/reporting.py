from __future__ import annotations

import json
from pathlib import Path

from jinja2 import Template
from markdown import markdown
from weasyprint import HTML

from hailo_benchmark.models import BenchmarkResult, ModelSummary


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
    table { border-collapse: collapse; width: 100%; margin: 8px 0 16px 0; }
    th, td { border: 1px solid #ccc; padding: 6px 8px; vertical-align: top; }
    th { background: #efefef; text-align: left; }
    .small { color: #555; font-size: 9pt; }
    .metric-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
    .chart { margin: 10px 0 18px 0; }
    .chart img { width: 100%; max-width: 700px; }
    .output-block { border: 1px solid #ddd; padding: 10px; margin: 10px 0 18px 0; background: #fafafa; }
    code, pre { font-family: monospace; }
    pre { white-space: pre-wrap; word-wrap: break-word; }
  </style>
</head>
<body>
  <h1>Hailo Benchmark Report</h1>
  <p class="small">Generated from {{ input_dir }}</p>

  <h2>Overall Ranking</h2>
  <table>
    <thead>
      <tr>
        <th>Rank</th>
        <th>Model</th>
        <th>Composite</th>
        <th>Quality</th>
        <th>Latency</th>
        <th>TPS</th>
        <th>Recommended For</th>
      </tr>
    </thead>
    <tbody>
      {% for s in summaries %}
      <tr>
        <td>{{ loop.index }}</td>
        <td>{{ s.model }}</td>
        <td>{{ "%.2f"|format(s.avg_composite_score) }}</td>
        <td>{{ "%.2f"|format(s.avg_quality) }}</td>
        <td>{{ "%.2f"|format(s.avg_time) }}s</td>
        <td>{{ "%.2f"|format(s.avg_tps) }}</td>
        <td>{{ ", ".join(s.recommended_for) }}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>

  <h2>Interpretation</h2>
  <p>
    Composite score balances response quality and latency. Quality is heuristic and task-aware,
    while latency is measured from end-to-end request time. Models with the highest composite score
    are the best all-around picks on this device, while category-specific scores suggest the best
    role for each model.
  </p>

  <h2>Charts</h2>
  {% for chart in charts %}
  <div class="chart">
    <h3>{{ chart.title }}</h3>
    <img src="{{ chart.path }}" alt="{{ chart.title }}">
  </div>
  {% endfor %}

  <h2>Model Details</h2>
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

    {% for result in grouped_results[s.model][:6] %}
      <div class="output-block">
        <strong>Prompt:</strong> {{ result.prompt_name }} ({{ result.prompt_category }})<br>
        <span class="small">
          wall_time={{ "%.2f"|format(result.wall_time) }}s,
          tps={{ "%.2f"|format(result.tokens_per_second) }},
          quality={{ "%.2f"|format(result.quality_score_total) }},
          composite={{ "%.2f"|format(result.composite_score) }}
        </span>
        <h4>Prompt Text</h4>
        <div>{{ result.prompt_html | safe }}</div>
        <h4>Model Output</h4>
        <div>{{ result.output_html | safe }}</div>
      </div>
    {% endfor %}
  {% endfor %}
</body>
</html>
"""


def _load_results(input_dir: Path) -> tuple[list[BenchmarkResult], list[ModelSummary]]:
    results: list[BenchmarkResult] = []
    with (input_dir / "raw_results.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            results.append(BenchmarkResult.model_validate_json(line))

    summaries = [
        ModelSummary.model_validate(item)
        for item in json.loads((input_dir / "summary.json").read_text(encoding="utf-8"))
    ]
    return results, summaries


def _md_to_html(text: str) -> str:
    return markdown(
        text,
        extensions=["extra", "fenced_code", "tables", "nl2br", "sane_lists"],
    )


def build_pdf_report(input_dir: Path, output_pdf: Path) -> None:
    results, summaries = _load_results(input_dir)

    grouped_results: dict[str, list[dict]] = {}
    for result in results:
        grouped_results.setdefault(result.model, []).append(
            {
                **result.model_dump(),
                "prompt_html": _md_to_html(result.prompt_text),
                "output_html": _md_to_html(result.output_text),
            }
        )

    charts = [
        {"title": "Average Wall Time", "path": str((input_dir / "charts" / "avg_time.png").resolve())},
        {"title": "Average Quality", "path": str((input_dir / "charts" / "avg_quality.png").resolve())},
        {"title": "Composite Score", "path": str((input_dir / "charts" / "avg_composite.png").resolve())},
        {
            "title": "Latency vs Quality",
            "path": str((input_dir / "charts" / "latency_vs_quality.png").resolve()),
        },
    ]

    html = Template(REPORT_TEMPLATE).render(
        input_dir=str(input_dir),
        summaries=[s.model_dump() for s in summaries],
        grouped_results=grouped_results,
        charts=charts,
    )
    HTML(string=html, base_url=str(input_dir.resolve())).write_pdf(str(output_pdf))
