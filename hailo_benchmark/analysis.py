from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

from hailo_benchmark.charts import bar_chart, scatter_latency_vs_quality
from hailo_benchmark.client import chat, get_models, pull_model
from hailo_benchmark.models import BenchmarkResult, ModelSummary, PromptCase
from hailo_benchmark.scoring import composite_score, latency_score, score_output
from hailo_benchmark.utils import ensure_dir, jsonl_write, load_prompt_files


def infer_recommended_tasks(category_scores: dict[str, float]) -> list[str]:
    ranked = sorted(category_scores.items(), key=lambda x: x[1], reverse=True)
    return [name for name, _ in ranked[:2]]


def summarize_results(results: list[BenchmarkResult]) -> list[ModelSummary]:
    grouped: dict[str, list[BenchmarkResult]] = {}
    for result in results:
        grouped.setdefault(result.model, []).append(result)

    summaries: list[ModelSummary] = []
    for model, items in grouped.items():
        category_scores: dict[str, list[float]] = {}
        for item in items:
            category_scores.setdefault(item.prompt_category, []).append(item.composite_score)

        prompt_category_scores = {
            category: round(statistics.mean(scores), 2)
            for category, scores in category_scores.items()
        }

        summary = ModelSummary(
            model=model,
            avg_time=round(statistics.mean(x.wall_time for x in items), 2),
            median_time=round(statistics.median(x.wall_time for x in items), 2),
            min_time=round(min(x.wall_time for x in items), 2),
            max_time=round(max(x.wall_time for x in items), 2),
            avg_tps=round(statistics.mean(x.tokens_per_second for x in items), 2),
            avg_quality=round(statistics.mean(x.quality_score_total for x in items), 2),
            avg_latency_score=round(statistics.mean(x.latency_score for x in items), 2),
            avg_composite_score=round(statistics.mean(x.composite_score for x in items), 2),
            prompt_category_scores=prompt_category_scores,
            recommended_for=infer_recommended_tasks(prompt_category_scores),
        )
        summaries.append(summary)

    summaries.sort(key=lambda x: x.avg_composite_score, reverse=True)
    return summaries


def save_results(output_dir: Path, results: list[BenchmarkResult], summaries: list[ModelSummary]) -> None:
    ensure_dir(output_dir)

    jsonl_write(output_dir / "raw_results.jsonl", [r.model_dump() for r in results])

    (output_dir / "summary.json").write_text(
        json.dumps([s.model_dump() for s in summaries], indent=2),
        encoding="utf-8",
    )

    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "model",
                "avg_time",
                "median_time",
                "min_time",
                "max_time",
                "avg_tps",
                "avg_quality",
                "avg_latency_score",
                "avg_composite_score",
                "recommended_for",
            ]
        )
        for s in summaries:
            writer.writerow(
                [
                    s.model,
                    s.avg_time,
                    s.median_time,
                    s.min_time,
                    s.max_time,
                    s.avg_tps,
                    s.avg_quality,
                    s.avg_latency_score,
                    s.avg_composite_score,
                    ";".join(s.recommended_for),
                ]
            )

    summary_md = ["# Benchmark Summary", ""]
    for idx, s in enumerate(summaries, start=1):
        summary_md.extend(
            [
                f"## {idx}. {s.model}",
                f"- avg_time: {s.avg_time}s",
                f"- median_time: {s.median_time}s",
                f"- avg_tps: {s.avg_tps}",
                f"- avg_quality: {s.avg_quality}",
                f"- avg_latency_score: {s.avg_latency_score}",
                f"- avg_composite_score: {s.avg_composite_score}",
                f"- recommended_for: {', '.join(s.recommended_for)}",
                "",
            ]
        )
    (output_dir / "SUMMARY.md").write_text("\n".join(summary_md), encoding="utf-8")


def generate_basic_charts(output_dir: Path, summaries: list[ModelSummary]) -> None:
    labels = [s.model for s in summaries]
    avg_time = [s.avg_time for s in summaries]
    avg_quality = [s.avg_quality for s in summaries]
    avg_composite = [s.avg_composite_score for s in summaries]

    charts_dir = output_dir / "charts"
    ensure_dir(charts_dir)

    bar_chart(labels, avg_time, "Average Wall Time by Model", "Seconds", charts_dir / "avg_time.png")
    bar_chart(
        labels,
        avg_quality,
        "Average Quality Score by Model",
        "Quality Score",
        charts_dir / "avg_quality.png",
    )
    bar_chart(
        labels,
        avg_composite,
        "Composite Score by Model",
        "Composite Score",
        charts_dir / "avg_composite.png",
    )
    scatter_latency_vs_quality(labels, avg_time, avg_quality, charts_dir / "latency_vs_quality.png")


def run_benchmark(
    *,
    host: str,
    models: list[str],
    prompts: list[PromptCase],
    repeats: int,
    system_prompt: str | None,
    num_predict: int,
    temperature: float,
) -> tuple[list[BenchmarkResult], list[ModelSummary], Path]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("benchmarks") / timestamp
    ensure_dir(output_dir)

    results: list[BenchmarkResult] = []

    for model in models:
        print(f"\n=== {model} ===")
        for prompt_case in prompts:
            for repeat_idx in range(1, repeats + 1):
                print(f"[{prompt_case.category}/{prompt_case.name}] run {repeat_idx}")
                start = time.time()
                response = chat(
                    host=host,
                    model=model,
                    prompt=prompt_case.prompt,
                    system_prompt=system_prompt,
                    stream=False,
                    options={"num_predict": num_predict, "temperature": temperature},
                )
                end = time.time()

                output_text = response.get("message", {}).get("content", "")
                eval_count = int(response.get("eval_count", 0))
                server_time = float(response.get("total_duration", 0)) / 1e9
                quality_scores = score_output(prompt_case.category, prompt_case.prompt, output_text)
                quality_total = float(quality_scores["total"])
                latency = end - start
                lscore = latency_score(latency)
                cscore = composite_score(quality_total, latency)

                result = BenchmarkResult(
                    model=model,
                    prompt_name=prompt_case.name,
                    prompt_category=prompt_case.category,
                    prompt_text=prompt_case.prompt,
                    repeat_index=repeat_idx,
                    wall_time=round(latency, 4),
                    server_time=round(server_time, 4),
                    eval_count=eval_count,
                    tokens_per_second=round((eval_count / server_time) if server_time > 0 else 0.0, 4),
                    output_text=output_text,
                    output_preview=output_text[:240],
                    done=bool(response.get("done", True)),
                    done_reason=response.get("done_reason"),
                    response_json=response,
                    quality_scores=quality_scores,
                    quality_score_total=quality_total,
                    latency_score=lscore,
                    composite_score=cscore,
                )
                print(
                    f"  -> {result.wall_time:.2f}s | {result.tokens_per_second:.2f} tok/s "
                    f"| quality={quality_total:.2f} | composite={cscore:.2f}"
                )
                results.append(result)

    summaries = summarize_results(results)
    save_results(output_dir, results, summaries)
    generate_basic_charts(output_dir, summaries)
    return results, summaries, output_dir


def run_benchmark_cli() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Hailo Ollama models")
    parser.add_argument("--host", required=True)
    parser.add_argument("--models", nargs="*", default=[])
    parser.add_argument("--all-models", action="store_true")
    parser.add_argument("--prompts-file", action="append", default=[])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--num-predict", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--system-prompt", default=None)
    parser.add_argument("--pull-missing", action="store_true")
    args = parser.parse_args()

    if args.all_models:
        models = get_models(args.host)
    else:
        models = list(args.models)

    if not models:
        raise SystemExit("No models selected. Use --all-models or --models ...")

    prompts = load_prompt_files(args.prompts_file)
    if not prompts:
        raise SystemExit("No prompts loaded. Use --prompts-file one or more times.")

    if args.pull_missing:
        for model in models:
            print(f"Pulling {model} ...")
            pull_model(args.host, model)

    _, summaries, output_dir = run_benchmark(
        host=args.host,
        models=models,
        prompts=prompts,
        repeats=args.repeats,
        system_prompt=args.system_prompt,
        num_predict=args.num_predict,
        temperature=args.temperature,
    )

    print("\n=== RANKING ===")
    for idx, summary in enumerate(summaries, start=1):
        print(
            f"{idx}. {summary.model} | composite={summary.avg_composite_score:.2f} "
            f"| quality={summary.avg_quality:.2f} | avg_time={summary.avg_time:.2f}s "
            f"| recommended_for={', '.join(summary.recommended_for)}"
        )
    print(f"\nResults saved to: {output_dir}")
