"""PDF generation and optional regenerate step (shared by ``hailo-benchmark pdf`` and wrappers)."""

from __future__ import annotations

import argparse
from pathlib import Path

from hailo_benchmark.analysis import regenerate_benchmark_artifacts
from hailo_benchmark.provenance import audit_benchmark_provenance
from hailo_benchmark.reporting import build_pdf_report
from hailo_benchmark.run_metadata import RunMetadata, load_run_metadata


def run_regenerate_step(input_dir: Path, args: argparse.Namespace) -> None:
    """Recompute derived artifacts from ``raw_results.jsonl`` + ``run_metadata.json``."""
    meta = load_run_metadata(input_dir / "run_metadata.json")
    if args.strict_repro:
        regenerate_benchmark_artifacts(
            input_dir,
            strict_repro=True,
            require_clean_provenance=args.require_clean_provenance,
            shape_weight=None,
            correctness_weight=None,
            quality_weight=None,
        )
    else:
        if args.include_warmup_in_scoring:
            exclude_warm = False
        else:
            exclude_warm = meta.exclude_warmup_from_scoring if meta else True
        if args.no_separate_cold_warm:
            separate = False
        else:
            separate = meta.separate_cold_warm if meta else True
        regenerate_benchmark_artifacts(
            input_dir,
            exclude_warmup_from_scoring=exclude_warm,
            separate_cold_warm=separate,
            max_diff_examples=args.max_diff_examples,
            max_diff_per_category=2,
            max_diff_model_pairs=3,
            rescore_on_regenerate=args.rescore_on_regenerate,
            write_raw_on_regenerate=args.write_raw_on_regenerate,
            require_clean_provenance=args.require_clean_provenance,
            strict_prompts=args.strict_prompts,
            shape_weight=args.shape_weight,
            correctness_weight=args.correctness_weight,
            quality_weight=args.quality_weight,
        )


def run_provenance_only_check(input_dir: Path, meta: RunMetadata | None) -> None:
    mm, ii = audit_benchmark_provenance(output_dir=input_dir, meta=meta, cwd=Path.cwd())
    for line in ii:
        print(f"[provenance] {line}")
    if mm:
        for line in mm:
            print(f"[provenance] {line}")
        raise SystemExit(1)


def build_pdf_parser(*, prog: str | None = None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=prog or "hailo-benchmark pdf",
        description="Generate PDF report from benchmark results (optionally regenerate first).",
    )
    p.add_argument("--input-dir", required=True, help="Benchmark output directory")
    p.add_argument(
        "--output",
        default=None,
        help="Output PDF path (defaults to <input-dir>/benchmark_report.pdf)",
    )
    p.add_argument(
        "--report-title",
        default="Hailo Benchmark Report",
        help="Title on the cover (default may be replaced from run_metadata.json).",
    )
    p.add_argument(
        "--max-diff-examples",
        type=int,
        default=8,
        help="Max diff prompt blocks in the PDF (subset of output_diffs.json).",
    )
    p.add_argument(
        "--max-output-examples-per-model",
        type=int,
        default=6,
        help="Max formatted output examples per model in Model Details.",
    )
    p.add_argument(
        "--regenerate-artifacts",
        action="store_true",
        help=(
            "Recompute summary, charts, pairwise, winners, diffs, and task JSON "
            "from raw_results.jsonl (defaults from run_metadata.json when present)."
        ),
    )
    p.add_argument(
        "--rescore-on-regenerate",
        action="store_true",
        help=(
            "With --regenerate-artifacts: re-run score_output on stored output_text "
            "using prompts from run_metadata prompt_files (opt-in; alters scored rows)."
        ),
    )
    p.add_argument(
        "--write-raw-on-regenerate",
        action="store_true",
        help=(
            "With --regenerate-artifacts: overwrite raw_results.jsonl (default: write "
            "derived_results.jsonl only; raw stays immutable)."
        ),
    )
    p.add_argument(
        "--strict-repro",
        action="store_true",
        help=(
            "With --regenerate-artifacts: recompute only from raw_results.jsonl + run_metadata "
            "defaults — no rescore, no raw overwrite, no CLI overrides of metadata fields."
        ),
    )
    p.add_argument(
        "--include-warmup-in-scoring",
        action="store_true",
        help="When regenerating, include warmup rows in aggregates (overrides metadata default).",
    )
    p.add_argument(
        "--no-separate-cold-warm",
        action="store_true",
        help="When regenerating, omit cold/warm split in summaries (overrides metadata).",
    )
    p.add_argument(
        "--require-clean-provenance",
        action="store_true",
        help=(
            "Exit with code 1 if prompt, scoring, or raw integrity checks fail against "
            "run_metadata (after regenerate if any, and before PDF)."
        ),
    )
    p.add_argument(
        "--strict-prompts",
        action="store_true",
        help="With --rescore-on-regenerate: fail if duplicate (name, category) prompt keys.",
    )
    p.add_argument(
        "--shape-weight",
        type=float,
        default=None,
        help="With --regenerate-artifacts: override shape blend weight (default: run_metadata).",
    )
    p.add_argument(
        "--correctness-weight",
        type=float,
        default=None,
        help="Override correctness blend weight on regenerate (default: run_metadata).",
    )
    p.add_argument(
        "--quality-weight",
        type=float,
        default=None,
        help="With --regenerate-artifacts: override quality blend weight (default: run_metadata).",
    )
    return p


def validate_pdf_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.rescore_on_regenerate and not args.regenerate_artifacts:
        parser.error("--rescore-on-regenerate requires --regenerate-artifacts")
    if args.write_raw_on_regenerate and not args.regenerate_artifacts:
        parser.error("--write-raw-on-regenerate requires --regenerate-artifacts")
    if args.strict_repro and not args.regenerate_artifacts:
        parser.error("--strict-repro requires --regenerate-artifacts")
    if args.strict_repro:
        if (
            args.include_warmup_in_scoring
            or args.no_separate_cold_warm
            or args.rescore_on_regenerate
            or args.write_raw_on_regenerate
        ):
            parser.error(
                "--strict-repro cannot be combined with warmup/cold-warm overrides, "
                "rescore, or write-raw"
            )
    if args.strict_prompts and not args.rescore_on_regenerate:
        parser.error("--strict-prompts requires --rescore-on-regenerate")


def run_pdf_cli(argv: list[str] | None = None) -> None:
    parser = build_pdf_parser()
    args = parser.parse_args(argv)
    validate_pdf_args(parser, args)

    input_dir = Path(args.input_dir)
    output = Path(args.output) if args.output else input_dir / "benchmark_report.pdf"
    meta = load_run_metadata(input_dir / "run_metadata.json")

    if args.regenerate_artifacts:
        run_regenerate_step(input_dir, args)
    elif args.require_clean_provenance:
        run_provenance_only_check(input_dir, meta)

    report_title = args.report_title
    if meta and meta.report_title and report_title == "Hailo Benchmark Report":
        report_title = meta.report_title

    build_pdf_report(
        input_dir=input_dir,
        output_pdf=output,
        report_title=report_title,
        max_diff_examples=args.max_diff_examples,
        max_output_examples_per_model=args.max_output_examples_per_model,
    )
    print(f"PDF written to: {output}")


def build_regenerate_parser() -> argparse.ArgumentParser:
    """Parser for ``hailo-benchmark regenerate`` (artifacts only, no PDF)."""
    p = argparse.ArgumentParser(
        prog="hailo-benchmark regenerate",
        description=(
            "Recompute summaries, charts, pairwise, winners, diffs, and task JSON from "
            "raw_results.jsonl using run_metadata.json defaults."
        ),
    )
    p.add_argument(
        "output_dir",
        type=Path,
        help="Benchmark output directory (contains raw_results.jsonl and run_metadata.json).",
    )
    p.add_argument(
        "--max-diff-examples",
        type=int,
        default=8,
        help="Passed through to extended artifacts (output diffs sampling).",
    )
    p.add_argument("--rescore-on-regenerate", action="store_true")
    p.add_argument("--write-raw-on-regenerate", action="store_true")
    p.add_argument("--strict-repro", action="store_true")
    p.add_argument("--include-warmup-in-scoring", action="store_true")
    p.add_argument("--no-separate-cold-warm", action="store_true")
    p.add_argument("--require-clean-provenance", action="store_true")
    p.add_argument("--strict-prompts", action="store_true")
    p.add_argument("--shape-weight", type=float, default=None)
    p.add_argument("--correctness-weight", type=float, default=None)
    p.add_argument("--quality-weight", type=float, default=None)
    return p


def validate_regenerate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Same coupling rules as PDF regenerate step."""
    if args.strict_repro:
        if (
            args.include_warmup_in_scoring
            or args.no_separate_cold_warm
            or args.rescore_on_regenerate
            or args.write_raw_on_regenerate
        ):
            parser.error(
                "--strict-repro cannot be combined with warmup/cold-warm overrides, "
                "rescore, or write-raw"
            )
    if args.strict_prompts and not args.rescore_on_regenerate:
        parser.error("--strict-prompts requires --rescore-on-regenerate")


def run_regenerate_cli(argv: list[str] | None = None) -> None:
    parser = build_regenerate_parser()
    args = parser.parse_args(argv)
    validate_regenerate_args(parser, args)
    run_regenerate_step(args.output_dir, args)
    print(f"[regenerate] Artifacts updated under {args.output_dir.resolve()}")
