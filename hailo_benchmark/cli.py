"""Canonical CLI for hailo-benchmark: ``hailo-benchmark <subcommand> ...``."""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence


def _epilog() -> str:
    return (
        "Compatibility: repo-root benchmark_harness.py and generate_pdf.py forward to "
        "`benchmark` and `pdf` subcommands. Prefer: uv run hailo-benchmark <cmd> ..."
    )


def build_main_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="hailo-benchmark",
        description="Benchmark Hailo Ollama models, regenerate artifacts, and build PDF reports.",
        epilog=_epilog(),
    )
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "benchmark",
        help="Run HTTP benchmark (requires --host and prompts; see --help on that command).",
        add_help=False,
    )
    sub.add_parser(
        "regenerate",
        help="Recompute derived artifacts from raw_results.jsonl + run_metadata.json.",
        add_help=False,
    )
    sub.add_parser(
        "pdf",
        help="Generate benchmark_report.pdf (optionally --regenerate-artifacts first).",
        add_help=False,
    )
    sub.add_parser(
        "test",
        help="Run the pytest suite (same as: uv run pytest tests/).",
        add_help=False,
    )
    return p


def main(argv: Sequence[str] | None = None) -> None:
    argv_list = list(sys.argv[1:] if argv is None else argv)
    if not argv_list:
        build_main_parser().print_help()
        raise SystemExit(2)

    # Dispatch without consuming subcommand help: each subparser handles its own -h.
    cmd = argv_list[0]
    rest = argv_list[1:]

    if cmd in ("-h", "--help"):
        build_main_parser().print_help()
        return

    if cmd == "benchmark":
        from hailo_benchmark.analysis import run_benchmark_cli

        run_benchmark_cli(rest)
        return

    if cmd == "regenerate":
        from hailo_benchmark.pdf_cmd import run_regenerate_cli

        run_regenerate_cli(rest)
        return

    if cmd == "pdf":
        from hailo_benchmark.pdf_cmd import run_pdf_cli

        run_pdf_cli(rest)
        return

    if cmd == "test":
        r = subprocess.run([sys.executable, "-m", "pytest", "tests", *rest])
        raise SystemExit(r.returncode)

    build_main_parser().error(f"unknown command: {cmd}")


if __name__ == "__main__":
    main()
