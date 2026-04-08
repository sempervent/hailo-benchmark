#!/usr/bin/env python3
import argparse
from pathlib import Path

from hailo_benchmark.reporting import build_pdf_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PDF report from benchmark results")
    parser.add_argument("--input-dir", required=True, help="Benchmark output directory")
    parser.add_argument(
        "--output",
        default=None,
        help="Output PDF path (defaults to <input-dir>/benchmark_report.pdf)",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output = Path(args.output) if args.output else input_dir / "benchmark_report.pdf"

    build_pdf_report(input_dir=input_dir, output_pdf=output)
    print(f"PDF written to: {output}")


if __name__ == "__main__":
    main()
