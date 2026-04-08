from __future__ import annotations

from hailo_benchmark.cli import build_main_parser


def test_main_parser_help_contains_subcommands() -> None:
    h = build_main_parser().format_help()
    assert "benchmark" in h
    assert "regenerate" in h
    assert "pdf" in h
    assert "test" in h
