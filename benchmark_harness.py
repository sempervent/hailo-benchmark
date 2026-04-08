#!/usr/bin/env python3
"""Compatibility shim: forwards to ``hailo-benchmark benchmark`` (canonical CLI)."""

import sys

from hailo_benchmark.cli import main

if __name__ == "__main__":
    sys.argv = [sys.argv[0], "benchmark", *sys.argv[1:]]
    main()
