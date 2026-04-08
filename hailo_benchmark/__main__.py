"""Allow ``python -m hailo_benchmark`` as an alias for the ``hailo-benchmark`` CLI."""

from hailo_benchmark.cli import main

if __name__ == "__main__":
    main()
