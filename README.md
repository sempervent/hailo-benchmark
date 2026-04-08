# hailo-benchmark

Benchmark Hailo Ollama models over HTTP, score outputs with explicit heuristics (shape, validation correctness, validation quality), apply **prompt weights** and deterministic signal diagnostics, and generate PDF reports. This is a **local** tool: there is **no CI** in this repository by design.

## Setup

```bash
uv venv
source .venv/bin/activate
uv sync --extra dev
```

`--extra dev` installs `pytest` and `ruff` for tests and lint.

## Canonical CLI

Install the package in editable mode (`uv sync` does this). The entry point is **`hailo-benchmark`**:

| Action | Command |
|--------|---------|
| Run benchmark | `uv run hailo-benchmark benchmark --host URL --prompts-file ...` |
| Regenerate artifacts | `uv run hailo-benchmark regenerate benchmarks/<timestamp>/` |
| Generate PDF | `uv run hailo-benchmark pdf --input-dir benchmarks/<timestamp>/` |
| Run tests | `uv run hailo-benchmark test` or `uv run pytest tests/` |
| Lint | `uv run ruff check hailo_benchmark tests` |

Aliases (same behavior, compatibility):

- `uv run python -m hailo_benchmark …` — same as `hailo-benchmark …`
- `python benchmark_harness.py …` — forwards to `hailo-benchmark benchmark …`
- `python generate_pdf.py …` — forwards to `hailo-benchmark pdf …`

### Benchmark run

```bash
uv run hailo-benchmark benchmark \
  --host http://127.0.0.1:11434 \
  --all-models \
  --prompts-file prompts/benchmark_prompts.json \
  --system-prompts-file prompts/system_prompts.json \
  --aggregate per_prompt \
  --latency-basis wall \
  --repeats 2 \
  --report-title "My benchmark run"
```

`hailo-benchmark benchmark --help` lists all flags (`--shape-weight`, `--correctness-weight`, `--quality-weight`, `--warmup`, `--exclude-warmup-from-scoring`, etc.).

### Regenerate artifacts

Recomputes `summary.json`, charts, pairwise JSON, winners, diffs, task recommendations, and updates `derived_results.jsonl` from `raw_results.jsonl` + `run_metadata.json`. **Does not** build a PDF.

```bash
uv run hailo-benchmark regenerate benchmarks/<timestamp>/
```

Options match the regenerate step of `pdf` (e.g. `--strict-repro`, `--rescore-on-regenerate`, `--write-raw-on-regenerate`). Default: **raw** `raw_results.jsonl` is not overwritten; scored rows go to `derived_results.jsonl`.

To regenerate **and** produce a PDF in one step, use `pdf --regenerate-artifacts` (below).

### Generate PDF

```bash
uv run hailo-benchmark pdf \
  --input-dir benchmarks/<timestamp> \
  --report-title "Edge benchmark — April 2026" \
  --max-diff-examples 8 \
  --max-output-examples-per-model 6
```

Recompute all derived artifacts first, then PDF:

```bash
uv run hailo-benchmark pdf --input-dir benchmarks/<timestamp>/ --regenerate-artifacts
```

`hailo-benchmark pdf --help` documents rescore, strict repro, blend overrides, and provenance checks.

## Scoring and validation

- **Quality** blends heuristic **shape** (format signals), task **correctness** (requirements), and graded **quality** (how well requirements are met). Weights: `--shape-weight`, `--correctness-weight`, `--quality-weight` (defaults 0.4 / 0.4 / 0.2).
- **Composite** combines quality with log-scaled latency using `--latency-basis` (`wall` or `server`).

## Weighted prompts

- Each prompt has a **`prompt_weight`** on every row: explicit `weight` in prompt JSON, or derived from `difficulty_band` × `signal_band` when `weight` is omitted.
- **`per_prompt` aggregation**: mean over repeats per prompt, then a **weighted** mean across prompts: \(\sum_i w_i \bar{x}_i / \sum_i w_i\).
- **`per_row` aggregation**: each scored row is weighted by its prompt’s weight.
- **`computed_signal_score`** (per prompt) is diagnostic only (cross-model spread, output similarity, speed heuristic); prompts are not dropped automatically.
- **`run_metadata.json`** (schema v5) stores `prompt_weight_profiles` and `prompt_weight_profile_digest`; the digest participates in the scoring configuration fingerprint for reproducibility.

## Provenance and regenerate

- Each run writes **`run_metadata.json`** (models, prompt files, aggregation, latency basis, tie/bootstrap settings, blend weights, prompt weight profile digest, hashes).
- **Regenerate** reloads `raw_results.jsonl`, reapplies metadata defaults (and optional rescore from prompt files), refreshes prompt-weight fields and diagnostics, and writes derived outputs. Use **`--strict-repro`** on `pdf`/`regenerate` to forbid CLI overrides and rescore; metadata alone drives behavior.
- **PDF** reads row data via `load_run_dataset_jsonl`: prefers **`derived_results.jsonl`** if present, else **`raw_results.jsonl`** (see `row_dataset_source` in `summary.json`).

## Aggregation (`--aggregate`)

| Mode | Meaning |
|------|--------|
| `per_prompt` (default) | Per model: mean over repeats per prompt, then **weighted** mean across prompts using `prompt_weight`. |
| `per_row` | **Weighted** mean over all scored rows (each row weighted by its prompt’s weight). |

## Uncertainty

- **Bootstrap 95% interval** on the **weighted** mean of prompt-level mean composites (resampling prompts with replacement). Omitted when prompt count < `min_prompts_for_interval` (default 3) or with `--no-bootstrap`.
- **Row-pooled normal CI** on composite is descriptive (not a full inferential cluster CI).

## Ties (`--tie-epsilon-composite`)

Pairwise metrics and per-prompt winners treat differences below epsilon as **ties**. Pairwise “wins” sum **prompt_weight** mass, not integer counts.

## Artifacts

Under `benchmarks/<timestamp>/`:

- `run_metadata.json` — configuration, schema v5, prompt weight profiles, hashes
- `raw_results.jsonl` — immutable capture of each run row
- `derived_results.jsonl` — present after regenerate when raw is not overwritten
- `summary.json` / `summary.csv` / `SUMMARY.md`
- `pairwise_comparisons.json`, `prompt_winners.json`, `best_model_by_task.json`, `output_diffs.json`
- `charts/`
- `benchmark_report.pdf` — after `hailo-benchmark pdf`

## Package layout (selected)

| Module | Role |
|--------|------|
| `hailo_benchmark/cli.py` | Canonical CLI (`hailo-benchmark` script) |
| `hailo_benchmark/pdf_cmd.py` | PDF generation and regenerate step |
| `hailo_benchmark/aggregation.py` | Weighted `per_row` / `per_prompt` aggregates |
| `hailo_benchmark/prompt_weights.py` | Weights, diagnostics, profiles |
| `hailo_benchmark/summarize.py` | Model summaries, weighted bootstrap CI |
| `hailo_benchmark/run_metadata.py` | `run_metadata.json` schema and migrations |
| `hailo_benchmark/provenance.py` | Hashes and audit |
| `hailo_benchmark/analysis.py` | Benchmark run, regenerate, scoring pipeline |

## Philosophy

Scores are **heuristic**. Read the PDF methodology section and this README before drawing strong conclusions. Validate locally with `uv run ruff check hailo_benchmark tests` and `uv run pytest tests/`.
