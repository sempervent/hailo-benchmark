# hailo-benchmark

Benchmark Hailo Ollama models over HTTP, score them across multiple task classes, and generate a PDF report with charts and formatted model outputs.

## Setup

```bash
uv venv
source .venv/bin/activate
uv sync
```

## Run Benchmark

```bash
python benchmark_harness.py \
  --host http://172.16.0.33:8000 \
  --all-models \
  --prompts-file prompts/benchmark_prompts.json \
  --prompts-file prompts/benchmark_subject_prompts.json \
  --prompts-file prompts/benchmark_code_prompts.json \
  --prompts-file prompts/benchmark_writing_prompts.json \
  --repeats 2 \
  --num-predict 192 \
  --temperature 0.2
```

## Generate Report PDF
```bash
python generate_pdf.py \
  --input-dir benchmarks/20260408_121847
```
