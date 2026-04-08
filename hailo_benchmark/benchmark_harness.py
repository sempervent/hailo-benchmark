#!/usr/bin/env python3

import argparse
import json
import time
import requests
import statistics
from datetime import datetime
from pathlib import Path


def get_models(host):
    r = requests.get(f"{host}/hailo/v1/list", timeout=30)
    r.raise_for_status()
    return r.json()["models"]


def run_chat(host, model, prompt, options):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": options,
    }

    t0 = time.time()
    r = requests.post(f"{host}/api/chat", json=payload, timeout=600)
    t1 = time.time()

    r.raise_for_status()
    data = r.json()

    duration = t1 - t0
    server_duration = data.get("total_duration", 0) / 1e9
    tokens = data.get("eval_count", 0)

    return {
        "model": model,
        "prompt": prompt,
        "wall_time": duration,
        "server_time": server_duration,
        "tokens": tokens,
        "tps": tokens / server_duration if server_duration > 0 else 0,
        "response_preview": data["message"]["content"][:200],
    }


def summarize(results):
    summary = {}

    for r in results:
        m = r["model"]
        summary.setdefault(m, {"times": [], "tps": []})
        summary[m]["times"].append(r["wall_time"])
        summary[m]["tps"].append(r["tps"])

    output = {}
    for m, v in summary.items():
        output[m] = {
            "avg_time": round(statistics.mean(v["times"]), 2),
            "min_time": round(min(v["times"]), 2),
            "max_time": round(max(v["times"]), 2),
            "avg_tps": round(statistics.mean(v["tps"]), 2),
        }

    return output


def write_outputs(results, summary, outdir):
    outdir.mkdir(parents=True, exist_ok=True)

    with open(outdir / "raw_results.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    with open(outdir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    with open(outdir / "summary.csv", "w") as f:
        f.write("model,avg_time,min_time,max_time,avg_tps\n")
        for m, v in summary.items():
            f.write(f"{m},{v['avg_time']},{v['min_time']},{v['max_time']},{v['avg_tps']}\n")

    with open(outdir / "SUMMARY.md", "w") as f:
        f.write("# Benchmark Summary\n\n")
        for m, v in summary.items():
            f.write(f"## {m}\n")
            f.write(f"- avg_time: {v['avg_time']}s\n")
            f.write(f"- min_time: {v['min_time']}s\n")
            f.write(f"- max_time: {v['max_time']}s\n")
            f.write(f"- avg_tps: {v['avg_tps']}\n\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", required=True)
    parser.add_argument("--models", nargs="*")
    parser.add_argument("--all-models", action="store_true")
    parser.add_argument("--prompts-file")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--num-predict", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.2)

    args = parser.parse_args()

    if args.all_models:
        models = get_models(args.host)
    else:
        models = args.models

    if args.prompts_file:
        prompts = json.load(open(args.prompts_file))
    else:
        prompts = [{"name": "default", "prompt": "Explain edge AI in 3 bullets."}]

    options = {
        "num_predict": args.num_predict,
        "temperature": args.temperature,
    }

    results = []

    for model in models:
        print(f"\n=== {model} ===")
        for p in prompts:
            for i in range(args.repeats):
                print(f"[{p['name']}] run {i+1}")
                try:
                    r = run_chat(args.host, model, p["prompt"], options)
                    print(f"  -> {r['wall_time']:.2f}s | {r['tps']:.2f} tok/s")
                    results.append(r)
                except Exception as e:
                    print(f"  !! ERROR: {e}")

    summary = summarize(results)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = Path(f"./benchmarks/{ts}")
    write_outputs(results, summary, outdir)

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"\nResults saved to: {outdir}")


if __name__ == "__main__":
    main()
