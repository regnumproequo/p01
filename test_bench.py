import json, os
from pathlib import Path

# Flag to run optional smoke test
BENCHMARK_SMOKE_TEST = False

# Build benchmark path
bench_path = Path.cwd() / "benchmarks" / "jarvis_reasoning_v01_20261218_115727.json"

try:
    with open(bench_path, "r", encoding="utf-8") as f:
        bench_data = json.load(f)
except FileNotFoundError:
    print(f"[ERROR] Benchmark file not found: {bench_path}")
    bench_data = None

if bench_data is None:
    print("[WARN] Skipping benchmark analysis due to missing data.")
else:
    # Validate required keys
    required_keys = {"configurations", "routing_runs", "actual_question_count"}
    missing = required_keys - bench_data.keys()
    if missing:
        print(f"[WARN] Missing keys in benchmark data: {missing}")

    configurations = bench_data.get("configurations", [])
    routing_runs = bench_data.get("routing_runs", [])
    num_questions = bench_data.get("actual_question_count")

    if not configurations or not routing_runs:
        print("[WARN] Empty configurations or routing_runs.")
    else:
        runs_per_config = len(routing_runs) // len(configurations) if len(configurations) > 0 else 0
        if runs_per_config == 0:
            print("[WARN] runs_per_config computed as 0; check benchmark data.")
        metrics = []
        for i, config in enumerate(configurations):
            start = i * runs_per_config
            end = (i + 1) * runs_per_config
            runs = routing_runs[start:end]
            elapsed = [r.get("elapsed_s", 0) for r in runs]
            avg_latency = sum(elapsed) / len(elapsed) if elapsed else 0
            quality = 0
            if runs:
                quality = sum(1 for r in runs if r.get("answer_text") not in ("NONE",)) / len(runs)
            metrics.append((config.get("configuration", "UNKNOWN"), avg_latency, quality))

        # Sort by latency ascending, quality descending
        metrics.sort(key=lambda x: (x[1], -x[2]))
        print("Configuration metrics (latency in sec, quality proxy):")
        for cfg, lat, q in metrics:
            print(f"  {cfg:<5}  Latency: {lat:.2f}s  Quality: {q:.2%}")

        # Find best trade‑off: minimal latency with quality >= 0.5
        candidates = [m for m in metrics if m[2] >= 0.5]
        best = min(candidates, key=lambda m: m[1]) if candidates else metrics[0]
        print("\nRecommended configuration for latency-optimized quality:", best[0])

    # Optional smoke test flag
    if BENCHMARK_SMOKE_TEST:
        print("-" * 72)
        print("SMOKE TEST COMPLETE")
        print("Review results before enabling the full benchmark.")
