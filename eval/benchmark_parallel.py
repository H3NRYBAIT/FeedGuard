"""
eval/benchmark_parallel.py

FeedGuard - Phase 2 (First Parallel Implementation)

Benchmarks the parallel feature extraction stage (parallel/feature_extraction_parallel.py)
against the sequential baseline (features/feature_extraction.py) across a
range of worker counts, for a fixed dataset size, and reports:
  - wall-clock time per worker count
  - speedup S_p = T_1 / T_p  (T_1 = parallel code path run with 1 worker,
    which is the fairest baseline since it shares all overhead except the
    pool itself; the pure Phase 1 sequential time is also reported for
    reference)
  - efficiency E_p = S_p / p

Usage:
    python -m eval.benchmark_parallel --input data/processed/ioc_20000.csv \
        --workers 1 2 4 8 --repeats 3
"""

import argparse
import statistics
import time

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from features.feature_extraction import extract_features
from parallel.feature_extraction_parallel import extract_features_parallel


def time_sequential(df, repeats=3):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        extract_features(df)
        times.append(time.perf_counter() - t0)
    return times


def time_parallel(df, n_workers, repeats=3):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        extract_features_parallel(df, n_workers=n_workers)
        times.append(time.perf_counter() - t0)
    return times


def run_benchmark(input_path, worker_counts, repeats=3):
    df = pd.read_csv(input_path, parse_dates=["first_seen"])
    print(f"Dataset: {input_path} ({len(df)} records, {df['ioc_id'].nunique()} unique IOCs)")

    print(f"\nTiming sequential baseline ({repeats} repeats)...")
    seq_times = time_sequential(df, repeats=repeats)
    seq_median = statistics.median(seq_times)
    print(f"  sequential median: {seq_median:.4f}s  (all runs: {[round(t, 4) for t in seq_times]})")

    rows = []
    t1_parallel_median = None
    for w in worker_counts:
        print(f"\nTiming parallel feature extraction with {w} worker(s) ({repeats} repeats)...")
        times = time_parallel(df, w, repeats=repeats)
        median = statistics.median(times)
        print(f"  workers={w} median: {median:.4f}s  (all runs: {[round(t, 4) for t in times]})")
        if w == 1:
            t1_parallel_median = median
        rows.append({"workers": w, "median_time_s": median, "all_runs_s": times})

    for row in rows:
        row["speedup_vs_parallel_w1"] = t1_parallel_median / row["median_time_s"]
        row["speedup_vs_sequential_baseline"] = seq_median / row["median_time_s"]
        row["efficiency_vs_parallel_w1"] = row["speedup_vs_parallel_w1"] / row["workers"]

    results_df = pd.DataFrame(rows)
    results_df["sequential_baseline_median_s"] = seq_median
    return results_df


def plot_results(results_df, out_png):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax1.plot(results_df["workers"], results_df["median_time_s"], marker="o", color="tab:blue")
    ax1.set_xlabel("Number of worker processes")
    ax1.set_ylabel("Median wall-clock time (s)")
    ax1.set_title("Runtime vs. Worker Count")
    ax1.grid(True, alpha=0.3)

    ideal_speedup = results_df["workers"]
    ax2.plot(results_df["workers"], results_df["speedup_vs_parallel_w1"], marker="o",
             color="tab:green", label="Measured speedup")
    ax2.plot(results_df["workers"], ideal_speedup, linestyle="--", color="gray", label="Ideal (linear) speedup")
    ax2.set_xlabel("Number of worker processes")
    ax2.set_ylabel("Speedup (relative to 1 worker)")
    ax2.set_title("Speedup vs. Worker Count")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print(f"\nChart written to {out_png}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark parallel feature extraction speedup.")
    parser.add_argument("--input", required=True, help="path to a prepared IOC CSV")
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--repeats", type=int, default=3, help="repeats per configuration (median reported)")
    parser.add_argument("--out", default="data/processed/parallel_benchmark_results.csv")
    parser.add_argument("--chart", default="data/processed/parallel_speedup_chart.png")
    args = parser.parse_args()

    results_df = run_benchmark(args.input, args.workers, repeats=args.repeats)
    results_df.to_csv(args.out, index=False)
    print(f"\nResults written to {args.out}")
    print(results_df[["workers", "median_time_s", "speedup_vs_parallel_w1",
                       "efficiency_vs_parallel_w1", "speedup_vs_sequential_baseline"]].to_string(index=False))
    plot_results(results_df, args.chart)


if __name__ == "__main__":
    main()
