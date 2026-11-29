"""
eval/benchmark.py

FeedGuard - Phase 1 (Sequential Baseline)

Generates datasets at several sizes, runs the sequential pipeline on each,
and records per-stage wall-clock timings to a CSV plus a bar chart, for
the baseline measurements required by Phase 1.

Usage:
    python -m eval.benchmark --sizes 1000 5000 20000 --out data/processed/benchmark_results.csv
"""

import argparse
import os
import subprocess
import sys

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval.run_sequential import run_pipeline


def ensure_dataset(n: int, data_dir: str, seed: int = 42) -> str:
    path = os.path.join(data_dir, f"ioc_{n}.csv")
    if not os.path.exists(path):
        subprocess.run(
            [sys.executable, "-m", "ingestion.generate_data",
             "--n", str(n), "--out", path, "--seed", str(seed)],
            check=True,
        )
    return path


def run_benchmark(sizes, data_dir="data/processed", out_csv="data/processed/benchmark_results.csv"):
    os.makedirs(data_dir, exist_ok=True)
    rows = []
    for n in sizes:
        dataset_path = ensure_dataset(n, data_dir)
        report_path = os.path.join(data_dir, f"report_{n}.csv")
        print(f"\n=== Benchmarking n={n} legitimate IOCs ===")
        _, timings = run_pipeline(dataset_path, report_path, verbose=True)
        row = {"n_legitimate_iocs": n}
        row.update(timings)
        rows.append(row)

    results_df = pd.DataFrame(rows)
    results_df.to_csv(out_csv, index=False)
    print(f"\nBenchmark results written to {out_csv}")
    print(results_df.to_string(index=False))
    return results_df


def plot_results(results_df, out_png="data/processed/benchmark_chart.png"):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(results_df["n_legitimate_iocs"], results_df["total"], marker="o", label="Total")
    ax.plot(results_df["n_legitimate_iocs"], results_df["feature_extraction"], marker="o",
            label="Feature extraction")
    ax.plot(results_df["n_legitimate_iocs"], results_df["scoring"], marker="o", label="Scoring")
    ax.set_xlabel("Number of legitimate IOCs (dataset size)")
    ax.set_ylabel("Wall-clock time (seconds)")
    ax.set_title("FeedGuard Sequential Baseline: Runtime vs. Dataset Size")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print(f"Chart written to {out_png}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark the FeedGuard sequential baseline.")
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 5000, 20000],
                         help="dataset sizes (number of legitimate IOCs) to benchmark")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--out", default="data/processed/benchmark_results.csv")
    parser.add_argument("--chart", default="data/processed/benchmark_chart.png")
    args = parser.parse_args()

    results_df = run_benchmark(args.sizes, data_dir=args.data_dir, out_csv=args.out)
    plot_results(results_df, out_png=args.chart)


if __name__ == "__main__":
    main()
