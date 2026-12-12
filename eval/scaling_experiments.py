"""
eval/scaling_experiments.py

FeedGuard - Phase 3 (Full Parallel Suite)

Systematic experimental campaign required for Phase 3:

  STRONG SCALING: fixed problem size, varying worker count. Measures how
  much a FIXED amount of work speeds up as more workers are added.
  (eval/benchmark_parallel.py already does this for feature extraction
  alone, Phase 2; this script repeats it for the full hybrid pipeline.)

  WEAK SCALING: problem size grows proportionally with worker count, so
  the work PER WORKER stays constant. Ideal weak scaling keeps runtime
  flat as both workers and data grow together; this measures whether the
  implementation keeps pace with growing data when given proportionally
  more workers, rather than how much a fixed job speeds up.

Usage:
    python -m eval.scaling_experiments --mode strong --base-input data/processed/ioc_20000.csv
    python -m eval.scaling_experiments --mode weak --base-n 5000
    python -m eval.scaling_experiments --mode both --base-input data/processed/ioc_20000.csv --base-n 5000
"""

import argparse
import random
import statistics
import time
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ingestion.generate_data import generate_clean_dataset, inject_poisoning
from parallel.full_pipeline_parallel import run_pipeline_parallel

WORKER_COUNTS = [1, 2, 4, 8]


def _make_dataset(n_legit, seed=42, poison_fraction=0.05):
    random.seed(seed)
    np.random.seed(seed)
    start_time = datetime(2026, 11, 1)
    span_hours = 72
    rows = generate_clean_dataset(n_legit, start_time, span_hours)
    rows = inject_poisoning(rows, start_time, span_hours, poison_fraction)
    df = pd.DataFrame(rows)
    df["first_seen"] = pd.to_datetime(df["first_seen"])
    return df.sort_values("first_seen").reset_index(drop=True)


def run_strong_scaling(input_path, worker_counts=WORKER_COUNTS, repeats=3):
    """Fixed dataset size, varying feature_workers. scoring_workers fixed at 2
    since the task-parallel scoring stage only has two independent tasks."""
    df = pd.read_csv(input_path, parse_dates=["first_seen"])
    print(f"[strong scaling] dataset: {input_path} ({len(df)} records)")

    rows = []
    t1_time = None
    for w in worker_counts:
        times = []
        for _ in range(repeats):
            _, timings = run_pipeline_parallel(df, feature_workers=w, scoring_workers=2)
            times.append(timings["total"])
        median = statistics.median(times)
        if w == 1:
            t1_time = median
        print(f"  feature_workers={w}: median total time = {median:.4f}s  (runs: {[round(t,4) for t in times]})")
        rows.append({"workers": w, "median_time_s": median})

    for row in rows:
        row["speedup_vs_1_worker"] = t1_time / row["median_time_s"]
        row["efficiency"] = row["speedup_vs_1_worker"] / row["workers"]

    return pd.DataFrame(rows)


def run_weak_scaling(base_n=5000, worker_counts=WORKER_COUNTS, repeats=3):
    """Dataset size scales with worker count (n = base_n * workers), so the
    amount of data handled per worker stays roughly constant. Ideal weak
    scaling keeps median_time_s flat across all worker counts."""
    rows = []
    t1_time = None
    for w in worker_counts:
        n = base_n * w
        print(f"[weak scaling] workers={w}, n_legitimate_iocs={n} ({n // w} per worker)")
        df = _make_dataset(n_legit=n, seed=42)

        times = []
        for _ in range(repeats):
            _, timings = run_pipeline_parallel(df, feature_workers=w, scoring_workers=2)
            times.append(timings["total"])
        median = statistics.median(times)
        if w == 1:
            t1_time = median
        print(f"  median total time = {median:.4f}s  (runs: {[round(t,4) for t in times]})")
        rows.append({"workers": w, "n_legitimate_iocs": n, "median_time_s": median})

    for row in rows:
        row["weak_scaling_efficiency"] = t1_time / row["median_time_s"]  # 1.0 = ideal (flat)

    return pd.DataFrame(rows)


def plot_strong(df, out_png):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.plot(df["workers"], df["median_time_s"], marker="o", color="tab:blue")
    ax1.set_xlabel("Feature-extraction workers")
    ax1.set_ylabel("Median total pipeline time (s)")
    ax1.set_title("Strong Scaling: Runtime vs. Workers")
    ax1.grid(True, alpha=0.3)

    ax2.plot(df["workers"], df["speedup_vs_1_worker"], marker="o", color="tab:green", label="Measured speedup")
    ax2.plot(df["workers"], df["workers"], linestyle="--", color="gray", label="Ideal (linear) speedup")
    ax2.set_xlabel("Feature-extraction workers")
    ax2.set_ylabel("Speedup")
    ax2.set_title("Strong Scaling: Speedup vs. Workers")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print(f"Chart written to {out_png}")


def plot_weak(df, out_png):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(df["workers"], df["median_time_s"], marker="o", color="tab:purple", label="Measured time")
    ax.axhline(df["median_time_s"].iloc[0], linestyle="--", color="gray", label="Ideal (flat) weak scaling")
    ax.set_xlabel("Workers (data size scales proportionally)")
    ax.set_ylabel("Median total pipeline time (s)")
    ax.set_title("Weak Scaling: Runtime vs. Workers")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print(f"Chart written to {out_png}")


def main():
    parser = argparse.ArgumentParser(description="Run strong and/or weak scaling experiments.")
    parser.add_argument("--mode", choices=["strong", "weak", "both"], default="both")
    parser.add_argument("--base-input", default="data/processed/ioc_20000.csv", help="dataset for strong scaling")
    parser.add_argument("--base-n", type=int, default=5000, help="per-worker dataset size for weak scaling")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    if args.mode in ("strong", "both"):
        strong_df = run_strong_scaling(args.base_input, repeats=args.repeats)
        strong_df.to_csv("data/processed/strong_scaling_results.csv", index=False)
        print(strong_df.to_string(index=False))
        plot_strong(strong_df, "data/processed/strong_scaling_chart.png")

    if args.mode in ("weak", "both"):
        weak_df = run_weak_scaling(base_n=args.base_n, repeats=args.repeats)
        weak_df.to_csv("data/processed/weak_scaling_results.csv", index=False)
        print(weak_df.to_string(index=False))
        plot_weak(weak_df, "data/processed/weak_scaling_chart.png")


if __name__ == "__main__":
    main()
