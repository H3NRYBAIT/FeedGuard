"""
eval/benchmark.py

Runs the compiled C++ pipelines (sequential, OpenMP, MPI) across a range of
dataset sizes and thread/process counts, and writes a single CSV plus a
speedup/efficiency difference table -- the core deliverable artifact for
the "Sequential Baseline + Parallel Implementations" requirement.

Usage:
    python3 eval/benchmark.py --build-dir build --sizes 2000 10000 30000 \
        --threads 1 2 4 --ranks 1 2 4 --out data/processed/benchmark_results.csv
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

METRIC_RE = re.compile(r"(\w+)=([^\s]+)")


def parse_output(line: str) -> dict:
    out = {}
    for key, val in METRIC_RE.findall(line):
        try:
            out[key] = float(val)
        except ValueError:
            out[key] = val
    return out


def run_binary(cmd, label):
    print(f"  -> {label}: {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        print(f"     FAILED (exit {proc.returncode}): {proc.stderr.strip()[-500:]}")
        return None
    # the one line of metrics is printed to stdout
    for line in proc.stdout.strip().splitlines():
        if line.startswith("mode="):
            return parse_output(line)
    print(f"     no metrics line found in output: {proc.stdout!r}")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", default="build")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--sizes", nargs="+", type=int, default=[2000, 10000, 30000])
    ap.add_argument("--threads", nargs="+", type=int, default=[1, 2, 4])
    ap.add_argument("--ranks", nargs="+", type=int, default=[1, 2, 4])
    ap.add_argument("--out", default="data/processed/benchmark_results.csv")
    ap.add_argument("--repeats", type=int, default=1)
    args = ap.parse_args()

    build = Path(args.build_dir)
    seq_bin = build / "main_sequential"
    omp_bin = build / "main_omp"
    mpi_bin = build / "main_mpi"

    results = []

    for n in args.sizes:
        in_csv = Path(args.data_dir) / f"ioc_{n}.csv"
        if not in_csv.exists():
            print(f"skip n={n}: {in_csv} not found (generate it first)")
            continue

        # --- Sequential baseline ---
        seq_times = []
        for rep in range(args.repeats):
            out_csv = f"/tmp/bench_seq_{n}_{rep}.csv"
            metrics = run_binary([str(seq_bin), str(in_csv), out_csv], f"sequential n={n} rep={rep}")
            if metrics:
                seq_times.append(metrics["total_s"])
                results.append({"n": n, "paradigm": "sequential", "workers": 1,
                                 "total_s": metrics["total_s"],
                                 "feature_extraction_s": metrics["feature_extraction_s"],
                                 "scoring_s": metrics["scoring_s"]})
        seq_best = min(seq_times) if seq_times else None

        # --- OpenMP ---
        for t in args.threads:
            out_csv = f"/tmp/bench_omp_{n}_{t}.csv"
            metrics = run_binary([str(omp_bin), str(in_csv), out_csv, str(t)], f"openmp n={n} threads={t}")
            if metrics:
                row = {"n": n, "paradigm": "openmp", "workers": t,
                       "total_s": metrics["total_s"],
                       "feature_extraction_s": metrics["feature_extraction_s"],
                       "scoring_s": metrics["scoring_s"]}
                if seq_best:
                    row["speedup"] = seq_best / metrics["total_s"]
                    row["efficiency"] = row["speedup"] / t
                results.append(row)

        # --- MPI ---
        if mpi_bin.exists():
            for r in args.ranks:
                out_csv = f"/tmp/bench_mpi_{n}_{r}.csv"
                cmd = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(r),
                       str(mpi_bin), str(in_csv), out_csv]
                metrics = run_binary(cmd, f"mpi n={n} ranks={r}")
                if metrics:
                    row = {"n": n, "paradigm": "mpi", "workers": r,
                           "total_s": metrics["total_s"],
                           "feature_extraction_s": metrics["feature_extraction_s"],
                           "scoring_s": metrics["scoring_s"]}
                    if seq_best:
                        row["speedup"] = seq_best / metrics["total_s"]
                        row["efficiency"] = row["speedup"] / r
                    results.append(row)

    df = pd.DataFrame(results)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"\nWrote {len(df)} rows to {out_path}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
