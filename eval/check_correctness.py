"""
eval/check_correctness.py

FeedGuard - Phase 2 (First Parallel Implementation)

Side-by-side correctness check: runs the sequential feature extraction
(features/feature_extraction.py, Phase 1) and the parallel feature
extraction (parallel/feature_extraction_parallel.py, Phase 2) on the same
input dataset, aligns their outputs by ioc_id, and verifies they are
identical (exact match for categorical columns, floating-point tolerance
for numeric columns, since multiprocessing can reorder floating-point
summation and introduce tiny rounding differences).

Usage:
    python -m eval.check_correctness --input data/processed/ioc_5000.csv --workers 4
"""

import argparse
import sys

import numpy as np
import pandas as pd

from features.feature_extraction import extract_features
from parallel.feature_extraction_parallel import extract_features_parallel

NUMERIC_COLUMNS = ["n_feeds", "velocity", "age_days", "whois_age_days", "volume_zscore"]
CATEGORICAL_COLUMNS = ["indicator", "type", "label"]


def check_correctness(input_path: str, n_workers: int, atol: float = 1e-8, rtol: float = 1e-6):
    df = pd.read_csv(input_path, parse_dates=["first_seen"])

    seq_df = extract_features(df).sort_values("ioc_id").reset_index(drop=True)
    par_df = extract_features_parallel(df, n_workers=n_workers).sort_values("ioc_id").reset_index(drop=True)

    report = {"input": input_path, "n_workers": n_workers, "checks": []}
    all_ok = True

    # 1. Same set of IOCs
    same_ids = list(seq_df["ioc_id"]) == list(par_df["ioc_id"])
    report["checks"].append(("same_ioc_ids_in_same_order_after_sort", same_ids))
    all_ok &= same_ids

    if not same_ids:
        missing_in_par = set(seq_df["ioc_id"]) - set(par_df["ioc_id"])
        missing_in_seq = set(par_df["ioc_id"]) - set(seq_df["ioc_id"])
        report["missing_in_parallel"] = list(missing_in_par)[:10]
        report["missing_in_sequential"] = list(missing_in_seq)[:10]

    # 2. Row counts match
    same_len = len(seq_df) == len(par_df)
    report["checks"].append(("same_row_count", same_len))
    all_ok &= same_len

    # 3. Categorical columns match exactly
    for col in CATEGORICAL_COLUMNS:
        matches = (seq_df[col].values == par_df[col].values).all()
        report["checks"].append((f"exact_match:{col}", bool(matches)))
        all_ok &= bool(matches)

    # 4. Numeric columns match within floating-point tolerance
    for col in NUMERIC_COLUMNS:
        close = np.allclose(seq_df[col].values, par_df[col].values, atol=atol, rtol=rtol)
        max_abs_diff = float(np.max(np.abs(seq_df[col].values - par_df[col].values)))
        report["checks"].append((f"numeric_close:{col}", bool(close)))
        report[f"max_abs_diff:{col}"] = max_abs_diff
        all_ok &= bool(close)

    report["all_passed"] = all_ok
    return report


def print_report(report):
    print(f"Input: {report['input']}")
    print(f"Workers: {report['n_workers']}")
    print()
    for name, passed in report["checks"]:
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {name}")
    print()
    for key in report:
        if key.startswith("max_abs_diff"):
            print(f"  {key}: {report[key]:.2e}")
    if not report["all_passed"]:
        if "missing_in_parallel" in report:
            print(f"\n  IOCs in sequential but not parallel: {report['missing_in_parallel']}")
        if "missing_in_sequential" in report:
            print(f"  IOCs in parallel but not sequential: {report['missing_in_sequential']}")
    print()
    print("RESULT:", "ALL CHECKS PASSED" if report["all_passed"] else "CORRECTNESS CHECK FAILED")


def main():
    parser = argparse.ArgumentParser(description="Check parallel vs. sequential correctness.")
    parser.add_argument("--input", required=True, help="path to prepared IOC CSV")
    parser.add_argument("--workers", type=int, default=4, help="number of parallel workers to test")
    args = parser.parse_args()

    report = check_correctness(args.input, args.workers)
    print_report(report)
    sys.exit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main()
