"""
eval/check_correctness_scoring.py

FeedGuard - Phase 3 (Full Parallel Suite)

Side-by-side correctness check for the second paradigm: compares the
sequential scoring stage (models/scoring.score_iocs) against the
task-parallel scoring stage (parallel/scoring_parallel.score_iocs_parallel)
on the same feature table.

Because both the Isolation Forest (random_state=42) and the autoencoder
(seed=42) are seeded identically and operate on the exact same input
matrix in both versions, with no data split involved, the two outputs are
expected to match exactly (not just within floating-point tolerance),
unlike the Phase 2 data-parallel check where multiprocessing could reorder
floating-point summation.

Usage:
    python -m eval.check_correctness_scoring --input data/processed/ioc_5000.csv
"""

import argparse
import sys

import numpy as np
import pandas as pd

from features.feature_extraction import extract_features
from models.scoring import score_iocs
from parallel.scoring_parallel import score_iocs_parallel

SCORE_COLUMNS = ["iso_forest_score", "autoencoder_score", "trust_score"]


def check_correctness_scoring(input_path: str, atol: float = 1e-8, rtol: float = 1e-6):
    df = pd.read_csv(input_path, parse_dates=["first_seen"])
    features_df = extract_features(df)

    seq_df = score_iocs(features_df).sort_values("ioc_id").reset_index(drop=True)
    par_df = score_iocs_parallel(features_df).sort_values("ioc_id").reset_index(drop=True)

    report = {"input": input_path, "checks": []}
    all_ok = True

    same_ids = list(seq_df["ioc_id"]) == list(par_df["ioc_id"])
    report["checks"].append(("same_ioc_ids_in_same_order_after_sort", same_ids))
    all_ok &= same_ids

    same_len = len(seq_df) == len(par_df)
    report["checks"].append(("same_row_count", same_len))
    all_ok &= same_len

    for col in SCORE_COLUMNS:
        close = np.allclose(seq_df[col].values, par_df[col].values, atol=atol, rtol=rtol)
        max_abs_diff = float(np.max(np.abs(seq_df[col].values - par_df[col].values)))
        report["checks"].append((f"numeric_close:{col}", bool(close)))
        report[f"max_abs_diff:{col}"] = max_abs_diff
        all_ok &= bool(close)

    report["all_passed"] = all_ok
    return report


def print_report(report):
    print(f"Input: {report['input']}")
    print()
    for name, passed in report["checks"]:
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {name}")
    print()
    for key in report:
        if key.startswith("max_abs_diff"):
            print(f"  {key}: {report[key]:.2e}")
    print()
    print("RESULT:", "ALL CHECKS PASSED" if report["all_passed"] else "CORRECTNESS CHECK FAILED")


def main():
    parser = argparse.ArgumentParser(description="Check parallel vs. sequential scoring correctness.")
    parser.add_argument("--input", required=True, help="path to a prepared IOC CSV")
    args = parser.parse_args()

    report = check_correctness_scoring(args.input)
    print_report(report)
    sys.exit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main()
