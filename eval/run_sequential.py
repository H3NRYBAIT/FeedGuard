"""
eval/run_sequential.py

FeedGuard - Phase 1 (Sequential Baseline)

Runs the full sequential pipeline (ingest -> extract features -> score ->
flag -> report) on a prepared IOC CSV, prints per-stage wall-clock timing,
and writes a flagged-IOC report.

Usage:
    python -m eval.run_sequential --input data/processed/ioc_10000.csv \
        --report data/processed/report_10000.csv
"""

import argparse
import time

import pandas as pd

from features.feature_extraction import extract_features_timed
from models.scoring import score_iocs_timed, flag_iocs


def run_pipeline(input_path: str, report_path: str = None, verbose: bool = True):
    timings = {}

    t0 = time.perf_counter()
    df = pd.read_csv(input_path, parse_dates=["first_seen"])
    timings["ingestion_load"] = time.perf_counter() - t0

    features_df, t_features = extract_features_timed(df)
    timings["feature_extraction"] = t_features

    scored_df, t_scoring = score_iocs_timed(features_df)
    timings["scoring"] = t_scoring

    t0 = time.perf_counter()
    flagged_df = flag_iocs(scored_df)
    timings["flagging"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    if report_path:
        flagged_df.sort_values("trust_score").to_csv(report_path, index=False)
    timings["reporting"] = time.perf_counter() - t0

    timings["total"] = sum(timings.values())

    if verbose:
        n_raw = len(df)
        n_unique = df["ioc_id"].nunique()
        print(f"Input records: {n_raw} (unique IOCs: {n_unique})")
        print("Verdict counts:")
        print(flagged_df["verdict"].value_counts().to_string())
        print("\nStage timings (seconds):")
        for stage, elapsed in timings.items():
            print(f"  {stage:20s} {elapsed:.4f}")

    return flagged_df, timings


def main():
    parser = argparse.ArgumentParser(description="Run the FeedGuard sequential baseline.")
    parser.add_argument("--input", required=True, help="path to prepared IOC CSV")
    parser.add_argument("--report", default=None, help="path to write the flagged-IOC report CSV")
    args = parser.parse_args()

    run_pipeline(args.input, args.report)


if __name__ == "__main__":
    main()
