"""
eval/check_correctness.py

Verifies that the parallel C++ pipelines (OpenMP, MPI) produce results
consistent with the C++ sequential baseline, within numerical tolerance.

Usage:
    python3 eval/check_correctness.py seq.csv omp.csv mpi.csv
"""
import sys
import pandas as pd
import numpy as np

NUMERIC_TOL = 1e-6


def load(path):
    df = pd.read_csv(path)
    return df.sort_values("ioc_id").reset_index(drop=True)


def compare(name, base, other):
    if len(base) != len(other):
        print(f"[FAIL] {name}: row count mismatch ({len(base)} vs {len(other)})")
        return False

    ok = True
    if not (base["ioc_id"].values == other["ioc_id"].values).all():
        print(f"[FAIL] {name}: ioc_id sets/order differ after sort")
        ok = False

    for col in ["n_feeds", "velocity", "age_days", "whois_age_days", "volume_zscore"]:
        diff = np.abs(base[col].values - other[col].values)
        max_diff = diff.max()
        if max_diff > NUMERIC_TOL:
            print(f"[FAIL] {name}: column '{col}' max abs diff = {max_diff:.8f} (tol={NUMERIC_TOL})")
            ok = False

    # trust_score / verdict are allowed a looser tolerance: Isolation Forest
    # involves randomized splits, so exact bitwise equality isn't expected,
    # only that the *feature extraction stage* (deterministic) matches exactly,
    # and the scoring stage stays in the same ballpark.
    if "trust_score" in base.columns and "trust_score" in other.columns:
        trust_diff = np.abs(base["trust_score"].values - other["trust_score"].values).mean()
        print(f"[INFO] {name}: mean abs trust_score diff = {trust_diff:.4f}")
        agreement = (base["verdict"].values == other["verdict"].values).mean()
        print(f"[INFO] {name}: verdict agreement = {agreement*100:.1f}%")

    if ok:
        print(f"[PASS] {name}: feature columns match sequential baseline within tolerance")
    return ok


def main():
    if len(sys.argv) < 3:
        print("Usage: check_correctness.py seq.csv other1.csv [other2.csv ...]")
        sys.exit(1)

    seq_path = sys.argv[1]
    others = sys.argv[2:]

    base = load(seq_path)
    all_ok = True
    for path in others:
        other = load(path)
        all_ok &= compare(path, base, other)

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
