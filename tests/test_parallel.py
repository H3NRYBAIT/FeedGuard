"""
tests/test_parallel.py

FeedGuard - Phase 2 (First Parallel Implementation)

Verifies the parallel feature extraction stage produces output identical
to the sequential baseline, across several worker counts. Run with:
    python -m pytest tests/test_parallel.py -v
"""

import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest

from ingestion.generate_data import generate_clean_dataset, inject_poisoning
from features.feature_extraction import extract_features
from parallel.feature_extraction_parallel import extract_features_parallel

NUMERIC_COLUMNS = ["n_feeds", "velocity", "age_days", "whois_age_days", "volume_zscore"]


def _tiny_dataset():
    start = datetime(2026, 11, 1)
    rows = generate_clean_dataset(n_iocs=200, start_time=start, span_hours=48)
    rows = inject_poisoning(rows, start_time=start, span_hours=48, poison_fraction=0.15)
    df = pd.DataFrame(rows)
    df["first_seen"] = pd.to_datetime(df["first_seen"])
    return df


@pytest.mark.parametrize("n_workers", [1, 2, 4, 8])
def test_parallel_matches_sequential(n_workers):
    df = _tiny_dataset()

    seq_df = extract_features(df).sort_values("ioc_id").reset_index(drop=True)
    par_df = extract_features_parallel(df, n_workers=n_workers).sort_values("ioc_id").reset_index(drop=True)

    assert list(seq_df["ioc_id"]) == list(par_df["ioc_id"])
    assert len(seq_df) == len(par_df)

    for col in NUMERIC_COLUMNS:
        assert np.allclose(seq_df[col].values, par_df[col].values, atol=1e-8, rtol=1e-6), (
            f"Column {col} differs between sequential and parallel (workers={n_workers})"
        )

    for col in ["indicator", "type", "label"]:
        assert (seq_df[col].values == par_df[col].values).all(), (
            f"Column {col} differs between sequential and parallel (workers={n_workers})"
        )
