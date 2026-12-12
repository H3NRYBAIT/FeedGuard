"""
tests/test_scoring_parallel.py

FeedGuard - Phase 3 (Full Parallel Suite)

Verifies the task-parallel scoring stage (second paradigm) produces output
identical to the sequential scoring stage. Run with:
    python -m pytest tests/test_scoring_parallel.py -v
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
from models.scoring import score_iocs
from parallel.scoring_parallel import score_iocs_parallel

SCORE_COLUMNS = ["iso_forest_score", "autoencoder_score", "trust_score"]


def _tiny_features():
    start = datetime(2026, 11, 1)
    rows = generate_clean_dataset(n_iocs=200, start_time=start, span_hours=48)
    rows = inject_poisoning(rows, start_time=start, span_hours=48, poison_fraction=0.15)
    df = pd.DataFrame(rows)
    df["first_seen"] = pd.to_datetime(df["first_seen"])
    return extract_features(df)


@pytest.mark.parametrize("n_workers", [1, 2])
def test_scoring_parallel_matches_sequential(n_workers):
    features_df = _tiny_features()

    seq_df = score_iocs(features_df).sort_values("ioc_id").reset_index(drop=True)
    par_df = score_iocs_parallel(features_df, n_workers=n_workers).sort_values("ioc_id").reset_index(drop=True)

    assert list(seq_df["ioc_id"]) == list(par_df["ioc_id"])
    assert len(seq_df) == len(par_df)

    for col in SCORE_COLUMNS:
        assert np.allclose(seq_df[col].values, par_df[col].values, atol=1e-8, rtol=1e-6), (
            f"Column {col} differs between sequential and task-parallel scoring (workers={n_workers})"
        )
