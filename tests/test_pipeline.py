"""
tests/test_pipeline.py

Minimal smoke tests for the Phase 1 sequential baseline. Run with:
    python -m pytest tests/ -v
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from ingestion.generate_data import generate_clean_dataset, inject_poisoning
from features.feature_extraction import extract_features
from models.scoring import score_iocs, flag_iocs
from datetime import datetime


def _tiny_dataset():
    start = datetime(2026, 11, 1)
    rows = generate_clean_dataset(n_iocs=50, start_time=start, span_hours=24)
    rows = inject_poisoning(rows, start_time=start, span_hours=24, poison_fraction=0.2)
    return pd.DataFrame(rows)


def test_generate_dataset_has_both_labels():
    df = _tiny_dataset()
    assert "benign" in set(df["label"])
    assert any(label.startswith("poisoned") for label in df["label"])


def test_feature_extraction_one_row_per_ioc():
    df = _tiny_dataset()
    df["first_seen"] = pd.to_datetime(df["first_seen"])
    features = extract_features(df)
    assert len(features) == df["ioc_id"].nunique()
    for col in ["n_feeds", "velocity", "age_days", "whois_age_days", "volume_zscore"]:
        assert col in features.columns


def test_scoring_produces_trust_score_in_range():
    df = _tiny_dataset()
    df["first_seen"] = pd.to_datetime(df["first_seen"])
    features = extract_features(df)
    scored = score_iocs(features)
    assert scored["trust_score"].between(0, 1).all()


def test_flagging_assigns_known_verdicts():
    df = _tiny_dataset()
    df["first_seen"] = pd.to_datetime(df["first_seen"])
    features = extract_features(df)
    scored = score_iocs(features)
    flagged = flag_iocs(scored)
    assert set(flagged["verdict"]).issubset({"trusted", "analyst_flag", "quarantine"})
