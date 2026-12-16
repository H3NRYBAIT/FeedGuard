"""
features/feature_extraction.py

FeedGuard - Phase 1 (Sequential Baseline)

Computes, for each unique IOC (ioc_id), the five features described in the
Scope Pack:
  (a) cross-feed agreement count
  (b) submission velocity (re-submissions per hour from the same feed)
  (c) indicator age (days)
  (d) "WHOIS-style" registration age -> reuses age_days as a proxy
  (e) population-level volume z-score (how unusual this feed's submission
      volume is in its time bucket, versus the other feeds)

This module is intentionally written as explicit, one-record-at-a-time
Python loops (no vectorized pandas groupby shortcuts for the core loop)
so that it faithfully represents the *sequential baseline* algorithm from
Section 3 of the Scope Pack. The parallel version (Phase 3) will replace
these loops with chunked, multi-process execution.
"""

import time
from collections import defaultdict

import numpy as np
import pandas as pd

TIME_BUCKET_MINUTES = 30  # window used for cross-feed corroboration + volume z-score


def _time_bucket(ts, bucket_minutes=TIME_BUCKET_MINUTES):
    epoch_minutes = int(ts.timestamp() // 60)
    return epoch_minutes // bucket_minutes


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """Sequential feature extraction over the raw IOC record table.

    Returns one row per unique ioc_id with the five engineered features.
    """
    df = df.copy()
    df["first_seen"] = pd.to_datetime(df["first_seen"])
    df["time_bucket"] = df["first_seen"].apply(_time_bucket)

    # --- Pass 1: build per-time-bucket, per-feed submission counts (for z-score) ---
    bucket_feed_counts = defaultdict(int)
    for _, row in df.iterrows():
        bucket_feed_counts[(row["time_bucket"], row["feed"])] += 1

    # mean/std of submission volume per bucket, across feeds, for z-score normalization
    bucket_volumes = defaultdict(list)
    for (bucket, feed), count in bucket_feed_counts.items():
        bucket_volumes[bucket].append(count)
    bucket_stats = {}
    for bucket, counts in bucket_volumes.items():
        arr = np.array(counts, dtype=float)
        bucket_stats[bucket] = (arr.mean(), arr.std() if arr.std() > 1e-6 else 1.0)

    # --- Pass 2: per-IOC aggregation (sequential, one record at a time) ---
    ioc_records = defaultdict(list)
    for _, row in df.iterrows():
        ioc_records[row["ioc_id"]].append(row)

    feature_rows = []
    for ioc_id, records in ioc_records.items():
        feeds_seen = [r["feed"] for r in records]
        n_feeds = len(set(feeds_seen))  # (a) cross-feed agreement count

        # (b) submission velocity: re-submissions per hour from the same feed
        records_sorted = sorted(records, key=lambda r: r["first_seen"])
        if len(records_sorted) > 1:
            span_hours = max(
                (records_sorted[-1]["first_seen"] - records_sorted[0]["first_seen"]).total_seconds() / 3600,
                1 / 60,  # avoid division by zero for near-simultaneous submissions
            )
            velocity = len(records_sorted) / span_hours
        else:
            velocity = 0.0

        # (c) indicator age in days (same across records for one ioc_id)
        age_days = float(records[0]["age_days"])

        # (d) WHOIS/registration-age proxy: reuse age_days (no live WHOIS lookups in Phase 1)
        whois_age_days = age_days

        # (e) population-level volume z-score: average, across this IOC's
        # submissions, of how unusual that feed's bucket volume was
        zscores = []
        for r in records:
            mean, std = bucket_stats[(r["time_bucket"])]
            feed_count = bucket_feed_counts[(r["time_bucket"], r["feed"])]
            zscores.append((feed_count - mean) / std)
        volume_zscore = float(np.mean(zscores))

        feature_rows.append(
            {
                "ioc_id": ioc_id,
                "indicator": records[0]["indicator"],
                "type": records[0]["type"],
                "n_feeds": n_feeds,
                "velocity": velocity,
                "age_days": age_days,
                "whois_age_days": whois_age_days,
                "volume_zscore": volume_zscore,
                "label": records[0]["label"],
            }
        )

    return pd.DataFrame(feature_rows)


def extract_features_timed(df: pd.DataFrame):
    start = time.perf_counter()
    features = extract_features(df)
    elapsed = time.perf_counter() - start
    return features, elapsed
