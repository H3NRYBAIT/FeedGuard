"""
parallel/feature_extraction_parallel.py

FeedGuard - Phase 2 (First Parallel Implementation)

Data-parallel version of the feature extraction stage, which Phase 1's
benchmark identified as the dominant and fastest-growing cost in the
sequential pipeline (up to 76% of total runtime at n=20,000).

Paradigm: data parallelism via a process pool (Python's multiprocessing),
matching Section 4.1 of the Scope Pack and the refined decomposition in
Phase 1's README Section 6.

Decomposition used here (slightly refined from the original time-bucket
proposal, see docs/phase2_notes.md for the justification):
  1. A single, cheap sequential pass builds the global per-time-bucket,
     per-feed submission counts and bucket statistics (mean/std), since
     every worker needs this shared, read-only information to compute the
     volume z-score feature. This pass is O(n) and inexpensive relative
     to the per-IOC aggregation below.
  2. The set of unique IOCs is partitioned into N equal-sized chunks
     (N = number of worker processes).
  3. Each worker independently computes the five engineered features
     for its chunk of IOCs (the Map step), using the shared bucket
     statistics from step 1 but touching no other worker's data.
  4. The main process concatenates all workers' per-chunk feature
     tables into a single result (the Reduce step).

This produces output identical to features/feature_extraction.py
(verified in eval/check_correctness.py), but does the expensive per-IOC
loop across multiple CPU cores instead of one.
"""

import time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd

TIME_BUCKET_MINUTES = 30  # must match features/feature_extraction.py

# Populated once per worker process via the Pool initializer, so the
# (potentially large) shared read-only statistics are not re-pickled on
# every single task dispatch.
_WORKER_BUCKET_FEED_COUNTS = None
_WORKER_BUCKET_STATS = None


def _time_bucket(ts, bucket_minutes=TIME_BUCKET_MINUTES):
    epoch_minutes = int(ts.timestamp() // 60)
    return epoch_minutes // bucket_minutes


def _build_shared_statistics(df: pd.DataFrame):
    """Sequential pass 1: per-bucket, per-feed counts and bucket mean/std.

    Identical logic to features/feature_extraction.py's first pass, kept
    sequential because it is O(n) and cheap, and because every worker
    needs the *complete* picture (not just its own chunk) to compute a
    meaningful population-level z-score.
    """
    bucket_feed_counts = defaultdict(int)
    for _, row in df.iterrows():
        bucket_feed_counts[(row["time_bucket"], row["feed"])] += 1

    bucket_volumes = defaultdict(list)
    for (bucket, feed), count in bucket_feed_counts.items():
        bucket_volumes[bucket].append(count)

    bucket_stats = {}
    for bucket, counts in bucket_volumes.items():
        arr = np.array(counts, dtype=float)
        bucket_stats[bucket] = (arr.mean(), arr.std() if arr.std() > 1e-6 else 1.0)

    return dict(bucket_feed_counts), bucket_stats


def _init_worker(bucket_feed_counts, bucket_stats):
    """Pool initializer: runs once per worker process, not once per task."""
    global _WORKER_BUCKET_FEED_COUNTS, _WORKER_BUCKET_STATS
    _WORKER_BUCKET_FEED_COUNTS = bucket_feed_counts
    _WORKER_BUCKET_STATS = bucket_stats


def _process_ioc_chunk(chunk):
    """Worker task (the Map step): compute features for one chunk of IOCs.

    `chunk` is a list of (ioc_id, records) pairs, where records is a list
    of plain dicts (not pandas Series, to keep inter-process pickling cheap).
    """
    feature_rows = []
    for ioc_id, records in chunk:
        feeds_seen = [r["feed"] for r in records]
        n_feeds = len(set(feeds_seen))

        records_sorted = sorted(records, key=lambda r: r["first_seen"])
        if len(records_sorted) > 1:
            span_hours = max(
                (records_sorted[-1]["first_seen"] - records_sorted[0]["first_seen"]).total_seconds() / 3600,
                1 / 60,
            )
            velocity = len(records_sorted) / span_hours
        else:
            velocity = 0.0

        age_days = float(records[0]["age_days"])
        whois_age_days = age_days

        zscores = []
        for r in records:
            mean, std = _WORKER_BUCKET_STATS[r["time_bucket"]]
            feed_count = _WORKER_BUCKET_FEED_COUNTS[(r["time_bucket"], r["feed"])]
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
    return feature_rows


def _chunk_list(items, n_chunks):
    """Split a list into n_chunks near-equal-sized parts."""
    n_chunks = max(1, n_chunks)
    k, m = divmod(len(items), n_chunks)
    chunks = []
    start = 0
    for i in range(n_chunks):
        size = k + (1 if i < m else 0)
        chunks.append(items[start:start + size])
        start += size
    return [c for c in chunks if c]  # drop empty chunks if n_chunks > n_iocs


def extract_features_parallel(df: pd.DataFrame, n_workers: int = 4) -> pd.DataFrame:
    """Parallel (data-parallel, multiprocessing) feature extraction.

    Produces a result identical (up to row order) to
    features.feature_extraction.extract_features(df).
    """
    df = df.copy()
    df["first_seen"] = pd.to_datetime(df["first_seen"])
    df["time_bucket"] = df["first_seen"].apply(_time_bucket)

    # Sequential shared-statistics pass (Section: see module docstring)
    bucket_feed_counts, bucket_stats = _build_shared_statistics(df)

    # Group records per IOC as plain dicts (cheap to pickle to worker processes)
    ioc_records = defaultdict(list)
    for row in df.to_dict("records"):
        ioc_records[row["ioc_id"]].append(row)

    ioc_items = list(ioc_records.items())
    chunks = _chunk_list(ioc_items, n_workers)

    if n_workers <= 1 or len(chunks) <= 1:
        # Degenerate case: run single-process, still through the same code
        # path, so n_workers=1 is a fair, apples-to-apples T1 baseline.
        _init_worker(bucket_feed_counts, bucket_stats)
        results = [_process_ioc_chunk(chunk) for chunk in chunks]
    else:
        with Pool(
            processes=len(chunks),
            initializer=_init_worker,
            initargs=(bucket_feed_counts, bucket_stats),
        ) as pool:
            results = pool.map(_process_ioc_chunk, chunks)

    # Reduce step: concatenate all workers' per-chunk feature tables
    all_rows = [row for chunk_result in results for row in chunk_result]
    return pd.DataFrame(all_rows)


def extract_features_parallel_timed(df: pd.DataFrame, n_workers: int = 4):
    start = time.perf_counter()
    features = extract_features_parallel(df, n_workers=n_workers)
    elapsed = time.perf_counter() - start
    return features, elapsed
