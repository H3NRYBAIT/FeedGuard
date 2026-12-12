"""
parallel/full_pipeline_parallel.py

FeedGuard - Phase 3 (Full Parallel Suite)

Hybrid pipeline: combines both parallel paradigms implemented so far.

  Stage 1 (ingestion)          sequential (cheap, I/O bound, not profiled
                                as a bottleneck in Phase 1)
  Stage 2 (feature extraction) DATA parallelism, multiprocessing.Pool
                                (parallel/feature_extraction_parallel.py,
                                Phase 2)
  Stage 3 (scoring)            TASK parallelism, ThreadPoolExecutor
                                (parallel/scoring_parallel.py, Phase 3)
  Stage 4 (flagging)           sequential (negligible cost, see Phase 1
                                timings: ~0.02s even at n=20,000)

This is a hybrid because it mixes two different parallel paradigms in one
pipeline, each matched to the stage it helps most: feature extraction is
an embarrassingly data-parallel loop over independent IOCs, while scoring
is two independent model computations better suited to task parallelism.
"""

import time

from models.scoring import flag_iocs
from parallel.feature_extraction_parallel import extract_features_parallel
from parallel.scoring_parallel import score_iocs_parallel


def run_pipeline_parallel(df, feature_workers: int = 4, scoring_workers: int = 2):
    timings = {}

    t0 = time.perf_counter()
    features_df = extract_features_parallel(df, n_workers=feature_workers)
    timings["feature_extraction"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    scored_df = score_iocs_parallel(features_df, n_workers=scoring_workers)
    timings["scoring"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    flagged_df = flag_iocs(scored_df)
    timings["flagging"] = time.perf_counter() - t0

    timings["total"] = sum(timings.values())
    return flagged_df, timings
