"""
parallel/scoring_parallel.py

FeedGuard - Phase 3 (Full Parallel Suite)

Second parallel paradigm: TASK PARALLELISM, implemented with a thread pool
(concurrent.futures.ThreadPoolExecutor), applied to the scoring stage
(models/scoring.py).

Why task parallelism here, and why threads instead of processes:

  - The scoring stage runs two independent anomaly detectors on the same
    feature table: an Isolation Forest (scikit-learn) and a hand-rolled
    NumPy autoencoder. Neither model depends on the other's output, so
    they are two independent TASKS that can run concurrently, rather than
    one task whose DATA can be split (which is what Phase 2 did for
    feature extraction).

  - Phase 2 showed that on Windows, multiprocessing's "spawn" start method
    pays a large fixed cost per worker process (re-importing the module,
    pickling shared state to every process), which dominated runtime for
    a stage that completes in a few seconds. Both scikit-learn's
    IsolationForest.fit/decision_function and the NumPy autoencoder's
    matrix operations release the Python GIL for most of their work
    (BLAS/LAPACK calls underneath NumPy, and scikit-learn's own use of
    joblib/NumPy internals), so a thread pool can achieve real concurrency
    for this stage without paying any process-spawn or pickling cost at
    all. This is a deliberate paradigm AND mechanism change from Phase 2,
    not just a re-run of the same idea.

Decomposition:
  1. Build the shared, read-only scaled feature matrix X once (cheap,
     sequential: StandardScaler.fit_transform).
  2. Submit two independent tasks to a thread pool:
       Task A: fit the Isolation Forest on X, compute its anomaly scores.
       Task B: fit the autoencoder on X, compute its reconstruction-error
               anomaly scores.
  3. Once both tasks complete, combine their normalized scores into the
     final trust_score (the "join" step of this task-parallel pipeline).

This produces output identical to models/scoring.score_iocs (verified in
eval/check_correctness_scoring.py), but runs the two independent models
concurrently instead of one after another.
"""

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from models.scoring import FEATURE_COLUMNS, SimpleAutoencoder, _minmax_normalize


def _run_isolation_forest(X: np.ndarray, contamination: float):
    iso_forest = IsolationForest(n_estimators=150, contamination=contamination, random_state=42)
    iso_forest.fit(X)
    iso_scores = -iso_forest.decision_function(X)
    return _minmax_normalize(iso_scores)


def _run_autoencoder(X: np.ndarray):
    autoencoder = SimpleAutoencoder(n_features=X.shape[1])
    autoencoder.fit(X, epochs=200)
    ae_errors = autoencoder.reconstruction_error(X)
    return _minmax_normalize(ae_errors)


def score_iocs_parallel(features_df, contamination: float = 0.08, n_workers: int = 2):
    """Task-parallel version of models.scoring.score_iocs.

    Runs the Isolation Forest task and the autoencoder task concurrently
    on a thread pool. n_workers is accepted for interface symmetry with
    the data-parallel stage (and for the benchmark script); with only two
    independent tasks, using more than 2 workers has no further effect,
    since there is nothing more to hand out.
    """
    X_raw = features_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)

    effective_workers = max(1, min(n_workers, 2))

    if effective_workers == 1:
        iso_scores_norm = _run_isolation_forest(X, contamination)
        ae_scores_norm = _run_autoencoder(X)
    else:
        with ThreadPoolExecutor(max_workers=effective_workers) as pool:
            future_iso = pool.submit(_run_isolation_forest, X, contamination)
            future_ae = pool.submit(_run_autoencoder, X)
            iso_scores_norm = future_iso.result()
            ae_scores_norm = future_ae.result()

    trust_score = 1.0 - 0.5 * (iso_scores_norm + ae_scores_norm)

    result = features_df.copy()
    result["iso_forest_score"] = iso_scores_norm
    result["autoencoder_score"] = ae_scores_norm
    result["trust_score"] = trust_score
    return result


def score_iocs_parallel_timed(features_df, contamination: float = 0.08, n_workers: int = 2):
    start = time.perf_counter()
    scored = score_iocs_parallel(features_df, contamination=contamination, n_workers=n_workers)
    elapsed = time.perf_counter() - start
    return scored, elapsed
