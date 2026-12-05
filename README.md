# FeedGuard

**Parallel detection of poisoned Indicators of Compromise (IOCs) in Cyber Threat Intelligence (CTI) feeds.**

Course project — Parallel and Distributed Computing, Fall 2026
Air University, Islamabad (National Cyber Security Academy)

| Name | Roll No. | Role |
|---|---|---|
| Abdullah Hassan | 241565 | Team Lead |
| Muhammad Ibrahim | 241579 | Member |

> **Status:** Phase 2 — First Parallel Implementation complete. The feature extraction stage (the confirmed bottleneck from Phase 1) now has a data-parallel, multiprocessing-based implementation, verified correct against the sequential baseline, with preliminary speedup/efficiency measurements. See `docs/scope-pack.pdf` (Phase 0) and `docs/phase1-submission.pdf` (Phase 1) for earlier submissions.

---

## 1. Problem

Open-source and commercial CTI feeds (ThreatFox, URLhaus, MalwareBazaar, OTX AlienVault, AbuseIPDB) are increasingly targeted by **feed poisoning attacks**, where adversaries inject fake or misleading IOCs to waste analyst time, trigger false blacklisting, or erode trust in automated threat intelligence.

**FeedGuard** ingests IOCs from multiple feeds, cross-validates each indicator against the rest of the feed population, and flags indicators that show statistical signs of injection (low cross-feed agreement, abnormal submission bursts, unusually fresh infrastructure, or coordinated multi-feed injection patterns).

The project implements both a **sequential baseline** (this phase) and a **parallelized pipeline** (upcoming phases), and benchmarks speed-up and efficiency between the two as dataset size and worker count scale, which is the core deliverable for this course.

## 2. Architecture (Sequential Baseline)

```
 Synthetic multi-feed IOC dataset (ingestion/generate_data.py)
          │
          ▼
 Feature extraction (features/feature_extraction.py)
   - cross-feed agreement count
   - submission velocity
   - indicator age
   - WHOIS/registration-age proxy
   - population-level volume z-score
          │
          ▼
 Anomaly scoring (models/scoring.py)
   - Isolation Forest + lightweight NumPy autoencoder (ensemble)
          │
          ▼
 Flagging (trusted / analyst_flag / quarantine)
          │
          ▼
 Report CSV + per-stage wall-clock timings (eval/run_sequential.py)
```

## 3. Repository Structure

```
FeedGuard/
├── ingestion/
│   └── generate_data.py       # synthetic multi-feed IOC + poisoning generator
├── features/
│   └── feature_extraction.py  # sequential, one-record-at-a-time feature engineering
├── models/
│   └── scoring.py             # Isolation Forest + NumPy autoencoder ensemble, flagging
├── eval/
│   ├── run_sequential.py       # runs the full sequential pipeline once, prints stage timings
│   ├── benchmark.py            # runs the sequential pipeline across several dataset sizes
│   ├── check_correctness.py    # parallel vs. sequential correctness check
│   └── benchmark_parallel.py   # parallel speedup/efficiency benchmark across worker counts
├── parallel/
│   └── feature_extraction_parallel.py  # data-parallel (multiprocessing) feature extraction
├── simulator/                  # reserved for a standalone poisoning simulator (next phase)
├── data/
│   ├── raw/                    # not committed, see .gitignore
│   └── processed/              # generated datasets, reports, benchmark results
├── docs/                       # scope pack, phase submissions, diagrams, design notes
├── tests/                      # unit tests (sequential + parallel correctness)
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## 4. Build and Run Instructions

### 4.1 Setup

```bash
git clone https://github.com/H3NRYBAIT/FeedGuard.git
cd FeedGuard
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 4.2 Generate a synthetic dataset

```bash
python -m ingestion.generate_data --n 5000 --out data/processed/ioc_5000.csv
```

`--n` is the number of legitimate IOCs; a configurable fraction (default 5%) of poisoned IOCs across all four attack patterns from the Scope Pack is appended automatically, with ground-truth labels kept for evaluation.

### 4.3 Run the sequential pipeline once

```bash
python -m eval.run_sequential --input data/processed/ioc_5000.csv --report data/processed/report_5000.csv
```

This prints the verdict breakdown (trusted / analyst_flag / quarantine) and the wall-clock time of each pipeline stage, and writes a sorted report CSV.

### 4.4 Run the full benchmark (all required dataset sizes)

```bash
python -m eval.benchmark --sizes 1000 5000 20000
```

This generates each dataset size if missing, runs the pipeline on each, and writes `data/processed/benchmark_results.csv` and `data/processed/benchmark_chart.png`.

## 5. Baseline Wall-Clock Measurements (Phase 1)

Measured on the target hardware (Intel i5, 10th Gen, 32 GB RAM, single-threaded sequential run):

| Dataset size (legitimate IOCs) | Total records (incl. poisoned) | Ingestion+Load (s) | Feature Extraction (s) | Scoring (s) | Flagging (s) | Reporting (s) | **Total (s)** |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000  | 2,058  | 0.046 | 0.659  | 0.808 | 0.002 | 0.046 | **1.561**  |
| 5,000  | 10,143 | 0.057 | 3.708  | 1.370 | 0.004 | 0.229 | **5.368**  |
| 20,000 | 40,567 | 0.131 | 13.574 | 3.123 | 0.021 | 0.976 | **17.825** |

**Observation:** feature extraction is the dominant and fastest-growing cost (about 42% of runtime at n=1,000, growing to about 76% of runtime at n=20,000), confirming the Scope Pack's complexity analysis that the cross-feed comparison step (embedded in feature extraction) is $O(n \cdot f)$ and should be the primary target for parallelization. Scoring grows much more slowly since both the Isolation Forest and the autoencoder process the already-aggregated per-IOC feature table rather than the raw per-record log.

See `data/processed/benchmark_chart.png` for the runtime-vs-size plot and `data/processed/benchmark_results.csv` for the raw numbers.

## 6. Updated Decomposition and Mapping Plan (Refined for Parallel Phases)

Phase 0 proposed partitioning by time window so each worker holds a complete slice of all feeds. Having implemented and profiled the sequential baseline, this plan is refined as follows:

1. **Primary target confirmed: feature extraction.** Timing data shows feature extraction, not scoring, is the dominant cost at every tested scale. The parallel version (Phase 3) will prioritize parallelizing `features/feature_extraction.py` first; parallelizing the scoring stage is a secondary optimization.
2. **Partitioning unit: time bucket, not raw record index.** The current implementation already groups records into `TIME_BUCKET_MINUTES`-wide buckets for cross-feed agreement and volume z-score. These buckets are independent of each other (no feature for an IOC in bucket $k$ depends on data in bucket $k+1$), so time buckets, not arbitrary row slices, will be the unit of work handed to each parallel worker. This preserves correctness without needing a separate "repartition by time window" step.
3. **Reduce step is lightweight.** Because feature extraction already produces one row per IOC, the Map (per-bucket feature extraction) to Reduce (concatenate per-bucket feature tables) step is a simple `pandas.concat`, with no further aggregation logic needed. This simplifies the MapReduce design from Phase 0's Section 4.
4. **Scoring remains a single process pool stage.** Since Isolation Forest fitting benefits from seeing the full feature table at once (contamination estimate depends on the global distribution), scoring will be parallelized only at inference time (`decision_function` calls on data chunks), after a single sequential `fit()` call. This is a refinement from Phase 0, which implied the whole scoring stage could be chunked independently.
5. **Benchmark design validated.** The 1,000 / 5,000 / 20,000 sizes already show clear super-linear growth in feature extraction, so Phase 1's benchmark script (`eval/benchmark.py`) will be reused as-is in Phase 3, simply swapping in the parallel implementation, to produce directly comparable speed-up and efficiency numbers.

## 7. Phase 2: First Parallel Implementation

### 7.1 Paradigm and Module

**Paradigm implemented:** data parallelism via a process pool (Python's `multiprocessing.Pool`), matching the Scope Pack's primary paradigm (Section 4.1).

**Module:** `parallel/feature_extraction_parallel.py` parallelizes `features/feature_extraction.py`, the stage Phase 1's benchmark identified as the dominant and fastest-growing cost (up to 76% of total pipeline runtime at n=20,000).

**Decomposition:**
1. A single, cheap sequential pass builds the shared, read-only per-time-bucket/per-feed submission counts and bucket statistics (every worker needs this to compute the volume z-score feature).
2. The set of unique IOCs is partitioned into *N* equal-sized chunks (*N* = number of worker processes).
3. Each worker (the Map step) independently computes the five engineered features for its chunk of IOCs, using the shared statistics from step 1 but touching no other worker's data.
4. The main process concatenates all workers' per-chunk feature tables into the final result (the Reduce step).

### 7.2 Running It

```bash
# Run parallel feature extraction directly
python -c "
import pandas as pd
from parallel.feature_extraction_parallel import extract_features_parallel
df = pd.read_csv('data/processed/ioc_5000.csv', parse_dates=['first_seen'])
features = extract_features_parallel(df, n_workers=4)
print(features.head())
"

# Side-by-side correctness check against the sequential baseline
python -m eval.check_correctness --input data/processed/ioc_5000.csv --workers 4

# Speedup/efficiency benchmark across a range of worker counts
python -m eval.benchmark_parallel --input data/processed/ioc_20000.csv --workers 1 2 4 8 --repeats 3
```

### 7.3 Correctness Evidence

`eval/check_correctness.py` runs both implementations on the same dataset, sorts both outputs by `ioc_id`, and checks: identical IOC sets, identical row counts, exact match on categorical columns (`indicator`, `type`, `label`), and floating-point-tolerant match (`numpy.allclose`, atol=1e-8) on all five numeric features. This was run at worker counts 1, 2, 4, and 8 against a 1,000-legitimate-IOC dataset (2,058 total records):

| Workers | same_ioc_ids | same_row_count | categorical columns | numeric columns (max abs diff) | Result |
|---:|---|---|---|---|---|
| 1 | PASS | PASS | PASS (all 3) | PASS (0.00e+00 on all 5) | **ALL CHECKS PASSED** |
| 2 | PASS | PASS | PASS (all 3) | PASS (0.00e+00 on all 5) | **ALL CHECKS PASSED** |
| 4 | PASS | PASS | PASS (all 3) | PASS (0.00e+00 on all 5) | **ALL CHECKS PASSED** |
| 8 | PASS | PASS | PASS (all 3) | PASS (0.00e+00 on all 5) | **ALL CHECKS PASSED** |

This is reinforced by `tests/test_parallel.py`, which runs the same comparison as an automated pytest suite parametrized over worker counts 1/2/4/8 and passes in CI.

### 7.4 Preliminary Speedup and Efficiency

Measured with `eval/benchmark_parallel.py` on `data/processed/ioc_20000.csv` (40,567 records,
21,500 unique IOCs), median of 3 repeats per worker count, on the team's target hardware
(Intel i5, 10th generation, Windows).

| Workers | Median time (s) | Speedup vs. 1 worker | Efficiency | Speedup vs. sequential baseline |
|---:|---:|---:|---:|---:|
| 1 | 4.765  | 1.000 | 1.000 | 2.314 |
| 2 | 11.415 | 0.417 | 0.209 | 0.966 |
| 4 | 18.339 | 0.260 | 0.065 | 0.601 |
| 8 | 29.703 | 0.160 | 0.020 | 0.371 |

### 7.5 Observed vs. Ideal Behaviour

Ideal (linear) speedup would give $S_p = p$ and efficiency $E_p = 1$ at every worker count.
The measured result is the opposite: runtime increases monotonically with worker count, and
speedup/efficiency fall well below 1 past a single worker. This is explained by the process
creation model used on Windows rather than by the decomposition itself.

Windows multiprocessing uses the `spawn` start method (unlike `fork` on Linux), meaning every
worker process is started fresh and must receive a complete, independently pickled copy of
the shared, read-only bucket statistics built in step 1 of the decomposition (`bucket_feed_counts`
and `bucket_stats`), passed through the pool initializer. For this dataset size, that shared
state is large enough that the one-time cost of spawning each process and pickling its copy of
the shared statistics exceeds the actual compute time saved by splitting the per-IOC feature
loop across cores. Adding workers compounds this: each additional worker requires its own full
spawn-and-pickle cost, so total wall-clock time grows roughly linearly with worker count instead
of shrinking.

Two things in the data support this explanation rather than a correctness or design flaw:
first, the 1-worker parallel code path is still 2.3x faster than the Phase 1 sequential baseline,
because it replaces repeated `DataFrame.iterrows()` calls with a single `to_dict("records")` pass,
confirming the underlying feature-extraction logic itself is correct and faster when run
single-process; second, the degradation is monotonic and consistent with each process paying a
fixed per-spawn overhead rather than with any one worker count behaving anomalously.

This motivates a concrete refinement for the next phase: replace the per-worker pickled copy of
the shared statistics with a mechanism that avoids re-sending it per process, such as
`multiprocessing.shared_memory`, a `Manager`-backed shared dict, or restructuring the shared
statistics into NumPy arrays passed via a memory-mapped file, all of which are designed to avoid
Windows' spawn-and-pickle cost. The reference 2-core Linux sandbox run (`docs/` reference figures)
showed a flatter, closer-to-expected curve, confirming this is a platform-specific overhead rather
than an inherent limitation of the data-parallel decomposition.

## 8. Branching Strategy

- `main` — stable, demo-ready code only.
- `dev` — active integration branch; all feature branches merge here first.
- `feature/<name>` — one branch per pipeline stage, e.g. `feature/ingestion`, `feature/parallel-scoring`, `feature/eval`.

## 9. Tagging Strategy

Tags follow `v0.<phase>.<increment>`:

| Tag | Milestone |
|---|---|
| `v0.1.0` | Phase 0 — Scope Pack complete |
| `v0.2.0` | Phase 1 — Sequential baseline complete |
| `v0.3.0` | Phase 2 — First working parallel version, verified correct *(this tag)* |
| `v0.4.0` | Full benchmark suite + report |

## 10. Data Sources

CTI data will be sourced from free, public feeds under their respective terms of use: ThreatFox, URLhaus, MalwareBazaar (abuse.ch), OTX AlienVault, AbuseIPDB, PhishTank. Phase 1 uses a synthetic generator (`ingestion/generate_data.py`) instead of live feed APIs, since no ground-truth poisoning labels exist in real feeds, and live API keys/network access are not required to develop and benchmark the pipeline.

## 11. Ethics

Any poisoning scenarios are **simulated synthetically** on local, generated data, strictly for detection-evaluation purposes. No real feed, third-party system, or production infrastructure is attacked, modified, or disrupted.

## 12. License

See [LICENSE](LICENSE) (MIT).
