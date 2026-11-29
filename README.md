# FeedGuard

**Parallel detection of poisoned Indicators of Compromise (IOCs) in Cyber Threat Intelligence (CTI) feeds.**

Course project — Parallel and Distributed Computing, Fall 2026
Air University, Islamabad (National Cyber Security Academy)

| Name | Roll No. | Role |
|---|---|---|
| Abdullah Hassan | 241565 | Team Lead |
| Muhammad Ibrahim | 241579 | Member |

> **Status:** Phase 1 — Sequential Baseline complete. A working sequential pipeline, synthetic data generator, and benchmark suite are implemented. See `docs/scope-pack.pdf` for the Phase 0 submission.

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
│   ├── run_sequential.py      # runs the full pipeline once, prints stage timings
│   └── benchmark.py           # runs the pipeline across several dataset sizes
├── parallel/                  # parallel/distributed execution layer (next phase)
├── simulator/                 # reserved for a standalone poisoning simulator (next phase)
├── data/
│   ├── raw/                   # not committed, see .gitignore
│   └── processed/             # generated datasets, reports, benchmark results
├── docs/                      # scope pack, diagrams, design notes
├── tests/                     # unit tests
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
| 1,000  | 2,058  | 0.046 | 0.156 | 0.276 | 0.001 | 0.015 | **0.456** |
| 5,000  | 10,143 | 0.024 | 0.830 | 0.420 | 0.002 | 0.075 | **1.351** |
| 20,000 | 40,567 | 0.101 | 3.283 | 0.923 | 0.005 | 0.276 | **4.588** |

**Observation:** feature extraction is the dominant and fastest-growing cost, rising from about 42% of total runtime at n=1,000 to about 76% of runtime at n=20,000, confirming the Scope Pack's complexity analysis that the cross-feed comparison step (embedded in feature extraction) is O(n·f) and should be the primary target for parallelization. Scoring grows more slowly in comparison, since both the Isolation Forest and the autoencoder process the already-aggregated per-IOC feature table rather than the raw per-record log.

See `data/processed/benchmark_chart.png` for the runtime-vs-size plot and `data/processed/benchmark_results.csv` for the raw numbers.

## 6. Updated Decomposition and Mapping Plan (Refined for Parallel Phases)

Phase 0 proposed partitioning by time window so each worker holds a complete slice of all feeds. Having implemented and profiled the sequential baseline, this plan is refined as follows:

1. **Primary target confirmed: feature extraction.** Timing data shows feature extraction, not scoring, is the dominant cost at every tested scale. The parallel version (Phase 3) will prioritize parallelizing `features/feature_extraction.py` first; parallelizing the scoring stage is a secondary optimization.
2. **Partitioning unit: time bucket, not raw record index.** The current implementation already groups records into `TIME_BUCKET_MINUTES`-wide buckets for cross-feed agreement and volume z-score. These buckets are independent of each other (no feature for an IOC in bucket $k$ depends on data in bucket $k+1$), so time buckets, not arbitrary row slices, will be the unit of work handed to each parallel worker. This preserves correctness without needing a separate "repartition by time window" step.
3. **Reduce step is lightweight.** Because feature extraction already produces one row per IOC, the Map (per-bucket feature extraction) to Reduce (concatenate per-bucket feature tables) step is a simple `pandas.concat`, with no further aggregation logic needed. This simplifies the MapReduce design from Phase 0's Section 4.
4. **Scoring remains a single process pool stage.** Since Isolation Forest fitting benefits from seeing the full feature table at once (contamination estimate depends on the global distribution), scoring will be parallelized only at inference time (`decision_function` calls on data chunks), after a single sequential `fit()` call. This is a refinement from Phase 0, which implied the whole scoring stage could be chunked independently.
5. **Benchmark design validated.** The 1,000 / 5,000 / 20,000 sizes already show clear super-linear growth in feature extraction, so Phase 1's benchmark script (`eval/benchmark.py`) will be reused as-is in Phase 3, simply swapping in the parallel implementation, to produce directly comparable speed-up and efficiency numbers.

## 7. Branching Strategy

- `main` — stable, demo-ready code only.
- `dev` — active integration branch; all feature branches merge here first.
- `feature/<name>` — one branch per pipeline stage, e.g. `feature/ingestion`, `feature/parallel-scoring`, `feature/eval`.

## 8. Tagging Strategy

Tags follow `v0.<phase>.<increment>`:

| Tag | Milestone |
|---|---|
| `v0.1.0` | Phase 0 — Scope Pack complete |
| `v0.2.0` | Phase 1 — Sequential baseline complete *(this tag)* |
| `v0.3.0` | First working parallel version |
| `v0.4.0` | Full benchmark suite + report |

## 9. Data Sources

CTI data will be sourced from free, public feeds under their respective terms of use: ThreatFox, URLhaus, MalwareBazaar (abuse.ch), OTX AlienVault, AbuseIPDB, PhishTank. Phase 1 uses a synthetic generator (`ingestion/generate_data.py`) instead of live feed APIs, since no ground-truth poisoning labels exist in real feeds, and live API keys/network access are not required to develop and benchmark the pipeline.

## 10. Ethics

Any poisoning scenarios are **simulated synthetically** on local, generated data, strictly for detection-evaluation purposes. No real feed, third-party system, or production infrastructure is attacked, modified, or disrupted.

## 11. License

See [LICENSE](LICENSE) (MIT).
