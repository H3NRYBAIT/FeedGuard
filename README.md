# FeedGuard

**Parallel detection of poisoned Indicators of Compromise (IOCs) in Cyber Threat Intelligence (CTI) feeds.**

Course project — Parallel and Distributed Computing, Fall 2026
Air University, Islamabad (National Cyber Security Academy)

| Name | Roll No. | Role |
|---|---|---|
| Abdullah Hassan | 241565 | Team Lead |
| Muhammad Ibrahim | 241579 | Member |

> **Status:** Phase 0 — Scope & Strategy. No code yet; this README defines the problem, planned architecture, and repo conventions. See `docs/scope-pack.pdf` for the full scope submission.

---

## 1. Problem

Open-source and commercial CTI feeds (ThreatFox, URLhaus, MalwareBazaar, OTX AlienVault, AbuseIPDB) are increasingly targeted by **feed poisoning attacks** — adversaries inject fake or misleading IOCs to waste analyst time, trigger false blacklisting, or erode trust in automated threat intelligence.

**FeedGuard** will ingest IOCs from multiple feeds concurrently, cross-validate each indicator against the rest of the feed population, and flag indicators that show statistical signs of injection (low cross-feed agreement, abnormal submission bursts, unusually fresh infrastructure, or coordinated multi-feed injection patterns).

The project will implement both a **sequential baseline** and a **parallelized pipeline**, and benchmark speed-up/efficiency between the two as dataset size and worker count scale — the core deliverable for this course.

## 2. Planned Architecture

```
 Feeds (ThreatFox, URLhaus, OTX, AbuseIPDB, ...)
          │  (parallel ingestion — I/O workers)
          ▼
 Normalized IOC store
          │  (MAP — data-parallel, one chunk per worker)
          ▼
 Feature extraction  →  Anomaly scoring (Isolation Forest + Autoencoder)
          │  (REDUCE)
          ▼
 Trust-scored, flagged IOC report
```

## 3. Planned Repository Structure

```
FeedGuard/
├── ingestion/      # Feed connectors (ThreatFox, URLhaus, OTX, AbuseIPDB, ...)
├── features/       # Feature engineering (cross-feed agreement, velocity, age, z-score)
├── models/         # Isolation Forest + autoencoder scoring models
├── simulator/       # Synthetic poisoning-attack injection
├── parallel/       # Parallel/distributed execution layer
├── eval/           # Benchmarking: sequential vs parallel, speed-up & efficiency
├── data/           # Local datasets (not committed — see .gitignore)
├── docs/           # Scope pack, diagrams, design notes
├── tests/          # Unit tests
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

Folders are currently placeholders (`.gitkeep`); implementation begins in the next phase.

## 4. Branching Strategy

- `main` — stable, demo-ready code only.
- `dev` — active integration branch; all feature branches merge here first.
- `feature/<name>` — one branch per pipeline stage, e.g. `feature/ingestion`, `feature/parallel-scoring`, `feature/eval`.

## 5. Tagging Strategy

Tags follow `v0.<phase>.<increment>`:

| Tag | Milestone |
|---|---|
| `v0.1.0` | Phase 0 — Scope Pack complete *(this tag)* |
| `v0.2.0` | Sequential baseline complete |
| `v0.3.0` | First working parallel version |
| `v0.4.0` | Full benchmark suite + report |

## 6. Data Sources

CTI data will be sourced from free, public feeds under their respective terms of use: ThreatFox, URLhaus, MalwareBazaar (abuse.ch), OTX AlienVault, AbuseIPDB, PhishTank.

## 7. Ethics

Any poisoning scenarios will be **simulated synthetically** on local copies of feed data, strictly for detection-evaluation purposes. No real feed, third-party system, or production infrastructure will be attacked, modified, or disrupted.

## 8. License

See [LICENSE](LICENSE) (MIT).
