"""
ingestion/generate_data.py

FeedGuard - Phase 1 (Sequential Baseline)

Generates a synthetic multi-feed IOC dataset for development and benchmarking.

Why synthetic data: Real feeds (ThreatFox, URLhaus, OTX, AbuseIPDB) require
API keys / network access and have no ground-truth "this IOC was poisoned"
label, which is needed to evaluate detection accuracy. We generate IOCs with
realistic field distributions (type, feed source, timestamps) and inject a
known fraction of poisoned IOCs using the four attack patterns from the
Scope Pack, so detection quality and runtime can both be measured against
ground truth.

Usage:
    python -m ingestion.generate_data --n 10000 --out data/processed/ioc_10000.csv
"""

import argparse
import random
import string
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

FEEDS = ["ThreatFox", "URLhaus", "MalwareBazaar", "OTX_AlienVault", "AbuseIPDB"]
IOC_TYPES = ["ip", "domain", "url", "hash"]


def _random_ip():
    return ".".join(str(random.randint(1, 254)) for _ in range(4))


def _random_domain():
    name = "".join(random.choices(string.ascii_lowercase, k=random.randint(5, 12)))
    tld = random.choice(["com", "net", "org", "xyz", "info"])
    return f"{name}.{tld}"


def _random_hash():
    return "".join(random.choices(string.hexdigits.lower(), k=64))


def _random_indicator(ioc_type):
    if ioc_type == "ip":
        return _random_ip()
    if ioc_type == "domain":
        return _random_domain()
    if ioc_type == "url":
        return "http://" + _random_domain() + "/" + "".join(
            random.choices(string.ascii_lowercase, k=6)
        )
    return _random_hash()


def generate_clean_dataset(n_iocs: int, start_time: datetime, span_hours: int = 72):
    """Generate n_iocs legitimate IOCs spread across FEEDS and span_hours.

    A legitimate indicator typically shows up in more than one feed within
    a short window (real malware infrastructure gets reported by several
    sources), so we simulate that by giving each indicator a 1-3 feed
    corroboration count.
    """
    rows = []
    for i in range(n_iocs):
        ioc_type = random.choice(IOC_TYPES)
        indicator = _random_indicator(ioc_type)
        first_seen = start_time + timedelta(
            seconds=random.randint(0, span_hours * 3600)
        )
        # legitimate IOCs are corroborated by 1-3 feeds, reported close together in time
        n_feeds_reporting = random.choice([1, 1, 2, 2, 3])
        reporting_feeds = random.sample(FEEDS, k=n_feeds_reporting)
        # domain/IP "age" in days: legitimate infra tends to be older on average
        age_days = max(0, np.random.normal(loc=400, scale=250))
        for feed in reporting_feeds:
            jitter = timedelta(minutes=random.randint(0, 180))
            rows.append(
                {
                    "ioc_id": f"ioc_{i}",
                    "indicator": indicator,
                    "type": ioc_type,
                    "feed": feed,
                    "first_seen": first_seen + jitter,
                    "age_days": age_days,
                    "label": "benign",
                }
            )
    return rows


def inject_poisoning(rows, start_time: datetime, span_hours: int, poison_fraction: float):
    """Append poisoned IOCs using the four attack patterns from the Scope Pack.

    1. False-positive injection: single-feed, isolated, no corroboration.
    2. Coordinated multi-feed injection: same fake indicator pushed to several
       feeds at nearly the same instant (unnaturally synchronized).
    3. Slow-burn injection: a steady trickle of a single fake indicator
       re-submitted repeatedly from one feed (abnormal submission velocity).
    4. Targeted industry poisoning: a burst of many distinct fake indicators
       from a single feed in a short window (volume spike / z-score anomaly).
    """
    n_clean = len(set(r["ioc_id"] for r in rows))
    n_poison = max(1, int(n_clean * poison_fraction))
    per_pattern = max(1, n_poison // 4)
    poisoned_rows = []
    next_id = n_clean

    # 1. False-positive injection
    for _ in range(per_pattern):
        ioc_type = random.choice(IOC_TYPES)
        indicator = _random_indicator(ioc_type)
        first_seen = start_time + timedelta(seconds=random.randint(0, span_hours * 3600))
        poisoned_rows.append(
            {
                "ioc_id": f"ioc_{next_id}",
                "indicator": indicator,
                "type": ioc_type,
                "feed": random.choice(FEEDS),
                "first_seen": first_seen,
                "age_days": max(0, np.random.normal(loc=2, scale=1)),  # very fresh
                "label": "poisoned_false_positive",
            }
        )
        next_id += 1

    # 2. Coordinated multi-feed injection
    for _ in range(per_pattern):
        ioc_type = random.choice(IOC_TYPES)
        indicator = _random_indicator(ioc_type)
        first_seen = start_time + timedelta(seconds=random.randint(0, span_hours * 3600))
        n_feeds = random.randint(3, len(FEEDS))
        for feed in random.sample(FEEDS, k=n_feeds):
            poisoned_rows.append(
                {
                    "ioc_id": f"ioc_{next_id}",
                    "indicator": indicator,
                    "type": ioc_type,
                    "feed": feed,
                    "first_seen": first_seen + timedelta(seconds=random.randint(0, 30)),
                    "age_days": max(0, np.random.normal(loc=1, scale=0.5)),
                    "label": "poisoned_coordinated",
                }
            )
        next_id += 1

    # 3. Slow-burn injection
    for _ in range(per_pattern):
        ioc_type = random.choice(IOC_TYPES)
        indicator = _random_indicator(ioc_type)
        feed = random.choice(FEEDS)
        base_time = start_time + timedelta(seconds=random.randint(0, span_hours * 3600 // 2))
        for rep in range(random.randint(5, 15)):
            poisoned_rows.append(
                {
                    "ioc_id": f"ioc_{next_id}",
                    "indicator": indicator,
                    "type": ioc_type,
                    "feed": feed,
                    "first_seen": base_time + timedelta(minutes=rep * random.randint(10, 40)),
                    "age_days": max(0, np.random.normal(loc=3, scale=1)),
                    "label": "poisoned_slow_burn",
                }
            )
        next_id += 1

    # 4. Targeted industry poisoning (volume burst from a single feed)
    burst_feed = random.choice(FEEDS)
    burst_start = start_time + timedelta(seconds=random.randint(0, span_hours * 3600 // 2))
    for _ in range(per_pattern * 3):
        ioc_type = random.choice(IOC_TYPES)
        indicator = _random_indicator(ioc_type)
        poisoned_rows.append(
            {
                "ioc_id": f"ioc_{next_id}",
                "indicator": indicator,
                "type": ioc_type,
                "feed": burst_feed,
                "first_seen": burst_start + timedelta(seconds=random.randint(0, 600)),
                "age_days": max(0, np.random.normal(loc=1, scale=0.5)),
                "label": "poisoned_targeted_burst",
            }
        )
        next_id += 1

    return rows + poisoned_rows


def main():
    parser = argparse.ArgumentParser(description="Generate a synthetic FeedGuard IOC dataset.")
    parser.add_argument("--n", type=int, default=10000, help="number of legitimate IOCs")
    parser.add_argument("--poison-fraction", type=float, default=0.05,
                         help="fraction of poisoned IOCs relative to legitimate count")
    parser.add_argument("--out", type=str, required=True, help="output CSV path")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    start_time = datetime(2026, 11, 1)
    span_hours = 72

    rows = generate_clean_dataset(args.n, start_time, span_hours)
    rows = inject_poisoning(rows, start_time, span_hours, args.poison_fraction)

    df = pd.DataFrame(rows)
    df = df.sort_values("first_seen").reset_index(drop=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} IOC records ({df['ioc_id'].nunique()} unique indicators) to {args.out}")
    print(df["label"].value_counts())


if __name__ == "__main__":
    main()
