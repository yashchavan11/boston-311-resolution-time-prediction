"""Measure the real resident routes on invented data in this process.

Run from the project root with Python 3.11 and the project's test dependencies.
No service, network, City data, credentials or deployment settings are used.
This is a regression check. It cannot measure network delay, host cold starts,
deployed memory, real visitor rate limits, or predictive accuracy.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.service.invented_city import build, local_app

NOW = pd.Timestamp("2026-12-24 16:00:00")
ROUTES = ("examples", "filing", "date-only")
REQUESTS = 240  # Both tails of the reported p95 contain at least 11 calls.


def measure(client, route, index):
    started = perf_counter()
    if route == "examples":
        name = ("pothole", "delayed", "reopened", "just-filed")[index % 4]
        response = client.post("/api/v1/lookups", json={"sample": name})
    elif route == "filing":
        issue = ("Pothole", "Needle Pickup", "Missed Waste Pick-up", "Illegal Parking")[index % 4]
        response = client.get("/api/v1/predictions", params={"service": issue})
    elif route == "date-only":
        day = (NOW - pd.Timedelta(days=index % 25 + 2)).date().isoformat()
        response = client.get("/api/v1/open-requests", params={"service": "Sidewalk Repair", "reported_on": day})
    else:
        raise ValueError("Unknown benchmark route")
    elapsed = (perf_counter() - started) * 1000
    if response.status_code != 200:
        raise RuntimeError("An invented request failed. No timing result is available.")
    body = response.json()
    if body.get("synthetic") is not True or not body.get("answer", {}).get("headline") or "reference" in body:
        raise RuntimeError("Invalid synthetic response. No timing result is available.")
    return elapsed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visitors", type=int, default=20, choices=range(1, 33))
    args = parser.parse_args(argv)
    with TemporaryDirectory(prefix="resident-timing-") as folder:
        started = perf_counter()
        bundle = build(Path(folder), NOW)
        app = local_app(bundle, now=lambda: NOW, rate_limit_per_minute=5000, lookup_rate_limit_per_minute=5000)
        startup = perf_counter() - started
        with TestClient(app) as client, ThreadPoolExecutor(max_workers=args.visitors) as pool:
            if client.get("/readyz").status_code != 200 or app.state.refresher is not None:
                raise RuntimeError("The isolated preview is not ready")
            summary = {}
            for route in ROUTES:
                times = list(pool.map(lambda i: measure(client, route, i), range(REQUESTS)))
                summary[route] = np.percentile(times, [50, 95])
    # Fixed report schema: synthetic run settings and aggregate elapsed times only.
    print(f"Invented preview, in process, {args.visitors} workers and {REQUESTS} calls per route")
    print(f"Fixture build and startup {startup:.2f} seconds")
    for route, (median, p95) in summary.items():
        print(f"{route:<10} p50 {median:>6.1f} ms   p95 {p95:>6.1f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
