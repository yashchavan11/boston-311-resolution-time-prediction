"""Delayed monitoring on two invented periods. No files, network or model are required.

    python -I -B benchmarks/monitor.py --verify
"""
from __future__ import annotations

from fractions import Fraction as F
from itertools import accumulate
import json
import math
import sys
from typing import NamedTuple

HOURS = (24, 72, 168)
SERVICES = ("A", "B")
MINIMUM = 11
EXPIRY = 36


class Batch(NamedTuple):
    """Disjoint filings sharing a service, observation age and issued forecast."""
    service: str
    n: int
    observed_hours: int          # elapsed follow-up through an exclusive data cutoff
    prediction: tuple | None     # percentage points at the three horizons, None for abstention
    exits: tuple | None = None   # first closed by day 1, then 3, then 7, handed off, still open


class _Scored(NamedTuple):
    n: int
    loss: F
    gaps: tuple


def generated(current):
    """Hold observed rates fixed. Change forecast quality, case mix and coverage."""
    batches = []
    for service, n, rates in (("A", 500 if current else 1000, (20, 40, 60)),
                              ("B", 1500 if current else 1000, (65, 80, 90))):
        shift = (15 if service == "A" else -5) if current else 0
        prediction = tuple(v + shift for v in rates)
        a, b, c = (n * v // 100 for v in rates)
        handoffs = n // 20
        batches.append(Batch(service, n, 336, prediction, (a, b-a, c-b, handoffs, n-c-handoffs)))
        # Even known early successes must wait for complete follow-up.
        batches.append(Batch(service, n//10, 168, prediction, (n//10, 0, 0, 0, 0)))
        declined = n // (2 if current else 4)
        batches.extend((Batch(service, declined, 336, None), Batch(service, declined//10, 168, None)))
    return batches


def require(condition):
    if not condition:
        raise ValueError("Incomplete or unsafe synthetic panel")


def _period(batches):
    total = answered = 0
    groups, seen = {}, set()
    for row in batches:
        require(isinstance(row, Batch) and type(row.service) is str and row.service in SERVICES
                and type(row.n) is int and row.n >= MINIMUM
                and type(row.observed_hours) is int and row.observed_hours >= 0)
        mature = row.observed_hours > HOURS[-1]
        cell = (row.service, mature, row.prediction is not None)
        require(cell not in seen)
        seen.add(cell)
        total += row.n
        if row.prediction is None:
            continue
        p = row.prediction
        require(type(p) is tuple and len(p) == len(HOURS) and all(type(x) is int and 0 <= x <= 100 for x in p)
                and p == tuple(sorted(p)))
        answered += row.n
        if not mature:
            continue
        # Protect cumulative numerators, complements and the intervals
        # recoverable by subtracting the published horizon summaries.
        parts = row.exits
        require(type(parts) is tuple and len(parts) == 5
                and all(type(k) is int and (k == 0 or k >= MINIMUM) for k in parts)
                and sum(parts) == row.n)
        y = tuple(accumulate(parts[:3]))
        require(all(min(k, row.n-k) >= MINIMUM for k in y))
        gaps = tuple(F(x, 100) - F(k, row.n) for x, k in zip(p, y))
        loss = sum(F(k * (100-x)**2 + (row.n-k) * x**2, row.n * 100**2) for x, k in zip(p, y)) / len(HOURS)
        groups[row.service] = _Scored(row.n, loss, gaps)
    require(set(groups) == set(SERVICES))
    scored = sum(group.n for group in groups.values())
    weights = {s: F(group.n, scored) for s, group in groups.items()}
    return F(answered, total), F(scored, answered), weights, groups


def rounded(x):
    return round(float(x), 6)


def compare(reference, current, source_age_hours):
    """Return only approved synthetic summaries or one categorical refusal."""
    if (type(source_age_hours) not in (int, float) or not 0 <= source_age_hours < EXPIRY
            or not math.isfinite(source_age_hours)):
        return {"decision": "withhold_numbers"}
    try:
        cover0, mature0, w0, old = _period(reference)
        cover1, mature1, w1, new = _period(current)
    except (TypeError, ValueError, OverflowError):
        return {"decision": "withhold_metrics"}

    baseline = sum(w0[s] * old[s].loss for s in SERVICES)
    observed = sum(w1[s] * new[s].loss for s in SERVICES)
    fixed = sum(w0[s] * new[s].loss for s in SERVICES)
    mix = sum(abs(w1[s]-w0[s]) for s in SERVICES) / 2
    pooled = [sum(w1[s] * new[s].gaps[j] for s in SERVICES) for j in range(len(HOURS))]
    flags = []
    if cover0 - cover1 >= F(5, 100):
        flags.append("coverage_drop")
    if mix >= F(10, 100):
        flags.append("mix_change")
    for s in SERVICES:
        if max(map(abs, new[s].gaps)) >= F(10, 100):
            flags.append(f"check_service_{s}")
    return {
        "decision": "review" if flags else "no_flag",
        "flags": flags,
        "coverage": {"reference": rounded(cover0), "current": rounded(cover1)},
        "mature_among_answered": {"reference": rounded(mature0), "current": rounded(mature1)},
        "current_gaps": {"pooled": list(map(rounded, pooled)),
                         **{s: list(map(rounded, new[s].gaps)) for s in SERVICES}},
        "mix_total_variation": rounded(mix),
        "mean_brier": {"reference": rounded(baseline), "current": rounded(observed),
                       "current_at_reference_mix": rounded(fixed)},
        "brier_change": {"observed": rounded(observed-baseline), "within_service": rounded(fixed-baseline),
                         "mix": rounded(observed-fixed)},
    }


def run():
    prior, current = generated(False), generated(True)
    return {"scope": "Invented requests only", "horizons_hours": list(HOURS),
            "fresh": compare(prior, current, 12), "expired": compare(prior, current, EXPIRY),
            "missing": compare(prior, current, None)}


def main(args=None):
    args = sys.argv[1:] if args is None else list(args)
    if args not in ([], ["--verify"]):
        print("Use no arguments or --verify.")
        return 2
    report = run()
    if args:
        # Check the whole projection so unexpected output fields fail verification too.
        expected = {
            "scope": "Invented requests only", "horizons_hours": [24, 72, 168],
            "missing": {"decision": "withhold_numbers"}, "expired": {"decision": "withhold_numbers"},
            "fresh": {
                "decision": "review", "flags": ["coverage_drop", "mix_change", "check_service_A"],
                "coverage": {"reference": .8, "current": .666667},
                "mature_among_answered": {"reference": .909091, "current": .909091},
                "current_gaps": {"pooled": [0.] * 3, "A": [.15] * 3, "B": [-.05] * 3},
                "mix_total_variation": .25,
                "mean_brier": {"reference": .18625, "current": .180208, "current_at_reference_mix": .19875},
                "brier_change": {"observed": -.006042, "within_service": .0125, "mix": -.018542},
            },
        }
        if report != expected:
            print("The invented monitoring exercise changed.")
            return 1
        print("Verified delayed scoring, service drift, coverage and source refusal on invented requests.")
    else:
        print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
