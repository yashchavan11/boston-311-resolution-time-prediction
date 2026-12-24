"""Invented requests with the screens the contract gives them, for any product to check its own code against.

    python benchmarks/request_signals/open_request_cases.py

Writes ``tests/data/open_request_cases.json``. Everything in it is made up:
the issue types, their curves and the requests. No number comes from the City's
file, so it may be public, unlike the real numbers of ``open_method.build``.

Each case holds what goes in (issue type, when it was filed, the moment it is
known to be open, and the situation), the numbers read for it, and the screen.
A product that gives the same screens for these cases follows the contract.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from benchmarks.request_signals import open_method, open_screens

OUT = ROOT / "tests" / "data" / "open_request_cases.json"
KNOWN_OPEN_AT = datetime(2027, 1, 20, 14, 0, tzinfo=open_method.BOSTON)          # a Wednesday afternoon
AGES = (0.02, 1 / 24, 0.2, 0.75, 0.99, 1.0, 2.4, 3.0, 3.1, 5.6, 9.3, 14.0, 21.5, 30.0, 30.2, 45.0)
TYPES = {   # invented: (chance of closing per day at first, and later; chance of a hand-off per day; requests per day; on record since)
    "Invented quick": (1.10, 0.10, 0.010, 40, "2025-08-01"),
    "Invented slow": (0.05, 0.03, 0.002, 25, "2025-08-01"),
    "Invented two speeds": (0.55, 0.04, 0.020, 30, "2025-08-01"),
    "Invented new type": (0.30, 0.08, 0.005, 35, "2026-12-28"),
    "Invented rare": (0.12, 0.05, 0.004, 1, "2025-08-01"),
}


def _curve(first: float, later: float, left: float, factor: float) -> Dict[str, List[float]]:
    """Closing at one rate in the first day, falling to another over the next three, with a constant rate of hand-offs."""
    days = np.linspace(0.0, 90.0, 90 * 48 + 1)
    rate = factor * (later + (first - later) * np.clip(1.0 - (days - 1.0) / 3.0, 0.0, 1.0))
    step = days[1] - days[0]
    still = np.exp(-np.concatenate([[0.0], np.cumsum((rate[:-1] + left) * step)]))
    gone, share = still[:-1] - still[1:], rate[:-1] / (rate[:-1] + left)
    closed, handed = np.concatenate([[0.0], np.cumsum(gone * share)]), np.concatenate([[0.0], np.cumsum(gone * (1.0 - share))])
    return {"closed": [round(float(np.interp(e, days, closed)), 9) for e in open_method.EDGES], "handed_off": [round(float(np.interp(e, days, handed)), 9) for e in open_method.EDGES]}


def invented_numbers() -> Dict[str, Any]:
    types = {}
    for name, (first, later, left, per_day, since) in TYPES.items():
        days_seen = min(120, (KNOWN_OPEN_AT.date() - datetime.fromisoformat(since).date()).days)
        types[name] = {"curve": _curve(first, later, left, 1.0), "weekday": [_curve(first, later, left, 1.0 - 0.08 * (d >= 4)) for d in range(7)],
                       "filed_at_least_days_ago": [max(0, per_day * (days_seen - d)) for d in range(32)], "on_record_since": since}
    return {"format": open_method.FORMAT, "method": open_method.METHOD, "contract": open_screens.VERSION, "counted_to": "2027-01-20 08:30", "edges_days": open_method.EDGES,
            "ratio": {"less_than_a_day": 1.0, "a_day_or_more": 0.9}, "ratio_seen": {"less_than_a_day": 5000, "a_day_or_more": 9000},
            "all_types": _curve(0.5, 0.06, 0.01, 1.0), "types": types}


def situations() -> List[Dict[str, Any]]:
    out = [{"name": f"{service}, open {age:g} days", "service": service, "filed_at": KNOWN_OPEN_AT - timedelta(days=age), "known_open_at": KNOWN_OPEN_AT, "situation": {}}
           for service in TYPES for age in AGES]
    nine = {"service": "Invented slow", "filed_at": KNOWN_OPEN_AT - timedelta(days=9.3), "known_open_at": KNOWN_OPEN_AT}
    out += [{"name": "closed in the City's file", **nine, "situation": {"closed": True, "closed_on": "19 January 2027"}},
            {"name": "the City's file is too old", **nine, "situation": {"out_of_date": True}},
            {"name": "closed counts before a file that is too old", **nine, "situation": {"closed": True, "closed_on": "19 January 2027", "out_of_date": True}},
            {"name": "an issue type without an estimate", **{**nine, "service": "Invented, not supported"}, "situation": {}},
            {"name": "the status is from an older file", **{**nine, "known_open_at": KNOWN_OPEN_AT - timedelta(days=2)}, "situation": {"as_of": "18 January 2027"}},
            {"name": "closed in between and open again", **nine, "situation": {"reopened": True}},
            {"name": "open again, from an older file", **nine, "situation": {"reopened": True, "as_of": "18 January 2027"}},
            {"name": "the estimate is paused", **nine, "situation": {"estimate_paused": True}},
            {"name": "the wait may not be compared", **nine, "situation": {"may_compare": False}}]
    # Elapsed time and not the difference of two wall clocks: 24 hours by the clock, 25 and 23 in fact.
    for name, filed, known in (("the clocks went back in between", datetime(2026, 10, 31, 12, 0), datetime(2026, 11, 1, 11, 30)), ("the clocks went forward in between", datetime(2027, 3, 13, 12, 0), datetime(2027, 3, 14, 12, 30))):
        out.append({"name": name, "service": "Invented slow", "filed_at": filed.replace(tzinfo=open_method.BOSTON), "known_open_at": known.replace(tzinfo=open_method.BOSTON), "situation": {}})
    return out


def everything() -> Dict[str, Any]:
    numbers = invented_numbers()
    method, cases = open_method.OpenMethod(numbers), []
    for one in situations():
        read = method.read(one["service"], one["filed_at"], one["known_open_at"])._asdict() if method.has(one["service"]) else None
        cases.append({"name": one["name"], "service": one["service"], "filed_at": one["filed_at"].isoformat(), "known_open_at": one["known_open_at"].isoformat(), "situation": one["situation"],
                      "numbers_read": None if read is None else {k: round(float(v), 6) for k, v in read.items()},
                      "screen": method.screen(one["service"], one["filed_at"], one["known_open_at"], **one["situation"])})
    return {"about": "Invented issue types, curves and requests, with the screens of docs/product/open_request_contract.md. Written by benchmarks/request_signals/open_request_cases.py.",
            "contract": open_screens.VERSION, "numbers": numbers, "cases": cases}


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    made = everything()
    OUT.write_bytes((json.dumps(made, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    rules = sorted({c["screen"]["rule"] for c in made["cases"]})
    print(f"{len(made['cases'])} invented cases, rules {rules}, {len({c['screen']['weekly'] for c in made['cases']} - {None})} different weekly sentences, {OUT.stat().st_size / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
