"""Certify public D2 bands together, without any request, estimate or private count.

Each constraint below is integer affine. We seek a hypothetical box of
integer values that satisfies all of them at once. Bounds supplied to the
solver come only from candidate PUBLIC percentage bands and previously
released totals. No solver solution or synthetic count leaves this module.
"""
from __future__ import annotations

import csv
import io
import math

import numpy as np
from scipy.optimize import linprog

from .bounds import (
    ALL, CRITERIA, FAST, FAST_RATE, INITIAL, PHRASES, RECENT, RECENT_D, RECENT_F, RECENT_N,
    TRASH, TRASH_RATES, Range,
)
from .disclosure import MINIMUM, POLICIES, POPS
from .reference import require

COVERAGE = ("duration", "frequency", "no_number")
FIELDS = {
    "coverage": ("population", "policy", "answer", "lower_pct", "upper_pct"),
    "duration": ("policy", "criterion", "lower_pct", "upper_pct"),
}
RADIUS = 11  # 23 integer possibilities along each independent dimension.
VARIABLES = ("d", "x", "f", "g", "xr", "overlap_d", "overlap_x", "overlap_f", "overlap_n",
             "q5", "qx", "hit5", "hitx", "late5", "latex", "by5", "byx")


def check_fields(coverage, duration):
    seen = set()
    for pop, policy, mode, interval in coverage:
        key = pop, policy, mode
        require(pop in POPS and policy in POLICIES and mode in COVERAGE and key not in seen, "Unclassified coverage field")
        require(type(interval) is Range and 0 <= interval.lo < interval.hi <= 100, "Invalid coverage interval")
        seen.add(key)
    for policy, criterion, interval in duration:
        key = policy, criterion
        require(policy in POLICIES and criterion in CRITERIA and key not in seen, "Unclassified duration field")
        require(type(interval) is Range and 0 <= interval.lo < interval.hi <= 100
                and interval.lo % 2 == interval.hi % 2 == 0, "Invalid duration interval")
        seen.add(key)


def _known_part(n, published_rate):
    """Use a previously released binary rate only if its integer part is safe."""
    count = round(n * published_rate)
    require(MINIMUM <= count <= n - MINIMUM and round(count / n, 8) == published_rate, "Invalid prior constraint")
    return count


def constraints(coverage, duration):
    """Return A and b for every encoded public constraint A @ x <= b."""
    check_fields(coverage, duration)
    unit = np.eye(len(VARIABLES) + 1, dtype=np.int64)
    v, one = dict(zip(VARIABLES, unit[:-1])), unit[-1]
    conditions = []

    def nonnegative(expression):
        # Store as affine expressions >= 0. The last column is the constant.
        conditions.append(expression)

    def band(part, total, pct):
        nonnegative(100 * part - pct.lo * total)
        nonnegative(pct.hi * total - 100 * part)

    # d is a five-list duration. x changes from a duration to a frequency.
    # f stays a frequency. g is the initial support lost to the restriction.
    d, x, f, g, xr = (v[name] for name in ("d", "x", "f", "g", "xr"))
    n = INITIAL * one - d - x - f - g
    recent_d = RECENT_D * one - xr
    for part in (d, x, f, g, n, xr, recent_d):
        nonnegative(part - MINIMUM * one)
    # The released weekly phrase groups can be realized entirely among
    # unchanged frequencies. This is a feasible subset, not an assertion of
    # true overlap. Tighter feasibility tests only make release harder.
    nonnegative(f - sum(size for size, _ in PHRASES.values()) * one)

    # The 28-day window crosses the seven-day cutoff. Encode a free overlap
    # variable per answer class, bounded simultaneously on both sides.
    shared = 0 * one
    for kind, m, r in (("d", d, recent_d), ("x", x, xr), ("f", f, RECENT_F * one), ("n", n, RECENT_N * one)):
        overlap = v["overlap_" + kind]
        nonnegative(overlap)
        nonnegative(r - overlap)
        nonnegative(m - overlap)
        shared += overlap
    # Public initial-support counts in the last two mature folds. The lower
    # bound follows from the previously released four-hour cohort totals.
    max_common = 5333 + 2717
    max_immature = (50385 - INITIAL) + (63012 - 62977)
    nonnegative(max_common * one - shared)
    nonnegative(shared - (RECENT - max_immature) * one)

    totals = {POPS[0]: ALL * one, POPS[1]: INITIAL * one, POPS[2]: INITIAL * one - g, POPS[3]: RECENT * one}
    for pop, policy, mode, interval in coverage:
        total = totals[pop]
        if pop == POPS[3]:
            movable, stable_d, stable_f = xr, recent_d, RECENT_F * one
        else:
            movable, stable_d, stable_f = x, d, f
        parts = {
            "duration": stable_d if policy == "five" else stable_d + movable,
            "frequency": stable_f + movable if policy == "five" else stable_f,
            "no_number": total - stable_d - stable_f - movable,
        }
        band(parts[mode], total, interval)

    # Include the endpoint subsets already released by D1. One feasible
    # public configuration takes its two duration groups as disjoint. For
    # the under-hour group put early closures in (half an hour, one hour)
    # and the other cases in (two, three] hours. No prior release fixes
    # those interior times, nor are the actual times input to this check.
    fast_hits = _known_part(FAST, FAST_RATE)
    fixed_hits = _known_part(TRASH, TRASH_RATES["within_factor_two"]) + fast_hits
    fixed_late = _known_part(TRASH, TRASH_RATES["late_after_three_times"])
    fixed_by = _known_part(TRASH, TRASH_RATES["by_stated"]) + fast_hits
    for suffix, available in (("5", d), ("x", x)):
        q, hit, late, by = (v[key + suffix] for key in ("q", "hit", "late", "by"))
        nonnegative(available - q)
        if suffix == "5":
            q = q - (TRASH + FAST) * one
            hit = hit - fixed_hits * one
            late = late - fixed_late * one
            by = by - fixed_by * one
        for part in (hit, late, by, q - hit - late, q - by - late):
            nonnegative(part)
    for policy, criterion, interval in duration:
        prefix = {"within_factor_two": "hit", "late_after_three_times": "late", "by_stated": "by"}[criterion]
        q = v["q5"] if policy == "five" else v["q5"] + v["qx"]
        part = v[prefix + "5"] if policy == "five" else v[prefix + "5"] + v[prefix + "x"]
        band(part, q, interval)
    whole = np.asarray(conditions, dtype=np.int64)
    return -whole[:, :-1], whole[:, -1]


def interior_box(a, b):
    """A public-only sufficient condition for 23 possibilities for every contrast.

    For any integer linear combination with at least one nonzero coefficient,
    varying that coordinate alone produces 23 distinct admissible totals.
    Require the same for contrasts involving complements or overlap counts.
    The solver proposes a center. Only the subsequent exact integer check can
    approve the box, using the worst corner independently for every inequality.
    """
    require(a.ndim == 2 and b.shape == (len(a),) and a.dtype == b.dtype == np.dtype("int64"),
            "Invalid constraint matrix")
    norms = np.abs(a).sum(axis=1)
    if np.any(b[norms == 0] < 0):
        return False
    # Leave half a unit for rounding the proposed center to a whole number.
    bound = b - (RADIUS + 0.5) * norms
    fit = linprog(np.zeros(a.shape[1]), A_ub=a, b_ub=bound, bounds=(RADIUS + 0.5, ALL - RADIUS - 0.5),
                  method="highs", options={"disp": False})
    if not fit.success or not np.isfinite(fit.x).all():
        return False
    center = np.rint(fit.x).astype("int64")
    return bool(np.all(center >= RADIUS) and np.all(center <= ALL - RADIUS)
                and np.all(a @ center + RADIUS * norms <= b))


def certified(coverage, duration):
    return interior_box(*constraints(coverage, duration))


def accepted(coverage, duration):
    """No opportunities for a narrower grid. Drop an uncertified family whole."""
    check_fields(coverage, duration)
    coverage = coverage if coverage and certified(coverage, []) else []
    duration = duration if duration and certified(coverage, duration) else []
    require(certified(coverage, duration), "Interval certificate failed")
    return coverage, duration


def serialize(coverage, duration):
    require(certified(coverage, duration), "Unsafe combination of public ranges")
    outputs = {}
    for name, rows in (("coverage", coverage), ("duration", duration)):
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(FIELDS[name])
        for *keys, interval in rows:
            writer.writerow([*keys, interval.lo, interval.hi])
        outputs[name + ".csv"] = buf.getvalue().encode("utf-8")
    return outputs
