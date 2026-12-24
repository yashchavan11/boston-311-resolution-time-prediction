"""Public-only second check for O2. No projections, counts or sealed blocks enter the solver.

The first check is structural: calculations consume only entire certified
blocks, including for each bootstrap draw. This check asks if the candidate
public point ranges, considered jointly, could pin down an additional
additive count. The hypothetical witness is discarded and never printed.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from .measure import BANDS, COVERAGE, PAIRS, TESTS, Envelope
from .replay import COST, require

RADIUS = 11
# A cell for each possible pair of spoken categories and binary outcome.
EVENTS = tuple((y, a, b) for y in (0, 1) for a in (1, 2, 3) for b in (1, 2, 3))
# Current only and common each need all 18 cells. For each outcome the
# earlier common catalog's last cell is determined by its shared total.
# Then two abstention counts, and earlier window membership before Aug 3 noon.
COLUMNS = 2 * len(EVENTS) + 16 + 3
PRIOR_N = 48416
MATURE_N = 57721


def check_fields(metrics):
    for (name, scale), value in metrics.items():
        require(name in TESTS and scale in (("absolute", "relative") if name in PAIRS else ("rate",)),
                "Unclassified headline measure")
        require(type(value) is Envelope and all(type(x) is int for x in vars(value).values()),
                "Invalid bounds")
        bottom, top = {"rate": (0, 100), "absolute": (-130, 130), "relative": (-100, 10**9)}[scale]
        for a, b in ((value.low, value.high), (value.week_low, value.week_high),
                     (value.fortnight_low, value.fortnight_high)):
            require(bottom <= a < b <= top, "Invalid published range")
        if scale == "relative":
            require((name, "absolute") in metrics, "Unpaired relative loss")


def linear_constraints(metrics):
    """Build integer inequalities from the printed grid and public time totals only."""
    check_fields(metrics)
    axes = np.eye(COLUMNS + 1, dtype=np.int64)
    const = axes[-1]
    exclusive, common = axes[:18], axes[18:36]
    main = exclusive + common
    earlier = []
    conditions = []
    for y in (0, 1):
        independent = axes[36 + 8 * y:44 + 8 * y]
        remaining = common[9 * y:9 * y + 9].sum(axis=0) - independent.sum(axis=0)
        conditions.append(remaining - 11 * const)
        earlier.extend([*independent, remaining])
    earlier = np.asarray(earlier)
    abstain, before = axes[-4:-2], axes[-2]
    active = main.sum(axis=0)
    paired = common.sum(axis=0)
    total = active + abstain.sum(axis=0)
    # The two windows overlap, not nest. 'before' is the earlier-only portion.
    # Both windows fall entirely in the published seven-day-mature population.
    overlap = PRIOR_N * const - before
    conditions.extend((overlap, total - overlap, MATURE_N * const - total - before))

    def require_band(part, denominator, envelope, factor=100):
        conditions.extend((factor * part - envelope.low * denominator, envelope.high * denominator - factor * part))

    for (name, scale), value in metrics.items():
        if name in COVERAGE:
            numerator = active if name == "supported" else paired
            require_band(numerator, total, value)
            conditions.extend((total - 500 * const, numerator - 11 * const, total - numerator - 11 * const))
        elif name in BANDS:
            mask = np.array([a == BANDS[name] for _, a, _ in EVENTS])
            all_in_band = main[mask].sum(axis=0)
            still = main[mask & np.array([y == 1 for y, _, _ in EVENTS])].sum(axis=0)
            require_band(still, all_in_band, value)
            conditions.extend((all_in_band - 500 * const, still - 11 * const, all_in_band - still - 11 * const))
        else:
            cells = {"primary": main, "common_current": common, "common_earlier": earlier}[name]
            base = np.array([COST[b, y] for y, _, b in EVENTS], dtype=np.int64) @ cells
            delta = np.array([COST[a, y] - COST[b, y] for y, a, b in EVENTS], dtype=np.int64) @ cells
            count = cells.sum(axis=0)
            conditions.append(count - 500 * const)
            if scale == "absolute":
                # Internally tenths, published as hundredths.
                require_band(delta, count, value, 10)
            else:
                conditions.append(base - const)
                require_band(delta, base, value)
    constraints = np.asarray(conditions, dtype=np.int64)
    return -constraints[:, :-1], constraints[:, -1]


def box(a, b):
    """A failed numerical search never authorizes release.

    Check the worst corner with integer arithmetic. A passing box contains
    23 consecutive whole numbers on every independent axis. Thus any new
    nonconstant integer linear contrast admits at least 23 different values.
    """
    require(a.dtype == b.dtype == np.dtype("int64") and a.shape == (len(b), COLUMNS), "Bad certificate shape")
    width = np.abs(a).sum(axis=1)
    radius = RADIUS + 0.5
    fit = linprog(np.zeros(COLUMNS), A_ub=a, b_ub=b - radius * width, bounds=(radius, MATURE_N - radius),
                  method="highs", options={"disp": False})
    if not fit.success or not np.isfinite(fit.x).all():
        return False
    center = np.rint(fit.x).astype(np.int64)
    return bool(np.all(center - RADIUS >= 0) and np.all(center + RADIUS <= MATURE_N)
                and np.all(a @ center + RADIUS * width <= b))


def certified(metrics):
    return box(*linear_constraints(metrics))


def release(metrics):
    """Fixed priorities. The earlier-clock contrast is meaningful only as a pair."""
    check_fields(metrics)
    proposed = [
        (("supported", "rate"),),
        (("primary", "absolute"),),
        (("primary", "relative"),),
        *[((category, "rate"),) for category in BANDS],
        (("supported_both", "rate"), ("common_current", "absolute"), ("common_earlier", "absolute")),
        (("common_current", "relative"), ("common_earlier", "relative")),
    ]
    public = {}
    for group in proposed:
        if not all(key in metrics for key in group):
            continue
        if any(scale == "relative" and (name, "absolute") not in public for name, scale in group):
            continue
        if group[0][0].startswith(("supported_both", "common_")) and ("primary", "absolute") not in public:
            continue
        candidate = {**public, **{key: metrics[key] for key in group}}
        if certified(candidate):
            public = candidate
    require(certified(public), "No safe joint certificate")
    return public
