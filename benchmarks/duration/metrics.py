"""Scores for the duration benchmark: one set of rules for a number of days and for a closing curve.

The benchmark compares two kinds of forecast for the same request.

A number of days
    "This case will take 2.3 days." That is what the original study's
    regression gives, and what any regression on durations gives.
A closing curve
    "40% are closed within a day, 70% within a week, 85% within a month."
    That is what the counting baseline and the survival ensemble give.

They can be compared only on a quantity that exists for every case. The
duration of a case does not: a case that is still open has none, and a
case handed to another record never will. So everything here is scored on
the *capped* time to closure.

Capped time to closure, cap ``tau``
    The number of the first ``tau`` days during which the case was not yet
    closed. A case closed after 2.5 days has 2.5. A case still open after
    ``tau`` days has ``tau``. So does a case that left by a hand-off
    (a competing event): under this case record it never closes, so it was
    "not yet closed" for all ``tau`` days. Nothing is dropped.
Who is scored
    Every case opened at least ``tau`` days before the data end, whatever
    happened to it. The rule looks at the calendar alone. For those cases
    the capped time is fully known, so no correction for censoring is
    needed in the scores themselves.

Scores
------
Absolute error of a middle estimate
    A single number per case: the model's median, capped at ``tau``.
    The mean absolute error (MAE) is lowest for the true median, so each
    model is scored on its own best guess of the median.
Error of an average estimate
    The root mean squared error (RMSE) is lowest for the true average, and
    the signed error (bias) of an average estimate should be zero. A model
    that can state an average (a curve can: the area above it) is scored on
    that for RMSE and bias. A median is expected to run low on these,
    because a few very long cases pull the average up and not the median.
Distribution score (CRPS)
    The continuous ranked probability score capped at ``tau``. Take every
    moment t between 0 and ``tau``. The forecast says "closed by t" with
    some probability F(t). The truth is 1 or 0. Square the gap and add it
    up over all t. It is measured in days and lower is better.

    For a single number p the forecast is "certainly open before p,
    certainly closed after". Its squared gap is 1 exactly on the stretch
    between p and the true time, so the score is their distance:

        CRPS of a single number = its absolute error.

    That identity is why this is the fair common score. A curve and a
    number are judged by one rule, and the number is not penalised for
    being a number beyond what its absolute error already says.
Range
    Share of cases whose capped time falls inside the stated 10%-to-90%
    range. A case not closed within ``tau`` days is inside only if the
    range's upper end is "``tau`` days or more".

A closing curve is given at the interval ends of ``target.BIN_EDGES_DAYS``.
Between two ends it is read as a straight line, the same reading the
product uses for its typical duration and its range.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from b311.evaluate import quantile_days
from b311.target import BIN_EDGES_DAYS, CLOSED, COMPETING, STILL_OPEN

TOLERANCE_DAYS = 1e-9


# ---------------------------------------------------------------------------
# The outcome every forecast is scored against
# ---------------------------------------------------------------------------

def capped_outcome(outcomes: pd.DataFrame, tau: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Capped time to closure, who can be scored, and who closed in time.

    Returns ``(capped_days, known, closed_in_time)``. ``known`` depends on
    the calendar alone: the case could be watched for ``tau`` days. For a
    case that is not known the capped time is returned as missing.
    """
    time = outcomes["time_days"].to_numpy(dtype="float64")
    state = outcomes["state"].to_numpy()
    closed_in_time = (state == CLOSED) & (time <= tau)
    known = outcomes["follow_up_days"].to_numpy(dtype="float64") >= tau
    capped = np.where(closed_in_time, time, float(tau))
    return np.where(known, capped, np.nan), known, closed_in_time


def outcome_groups(outcomes: pd.DataFrame, tau: float) -> np.ndarray:
    """What happened to each case within ``tau`` days, in plain groups (missing if it cannot be known yet)."""
    time = outcomes["time_days"].to_numpy(dtype="float64")
    state = outcomes["state"].to_numpy()
    known = outcomes["follow_up_days"].to_numpy(dtype="float64") >= tau
    closed = (state == CLOSED) & (time <= tau)
    handed_off = (state == COMPETING) & (time <= tau)
    group = np.full(len(outcomes), "still open after the cap", dtype=object)
    group[handed_off] = "handed off (never closed under this case)"
    group[closed & (time <= 1.0)] = "closed within 1 day"
    group[closed & (time > 1.0) & (time <= 7.0)] = "closed in 1 to 7 days"
    group[closed & (time > 7.0)] = "closed in 7 to 30 days"
    group[~known] = None
    return group


# ---------------------------------------------------------------------------
# Reading a closing curve
# ---------------------------------------------------------------------------

def _bins_up_to(tau: float, edges: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, int]:
    edges = np.asarray(edges, dtype="float64")
    hit = np.flatnonzero(np.isclose(edges, float(tau)))
    if len(hit) == 0:
        raise ValueError(f"the cap must be one of the interval ends; {tau} is not")
    k = int(hit[0])
    ends = edges[: k + 1]
    starts = np.concatenate([[0.0], ends[:-1]])
    return starts, ends, k


def curve_at(cif: np.ndarray, days: float, edges: Sequence[float] = BIN_EDGES_DAYS) -> np.ndarray:
    """Chance of being closed by ``days``: the curve read as straight lines between interval ends."""
    cif = np.asarray(cif, dtype="float64")
    grid = np.concatenate([[0.0], np.asarray(edges, dtype="float64")])
    values = np.concatenate([np.zeros((cif.shape[0], 1)), cif], axis=1)
    j = int(np.clip(np.searchsorted(grid, days, side="right") - 1, 0, len(grid) - 2))
    fraction = (min(float(days), grid[-1]) - grid[j]) / (grid[j + 1] - grid[j])
    return values[:, j] + fraction * (values[:, j + 1] - values[:, j])


def middle_estimate(cif: np.ndarray, tau: float, edges: Sequence[float] = BIN_EDGES_DAYS) -> np.ndarray:
    """The curve's median of the capped time: the day by which half are closed, or ``tau`` if that comes later or never."""
    median = quantile_days(cif, 0.5, edges)
    return np.where(np.isnan(median), float(tau), np.minimum(median, float(tau)))


def average_estimate(cif: np.ndarray, tau: float, edges: Sequence[float] = BIN_EDGES_DAYS) -> np.ndarray:
    """The curve's average of the capped time: the area above the curve between 0 and ``tau`` days.

    At each moment the chance of still not being closed is one minus the
    curve. Adding that up over the first ``tau`` days gives the expected
    number of those days spent not yet closed.
    """
    cif = np.asarray(cif, dtype="float64")
    starts, ends, k = _bins_up_to(tau, edges)
    at_end = cif[:, : k + 1]
    at_start = np.concatenate([np.zeros((cif.shape[0], 1)), at_end[:, :-1]], axis=1)
    return ((ends - starts) * (1.0 - (at_start + at_end) / 2.0)).sum(axis=1)


def curve_range(cif: np.ndarray, tau: float, low: float = 0.1, high: float = 0.9,
                edges: Sequence[float] = BIN_EDGES_DAYS) -> Tuple[np.ndarray, np.ndarray]:
    """Lower and upper end of the curve's range for the capped time. An end that lies beyond ``tau`` is returned as ``tau``."""
    lo = quantile_days(cif, low, edges); hi = quantile_days(cif, high, edges)
    lo = np.where(np.isnan(lo) | (lo > tau), float(tau), lo)
    hi = np.where(np.isnan(hi) | (hi > tau), float(tau), hi)
    return lo, hi


# ---------------------------------------------------------------------------
# Distribution score
# ---------------------------------------------------------------------------

def crps_curve(cif: np.ndarray, capped_days: np.ndarray, closed_in_time: np.ndarray, tau: float,
               edges: Sequence[float] = BIN_EDGES_DAYS) -> np.ndarray:
    """Distribution score of a closing curve, per case, in days.

    For a case closed at time T the truth is "open" (0) before T and
    "closed" (1) after it, so the score is the area of curve squared before
    T plus the area of (1 - curve) squared between T and ``tau``. For a
    case not closed within ``tau`` days the truth is 0 throughout. Within
    an interval the curve is a straight line, so each area has a closed
    form: a line from u to v over a length w has squared area
    w * (u*u + u*v + v*v) / 3.
    """
    cif = np.asarray(cif, dtype="float64")
    starts, ends, k = _bins_up_to(tau, edges)
    at_end = cif[:, : k + 1]
    at_start = np.concatenate([np.zeros((cif.shape[0], 1)), at_end[:, :-1]], axis=1)
    closed_at = np.where(np.asarray(closed_in_time, dtype=bool), np.asarray(capped_days, dtype="float64"), np.inf)[:, None]
    turn = np.clip(closed_at, starts, ends)                       # where the truth switches from 0 to 1 inside each interval
    span = ends - starts
    at_turn = at_start + (at_end - at_start) * (turn - starts) / span
    before = (turn - starts) * (at_start ** 2 + at_start * at_turn + at_turn ** 2) / 3.0
    still_open_then, still_open_end = 1.0 - at_turn, 1.0 - at_end
    after = (ends - turn) * (still_open_then ** 2 + still_open_then * still_open_end + still_open_end ** 2) / 3.0
    return (before + after).sum(axis=1)


def crps_number(days: np.ndarray, capped_days: np.ndarray, tau: float) -> np.ndarray:
    """Distribution score of a single number: its absolute error on the capped time."""
    return np.abs(np.minimum(np.asarray(days, dtype="float64"), float(tau)) - np.asarray(capped_days, dtype="float64"))


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def error_summary(forecast_days: np.ndarray, capped_days: np.ndarray) -> Dict[str, float]:
    """MAE, median absolute error, RMSE, bias and tail of one forecast on the capped time (inputs already restricted to scored cases)."""
    error = np.asarray(forecast_days, dtype="float64") - np.asarray(capped_days, dtype="float64")
    if len(error) == 0:
        return {"cases": 0}
    size = np.abs(error)
    return {
        "cases": int(len(error)), "mae": float(size.mean()), "median_ae": float(np.median(size)),
        "rmse": float(np.sqrt(np.mean(error ** 2))), "bias": float(error.mean()),
        "p90_abs_error": float(np.percentile(size, 90)),
        "within_1d": float((size <= 1.0).mean()), "within_3d": float((size <= 3.0).mean()),
    }


def range_summary(low_days: np.ndarray, high_days: np.ndarray, capped_days: np.ndarray, tau: float,
                  low: float = 0.1, high: float = 0.9, tolerance: float = TOLERANCE_DAYS) -> Dict[str, float]:
    """Coverage, claim and width of a range for the capped time (inputs already restricted to scored cases).

    Both ends are capped at ``tau``. An upper end at ``tau`` means "``tau``
    days or more", so the range then claims everything above its lower
    end: ``1 - low`` of cases instead of ``high - low``.
    """
    lo = np.minimum(np.asarray(low_days, dtype="float64"), float(tau))
    hi = np.minimum(np.asarray(high_days, dtype="float64"), float(tau))
    y = np.asarray(capped_days, dtype="float64")
    if len(y) == 0:
        return {"cases": 0}
    covered = (lo - tolerance <= y) & (y <= hi + tolerance)
    open_ended = hi >= tau - tolerance
    claimed = np.where(open_ended, 1.0 - low, high - low)
    return {
        "cases": int(len(y)), "coverage": float(covered.mean()), "claimed_coverage": float(claimed.mean()),
        "coverage_minus_claim": float(covered.mean() - claimed.mean()), "mean_width_days": float((hi - lo).mean()),
        "share_upper_end_at_cap": float(open_ended.mean()),
        "coverage_when_closed_in_time": float(covered[y < tau - tolerance].mean()) if (y < tau - tolerance).any() else float("nan"),
        "coverage_when_not_closed": float(covered[y >= tau - tolerance].mean()) if (y >= tau - tolerance).any() else float("nan"),
    }


def yes_no_from_number(days: np.ndarray, horizons: Iterable[float]) -> pd.DataFrame:
    """Read a single number as a certain answer to "closed within h days?": yes (1) if it is at most h, otherwise no (0)."""
    days = np.asarray(days, dtype="float64")
    return pd.DataFrame({f"closed_within_{int(h)}d": (days <= float(h)).astype("float64") for h in horizons})


def share_of_total_error(abs_error: np.ndarray, groups: np.ndarray) -> pd.DataFrame:
    """How much of a model's total absolute error each group of cases carries."""
    frame = pd.DataFrame({"group": groups, "abs_error": abs_error})
    out = frame.groupby("group", sort=True)["abs_error"].agg(cases="size", mae="mean", total="sum").reset_index()
    out["share_of_cases"] = out["cases"] / out["cases"].sum()
    out["share_of_total_error"] = out["total"] / out["total"].sum()
    return out.drop(columns=["total"])
