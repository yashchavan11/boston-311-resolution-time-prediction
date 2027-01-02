"""How much can missing evidence change a paired Brier score?

Each row is one report at one origin. Outcomes are cumulative qualifying
closures ordered by deadline. A transfer never becomes a qualifying closure.
This module has no data loaders. The command runs only invented examples.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np


@dataclass(frozen=True)
class Bounds:
    """Candidate loss minus baseline loss. Smaller values favor the candidate."""

    low: float
    high: float

    def __post_init__(self):
        if (any(isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x)
                for x in (self.low, self.high)) or not -1 <= self.low <= self.high <= 1):
            raise ValueError("Expected ordered loss differences in [-1, 1]")


def paired_bounds(baseline, candidate, observed) -> Bounds:
    """Sharp bounds when both predictions exist but some labels are missing.

    Each input must be a nonempty n by h matrix in the same row and deadline
    order. Unknown outcomes are NaN. Every row is weighted equally and every
    horizon within each row is weighted equally. Use the same cases for both
    forecasts. This function does not impute absent forecasts or check IDs.

    A cumulative binary outcome has one threshold. If k deadlines precede
    the first qualifying closure, the first k labels are zero, the remainder
    are one. k equal to the number of columns means no qualifying event within
    any deadline. Partial observations narrow the admissible range of k.
    """
    raw = tuple(np.asarray(x) for x in (baseline, candidate, observed))
    if (raw[0].ndim != 2 or 0 in raw[0].shape or any(x.shape != raw[0].shape for x in raw)
            or any(x.dtype.kind not in "iuf" for x in raw)):
        raise ValueError("Expected aligned, nonempty numeric matrices")
    a, b, outcome = (x.astype(np.float64, copy=False) for x in raw)
    for curve in (a, b):
        if (not np.isfinite(curve).all() or (curve < 0).any() or (curve > 1).any()
                or (np.diff(curve, axis=1) < 0).any()):
            raise ValueError("Forecast must be a cumulative probability")
    if not (np.isnan(outcome) | (outcome == 0) | (outcome == 1)).all():
        raise ValueError("Expected zero, one or a missing outcome")

    h = a.shape[1]
    columns = np.arange(h)
    earliest = np.where(outcome == 0, columns + 1, 0).max(axis=1)
    latest = np.where(outcome == 1, columns, h).min(axis=1)
    if (earliest > latest).any():
        raise ValueError("An observed qualifying closure cannot disappear")

    # Begin with all labels equal to one. Moving the first k to zero
    # increases the total paired difference by 2 * sum(b[:k] - a[:k]).
    delta = np.empty((len(a), h + 1), dtype=np.float64)
    delta[:, 0] = (np.square(1 - b) - np.square(1 - a)).sum(axis=1)
    delta[:, 1:] = delta[:, :1] + np.cumsum(2 * (b - a), axis=1)
    idx = np.arange(h + 1)
    allowed = (idx >= earliest[:, None]) & (idx <= latest[:, None])
    lower = np.where(allowed, delta, np.inf).min(axis=1).mean() / h
    upper = np.where(allowed, delta, -np.inf).max(axis=1).mean() / h
    return Bounds(max(-1., min(1., float(lower))), max(-1., min(1., float(upper))))


def missing_reports(seen: Bounds, fraction: float, *, unseen: Bounds = Bounds(-1., 1.)) -> Bounds:
    """Combine seen and entirely absent groups by fraction of the target population.

    The default unseen range is worst-case. A narrower range is an explicit
    sensitivity assumption. It needs an external justification.
    """
    if (not isinstance(seen, Bounds) or not isinstance(unseen, Bounds)
            or isinstance(fraction, bool) or not isinstance(fraction, Real)
            or not isfinite(fraction) or not 0 <= fraction <= 1):
        raise ValueError("Expected two bounded comparisons and a fraction in [0, 1]")
    return Bounds(*((1. - fraction) * left + fraction * right
                    for left, right in ((seen.low, unseen.low), (seen.high, unseen.high))))


def example():
    """A report known open on day one cannot have closed by that deadline."""
    baseline = [[.20, .40, .60], [.30, .40, .50]]
    candidate = [[.10, .50, .60], [.20, .40, .70]]
    observed = [[0, 1, 1], [0, np.nan, np.nan]]
    partial = paired_bounds(baseline, candidate, observed)
    complete = paired_bounds(baseline, candidate, [[0, 1, 1], [0, 0, 1]])
    for title, bounds in (("Partly observed", partial), ("All labels known", complete),
                          ("10% of reports missing", missing_reports(complete, .10))):
        print(f"{title:23}  {bounds.low:+.4f} to {bounds.high:+.4f}")


if __name__ == "__main__":
    example()
