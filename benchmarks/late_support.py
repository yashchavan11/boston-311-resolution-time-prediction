"""Offline diagnostic of direct evidence for a long wait, independent of the live release.

A small surviving fraction and a small absolute comparison group are
different. This module tests whether a general same-service rate could
be supported after a personalised forecast was withheld.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from benchmarks.landmark_history import DAY, HOUR, check


@dataclass(frozen=True)
class Support:
    probability: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    admissible: np.ndarray

    def classify(self, age):
        check(age.shape == self.probability.shape and age.dtype == np.dtype("int64"))
        check((age >= HOUR).all() and (age <= 720 * HOUR).all())
        rounded = np.floor(10. * self.probability + .5).astype(np.int64)
        maximum = np.where(age < DAY, 9, np.where(age <= 3 * DAY, 6, 3))
        number = np.where(self.admissible & (rounded > 0) & (rounded <= maximum), rounded, 0)
        small = self.admissible & (rounded == 0) & (self.upper <= .10)
        return number, small


def wilson(positive, n, z=1.959963984540054):
    """Interval for a binomial proportion. No independence claim about City episodes."""
    check(positive.shape == n.shape and n.dtype.kind in "iu" and positive.dtype.kind in "iu")
    check(np.all((0 <= positive) & (positive <= n)) and np.isfinite(z) and z > 0)
    size = np.maximum(n.astype(float), 1.)
    p = positive / size
    factor = 1. + z**2 / size
    center = p + z**2 / (2 * size)
    half = z * np.sqrt((p * (1 - p) + z**2 / (4 * size)) / size)
    lo = np.where(n == 0, 0., np.maximum(0., (center - half) / factor))
    hi = np.where(n == 0, 1., np.minimum(1., (center + half) / factor))
    return lo, hi


def estimate(opened, stopped, closed, service, queries, cutoff, age):
    """Build a one-week forecast from fully mature earlier episodes.

    Times must have the same UTC nanosecond basis. Every question is
    evaluated against its own service, observation age and publication.
    Censored records must be right-censored no earlier than publication.
    """
    check(opened.ndim == 1 and opened.dtype == stopped.dtype == age.dtype == cutoff.dtype == np.dtype("int64"))
    check(age.shape == queries.shape == cutoff.shape and age.ndim == 1 and len(age) > 0)
    check(opened.shape == stopped.shape == closed.shape == service.shape)
    check(len(opened) > 0 and np.all(np.diff(opened) >= 0) and np.all(stopped >= opened))
    check(closed.dtype == bool and queries.dtype.kind in "iu" and service.dtype.kind in "iu")
    check(np.all((age >= HOUR) & (age <= 720 * HOUR)))
    band = np.minimum(age // HOUR, 719)
    totals = np.zeros((len(age), 6), dtype=np.int64)
    for s in np.unique(queries):
        cases = service == s
        start = opened[cases]
        duration = stopped[cases] - start
        event = closed[cases]
        ix = np.flatnonzero(queries == s)
        group = ix[np.argsort(band[ix], kind="stable")]
        for ask in np.split(group, 1 + np.flatnonzero(np.diff(band[group]))):
            left = band[ask[0]] * HOUR
            right = left + HOUR
            midpoint = left + HOUR // 2
            mature = cutoff[ask] - right - 7 * DAY
            whole = duration > right
            before = duration > left
            pos = whole & event & (duration <= left + 7 * DAY)
            neg = whole & (~event | (duration > right + 7 * DAY))
            at_midpoint = duration > midpoint
            success = at_midpoint & event & (duration <= midpoint + 7 * DAY)
            for j, take in enumerate((whole, before, pos, neg, at_midpoint, success)):
                totals[ask, j] = np.searchsorted(start[take], mature, side="left")
    whole, before, pos, neg, denominator, numerator = totals.T
    check(np.all((whole <= denominator) & (denominator <= before)))
    check(np.all((pos <= numerator) & (numerator + neg <= denominator)))
    low, _ = wilson(pos, before)
    _, high = wilson(before - neg, before)
    eligible = (whole >= 50) & (pos >= 11) & (neg >= 11) & (high - low <= .2)
    rate = numerator / np.maximum(denominator, 1)
    check(np.all((low[eligible] <= rate[eligible]) & (rate[eligible] <= high[eligible])))
    return Support(rate, low, high, eligible)
