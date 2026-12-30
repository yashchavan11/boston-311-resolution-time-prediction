"""Matched forecast comparisons with joint calendar resampling.

These numerical routines require a common evaluation population and target.
They do not authorize releasing tables or deciding which cases to answer.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


SEED = 31127031
DRAWS = 20_000
PERIODS = (15, 8)
PRIMARY = 20


def _check(value):
    if not value:
        raise ValueError("Invalid paired comparison")


@lru_cache(maxsize=1)
def draws() -> tuple[np.ndarray, ...]:
    """Shared multiplicities keep comparisons paired across all arms."""
    rng = np.random.default_rng(SEED)
    result = []
    for k in PERIODS:
        ix = rng.integers(0, k, size=(DRAWS, k))
        array = np.eye(k, dtype=np.int16)[ix].sum(axis=1, dtype=np.int16)
        array.flags.writeable = False
        result.append(array)
    return tuple(result)


def _interval(s, alpha):
    lo, hi = np.quantile(s, (alpha / 2, 1 - alpha / 2))
    return float(lo), float(hi)


def _groups(weeks, n):
    _check(weeks.shape == (n,) and weeks.dtype.kind in "iu" and n > 0)
    _check(weeks.min() >= 0 and weeks.max() < 15)
    for k, resample, group in zip(PERIODS, draws(), (weeks, weeks // 2)):
        sizes = np.bincount(group, minlength=k)
        _check(np.all(sizes > 0))
        yield group, sizes, resample


@dataclass(frozen=True)
class Comparison:
    control: float
    candidate: float
    change: float
    improvement: float
    week: tuple[float, float]
    window: tuple[float, float]
    wins: int
    ties: int
    worst_omission: float

    def supported(self, minimum=0.):
        """Two losses below zero are impossible. An exact tie gives no evidence."""
        return self.week[0] > minimum and self.window[0] > minimum


def compare(outcomes, old, new, weeks, *, family_size=PRIMARY):
    """Mean Brier per opportunity, with all selected deadlines weighted equally.

    For a selected deadline pass three (n, 1) columns, matched to the same
    declared day on each row. Gains are relative reductions in loss, in percent.
    """
    _check(type(family_size) is int and family_size >= 1)
    _check(old.shape == new.shape == outcomes.shape and outcomes.ndim == 2 and outcomes.shape[1] in (1, 3))
    _check(np.isin(outcomes, [0., 1.]).all())
    for arr in (outcomes, old, new):
        _check(np.isfinite(arr).all() and arr.min() >= 0 and arr.max() <= 1)
        _check((np.diff(arr.astype(float), axis=1) >= -1.e-10).all())
    y = outcomes.astype(float)
    first = np.square(old.astype(float) - y).mean(axis=1)
    second = np.square(new.astype(float) - y).mean(axis=1)
    intervals = []
    for group, sizes, resample in _groups(weeks, len(first)):
        # Aggregate sums retain the actual case weighting of short and long blocks.
        base = np.bincount(group, first, minlength=len(sizes))
        delta = np.bincount(group, first - second, minlength=len(sizes))
        _check(np.all(base > 0))
        gain = 100. * (resample @ delta) / (resample @ base)
        intervals.append(_interval(gain, .05 / family_size))
    omissions = 100. * (delta.sum() - delta) / (base.sum() - base)
    return Comparison(float(first.mean()), float(second.mean()), float((second - first).mean()),
                      float(100. * (1. - second.sum() / first.sum())), *intervals,
                      int(np.sum(delta > 1e-10)), int(np.sum(abs(delta) <= 1e-10)), float(omissions.min()))


@dataclass(frozen=True)
class Calibration:
    gap: float
    brier: float
    absolute_gap: float
    week: tuple[float, float]
    window: tuple[float, float]


def displayed(outcomes, tenths, weeks, *, family_size=1):
    """Compare the number the resident sees against uncapped binary events."""
    _check(type(family_size) is int and family_size >= 1)
    _check(outcomes.shape == tenths.shape and outcomes.ndim == 1 and np.isin(outcomes, [0., 1.]).all())
    _check(tenths.dtype.kind in "iu" and tenths.min() >= 1 and tenths.max() <= 9)
    errors = tenths.astype(float) / 10. - outcomes
    bins = np.bincount(tenths, weights=errors, minlength=10)
    intervals = []
    for group, sizes, resample in _groups(weeks, len(errors)):
        sums = np.bincount(group, weights=errors, minlength=len(sizes))
        intervals.append(_interval(100. * (resample @ sums) / (resample @ sizes), .05 / family_size))
    return Calibration(float(100. * errors.mean()), float(np.mean(errors ** 2)),
                       float(100. * np.abs(bins).sum() / len(errors)), *intervals)
