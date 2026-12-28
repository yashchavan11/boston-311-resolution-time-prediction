"""Competing-risk arithmetic for the historical remaining-week comparison."""

from __future__ import annotations

import numpy as np

from .ensemble import check


HOURS = np.array([1, 2, 4, 8, 12, 24, 36, 48, 72, 96, 120, 144, 168, 240, 336, 504, 720, 1080, 1440, 2160])
BINS = np.array([1, 3, 6, 12, *range(24, 721, 24)])


def fraction(curve: np.ndarray, age_hours: float) -> tuple[float, float]:
    """Interpolate cumulative closure and survival with constant total exit hazard."""
    check(curve.shape == (2, len(HOURS)) and 0 <= age_hours < HOURS[-1])
    i = int(np.searchsorted(HOURS, age_hours, side="right"))
    left = float(HOURS[i - 1]) if i else 0.
    portion = (age_hours - left) / (HOURS[i] - left)
    closed = float(curve[0, i - 1]) if i else 0.
    survival = float(1. - curve[:, i - 1].sum()) if i else 1.
    if portion == 0:
        return closed, float(np.clip(survival, 0, 1))
    before = np.clip(survival, 1e-12, 1.)
    after = np.clip(1. - curve[:, i].sum(), 1e-12, 1.)
    now = before * (after / before) ** portion
    drop = before - after
    share = (before - now) / drop if drop > 1e-12 else portion
    return float(closed + (curve[0, i] - closed) * share), float(now)


def chances(curve: np.ndarray, age_hours: float, factor: float) -> np.ndarray | None:
    current, survival = fraction(curve, age_hours)
    if survival < 1e-6:
        return None
    z = np.array([(fraction(curve, age_hours + hours)[0] - current) / survival for hours in (24., 72., 168.)])
    z = np.clip(z, 0., 1.)
    z[2] = np.clip(z[2] * factor, 0., 1.)
    z[:2] = np.minimum(z[:2], z[2])
    check(np.isfinite(z).all() and (np.diff(z) >= -1e-10).all())
    return z


def historical_gate(index: int, weekday: int, age: float, values: dict) -> tuple[str, np.ndarray | None, float]:
    """Apply both the standing safety screen and the actual survivor-count test."""
    if not 1 <= age <= 720:
        return "age", None, 0.
    _, still = fraction(values["table"][index], age)
    if still <= .2:
        return "long", None, still
    rank = int(np.clip(np.searchsorted(BINS, age, side="right") - 1, 0, len(BINS) - 2))
    counts = values["counts"][index]
    stayed = float(np.interp(age / 24., np.arange(len(counts)), counts)) * still
    if stayed < 100 or not values["final_eligible"][index, rank]:
        return "support", None, still
    factor = values["ratios"][int(age >= 24.)]
    prior = chances(values["weekday_table"][index, weekday], age, factor)
    if prior is None:
        prior = chances(values["all_table"], age, factor)
    if prior is None:
        return "support", None, still
    return "ready", prior, still


def frequency(probability: float, age_hours: float) -> int | None:
    """No favorable clipping. Unreliable high answers are withheld."""
    check(np.isfinite(probability) and 0. <= probability <= 1.)
    maximum = 9 if age_hours < 24. else (6 if age_hours <= 72. else 3)
    rounded = int(np.floor(10. * probability + .5))
    return rounded if 1 <= rounded <= maximum else None
