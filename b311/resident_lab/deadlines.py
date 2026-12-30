"""Select a single already-supported cumulative deadline for the resident.

The weekly answer has priority. A high weekly number may justify an earlier
question only when there is separate evidence at that deadline. This function
does not decide service, support, status, or consent eligibility.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import floor, isfinite
from numbers import Real

import numpy as np


DAYS = (1, 3, 7)


@dataclass(frozen=True, slots=True)
class Deadline:
    days: int
    tenth: int


def ceiling(age_seconds: int) -> int:
    if type(age_seconds) is not int or not 0 <= age_seconds <= 30 * 86400:
        raise ValueError("Unexpected age")
    return 9 if age_seconds < 86400 else (6 if age_seconds <= 3 * 86400 else 3)


def select(
    probabilities: tuple[float, float, float],
    allowed: tuple[bool, bool, bool],
    age_seconds: int,
) -> Deadline | None:
    """A disabled seven-day route never opens a shorter route."""
    cap = ceiling(age_seconds)
    if len(probabilities) != 3 or len(allowed) != 3 or any(type(v) is not bool for v in allowed):
        raise ValueError("Expected three deadlines")
    if any(isinstance(p, bool) or not isinstance(p, Real) or not isfinite(p) or not 0 <= p <= 1
           for p in probabilities) or any(a > b + 1e-10 for a, b in zip(probabilities, probabilities[1:])):
        raise ValueError("Invalid cumulative event probabilities")
    if not allowed[2]:
        return None
    for j in (2, 1, 0):
        if not allowed[j]:
            continue
        tenth = floor(10. * float(probabilities[j]) + .5)
        if tenth == 0:
            return None
        if tenth <= cap:
            return Deadline(DAYS[j], tenth)
    return None


def batch(probabilities: np.ndarray, allowed: np.ndarray, age_seconds: np.ndarray):
    """Vectorized replay of select. Return zero days and zero tenths for abstentions."""
    n = len(probabilities)
    if (probabilities.shape != (n, 3) or probabilities.dtype.kind != "f" or allowed.shape != (n, 3)
            or allowed.dtype != bool or age_seconds.shape != (n,) or age_seconds.dtype.kind not in "iu"
            or not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1))
            or np.any(np.diff(probabilities, axis=1) < -1e-10)
            or np.any((age_seconds < 0) | (age_seconds > 30 * 86400))):
        raise ValueError("Invalid deadline batch")
    cap = np.where(age_seconds < 86400, 9, np.where(age_seconds <= 3 * 86400, 6, 3))
    rounded = np.floor(10. * probabilities.astype(np.float64) + .5).astype(np.int64)
    days = np.zeros(n, dtype=np.int64)
    tenths = np.zeros_like(days)
    pending = allowed[:, 2].copy()
    for j in (2, 1, 0):
        pick = pending & allowed[:, j] & (rounded[:, j] >= 1) & (rounded[:, j] <= cap)
        days[pick] = DAYS[j]
        tenths[pick] = rounded[pick, j]
        pending &= ~allowed[:, j] | (rounded[:, j] > cap)
    return days, tenths
