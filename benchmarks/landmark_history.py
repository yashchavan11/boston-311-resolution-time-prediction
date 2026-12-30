"""As-of, competing-risk histories for original reports that are still open.

All clocks are elapsed integer nanoseconds. The caller supplies only coded
features and censored event times. No identifiers or precise locations enter
this module. Finer support checks are independent of the model feature grid.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np


MINUTE = 60_000_000_000
HOUR = MINUTE * 60
DAY = HOUR * 24
DEADLINES = DAY * np.array([1, 3, 7], dtype=np.int64)
LANDMARKS = np.array([HOUR, 3 * HOUR, 6 * HOUR, 12 * HOUR, *(d * DAY for d in range(1, 31))])
_FAMILIES = (
    r"pothole|sidewalk|curb|pavement|roadway|crosswalk|street defect|street repair|resurfac",
    r"street light|lighting|light outage|traffic signal|signal repair|streetlight|signal timing",
    r"trees?\b|prun|branch|parks?\b|groundskeeping|playground|horticultur|open space",
    r"trash|dump|litter|debris|waste|clean|graffiti|recycl|cart\b|bin\b|collection|sweep",
    r"parking|vehicle|towing|transport|street sign|traffic|bik|bicycle|pedestrian|bus stop|meter\b",
    r"inspection|property|construction|housing|building|code |enforcement|landlord|structur|zoning",
    r"animal|dog\b|rat\b|rodent|pest|wildlife|bird\b",
    r"water|sewer|drain|flood|hydrant|catch basin",
)


def check(ok):
    if not ok:
        raise ValueError("Invalid landmark inputs")


# Explicit precedence for labels that can describe both an object and an activity.
_OVERRIDES = {
    "illegally blocked sidewalk": 1,
    "broken park equipment": 3,
    "street cleaning": 4,
    "street sweeping": 4,
    "street sign": 5,
    "missing / knocked down sign": 5,
    "new / modified sign request": 5,
    "install new signal": 2,
    "improper trash storage": 4,
    "missed waste pick-up": 4,
    "utility contractor complaints": 6,
    "unauthorized signage": 6,
}


def family(name: str) -> int:
    """Frozen broad groupings from issue names alone. Zero is the residual pool."""
    key = " ".join(name.casefold().split())
    if key in _OVERRIDES:
        return _OVERRIDES[key]
    for i, rule in enumerate(_FAMILIES, 1):
        if re.search(r"\b(?:" + rule + r")", key):
            return i
    return 0


@dataclass(frozen=True)
class Filings:
    opened: np.ndarray
    stopped: np.ndarray
    event: np.ndarray
    service: np.ndarray
    family: np.ndarray
    weekday: np.ndarray
    shift: np.ndarray
    area: np.ndarray

    def validate(self):
        n = len(self.opened)
        check(n > 0 and all(x.shape == (n,) for x in vars(self).values()))
        check(self.opened.dtype == self.stopped.dtype == np.dtype("int64"))
        check(self.event.dtype == bool and (self.opened <= self.stopped).all())
        check((np.diff(self.opened) >= 0).all())
        for field in (self.service, self.family, self.weekday, self.shift, self.area):
            check(field.dtype.kind in "iu" and field.min() >= 0 and field.max() <= 32767)
        check(self.weekday.max() < 7 and self.shift.max() < 24)


@dataclass(frozen=True)
class Questions:
    source: np.ndarray
    cutoff: np.ndarray
    age: np.ndarray
    remaining: bool

    def validate(self, history: Filings):
        n = len(self.source)
        check(n > 0 and self.source.dtype.kind in "iu")
        check(all(x.shape == (n,) for x in (self.source, self.age, self.cutoff)))
        check(self.age.dtype == self.cutoff.dtype == np.dtype("int64"))
        check(self.source.min() >= 0 and self.source.max() < len(history.opened))
        check(self.age.min() >= (HOUR if self.remaining else 0))
        check(self.age.max() <= 30 * DAY if self.remaining else self.age.max() < HOUR)
        check((self.cutoff < history.opened[self.source] + self.age).all())
        # Risk-set membership is decided before evaluating the prediction.
        check(((self.age == 0) | (history.stopped[self.source] >
                                  history.opened[self.source] + self.age)).all())


def nearest(age):
    """Nearest fixed landmark in elapsed time. Resolve ties toward the earlier one."""
    i = np.searchsorted(LANDMARKS, age)
    lo = np.maximum(i - 1, 0)
    hi = np.minimum(i, len(LANDMARKS) - 1)
    return np.where(age - LANDMARKS[lo] <= LANDMARKS[hi] - age, LANDMARKS[lo], LANDMARKS[hi])


def _by_prefix(opened, group, query_group, until, eligible, payload):
    """Sum a vector over eligible same-group rows with opened strictly before until.

    Use the rank of each opening, including tie blocks. Combining an integer
    group and a rank is safe even with timestamps near the int64 limits.
    """
    n = len(opened)
    indices = np.flatnonzero(eligible)
    rank = np.searchsorted(opened, until, side="left")
    base = query_group.astype(np.int64) * (n + 1)
    codes = group[indices].astype(np.int64) * (n + 1) + indices
    order = np.argsort(codes, kind="stable")
    codes = codes[order]
    cumulative = np.zeros((len(indices) + 1, payload.shape[1]), np.int64)
    np.cumsum(payload[indices[order]], axis=0, dtype=np.int64, out=cumulative[1:])
    lo = np.searchsorted(codes, base, side="left")
    hi = np.searchsorted(codes, base + rank, side="left")
    return cumulative[hi] - cumulative[lo]


def _keys(h: Filings):
    sv = h.service.astype(np.int64)
    return {
        "city": np.zeros_like(sv),
        "family": h.family,
        "service": sv,
        "weekday": sv * 7 + h.weekday,
        "shift": sv * 24 + h.shift,
        "area": h.area,
        "local": sv * (int(h.area.max()) + 1) + h.area,
    }


def earlier_counts(h: Filings, q: Questions) -> dict[str, np.ndarray]:
    """Return [at risk, event by day 1, day 3, day 7] counts at each forecast.

    For a remaining-time question, the denominator counts historical cases
    that were still open at the landmark. That same selection automatically
    updates the neighborhood mix among survivors for missing-area forecasts.
    """
    h.validate()
    q.validate(h)
    duration = h.stopped - h.opened
    grid = nearest(q.age) if q.remaining else q.age
    keys = _keys(h)
    result = {key: np.zeros((len(q.source), 4), dtype=np.int64) for key in (*keys, "recent")}
    for age in np.unique(grid):
        ask = np.flatnonzero(grid == age)
        source = q.source[ask]
        offset = age if q.remaining else 0
        until = q.cutoff[ask] - DEADLINES[-1] - offset
        at_risk = duration > age if age else np.ones(len(duration), dtype=bool)
        y = h.event[:, None] & (duration[:, None] <= DEADLINES[None, :] + offset)
        payload = np.column_stack([at_risk, y])
        for name, key in keys.items():
            counts = _by_prefix(h.opened, key, key[source], until, at_risk, payload)
            result[name][ask] = counts
            if name == "service":
                prior = _by_prefix(h.opened, key, key[source], until - 28 * DAY, at_risk, payload)
                result["recent"][ask] = counts - prior
    unknown = h.area[q.source] == 0
    for key in ("area", "local"):
        result[key][unknown] = 0
    for a in result.values():
        check((a >= 0).all() and (np.diff(a[:, 1:], axis=1) >= 0).all() and (a[:, 3] <= a[:, 0]).all())
    return result


def shrink(counts: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Fixed prior strengths, on the probability scale for cumulative events."""
    def pool(x, mean, weight):
        smoothed = (x[:, 1:] + weight * mean) / (x[:, :1] + weight)
        return np.where(x[:, :1] > 0, smoothed, mean)

    city = pool(counts["city"], .5, 2)
    group = pool(counts["family"], city, 60)
    service = pool(counts["service"], group, 24)
    out = {"city": city, "family": group, "service": service}
    for key in ("weekday", "shift", "recent"):
        out[key] = pool(counts[key], service, 48)
    out["area"] = pool(counts["area"], city, 55)
    out["local"] = pool(counts["local"], service, 55)
    return out


def local_pressure(h: Filings, q: Questions) -> np.ndarray:
    """As-of local workload. Never count an exit that occurs at or after the cutoff."""
    h.validate()
    q.validate(h)
    keys = _keys(h)
    columns = []
    for name in ("area", "local"):
        codes = keys[name]
        query = codes[q.source]
        # First column is the current queue. Other columns are recent arrivals.
        raw = np.zeros((len(query), 4), float)
        order = np.argsort(codes, kind="stable")
        query_order = np.argsort(query, kind="stable")
        sc, sq = codes[order], query[query_order]
        for code in np.unique(query):
            a, b = np.searchsorted(sc, [code, code + 1])
            i, j = np.searchsorted(sq, [code, code + 1])
            rows, asks = order[a:b], query_order[i:j]
            cutoff = q.cutoff[asks]
            arrivals = h.opened[rows]
            total = np.searchsorted(arrivals, cutoff)
            leaving = np.searchsorted(np.sort(h.stopped[rows]), cutoff)
            raw[asks, 0] = total - leaving
            for k, days in enumerate((1, 7, 28), 1):
                raw[asks, k] = total - np.searchsorted(arrivals, cutoff - days * DAY)
        raw[h.area[q.source] == 0] = 0
        check((raw >= 0).all())
        columns.append(np.log1p(raw))
    return np.column_stack(columns)


def evidence(h: Filings, q: Questions, *, by_family=False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Conservative evidence at *each* deadline, independent of model predictors.

    For a remaining wait use one-hour bands. Count only cases surviving past
    the upper edge. For a positive require the event by the earliest possible
    deadline. For a negative require no event by the latest one. Ambiguous
    outcomes help neither side. Intake deadlines always originate at filing.
    """
    h.validate()
    q.validate(h)
    key = h.family if by_family else h.service
    n = len(q.source)
    total = np.zeros(n, dtype=np.int64)
    yes = np.zeros((n, 3), dtype=np.int64)
    no = np.zeros_like(yes)
    band = np.minimum(q.age // HOUR, 719) if q.remaining else q.age
    # Iterate by issue for a small resident roster. Each historical group is
    # already sorted by UTC opening time, including ties.
    for group in np.unique(key[q.source]):
        src = np.flatnonzero(key == group)
        rows = np.flatnonzero(key[q.source] == group)
        start = h.opened[src]
        duration = h.stopped[src] - start
        closed = h.event[src]
        ordered = rows[np.argsort(band[rows], kind="stable")]
        for take in np.split(ordered, 1 + np.flatnonzero(np.diff(band[ordered]))):
            b = band[take[0]]
            low, high = (b * HOUR, (b + 1) * HOUR) if q.remaining else (0, 0)
            whole = duration > high if q.remaining else ((duration > b) | (b == 0))
            cutoff = q.cutoff[take] - high - DEADLINES[-1]
            total[take] = np.searchsorted(start[whole], cutoff, side="left")
            for j, delta in enumerate(DEADLINES):
                positive = whole & closed & (duration <= low + delta)
                negative = whole & (~closed | (duration > high + delta))
                yes[take, j] = np.searchsorted(start[positive], cutoff, side="left")
                no[take, j] = np.searchsorted(start[negative], cutoff, side="left")
    check((yes + no <= total[:, None]).all())
    return total, yes, no
