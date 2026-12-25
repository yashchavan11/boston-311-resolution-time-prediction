"""D4. Count only service-policy abstention on whole protected development blocks.

No predictor is fitted or queried here. A sealed block never reaches the
new eligibility decision. The only possible measurement is an outer band.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from b311.asof import cutoff_to_utc
from b311.config import HEADLINE_HORIZONS, SUPPORT_FULL_CASES, SUPPORT_MONTH_OLD_CASES
from b311.features import RATE_WINDOW_DAYS, information_cutoff
from b311.target import EVENT_CLASSES
from . import beta_coverage_certificate as proof, bounds
from .disclosure import MINIMUM
from .reference import require
from .replay import DURATION, FREQUENCY, NO_NUMBER, source

NUMERICAL = frozenset("DXF")
QUESTIONS = ("mature", *bounds.CRITERIA)


def opening_statistics(history, cutoff):
    """Counts for one service. Opening windows use local days and exits use elapsed time."""
    cutoff = pd.Timestamp(cutoff)
    require(cutoff.tz is None and cutoff == cutoff.normalize() + pd.Timedelta(hours=8, minutes=30)
            and cutoff < source.END and history.opened_at.is_monotonic_increasing,
            "Invalid as-of input")
    denominators, events = {}, {}
    for day in (*HEADLINE_HORIZONS, 30):
        end = cutoff - pd.Timedelta(days=day)
        start = end - pd.Timedelta(days=RATE_WINDOW_DAYS)
        lo, hi = history.opened_at.searchsorted([start, end], side="left")
        denominators[str(day)] = int(hi - lo)
        if day == 30:
            continue
        part = history.iloc[lo:hi]
        known = part.is_closed & part.closed_at_utc.lt(cutoff_to_utc(cutoff))
        seen = part.loc[known]
        elapsed = seen.closed_at_utc - seen.opened_at_utc
        events[str(day)] = int((seen.closure_class.isin(EVENT_CLASSES)
                                & elapsed.le(pd.Timedelta(days=day))).sum())
    return denominators, events


def filing_cutoffs(opened):
    stepped = opened.dt.floor("5min")
    clocks = information_cutoff(stepped)
    require(clocks.equals(information_cutoff(opened)), "The five-minute step changed the schedule")
    return clocks


class ServiceGuard:
    """Evaluate the pinned guard lazily, only on previously resolved numerical leaves."""

    def __init__(self, frame, view, cases, integration):
        source.validate_development(frame)
        require((tuple(HEADLINE_HORIZONS), RATE_WINDOW_DAYS, SUPPORT_FULL_CASES, SUPPORT_MONTH_OLD_CASES)
                == ((1, 3, 7), 56, 100, 30), "Changed service support")
        self._frame = frame
        self._cases = cases
        self._integration = integration
        self._cutoffs = filing_cutoffs(frame.opened_at.iloc[view.rows].reset_index(drop=True))
        names = frame.service_raw.astype(object).fillna("unknown")
        require(len(view.rows) == len(np.unique(view.rows)) and self._cutoffs.equals(view.cutoffs)
                and np.array_equal(names.iloc[view.rows], cases.names)
                and np.array_equal(view.supported, cases.supported), "Unmatched filing inputs")
        self._indices = names.groupby(names, sort=False).indices
        self._cache = {}

    def _lost(self, name, cutoff):
        key = name, cutoff
        if key not in self._cache:
            require(name in self._integration.listed, "Unapproved ordinary service")
            n, k = opening_statistics(self._frame.iloc[self._indices[name]], cutoff)
            require(all(n[str(h)] >= SUPPORT_FULL_CASES for h in HEADLINE_HORIZONS)
                    and n["30"] >= SUPPORT_MONTH_OLD_CASES, "Initial support mismatch")
            item = {"status": "supported", "horizons": list(HEADLINE_HORIZONS),
                    "recent_cases_old_enough": n, "recent_cases_closed": k}
            self._cache[key] = not self._integration.eligible(item)
        return self._cache[key]

    def __call__(self, rows):
        require(len(rows) >= MINIMUM and self._cases.allowed[rows].all()
                and self._cases.mature[rows].all(), "Ineligible disclosure branch")
        return np.array([self._lost(self._cases.names[i], self._cutoffs.iat[i]) for i in rows], dtype=bool)


@dataclass(frozen=True, repr=False)
class Leaf:
    rows: np.ndarray
    flags: tuple
    sealed: bool


def duration_leaves(cases, shown, rows, flags=()):
    """Replay D2 order exactly, also retaining the unscored side of a safe maturity split."""
    if len(flags) == len(QUESTIONS):
        yield Leaf(rows, flags, False)
        return
    question = QUESTIONS[len(flags)]
    children = bounds.split_block(rows, lambda r: bounds._outcome(cases, shown, r, question))
    if children is None:
        yield Leaf(rows, flags + (None,) * (len(QUESTIONS)-len(flags)), True)
        return
    for child, answer in zip(children, (True, False)):
        if not len(child):
            continue
        next_flags = (*flags, answer)
        if question == "mature" and not answer:
            yield Leaf(child, next_flags, False)
        else:
            yield from duration_leaves(cases, shown, child, next_flags)


def _leaves(cases, five, six, block):
    if not block.possible & NUMERICAL:
        if not block.sealed:
            require((five.mode[block.rows] == NO_NUMBER).all() and (six.mode[block.rows] == NO_NUMBER).all(),
                    "Inconsistent prior abstention")
        return
    if block.sealed:
        yield Leaf(block.rows, (), True)
        return
    category, = block.possible
    rows = block.rows
    expected = {"D": (DURATION, DURATION), "X": (FREQUENCY, DURATION), "F": (FREQUENCY, FREQUENCY)}
    left, right = expected[category]
    require((five.mode[rows] == left).all() and (six.mode[rows] == right).all(),
            "Inconsistent prior numerical membership")
    if category == "F":
        yield Leaf(rows, (), False)
        return
    shown = five if category == "D" else six
    leaves = list(duration_leaves(cases, shown, rows))
    require([(len(leaf.rows), leaf.flags) for leaf in leaves if leaf.flags[0] is not False]
            == list(bounds.scored_blocks(cases, shown, rows, QUESTIONS))
            and np.array_equal(np.sort(np.concatenate([leaf.rows for leaf in leaves])), np.sort(rows)),
            "D2 outcome traversal mismatch")
    yield from leaves


def quantize(low, high, total):
    """The two endpoints round strictly outward, including on exact grid ties."""
    require(all(type(n) is int for n in (low, high, total)) and 0 <= low <= high <= total and total > 0,
            "Invalid interval")
    step = proof.STEP
    return bounds.Range(step * ((100 * low - 1) // (step * total)),
                        step * (100 * high // (step * total) + 1))


def assess(cases, five, six, blocks, guard, feasible):
    """Measure once on the entire mature denominator. Never return a split or an exact quantity."""
    eligible = cases.mature & cases.supported
    require(int(cases.mature.sum()) == bounds.ALL and int(eligible.sum()) == bounds.INITIAL,
            "Unexpected D4 cohort")
    used = np.zeros(len(eligible), dtype=bool)
    lost = retained = uncertain = 0
    for block in blocks:
        rows = block.rows
        require(rows.ndim == 1 and rows.dtype.kind in "iu" and len(rows) > 0 and rows.min() >= 0
                and rows.max() < len(used) and len(np.unique(rows)) == len(rows) and not used[rows].any()
                and np.all(eligible[rows] == eligible[rows[0]]) and block.possible
                and block.possible <= bounds.CATEGORIES
                and (block.sealed or (len(rows) >= MINIMUM and len(block.possible) == 1)),
                "Prior partition failed")
        used[rows] = True
        if not eligible[rows[0]]:
            continue
        for leaf in _leaves(cases, five, six, block):
            children = None if leaf.sealed else bounds.split_block(leaf.rows, guard)
            if children is None:
                uncertain += len(leaf.rows)
            else:
                lost += len(children[0])
                retained += len(children[1])
    require(used[eligible].all() and lost + retained + uncertain <= bounds.INITIAL, "Incomplete partition")
    if min(lost, retained) < MINIMUM or lost + retained < 200:
        return None
    band = quantize(lost, lost + uncertain, bounds.ALL)
    return band if proof.valid_band(band) and band in feasible else None
