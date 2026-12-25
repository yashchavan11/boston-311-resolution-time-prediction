"""One in-memory, invented replay of default filing answers. No operational writer.

Use every filing opportunity once, including abstentions and absent decisions.
The caller supplies the actual rendered fields, a fixed 5/17 policy identity and
one exclusive observation cutoff. A recorded hand-off never counts as closure.
Do not interpret this as observed traffic, proof of delivery or a release check.

Only seven-day-mature openings contribute. All eligible durations need complete
follow-up through 3D. This exercise deliberately uses no outcomes beyond seven
days, so longer observations remain unresolved even after a known early exit.
Frequency reliability concerns the observed wording at each displayed deadline.
An absent supported decision could have been either type of answer. Let it
widen both checks. The coarse ranges represent disclosure and missingness
uncertainty only, with no claim about sampling error.

Use a single cohort. A caller simulating multiple batches must supply all prior
in-memory keys to reject overlap. This pure function has no cross-run ledger and
cannot verify an omitted opportunity, a falsely asserted provenance or a policy
change under the same identifier. It is unsuitable for recurring publication.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from datetime import datetime
from numbers import Real
from typing import NamedTuple

import numpy as np
import pandas as pd

from b311.serving import display

POLICY_ID = "invented-filing-v1"
COLUMNS = ("match_key", "opened_at", "outcome_as_of", "policy_id", "initially_supported", "mode",
           "duration_unit", "duration_count", "within_days", "words", "outcome", "closed_days", "y1", "y3", "y7")
CHECKS = ("within_factor_two", "late_after_three_times", "by_stated", "under_hour")
FIELDS = ("scope", "coverage_all", "coverage_initial", *CHECKS, "frequency")
WITHHELD = "withheld"
UNRESOLVED = "unresolved"
MINIMUM = 11
EVIDENCE = 200
DAY = 86_400_000_000_000
WORDS = {display.share_words(i / 10)[0]: i for i in range(11)}


class _Opportunity(NamedTuple):
    supported: bool
    mode: str
    duration: int | None       # displayed hours, zero denotes strictly under an hour
    deadline: int | None
    phrase: int | None
    closed: float | None       # elapsed days, beyond 7 is a miss, None is unknown


def _require(ok):
    if not ok:
        raise ValueError("Unusable invented opportunity")


def _stamp(value):
    _require(isinstance(value, datetime) or (isinstance(value, str) and re.fullmatch(
        r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:\.\d{1,9})?(?:Z|\+00:00)", value, re.ASCII)))
    t = pd.Timestamp(value)
    _require(not pd.isna(t) and t.tzinfo is not None and t.utcoffset().total_seconds() == 0)
    return t.value


def _number(value):
    _require(isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and math.isfinite(value))
    _require(value == float(value))
    return float(value)


def _key(value):
    _require(isinstance(value, str) and re.fullmatch(r"invented-[a-zA-Z0-9_-]{1,96}", value))
    return value


def _opportunities(frame, cutoff, prior):
    _require(isinstance(frame, pd.DataFrame) and frame.columns.is_unique and set(frame.columns) == set(COLUMNS))
    _require(not isinstance(prior, (str, bytes)))
    seen = {_key(key) for key in prior}
    for row in frame.loc[:, list(COLUMNS)].itertuples(index=False):
        key = _key(row.match_key)
        _require(key not in seen and row.policy_id == POLICY_ID and _stamp(row.outcome_as_of) == cutoff)
        seen.add(key)
        observed = cutoff - _stamp(row.opened_at)
        _require(observed > 0 and isinstance(row.initially_supported, (bool, np.bool_)))
        _require(row.mode in {"duration", "frequency", "no_number", "unknown"})
        _require(row.initially_supported or row.mode in {"no_number", "unknown"})
        duration = deadline = phrase = None
        if row.mode == "duration":
            count = _number(row.duration_count)
            unit = row.duration_unit
            _require(count.is_integer() and unit in {"hour", "day", "week"})
            duration = int(count) * {"hour": 1, "day": 24, "week": 168}[unit]
            # A duration depending on the pending 30-day point must fall back.
            _require(0 <= duration <= 14 * 24)
            shown = display.shown_duration(duration / 24)
            _require((shown.unit, shown.count) == (unit, count))
        else:
            _require(pd.isna(row.duration_unit) and pd.isna(row.duration_count))
        if row.mode == "frequency":
            days = _number(row.within_days)
            _require(days in (1, 3, 7) and row.words in WORDS)
            deadline, phrase = int(days), WORDS[row.words]
            _require(deadline == 7 or phrase >= 7)
        else:
            _require(pd.isna(row.within_days) and pd.isna(row.words))

        _require(row.outcome in {"closed", "open", "handoff", "unknown"})
        closed = None if row.outcome == "unknown" else 8.0
        if not pd.isna(row.closed_days):
            # Keep elapsed days in their supplied precision. Rounding to ns
            # could move an adjacent float onto a decision boundary.
            elapsed = _number(row.closed_days)
            _require(row.outcome == "closed" and 0 <= elapsed < observed / DAY)
            closed = elapsed if elapsed <= 7 else 8.0
        elif row.outcome == "closed" and observed <= 7 * DAY:
            # An immature row may omit all labels. On a mature one the
            # elapsed time may be absent only for three known misses.
            closed = None
        for day, label in zip((1, 3, 7), (row.y1, row.y3, row.y7)):
            if observed <= day * DAY or closed is None:
                _require(pd.isna(label))
            elif observed > 7 * DAY or not pd.isna(label):
                _require(_number(label) == int(closed <= day))
        if observed > 7 * DAY:
            yield _Opportunity(bool(row.initially_supported), row.mode, duration, deadline, phrase, closed)


def _safe(sizes):
    return all(n == 0 or n >= MINIMUM for n in sizes)


def _bounds(yes, no, unresolved, step):
    """A D2-style outer range with a fixed additional privacy margin on both sides."""
    if min(yes, no) < MINIMUM or yes + no < EVIDENCE:
        return None
    # Unknowns can all be misses or all hits. Widen even at exact grid ties.
    total = yes + no + unresolved
    lo = (100 * (yes - MINIMUM) - 1) // (step * total) * step
    hi = (100 * (yes + unresolved + MINIMUM) // (step * total) + 1) * step
    return max(0, lo), min(100, hi)


def _coverage(rows):
    yes = sum(r.mode in {"frequency", "duration"} for r in rows)
    no = sum(r.mode == "no_number" for r in rows)
    return yes, no, len(rows) - yes - no


def _coverage_band(counts):
    band = _bounds(*counts, 10) if _safe(counts) else None
    return f"{band[0]} to {band[1]} percent" if band else WITHHELD


def _split(rows, test):
    if len(rows) < MINIMUM:
        return None
    yes, no = [], []
    for r in rows:
        (yes if test(r) else no).append(r)
    return (yes, no) if _safe((len(yes), len(no))) else None


def _duration_events(r):
    hours = max(1, r.duration)
    if r.closed is None or 3 * hours > 7 * 24:
        return None
    return (hours / 2 / 24 < r.closed <= 2 * hours / 24, r.closed > 3 * hours / 24, r.closed <= hours / 24,
            r.closed < 1 / 24 if r.duration == 0 else None)


def _duration_checks(rows, absent):
    """Split in the D2 order. Never refine a parent after an unsafe split."""
    counts = {name: [0, 0, absent] for name in CHECKS}

    def refine(block, level):
        if not block or level == len(CHECKS):
            return
        if level == 0:
            split = _split(block, lambda r: _duration_events(r) is not None)
            if split is None:
                split = ([], block)
            block, unknown = split
            for values in counts.values():
                values[2] += len(unknown)
            if not block:
                return
        if CHECKS[level] == "under_hour":
            under = _split(block, lambda r: r.duration == 0)
            if under is None:
                counts["under_hour"][2] += len(block)
                return
            block = under[0]
        split = _split(block, lambda r: _duration_events(r)[level])
        if split is None:
            for name in CHECKS[level:]:
                counts[name][2] += len(block)
            return
        for side, child in enumerate(split):
            counts[CHECKS[level]][side] += len(child)
            refine(child, level + 1)

    refine(rows, 0)
    result = {}
    for name, answers in counts.items():
        band = _bounds(*answers, 2)
        if not band:
            result[name] = WITHHELD
            continue
        lo, hi = band
        if name == "within_factor_two":
            result[name] = "within_reference" if lo >= 50 else "below_reference" if hi < 50 else UNRESOLVED
        elif name == "late_after_three_times":
            result[name] = "within_reference" if hi <= 20 else "optimistic" if lo > 20 else UNRESOLVED
        else:
            result[name] = ("within_reference" if lo >= 40 and hi <= 60 else "optimistic" if hi < 40
                            else "conservative" if lo > 60 else UNRESOLVED)
    return result


def _frequency(rows, absent):
    """Check every distinct deadline and phrase against its own uncapped empirical rate."""
    groups = defaultdict(list)
    for r in rows:
        groups[r.deadline, r.phrase].append(r)
    if not groups or not _safe(map(len, groups.values())):
        return WITHHELD
    # Missing decisions could belong to a new group or to any existing
    # group. Each directional claim must survive its own worst case.
    flags = {UNRESOLVED} if absent else set()
    checked = False
    for (day, phrase), group in groups.items():
        known = _split(group, lambda r: r.closed is not None)
        if known is None:
            flags.add(UNRESOLVED)
            continue
        observed, unknown = known
        answered = _split(observed, lambda r: r.closed <= day)
        band = _bounds(len(answered[0]), len(answered[1]), len(unknown) + absent, 2) if answered else None
        if not band:
            flags.add(UNRESOLVED)
            continue
        checked = True
        lo, hi = (WORDS[display.share_words(n / 100)[0]] for n in band)
        flags.add("within_words" if lo == hi == phrase else "optimistic" if hi < phrase
                  else "conservative" if lo > phrase else UNRESOLVED)
    if not checked:
        return WITHHELD
    if {"optimistic", "conservative"} <= flags:
        return "both_directions"
    if "optimistic" in flags:
        return "some_optimistic"
    if "conservative" in flags:
        return "some_conservative"
    return UNRESOLVED if UNRESOLVED in flags else "within_words"


def measure_filing(frame: pd.DataFrame, *, outcome_as_of, policy_id: str, invented: bool = False,
                   prior_match_keys=()) -> dict[str, str]:
    """Return fixed, coarse strings only. Invalid, overlapping or unmarked inputs yield no measurements."""
    withheld = dict.fromkeys(FIELDS, WITHHELD)
    if invented is not True or not isinstance(policy_id, str) or policy_id != POLICY_ID:
        return withheld
    try:
        _require(display.SHARE_DAYS == (1, 3, 7) and display.SHARE_FROM == .65)
        rows = list(_opportunities(frame, _stamp(outcome_as_of), prior_match_keys))
        if len(rows) < EVIDENCE:
            return withheld
        result = dict(withheld, scope="invented_only")
        total = _coverage(rows)
        result["coverage_all"] = _coverage_band(total)
        split = _split(rows, lambda r: r.supported)
        if split is None or not _safe(total):
            return result
        supported, other = split
        initial = _coverage(supported)
        if not _safe(initial) or not _safe(_coverage(other)):
            return result
        result["coverage_initial"] = _coverage_band(initial)
        answered = [r for r in supported if r.mode in {"duration", "frequency"}]
        modes = _split(answered, lambda r: r.mode == "duration")
        if modes is not None:
            result.update(_duration_checks(modes[0], initial[2]))
            result["frequency"] = _frequency(modes[1], initial[2])
        return result
    except (AttributeError, IndexError, KeyError, OverflowError, TypeError, ValueError):
        return withheld
