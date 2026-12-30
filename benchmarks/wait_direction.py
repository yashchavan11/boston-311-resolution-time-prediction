"""Research question for already-open reports that receive no weekly number.

Classify only the direction of the earlier, same-service seven-day frequency.
A low direction includes transfers. It does not mean cases all stayed open.
This module is offline and cannot alter a resident answer.
"""
from __future__ import annotations

import numpy as np

from benchmarks import late_support, paired_time
from benchmarks.landmark_history import HOUR, DAY, check


def direction(history, survivors, eligible, displayed):
    """Return -1 for a nonclosure majority, +1 for closure and 0 to abstain."""
    check(eligible.ndim == 1 and eligible.dtype == displayed.dtype == bool)
    check(survivors.dtype.kind in "iu" and np.all(survivors >= 0))
    check(all(v.shape == eligible.shape for v in
              (survivors, displayed, history.lower, history.upper, history.admissible)))
    check(history.admissible.dtype == bool)
    check(np.all((0 <= history.lower) & (history.lower <= history.upper) & (history.upper <= 1)))
    usable = eligible & ~displayed & (survivors >= 100) & history.admissible
    low = usable & (history.upper < .40)
    high = usable & (history.lower > .60)
    return high.astype(np.int8) - low.astype(np.int8)


def history_at(opened, stopped, closed, service, queries, cutoff, age):
    """Count whole-band survivors again to apply the higher absolute minimum."""
    history = late_support.estimate(opened, stopped, closed, service, queries, cutoff, age)
    upper = np.minimum(age // HOUR + 1, 720) * HOUR
    n = np.zeros(len(queries), np.int64)
    for kind in np.unique(queries):
        sel = service == kind
        start = opened[sel]
        waited = stopped[sel] - start
        ix = np.flatnonzero(queries == kind)
        groups = ix[np.argsort(upper[ix], kind="stable")]
        for ask in np.split(groups, 1 + np.flatnonzero(np.diff(upper[groups]))):
            end = upper[ask[0]]
            last = cutoff[ask] - end - 7 * DAY
            n[ask] = np.searchsorted(start[waited > end], last, side="left")
    return history, n


def constant(clock, eligible, closed):
    """Choose a single direction from the earlier, fully mature at-risk cohort."""
    clock.validate()
    check(eligible.shape == closed.shape == clock.fold.shape and eligible.dtype == bool)
    check(np.isin(closed, (0, 1)).all())
    result = np.zeros(len(closed), np.int8)
    for i in range(len(clock.publications)):
        past, now = clock.split(i)
        prior = past[eligible[past]]
        if len(prior) >= 100:
            result[now] = 1 if np.mean(closed[prior]) > .5 else -1
    return result


def evidence(correct, weeks):
    """Require a stable majority across the original 15 weeks and eight windows.

    Callers must check support and disclosure independently. A failure or
    insufficient evidence cannot authorize any wording for a resident.
    """
    check(correct.shape == weeks.shape and correct.ndim == 1 and correct.dtype == bool)
    check(weeks.dtype.kind in "iu")
    if len(correct) < 500 or not np.array_equal(np.unique(weeks), np.arange(15)):
        return False
    for group, repeats in zip((weeks, weeks // 2), paired_time.draws()):
        n = np.bincount(group)
        hits = np.bincount(group, weights=correct.astype(float))
        sample = (repeats @ hits) / (repeats @ n)
        if np.quantile(sample, .025 / 4) <= .60:
            return False
    # Here hits and n are totals in each chronological window.
    return bool(np.all((hits.sum() - hits) / (n.sum() - n) > .60))
