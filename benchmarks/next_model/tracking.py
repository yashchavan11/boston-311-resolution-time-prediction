"""Counting curves replayed over years of history, quickly.

Why this exists
---------------
The reference model counts, for each service and each time interval, how
many cases were still open at the start of the interval and how many of
them closed in it. It recounts at every daily publication. Asking "what
would this model have said on each of 2,000 mornings, and how would a
variant that trusts recent cases more have compared?" by refitting it
2,000 times on millions of legacy cases would take days.

The counts do not need refitting. A case tells us something about an
interval at one known moment: when it closes in the interval, or when it
reaches the end of the interval still open. So each case and interval is
one *record* with the moment it became known. The counts at any morning
are sums over the records known by then, and with the records sorted by
that moment a sum is one lookup in a running total.

Trusting recent cases more
--------------------------
With a half-life of H days a case counts for 1 when it is opened, one half
H days later, one quarter after 2H days. That weight is
0.5 ** ((morning - opened) / H) = 0.5 ** (morning / H) * 2 ** (opened / H),
a factor that depends only on the morning times a factor that depends only
on the case. So the weighted sums are running totals of 2 ** (opened / H),
scaled once per morning. Nothing is approximated.

Exact moments
-------------
Cutoffs follow the project's rule (b311.asof): a closure is known at a
morning only if it was recorded strictly before it, and a case that
reaches the end of an interval exactly at the morning has got through that
interval. The City records closures to the second, and the daily cutoff is
08:30:00, so a closure exactly at a cutoff does happen (twice in the
development data). Moments are therefore kept as whole nanoseconds on the
UTC timeline and compared exactly. A first version kept them as fractions
of a day and counted those two closures a morning early.

A test checks the counts against the release code's own counting on the
as-of view, morning by morning, and counting_candidates.py checks the curves
against the forecasts stored for the two released counting models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from b311.asof import cutoff_to_utc
from b311.target import BIN_EDGES_DAYS, CLOSED, COMPETING, STILL_OPEN, cumulative_incidence

N_BINS = len(BIN_EDGES_DAYS)
DAY_NS = 86_400_000_000_000
EDGES_NS = np.array([int(round(e * 24)) * 3_600_000_000_000 for e in BIN_EDGES_DAYS], dtype="int64")     # every interval end is a whole number of hours
assert np.allclose(EDGES_NS / DAY_NS, BIN_EDGES_DAYS)
STARTS_NS = np.concatenate([[0], EDGES_NS[:-1]]).astype("int64")


def utc_ns(moments) -> np.ndarray:
    """Timezone-aware moments as whole nanoseconds on the UTC timeline (missing moments become the smallest integer)."""
    stamps = pd.DatetimeIndex(pd.to_datetime(pd.Series(moments), utc=True))
    return stamps.as_unit("ns").asi8.copy()


def cutoffs_ns(mornings) -> np.ndarray:
    """Boston wall-clock cutoffs as whole nanoseconds on the UTC timeline, by the same rule the data use."""
    return np.array([cutoff_to_utc(m).as_unit("ns").value for m in mornings], dtype="int64")


def wall_days(moments, origin: pd.Timestamp) -> np.ndarray:
    """Boston wall-clock moments as days from an origin. Used only for the age of a case when recent cases are weighted more."""
    stamps = pd.DatetimeIndex(pd.to_datetime(pd.Series(moments)))
    return np.asarray((stamps - pd.Timestamp(origin)) / pd.Timedelta(days=1), dtype="float64")


@dataclass
class Counts:
    """Weighted counts at each morning, group and interval: cases at risk, closures and hand-offs."""

    at_risk: np.ndarray       # shape (mornings, groups, intervals)
    closed: np.ndarray
    competing: np.ndarray


class CountingReplay:
    """Interval counts of a set of cases as they stood at any past morning.

    ``opened_ns``    when each case was opened (UTC, nanoseconds)
    ``time_days``    how long it was watched: open to closure if it ended, otherwise open to the end of observation
    ``state``        ``CLOSED``, ``COMPETING`` or ``STILL_OPEN``: how observation ended
    ``group``        integer code of the case's group (a service, or a service and a time slot)
    ``ended_ns``     for a case that ended, the exact moment of its closure (UTC, nanoseconds). Without it the moment is
                     rebuilt from ``time_days``, which is exact to about a tenth of a millisecond.
    ``weight_days``  the opening time used for a case's age when recent cases are weighted more, in days from any origin.
                     The release code measures age on the Boston wall clock (b311.experiments.decay_weights).
                     Defaults to the UTC opening time in days.

    ``time_days`` and ``state`` describe the whole record, as known at the
    end of the data. The replay hides whatever was not yet known at a morning.
    """

    def __init__(self, opened_ns: np.ndarray, time_days: np.ndarray, state: np.ndarray, group: np.ndarray, n_groups: Optional[int] = None,
                 ended_ns: Optional[np.ndarray] = None, weight_days: Optional[np.ndarray] = None):
        opened = np.asarray(opened_ns, dtype="int64"); state = np.asarray(state); group = np.asarray(group, dtype="int64")
        ended = state != STILL_OPEN
        end = opened + np.rint(np.asarray(time_days, dtype="float64") * DAY_NS).astype("int64")
        if ended_ns is not None:
            # A closure recorded before the opening (a faulty record) has lasted zero time, and is known once the case exists.
            end = np.where(ended, np.maximum(np.asarray(ended_ns, dtype="int64"), opened), end)
        time = end - opened
        aged_from = opened / DAY_NS if weight_days is None else np.asarray(weight_days, dtype="float64")
        self.n_groups = int(n_groups if n_groups is not None else (group.max() + 1 if len(group) else 0))
        self._survived: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}     # (group, interval) -> (known_at sorted, age origin in that order)
        self._ended: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray]] = {}   # (group, interval, kind) -> the same
        for j in range(N_BINS):
            entered = (time > STARTS_NS[j]) if j > 0 else np.ones(len(time), dtype=bool)
            ended_here = entered & ended & (time <= EDGES_NS[j])
            survived = entered & ((ended & (time > EDGES_NS[j])) | (~ended & (time >= EDGES_NS[j])))
            self._store(self._survived, group[survived], j, None, opened[survived] + EDGES_NS[j], aged_from[survived])
            for kind in (CLOSED, COMPETING):
                here = ended_here & (state == kind)
                self._store(self._ended, group[here], j, kind, end[here], aged_from[here])

    def _store(self, target, groups, j, kind, known_at, aged_from) -> None:
        if len(groups) == 0:
            return
        order = np.lexsort((known_at, groups))
        groups, known_at, aged_from = groups[order], known_at[order], aged_from[order]
        bounds = np.flatnonzero(np.diff(groups)) + 1
        for g, a, b in zip(groups[np.concatenate([[0], bounds])], np.concatenate([[0], bounds]), np.concatenate([bounds, [len(groups)]])):
            key = (int(g), j) if kind is None else (int(g), j, int(kind))
            target[key] = (known_at[a:b], aged_from[a:b])

    @staticmethod
    def _total(known_at: np.ndarray, aged_from: np.ndarray, mornings: np.ndarray, aged_to: np.ndarray, half_life: Optional[float], origin: float, strict: bool) -> np.ndarray:
        """Weighted number of records known at each morning."""
        position = np.searchsorted(known_at, mornings, side="left" if strict else "right")
        if half_life is None:
            return position.astype("float64")
        running = np.concatenate([[0.0], np.cumsum(np.power(2.0, (aged_from - origin) / half_life))])
        return running[position] * np.power(0.5, (aged_to - origin) / half_life)

    def counts(self, mornings_ns: np.ndarray, half_life: Optional[float] = None, weight_mornings: Optional[np.ndarray] = None) -> Counts:
        """Counts at each morning. ``half_life`` in days, or None for every case counting the same.

        ``mornings_ns`` are cutoffs on the UTC timeline in nanoseconds. ``weight_mornings`` are the same mornings on the timeline of
        ``weight_days`` (defaults to the UTC mornings in days).
        """
        mornings = np.asarray(mornings_ns, dtype="int64")
        aged_to = mornings / DAY_NS if weight_mornings is None else np.asarray(weight_mornings, dtype="float64")
        origin = float(aged_to.max()) if len(aged_to) else 0.0            # weights are measured back from the latest morning, so they never overflow
        shape = (len(mornings), self.n_groups, N_BINS)
        survived = np.zeros(shape); closed = np.zeros(shape); competing = np.zeros(shape)
        for (g, j), (known_at, aged_from) in self._survived.items():
            survived[:, g, j] = self._total(known_at, aged_from, mornings, aged_to, half_life, origin, strict=False)
        for (g, j, kind), (known_at, aged_from) in self._ended.items():
            (closed if kind == CLOSED else competing)[:, g, j] = self._total(known_at, aged_from, mornings, aged_to, half_life, origin, strict=True)
        return Counts(survived + closed + competing, closed, competing)


# ---------------------------------------------------------------------------
# From counts to closing curves
# ---------------------------------------------------------------------------

def overall_chances(counts: Counts) -> Tuple[np.ndarray, np.ndarray]:
    """Per-interval chances of closing and of leaving, all groups together (shape: mornings, intervals)."""
    risk = counts.at_risk.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        closed = np.where(risk > 0, counts.closed.sum(axis=1) / np.maximum(risk, 1e-12), 0.0)
        competing = np.where(risk > 0, counts.competing.sum(axis=1) / np.maximum(risk, 1e-12), 0.0)
    return closed, competing


def group_chances(counts: Counts, prior_cases: float = 20.0, toward: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Per-interval chances for each group, pulled toward a starting point as if ``prior_cases`` cases of it had been added.

    With no starting point given, every group is pulled toward the
    all-groups chances, which is what the reference model does
    (b311.models.EmpiricalCurve). ``toward`` may instead give each group
    its own starting point, shape (mornings, groups, intervals): that is
    how a curve counted on recent cases is pulled toward the same
    service's curve counted on all of its history.
    """
    if toward is None:
        closed0, competing0 = overall_chances(counts)
        closed0, competing0 = closed0[:, None, :], competing0[:, None, :]
    else:
        closed0, competing0 = toward
    closed = (counts.closed + prior_cases * closed0) / (counts.at_risk + prior_cases)
    competing = (counts.competing + prior_cases * competing0) / (counts.at_risk + prior_cases)
    return closed, competing


def scaled_start(counts: Counts, prior_events: float = 5.0, ceiling: float = 0.98,
                 base: Optional[Tuple[np.ndarray, np.ndarray]] = None, blocks: Optional[Sequence[np.ndarray]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """A starting point for each group: the all-groups chances, scaled to the group's own speed.

    The reference model pulls a small service toward the all-services
    curve as it is. A new service that is five times slower than average
    is then forecast as average wherever it has no cases of its own yet,
    which is every interval longer than the service is old.

    Here the all-services chances are first multiplied by one number per
    group: closures the group has had, divided by the closures it would
    have had at the all-services chances given how many of its cases
    reached each interval. A group that closes half as often as average
    where it can be compared is assumed to close half as often where it
    cannot. ``prior_events`` closures at exactly the average rate are
    added on both sides, so that a group with a handful of cases stays
    near 1. Hand-offs are scaled the same way, with their own number.

    ``base`` replaces the all-groups chances by any other curve to scale:
    a pair (closing chances, hand-off chances) of shape (mornings,
    intervals), the same for every group, or (mornings, groups,
    intervals), one per group. That is how a service can start from the
    curve of the team that handles it, scaled to its own speed.

    ``blocks`` splits the intervals into stretches that each get a speed
    of their own: a list of yes/no masks over the intervals, every
    interval in exactly one. With one speed for all intervals, what a
    service did in its first days is assumed of the cases still open weeks
    later. little_history_legacy.py measures how far that holds: in the
    legacy system a type's first-day speed says almost nothing about its
    speed after a week, and in the new system it points the other way.
    Two blocks (up to three days, and later) keep the two apart, and a
    service with no cases in the later block yet starts that block from
    the unscaled curve.

    Returns (closing chances, hand-off chances), shape (mornings, groups, intervals), to pass as ``toward`` to ``group_chances``.
    """
    closed0, competing0 = overall_chances(counts) if base is None else base
    blocks = [np.ones(N_BINS, dtype=bool)] if blocks is None else [np.asarray(block, dtype=bool) for block in blocks]
    if not (np.sum(blocks, axis=0) == 1).all():
        raise ValueError("every interval must be in exactly one block")
    parts = []
    for seen, chance in ((counts.closed, closed0), (counts.competing, competing0)):
        chance = chance[:, None, :] if chance.ndim == 2 else chance
        scaled = np.zeros(counts.at_risk.shape)
        for block in blocks:
            expected = (counts.at_risk[:, :, block] * chance[:, :, block]).sum(axis=2)
            speed = (seen[:, :, block].sum(axis=2) + prior_events) / (expected + prior_events)
            scaled[:, :, block] = speed[:, :, None] * chance[:, :, block]
        parts.append(scaled)
    total = parts[0] + parts[1]
    shrink = np.where(total > ceiling, ceiling / np.maximum(total, 1e-12), 1.0)          # a chance of closing plus a chance of leaving cannot exceed 1
    return parts[0] * shrink, parts[1] * shrink


def counts_at(opened_ns: np.ndarray, time_days: np.ndarray, state: np.ndarray, morning_ns: int, ended_ns: Optional[np.ndarray] = None) -> Counts:
    """Interval counts of one set of cases as they stood at one morning, counted directly.

    The slow and obvious way: hide what was not yet known at the morning,
    then count interval by interval. It is used where the set of visible
    cases changes from morning to morning (a service made to look younger
    than it is), which running totals cannot do, and as an independent
    check of ``CountingReplay``. Cases opened at or after the morning are
    ignored. Returns counts of shape (1, 1, intervals).
    """
    opened = np.asarray(opened_ns, dtype="int64"); state = np.asarray(state)
    ended = state != STILL_OPEN
    end = opened + np.rint(np.asarray(time_days, dtype="float64") * DAY_NS).astype("int64")
    if ended_ns is not None:
        end = np.where(ended, np.maximum(np.asarray(ended_ns, dtype="int64"), opened), end)
    exists = opened < morning_ns
    known_end = ended & (end < morning_ns)                                 # a closure is known only if it was recorded strictly before the morning
    watched = np.where(known_end, end, morning_ns) - opened               # how long the case had been watched, as known that morning
    watched, known_end, state = watched[exists][:, None], known_end[exists][:, None], state[exists][:, None]
    entered = np.concatenate([np.ones((len(watched), 1), dtype=bool), watched > STARTS_NS[None, 1:]], axis=1)
    ended_here = entered & known_end & (watched <= EDGES_NS[None, :])
    survived = entered & ((known_end & (watched > EDGES_NS[None, :])) | (~known_end & (watched >= EDGES_NS[None, :])))
    closed = (ended_here & (state == CLOSED)).sum(axis=0).astype("float64")
    competing = (ended_here & (state == COMPETING)).sum(axis=0).astype("float64")
    at_risk = survived.sum(axis=0).astype("float64") + closed + competing
    return Counts(at_risk[None, None, :], closed[None, None, :], competing[None, None, :])


def curves(closed: np.ndarray, competing: np.ndarray) -> np.ndarray:
    """Closing curves from per-interval chances, for any leading shape (..., intervals)."""
    flat = cumulative_incidence(closed.reshape(-1, N_BINS), competing.reshape(-1, N_BINS))
    return flat.reshape(closed.shape)
