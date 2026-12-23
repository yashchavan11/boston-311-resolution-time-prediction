"""Counting curves with any number of nested splits, replayed morning by morning.

The released counting curve is one closing curve per service and time
slot. A cell with few cases is pulled toward the curve of the service,
and a service with few cases toward the curve of all services. This
module does the same for any chain of splits (service, then kind of day,
then part of the day, then neighborhood, ...), so that a new piece of
information can be tried in the simplest possible model before anything
is trained on it.

"Pulled toward" has one meaning throughout, the release code's: a cell's
chance of closing in an interval is

    (closures in the cell + m x chance one level up) / (cases at risk in the cell + m)

where m is a number of imaginary cases. A cell with thousands of cases
keeps its own share. A cell with five behaves like its parent. This is
partial pooling: neither one curve for everybody nor a separate curve
for every small group.

Everything is counted as it stood on each morning, by the next-model
study's replay (benchmarks/next_model/tracking.py), which was checked
there against the release code and the stored forecasts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from b311.experiments import Prepared, make_folds
from b311.features import _HOLIDAYS, daily_cutoffs, information_cutoff
from b311.models import TIME_SLOTS, time_slot
from b311.target import BIN_EDGES_DAYS, CLOSED
from benchmarks.next_model.tracking import N_BINS, CountingReplay, Counts, curves, cutoffs_ns, group_chances, utc_ns

SERVICE_PRIOR = 20.0          # the release setting: a service is pulled toward all services as if 20 cases were added
CELL_PRIOR = 50.0             # the release setting for a split within a service
EDGES = list(BIN_EDGES_DAYS)


def codes_of(values) -> Tuple[np.ndarray, List[str]]:
    """Integer codes for a column of labels, and the labels in code order. Missing becomes 'unknown'."""
    series = pd.Series(values).astype("object")
    series = series.where(series.notna(), "unknown")
    names = sorted(pd.unique(series))
    lookup = {name: i for i, name in enumerate(names)}
    return series.map(lookup).to_numpy(dtype="int64"), names


@dataclass
class Level:
    """One split below the service: an integer code per case and how many values it takes."""

    name: str
    code: np.ndarray
    size: int
    prior: float = CELL_PRIOR


class Replay:
    """The development table set up once, so that many splits can be replayed on it."""

    def __init__(self, prep: Prepared, rows: np.ndarray, mornings: Optional[pd.DatetimeIndex] = None, forecast_at: Optional[pd.Series] = None):
        """``forecast_at`` gives the Boston wall-clock moment each forecast is made, one per row. It defaults to the
        moment the request was filed. A later moment is a forecast for a request that is already open: the curve is
        then counted from what the City had published by that later moment."""
        self.prep = prep
        self.rows = np.asarray(rows)
        cases = prep.cases
        opened = cases["opened_at"]
        if mornings is None:
            folds = make_folds()
            mornings = daily_cutoffs(folds[0].train_cutoff, folds[-1].test_end)
        self.mornings = pd.DatetimeIndex(mornings)
        self.mornings_ns = cutoffs_ns(self.mornings)
        moments = opened.iloc[self.rows] if forecast_at is None else pd.Series(pd.to_datetime(forecast_at)).reset_index(drop=True)
        self.morning_of = pd.Index(self.mornings).get_indexer(information_cutoff(moments))
        if (self.morning_of < 0).any():
            raise ValueError("a request's information cutoff is not among the mornings replayed")
        self.service_code, self.services = codes_of(cases["service_raw"])
        self.n_services = len(self.services)
        self.opened_ns = utc_ns(cases["opened_at_utc"])
        self.ended_ns = utc_ns(cases["closed_at_utc"])
        self.time_days = prep.outcomes["time_days"].to_numpy()
        self.state = prep.outcomes["state"].to_numpy()

    # -- standard levels ---------------------------------------------------------------
    def slot_level(self) -> Level:
        code = pd.Series(time_slot(self.prep.features)).map({name: i for i, name in enumerate(TIME_SLOTS)}).to_numpy(dtype="int64")
        return Level("time slot", code, len(TIME_SLOTS))

    def column_level(self, name: str, values) -> Level:
        code, names = codes_of(values)
        return Level(name, code, len(names))

    def day_kind_level(self) -> Level:
        """Four kinds of day: Monday to Thursday, Friday or the eve of a public holiday, Saturday, Sunday or a public holiday.

        The eve of a holiday is treated like a Friday because what is not handled that day waits through a day off, as on a Friday.
        """
        opened = pd.to_datetime(self.prep.cases["opened_at"])
        day = opened.dt.dayofweek.to_numpy()
        dates = opened.dt.normalize()
        holidays = set(_HOLIDAYS.holidays(start=dates.min() - pd.Timedelta(days=2), end=dates.max() + pd.Timedelta(days=2)))
        holiday = dates.isin(holidays).to_numpy()
        eve = (dates + pd.Timedelta(days=1)).isin(holidays).to_numpy() & (day <= 4)
        code = np.where((day == 6) | holiday, 3, np.where(day == 5, 2, np.where((day == 4) | eve, 1, 0)))
        return Level("kind of day", code.astype("int64"), 4)

    def part_of_day_level(self, edges: Sequence[int] = (6, 9, 12, 15, 18)) -> Level:
        """Parts of the day by the hour of filing: before 6, 6 to 9, 9 to 12, 12 to 15, 15 to 18, 18 and later."""
        hour = pd.to_datetime(self.prep.cases["opened_at"]).dt.hour.to_numpy()
        return Level("part of day", np.digitize(hour, list(edges)).astype("int64"), len(edges) + 1)

    # -- the replay --------------------------------------------------------------------
    def nested(self, levels: Sequence[Level], service_prior: float = SERVICE_PRIOR, half_life: Optional[float] = None,
               return_all_levels: bool = False, recent_half_life: Optional[float] = None, recent_strength: float = 200.0,
               mornings_per_pass: int = 16, with_exits: bool = False):
        """Closing curves for ``rows`` from a chain of nested splits below the service.

        Returns an array (requests, intervals). With ``return_all_levels`` it returns one such array per
        depth: the service alone, the service and the first split, and so on.

        ``recent_half_life`` adds a second scale at the finest level: the cell's cases are counted again with a
        weight that halves every that many days, and that recent curve is pulled toward the all-history curve of
        the same cell as if ``recent_strength`` cases of it had been added. A cell that is changing follows its
        last weeks. A cell with little recent traffic stays where its history puts it.

        ``with_exits`` returns a pair: the closing curve, and the curve of leaving by a hand-off (the chance of having
        been transferred, marked duplicate or otherwise ended without the event by each time). One minus both is the
        chance of still being open, which a forecast for an already-open request divides by.
        """
        sizes = [int(level.size) for level in levels]
        cell = np.zeros(len(self.service_code), dtype="int64")
        for level in levels:
            cell = cell * int(level.size) + np.asarray(level.code, dtype="int64")
        per_service = int(np.prod(sizes)) if sizes else 1
        engine = CountingReplay(self.opened_ns, self.time_days, self.state, self.service_code * per_service + cell,
                                n_groups=self.n_services * per_service, ended_ns=self.ended_ns)

        def pooled(counts: Counts, keep: int) -> Counts:
            """Add up cells so that only the first ``keep`` levels remain."""
            groups = self.n_services * (int(np.prod(sizes[:keep])) if keep else 1)
            inner = int(np.prod(sizes[keep:])) if keep < len(sizes) else 1
            fold = lambda a: a.reshape(a.shape[0], groups, inner, N_BINS).sum(axis=2)
            return Counts(fold(counts.at_risk), fold(counts.closed), fold(counts.competing))

        # The code of each request's cell at every depth: the service, the service and the first split, and so on.
        codes = [self.service_code.copy()]
        for level in levels:
            codes.append(codes[-1] * int(level.size) + np.asarray(level.code, dtype="int64"))
        depths = len(levels) + 1
        out = [np.full((len(self.rows), N_BINS), np.nan) for _ in range(depths if return_all_levels else 1)]
        exits = np.full((len(self.rows), N_BINS), np.nan) if with_exits else None
        # Mornings are replayed a few at a time: the counts of a fine split for every morning at once would not fit in memory.
        step = max(1, int(mornings_per_pass))
        for first in range(0, len(self.mornings_ns), step):
            here = np.flatnonzero((self.morning_of >= first) & (self.morning_of < first + step))
            if len(here) == 0:
                continue
            mornings = self.mornings_ns[first:first + step]
            local = self.morning_of[here] - first
            finest = engine.counts(mornings, half_life)
            chances = group_chances(pooled(finest, 0), service_prior)
            if return_all_levels:
                out[0][here] = curves(*chances)[local, codes[0][self.rows[here]]]
            for depth, level in enumerate(levels, start=1):
                counts = finest if depth == len(levels) else pooled(finest, depth)
                toward = tuple(np.repeat(part, int(level.size), axis=1) for part in chances)
                chances = group_chances(counts, level.prior, toward=toward)
                if return_all_levels:
                    out[depth][here] = curves(*chances)[local, codes[depth][self.rows[here]]]
            if return_all_levels:
                continue
            if recent_half_life is not None:
                # Two scales: the cell's cases weighted toward the last weeks, pulled toward the same cell's curve counted on all of its history.
                recent = engine.counts(mornings, recent_half_life)
                chances = group_chances(recent, recent_strength, toward=chances)
            # Only the cells that a request of this pass sits in are turned into curves.
            cells = codes[-1][self.rows[here]]
            picked = tuple(part[local, cells] for part in chances)
            out[0][here] = curves(*picked)
            if with_exits:
                exits[here] = curves(picked[1], picked[0])                    # the same sum with the two kinds of ending swapped
        if with_exits:
            return out[0], exits
        return out if return_all_levels else out[0]


    def cell_table(self, levels: Sequence[Level], morning: pd.Timestamp, service_prior: float = SERVICE_PRIOR,
                   recent_half_life: Optional[float] = None, recent_strength: float = 200.0) -> Tuple[np.ndarray, np.ndarray]:
        """The closing curve of every cell as it stood on one morning, and how many cases each cell had seen.

        Returns (curves, cases): curves has shape (services, *sizes of the levels, intervals), cases the same
        without the last axis: the cases of the cell whose first hour was over by that morning. This is what a
        service would hold in memory to answer a request: one row per answer a resident can give. Counted
        exactly as ``nested`` counts for a request filed that day.
        """
        sizes = [int(level.size) for level in levels]
        cell = np.zeros(len(self.service_code), dtype="int64")
        for level in levels:
            cell = cell * int(level.size) + np.asarray(level.code, dtype="int64")
        per_service = int(np.prod(sizes)) if sizes else 1
        engine = CountingReplay(self.opened_ns, self.time_days, self.state, self.service_code * per_service + cell,
                                n_groups=self.n_services * per_service, ended_ns=self.ended_ns)
        at = cutoffs_ns([pd.Timestamp(morning)])
        finest = engine.counts(at, None)

        def pooled(counts: Counts, keep: int) -> Counts:
            groups = self.n_services * (int(np.prod(sizes[:keep])) if keep else 1)
            inner = int(np.prod(sizes[keep:])) if keep < len(sizes) else 1
            fold = lambda a: a.reshape(a.shape[0], groups, inner, N_BINS).sum(axis=2)
            return Counts(fold(counts.at_risk), fold(counts.closed), fold(counts.competing))

        chances = group_chances(pooled(finest, 0), service_prior)
        for depth, level in enumerate(levels, start=1):
            counts = finest if depth == len(levels) else pooled(finest, depth)
            chances = group_chances(counts, level.prior, toward=tuple(np.repeat(part, int(level.size), axis=1) for part in chances))
        if recent_half_life is not None:
            chances = group_chances(engine.counts(at, recent_half_life), recent_strength, toward=chances)
        shape = [self.n_services] + sizes
        return curves(*chances)[0].reshape(shape + [N_BINS]), finest.at_risk[0, :, 0].reshape(shape)


# ---------------------------------------------------------------------------
# Scoring a closing curve at any of its twenty points
# ---------------------------------------------------------------------------

def labels_at(prep: Prepared, rows: np.ndarray, horizon_days: float) -> np.ndarray:
    """1 if the request was closed within the horizon, 0 if not, and missing if it could not be watched that long.

    Whether a request counts depends on the calendar alone: it must have
    been opened at least ``horizon_days`` before the end of development.
    """
    outcomes = prep.outcomes.iloc[rows]
    time = outcomes["time_days"].to_numpy(); state = outcomes["state"].to_numpy(); follow = outcomes["follow_up_days"].to_numpy()
    label = np.where((state == CLOSED) & (time <= horizon_days), 1.0, 0.0)
    label[follow < horizon_days] = np.nan
    return label


def brier_at(cif: np.ndarray, prep: Prepared, rows: np.ndarray, horizon_days: float) -> np.ndarray:
    """Per-request squared gap at one point of the curve. Missing where the request is too young for it."""
    label = labels_at(prep, rows, horizon_days)
    return (cif[:, EDGES.index(float(horizon_days))] - label) ** 2


def primary_loss(cif: np.ndarray, prep: Prepared, rows: np.ndarray, horizons: Sequence[float] = (1, 3, 7)) -> np.ndarray:
    """The product's primary metric per request: the mean squared gap over the 1-, 3- and 7-day questions.

    Missing unless all three answers are known, which is how the product's experiments define it.
    """
    return np.mean([brier_at(cif, prep, rows, h) for h in horizons], axis=0)


def chance_given_still_open(closed_cif: np.ndarray, exit_cif: np.ndarray, age_days: float, until_days: float, floor: float = 0.02) -> np.ndarray:
    """The chance of being closed by ``until_days``, for a request known to be still open at ``age_days``.

    (closed by the later time minus closed by the age) divided by (still open at the age), where "still open" means
    neither closed nor handed off. With no hand-offs this is the textbook 1 - S(later) / S(age). Where the curve says
    that fewer than ``floor`` of requests are still open at that age, the ratio of two tiny numbers is not trusted
    and the result is missing: the caller falls back to a coarser curve.
    """
    a, b = EDGES.index(float(age_days)), EDGES.index(float(until_days))
    still_open = 1.0 - closed_cif[:, a] - exit_cif[:, a]
    with np.errstate(invalid="ignore", divide="ignore"):
        chance = (closed_cif[:, b] - closed_cif[:, a]) / still_open
    return np.where(still_open >= floor, np.clip(chance, 0.0, 1.0), np.nan)


def stack(stored: pd.DataFrame) -> np.ndarray:
    """The stored closing curves of one model as a (requests, intervals) array."""
    return np.vstack(stored["cif"].to_numpy()).astype("float64")
