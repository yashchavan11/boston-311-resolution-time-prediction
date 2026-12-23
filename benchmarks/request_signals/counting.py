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
from b311.features import daily_cutoffs, information_cutoff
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

    def __init__(self, prep: Prepared, rows: np.ndarray, mornings: Optional[pd.DatetimeIndex] = None):
        self.prep = prep
        self.rows = np.asarray(rows)
        cases = prep.cases
        opened = cases["opened_at"]
        if mornings is None:
            folds = make_folds()
            mornings = daily_cutoffs(folds[0].train_cutoff, folds[-1].test_end)
        self.mornings = pd.DatetimeIndex(mornings)
        self.mornings_ns = cutoffs_ns(self.mornings)
        self.morning_of = pd.Index(self.mornings).get_indexer(information_cutoff(opened.iloc[self.rows]))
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

    # -- the replay --------------------------------------------------------------------
    def nested(self, levels: Sequence[Level], service_prior: float = SERVICE_PRIOR, half_life: Optional[float] = None,
               return_all_levels: bool = False):
        """Closing curves for ``rows`` from a chain of nested splits below the service.

        Returns an array (requests, intervals). With ``return_all_levels`` it returns one such array per
        depth: the service alone, the service and the first split, and so on.
        """
        sizes = [int(level.size) for level in levels]
        cell = np.zeros(len(self.service_code), dtype="int64")
        for level in levels:
            cell = cell * int(level.size) + np.asarray(level.code, dtype="int64")
        per_service = int(np.prod(sizes)) if sizes else 1
        engine = CountingReplay(self.opened_ns, self.time_days, self.state, self.service_code * per_service + cell,
                                n_groups=self.n_services * per_service, ended_ns=self.ended_ns)
        finest = engine.counts(self.mornings_ns, half_life)

        def pooled(counts: Counts, keep: int) -> Counts:
            """Add up cells so that only the first ``keep`` levels remain."""
            groups = self.n_services * (int(np.prod(sizes[:keep])) if keep else 1)
            inner = int(np.prod(sizes[keep:])) if keep < len(sizes) else 1
            fold = lambda a: a.reshape(a.shape[0], groups, inner, N_BINS).sum(axis=2)
            return Counts(fold(counts.at_risk), fold(counts.closed), fold(counts.competing))

        chances = group_chances(pooled(finest, 0), service_prior)
        picked = []
        code_at_depth = self.service_code.copy()
        if return_all_levels:
            picked.append(curves(*chances)[self.morning_of, code_at_depth[self.rows]])
        for depth, level in enumerate(levels, start=1):
            counts = finest if depth == len(levels) else pooled(finest, depth)
            toward = tuple(np.repeat(part, int(level.size), axis=1) for part in chances)
            chances = group_chances(counts, level.prior, toward=toward)
            code_at_depth = code_at_depth * int(level.size) + np.asarray(level.code, dtype="int64")
            if return_all_levels:
                picked.append(curves(*chances)[self.morning_of, code_at_depth[self.rows]])
        if return_all_levels:
            return picked
        return curves(*chances)[self.morning_of, code_at_depth[self.rows]]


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


def stack(stored: pd.DataFrame) -> np.ndarray:
    """The stored closing curves of one model as a (requests, intervals) array."""
    return np.vstack(stored["cif"].to_numpy()).astype("float64")
