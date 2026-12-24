"""M1. Recount the same competing-risk curves under two eligibility rules.

Keep the bin, cause, hierarchy and smoothing fixed. Only change the first
morning at which a risk observation becomes eligible. Counts are cumulative
sums indexed by that morning, so no repeated fits or saved forecasts are needed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd

from b311.clock import local_to_utc
from b311.config import SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, SUPPORT_MONTH_OLD_CASES
from b311.experiments import make_folds
from b311.features import _HOLIDAYS, calendar_features, information_cutoff, support_status, support_table
from b311.models import time_slot
from b311.target import BIN_EDGES_DAYS, CLOSED, COMPETING, outcome_frame
from benchmarks.new_modeling.maturity_data import END, END_UTC, validate_development

DAY = 86_400_000_000_000
HOUR = DAY // 24
HOURS = (8, 24, 72, 168, 720)
EDGES = tuple(round(days * DAY) for days in BIN_EDGES_DAYS if days <= 30)
PRIMARY = (1, 2, 3)  # column positions for one, three and seven days
METHODS = ("service", "service_recent", "slot", "slot_neighborhood", "slot_neighborhood_recent",
           "day_kind_part_neighborhood")
MAIN = "service_recent"


class StudyError(RuntimeError):
    """A control or data invariant failed. No source values in diagnostics."""


def require(ok: bool, message: str) -> None:
    if not ok:
        raise StudyError(message)


def _ns(values) -> np.ndarray:
    return pd.DatetimeIndex(values).as_unit("ns").asi8.copy()


def _codes(labels) -> np.ndarray:
    return pd.factorize(labels, sort=True)[0].astype("int64")


def _child(parent: np.ndarray, level: np.ndarray) -> np.ndarray:
    # Assign an integer only to combinations present in the table. No outcome
    # enters this coding. A group with no observable history gets its parent.
    return _codes(parent * int(level.max() + 1) + level)


def _groups(cases: pd.DataFrame) -> dict[str, np.ndarray]:
    opened = cases["opened_at"]
    day = opened.dt.dayofweek.to_numpy()
    dates = opened.dt.normalize()
    holidays = _HOLIDAYS.holidays(start=dates.min() - pd.Timedelta(days=2), end=dates.max() + pd.Timedelta(days=2))
    holiday = dates.isin(holidays).to_numpy()
    eve = (dates + pd.Timedelta(days=1)).isin(holidays).to_numpy() & (day <= 4)
    # Same four kinds and six parts of day as the locked eight-hour comparator.
    kind = np.where((day == 6) | holiday, 3, np.where(day == 5, 2, np.where((day == 4) | eve, 1, 0)))
    part = np.digitize(opened.dt.hour.to_numpy(), [6, 9, 12, 15, 18])
    hood = _codes(cases["neighborhood"].astype("object").fillna("unknown"))
    service = _codes(cases["service_raw"].astype("object").fillna("unknown"))
    slot = _child(service, _codes(time_slot(calendar_features(opened))))
    by_day = _child(service, kind)
    by_part = _child(by_day, part)
    return {
        "service": service, "slot": slot, "slot_neighborhood": _child(slot, hood),
        "day_kind": by_day, "day_kind_part": by_part, "day_kind_part_neighborhood": _child(by_part, hood),
    }


@dataclass(frozen=True)
class Schedule:
    mornings: np.ndarray     # distinct exclusive publication cutoffs on the UTC timeline
    index: np.ndarray        # one cutoff position per scored opening


@dataclass(frozen=True)
class Study:
    opened: np.ndarray       # UTC nanoseconds over all development history
    stopped: np.ndarray      # UTC exit time, or development end if still open
    state: np.ndarray
    groups: dict[str, np.ndarray]
    rows: np.ndarray         # positions of the requests scored
    dates: pd.Series         # Boston local filing times, only for rows
    cutoffs: pd.Series       # available publication cutoff, Boston local
    supported: np.ndarray
    allowed: np.ndarray      # initial support plus the evaluated service restriction
    offered_month: np.ndarray
    labels: np.ndarray       # columns in HOURS, unavailable labels are NaN

    def schedule(self, days_late: int = 0) -> Schedule:
        require(days_late in (0, 1), "Unknown delay setting")
        local = self.cutoffs - pd.Timedelta(days=days_late)
        morning, index = np.unique(_ns(local_to_utc(local)), return_inverse=True)
        require((morning[index] < self.opened[self.rows]).all(), "A publication is not earlier than its requests")
        return Schedule(morning, index)


def prepare(cases: pd.DataFrame, *, pilot: bool = False) -> Study:
    validate_development(cases)
    folds = make_folds()
    start, end = folds[0].train_cutoff, folds[0].test_end if pilot else folds[-1].test_end
    rows = np.flatnonzero(((cases["opened_at"] >= start) & (cases["opened_at"] < end)).to_numpy())
    require(len(rows) > 0 and end <= END, "Invalid study window")
    dates = cases["opened_at"].iloc[rows].reset_index(drop=True)
    cutoffs = information_cutoff(dates)
    support = support_table(cases, pd.DatetimeIndex(cutoffs.unique()))
    service = cases["service_raw"].iloc[rows].astype("object").fillna("unknown").reset_index(drop=True)
    table = support.reindex(pd.MultiIndex.from_arrays([cutoffs, service])).fillna(0)
    status = support_status(table, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, month_old_cases=SUPPORT_MONTH_OLD_CASES)
    supported = status.to_numpy() == "supported"
    allowed = supported & service.ne("Illegal Graffiti").to_numpy(dtype=bool)
    offered_month = allowed & (table["n_30d"].to_numpy() >= SUPPORT_FULL_CASES)

    opened = _ns(cases["opened_at_utc"])
    stopped = _ns(cases["closed_at_utc"].fillna(END_UTC))
    state = outcome_frame(cases, END)["state"].to_numpy()
    horizons = opened[rows, None] + np.asarray(HOURS, dtype="int64") * HOUR
    labels = np.where(horizons < END_UTC.value,
                      ((state[rows, None] == CLOSED) & (stopped[rows, None] <= horizons)).astype(float), np.nan)
    return Study(opened, stopped, state, _groups(cases), rows, dates, cutoffs, supported, allowed, offered_month, labels)


class FirstMorning(NamedTuple):
    risk: np.ndarray
    closed: np.ndarray
    competing: np.ndarray


def eligible_from(view: Study, schedule: Schedule, start: int, end: int, mature: bool) -> FirstMorning:
    """First morning with each contribution, using a sentinel for never observed.

    Control reproduces person_periods(as_of(...)). An event exactly at both
    the observation cutoff and right edge is still hidden. At that morning it
    contributes to risk as a survivor under the control, but not yet to exits.
    At subsequent mornings it is observed in this interval. In the alternative
    even the risk contribution waits until the edge is strictly in the past.
    """
    mornings = schedule.mornings
    entered = (view.stopped > view.opened + start) if start else np.ones(len(view.opened), dtype=bool)
    reaches = view.opened + end
    exited = entered & (view.state != 0) & (view.stopped <= reaches)
    complete = np.searchsorted(mornings, reaches, side="right" if mature else "left")
    observed = complete if mature else np.searchsorted(mornings, view.stopped, side="right")
    sentinel = len(mornings)
    risk = np.where(entered, np.where(exited, np.minimum(complete, observed), complete), sentinel)
    closed = np.where(exited & (view.state == CLOSED), observed, sentinel)
    competing = np.where(exited & (view.state == COMPETING), observed, sentinel)
    return FirstMorning(risk, closed, competing)


class Counts(NamedTuple):
    risk: np.ndarray
    closed: np.ndarray
    competing: np.ndarray


def _counts(first: FirstMorning, group: np.ndarray, rows: np.ndarray, schedule: Schedule,
            weights: np.ndarray | None = None, scale: np.ndarray | None = None) -> Counts:
    # Only query the cells actually needed, and keep one dense time-by-group
    # array live at a time. The final sentinel row never enters a forecast.
    size = int(group.max()) + 1
    count = len(schedule.mornings) + 1
    positions = group[rows]
    query = schedule.index

    def amounts(days: np.ndarray) -> np.ndarray:
        increments = np.bincount(days * size + group, weights=weights, minlength=count * size).reshape(count, size)
        np.cumsum(increments, axis=0, out=increments)
        at_request = increments[query, positions]
        return at_request if scale is None else at_request * scale

    return Counts(*(amounts(day) for day in first))


def _hazards(count: Counts, prior: np.ndarray | None = None, strength: float = 0.0) -> np.ndarray:
    amounts = np.column_stack((count.closed, count.competing)).astype("float64")
    if prior is not None:
        amounts += prior * strength
    return amounts / np.maximum(1.0, count.risk[:, None] + strength)


def predict(view: Study, *, mature: bool, days_late: int = 0, main_only: bool = False) -> dict[str, np.ndarray]:
    """Give each method a coherent cumulative probability at all scored horizons."""
    schedule = view.schedule(days_late)
    rows, groups = view.rows, view.groups
    origin = schedule.mornings[-1]
    weights = np.exp2((view.opened - origin) / (28 * DAY))
    scale = np.exp2((origin - schedule.mornings[schedule.index]) / (28 * DAY))
    overall = np.zeros(len(view.opened), dtype="int64")
    methods = (MAIN,) if main_only else METHODS
    result = {m: np.full((len(rows), len(HOURS)), np.nan) for m in methods}
    survival = {m: np.ones(len(rows)) for m in methods}
    incidence = {m: np.zeros(len(rows)) for m in methods}

    start = 0
    for end in EDGES:
        first = eligible_from(view, schedule, start, end, mature)

        def shrink(key, prior, strength, recent=False):
            count = _counts(first, groups[key], rows, schedule, weights if recent else None, scale if recent else None)
            return _hazards(count, prior, strength)

        base = _hazards(_counts(first, overall, rows, schedule))
        service = shrink("service", base, 20)
        hazards = {MAIN: shrink("service", service, 200, recent=True)}
        if not main_only:
            slot = shrink("slot", service, 50)
            area = shrink("slot_neighborhood", slot, 50)
            kind = shrink("day_kind", service, 50)
            part = shrink("day_kind_part", kind, 50)
            hazards.update(service=service, slot=slot, slot_neighborhood=area,
                           slot_neighborhood_recent=shrink("slot_neighborhood", area, 200, recent=True),
                           day_kind_part_neighborhood=shrink("day_kind_part_neighborhood", part, 50))

        for method, hazard in hazards.items():
            leave = hazard.sum(axis=1)
            require(np.isfinite(hazard).all() and (hazard >= 0).all() and (leave <= 1 + 1e-12).all(),
                    "Invalid competing-risk hazards")
            incidence[method] += survival[method] * hazard[:, 0]
            survival[method] *= np.maximum(0.0, 1 - leave)
            if end // HOUR in HOURS:
                result[method][:, HOURS.index(end // HOUR)] = incidence[method]
        start = end

    for curve in result.values():
        require(np.isfinite(curve).all() and (curve >= 0).all() and (curve <= 1 + 1e-12).all()
                and (np.diff(curve, axis=1) >= 0).all(), "Invalid cumulative incidence")
    return result
