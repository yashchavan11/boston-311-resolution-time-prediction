"""M4. A filing forecast based on time at risk during the future calendar.

The only data inputs here are the reviewed development projection and its M1
array alignment. Counting is incremental, across strictly increasing publication
cutoffs. Both exit causes stop exposure. Calendar features are deterministic
functions of the forecast time, never observations of future activity.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from b311.clock import BOSTON_TZ
from b311.features import _HOLIDAYS
from b311.target import CLOSED, COMPETING
from benchmarks.new_modeling.maturity_data import END_UTC, validate_development
from benchmarks.new_modeling.maturity_replay import EDGES, HOUR, HOURS, Study, require

PLAN = "7c612ba6d5ebcacf66946b15d15555a726a0f37b"
HORIZONS = HOURS[:4]
LIMIT = HORIZONS[-1] * HOUR
RIGHT = np.array([edge for edge in EDGES if edge <= LIMIT], dtype="int64")
WIDTH = np.diff(np.r_[0, RIGHT]) / HOUR
N_BINS, CLOCKS = len(RIGHT), 4 * 24
BIN_AT_HOUR = np.searchsorted(RIGHT, np.arange(1, HORIZONS[-1] + 1, dtype="int64") * HOUR)
SERVICE_PRIOR, AREA_PRIOR = 20.0, 50.0
GLOBAL_CLOCK_PRIOR, SERVICE_CLOCK_PRIOR = 20.0, 5.0
SWEEPS = 8
SCHEDULES = ("scheduled", "one_publication_late")
PLAIN, CLOCK, ROTATED, BLEND = "exposure_only", "exposure_clock", "rotated_clock", "exposure_blend"
BATCH = 1024


@dataclass(frozen=True)
class Calendar:
    origin: int
    codes: np.ndarray

    @classmethod
    def between(cls, start_ns: int, stop_ns: int) -> Calendar:
        """A UTC hour has one Boston hour and day kind, even at a DST transition."""
        first, last = start_ns // HOUR, stop_ns // HOUR
        require(0 <= last - first < 5 * 366 * 24, "Calendar exceeds the study window")
        hours = pd.to_datetime(np.arange(first, last + 1), unit="h", utc=True)
        local = hours.tz_convert(BOSTON_TZ).tz_localize(None)
        dates = local.normalize()
        holidays = _HOLIDAYS.holidays(start=dates.min() - pd.Timedelta(days=2), end=dates.max() + pd.Timedelta(days=2))
        weekday = local.dayofweek.to_numpy()
        holiday = dates.isin(holidays)
        eve = (dates + pd.Timedelta(days=1)).isin(holidays) & (weekday <= 4)
        day = np.where((weekday == 6) | holiday, 3, np.where(weekday == 5, 2, np.where((weekday == 4) | eve, 1, 0)))
        return cls(first, 24 * day + local.hour.to_numpy())

    def at(self, hours: np.ndarray) -> np.ndarray:
        index = hours - self.origin
        require((index >= 0).all() and (index < len(self.codes)).all(), "Clock outside fixed calendar")
        return self.codes[index]


@dataclass(frozen=True)
class Groups:
    area: np.ndarray             # service by neighborhood, coded in service order
    parent: np.ndarray           # service of each area
    first: np.ndarray            # first area of each service

    @classmethod
    def from_cases(cls, cases: pd.DataFrame, view: Study) -> Groups:
        validate_development(cases)
        service = view.groups["service"]
        check = pd.factorize(cases.service_raw.astype("object").fillna("unknown"), sort=True)[0]
        require(np.array_equal(check, service)
                and np.array_equal(pd.DatetimeIndex(cases.opened_at_utc).as_unit("ns").asi8, view.opened),
                "Unaligned historical risk inputs")
        neighborhoods = cases.neighborhood.astype("object").fillna("unknown")
        hood = pd.factorize(neighborhoods, sort=True)[0]
        size = int(hood.max()) + 1
        pairs, area = np.unique(service * size + hood, return_inverse=True)
        parent = pairs // size
        group, first = np.unique(parent, return_index=True)
        require(np.array_equal(group, np.arange(len(group))) and len(parent) * N_BINS * CLOCKS <= 8_000_000,
                "Invalid or excessive state dimensions")
        return cls(area, parent, first)

    def by_service(self, values: np.ndarray) -> np.ndarray:
        return np.add.reduceat(values, self.first, axis=0)


@dataclass(frozen=True)
class Rates:
    instant: np.ndarray         # service by cause, probability at the moment of filing
    intensity: np.ndarray       # area by age by cause, per elapsed hour
    clock: np.ndarray           # service by local hour/day kind by cause, multiplier


def _rates(exposure: np.ndarray, exits: np.ndarray, prior: np.ndarray, strength: float) -> np.ndarray:
    """One smoothed rate per age and cause. Strength is a number of whole bin widths."""
    hours = strength * WIDTH[None, :, None]
    return (exits + hours * prior) / (exposure + hours)


class RiskHistory:
    """Fixed-size sufficient statistics at the latest observed publication."""

    def __init__(self, groups: Groups, calendar: Calendar):
        self.groups, self.calendar = groups, calendar
        s, g = len(groups.first), len(groups.parent)
        self.cases = np.zeros(s, dtype="int64")
        self.instant = np.zeros((s, 2), dtype="int64")
        self.exposure = np.zeros((g, N_BINS, CLOCKS))
        self.exits = np.zeros((g, N_BINS, 2), dtype="int64")
        self.clock_exits = np.zeros((s, CLOCKS, 2), dtype="int64")
        self.until = None

    def advance(self, view: Study, until: int) -> None:
        """Add time in [previous, until) and exits observed strictly before until."""
        previous = self.until if self.until is not None else min(int(view.opened.min()), until)
        require(previous <= until < END_UTC.value and (self.until is None or until > self.until),
                "Publication clock out of order")
        opened, stopped = view.opened, view.stopped
        service, area = view.groups["service"], self.groups.area
        entered = (opened >= previous) & (opened < until)
        np.add.at(self.cases, service[entered], 1)
        # Use a left-limit calendar at an exact hour boundary. The right edge
        # of an age bin belongs to that bin, just as in the product.
        exited = (stopped >= previous) & (stopped < until) & (stopped <= opened + LIMIT)
        here = np.flatnonzero(exited)
        duration = stopped[here] - opened[here]
        require((duration >= 0).all() and np.isin(view.state[here], (CLOSED, COMPETING)).all(), "Invalid exit state")
        instant, positive = here[duration == 0], here[duration > 0]
        cause = lambda i: (view.state[i] == COMPETING).astype("int64")
        np.add.at(self.instant, (service[instant], cause(instant)), 1)
        age = np.searchsorted(RIGHT, stopped[positive] - opened[positive], side="left")
        clock = self.calendar.at((stopped[positive] - 1) // HOUR)
        np.add.at(self.exits, (area[positive], age, cause(positive)), 1)
        np.add.at(self.clock_exits, (service[positive], clock, cause(positive)), 1)

        # Censor before splitting: a later change can neither move exposure
        # to the other side of a cutoff nor tell us an exit occurred.
        start = np.maximum(opened, previous)
        end = np.minimum(np.minimum(stopped, opened + LIMIT), until)
        active = np.flatnonzero(end > start)
        for k in range(0, len(active), BATCH):
            idx = active[k:k + BATCH]
            self._deposit(opened[idx], start[idx], end[idx], area[idx])
        self.until = until

    def _deposit(self, filed, start, end, area) -> None:
        # Every elapsed hour from filing crosses at most one UTC hour
        # boundary. Clip both pieces if an observation starts or ends inside it.
        first = (start - filed) // HOUR
        length = (end - filed - 1) // HOUR - first + 1
        ix = np.repeat(np.arange(len(filed)), length)
        tick = first[ix] + np.arange(len(ix)) - np.repeat(np.cumsum(length) - length, length)
        origin = filed[ix] + tick * HOUR
        left, right = np.maximum(origin, start[ix]), np.minimum(origin + HOUR, end[ix])
        utc_hour = origin // HOUR
        split = np.maximum(left, np.minimum(right, (utc_hour + 1) * HOUR))
        for slot, duration in ((utc_hour, split - left), (utc_hour + 1, right - split)):
            keep = duration > 0
            cells = (area[ix[keep]], BIN_AT_HOUR[tick[keep]], self.calendar.at(slot[keep]))
            np.add.at(self.exposure, cells, duration[keep] / HOUR)

    def fit(self) -> tuple[Rates, Rates]:
        """Estimate both causes by the same fixed shrinkage rule on this publication only."""
        require(self.until is not None and self.cases.sum() > 0, "No observed filing history")
        grouped = self.groups.by_service
        hours = grouped(self.exposure)                         # service, age, clock slot
        exits = grouped(self.exits)                            # service, age, cause
        require(np.array_equal(exits.sum(axis=1), self.clock_exits.sum(axis=1)), "Exit totals do not reconcile")
        global_zero = self.instant.sum(axis=0) / self.cases.sum()
        zero = (self.instant + SERVICE_PRIOR * global_zero) / (self.cases[:, None] + SERVICE_PRIOR)
        pooled_hours = hours.sum(axis=(0, 2))[:, None]
        pooled = np.divide(exits.sum(axis=0), pooled_hours, out=np.zeros((N_BINS, 2)), where=pooled_hours > 0)
        original = _rates(hours.sum(axis=2, keepdims=True), exits, pooled, SERVICE_PRIOR)
        areas = _rates(self.exposure.sum(axis=2, keepdims=True), self.exits, original[self.groups.parent], AREA_PRIOR)
        plain = Rates(zero, areas, np.ones_like(self.clock_exits, dtype=float))

        # A piecewise-exponential likelihood depends on event counts and
        # person-hours. Alternate service-age rates and service-clock factors.
        # The pooled clock prior is standardized for service and age mix once.
        expected = np.einsum("sah,sak->hk", hours, original)
        parent_clock = (self.clock_exits.sum(axis=0) + GLOBAL_CLOCK_PRIOR) / (expected + GLOBAL_CLOCK_PRIOR)
        baseline = original
        for _ in range(SWEEPS):
            expected = np.einsum("sah,sak->shk", hours, baseline)
            factor = (self.clock_exits + SERVICE_CLOCK_PRIOR * parent_clock) / (expected + SERVICE_CLOCK_PRIOR)
            adjusted = np.einsum("sah,shk->sak", hours, factor)
            baseline = _rates(adjusted, exits, pooled, SERVICE_PRIOR)
        adjusted = np.einsum("gah,ghk->gak", self.exposure, factor[self.groups.parent])
        areas = _rates(adjusted, self.exits, baseline[self.groups.parent], AREA_PRIOR)
        calendar = Rates(zero, areas, factor)
        for estimate in (plain, calendar):
            require(all(np.isfinite(v).all() and (v >= 0).all() for v in vars(estimate).values())
                    and (estimate.instant.sum(axis=1) <= 1 + 1e-12).all(), "Invalid exposure estimate")
        return plain, calendar


def integrate(rates: Rates, filed: np.ndarray, service: np.ndarray, area: np.ndarray,
              calendar: Calendar, *, rotate: bool = False) -> np.ndarray:
    """Cumulative incidence of each exit at 8, 24, 72 and 168 elapsed hours."""
    require(len(filed) <= BATCH and filed.shape == service.shape == area.shape, "Invalid query batch")
    hour = filed // HOUR
    fraction = (filed % HOUR) / HOUR
    # The fraction after the UTC boundary stays the same at every whole age.
    widths = np.column_stack([1 - fraction, fraction])
    age = np.repeat(BIN_AT_HOUR, 2)
    shift = np.repeat(np.arange(HORIZONS[-1]), 2) + np.tile([0, 1], HORIZONS[-1])
    clock = calendar.at(hour[:, None] + shift)
    if rotate:
        clock = 24 * (clock // 24) + ((clock + 12) % 24)
    hazard = rates.intensity[area[:, None], age] * rates.clock[service[:, None], clock]
    total = hazard.sum(axis=-1)
    integrated = total * np.tile(widths, (1, HORIZONS[-1]))
    end_survival = np.exp(-np.cumsum(integrated, axis=1))
    begin_survival = np.column_stack([np.ones(len(filed)), end_survival[:, :-1]])
    exited = begin_survival * -np.expm1(-integrated)
    scale = np.divide(exited, total, out=np.zeros_like(total), where=total > 0)
    positions = 2 * np.asarray(HORIZONS) - 1
    incidence = np.cumsum(scale[..., None] * hazard, axis=1)[:, positions, :]
    instant = rates.instant[service]
    delayed = 1 - instant.sum(axis=1)
    answer = instant[:, None, :] + delayed[:, None, None] * incidence
    still = delayed[:, None] * end_survival[:, positions]
    require(np.isfinite(answer).all() and (np.diff(answer, axis=1) >= -1e-12).all()
            and (answer >= -1e-12).all() and (still >= -1e-12).all()
            and np.allclose(answer.sum(axis=-1) + still, 1.0, atol=1e-10, rtol=0),
            "Nonconserving exposure forecasts")
    return np.clip(answer, 0, 1)


def forecast(cases: pd.DataFrame, view: Study, *, first_window=None) -> dict[str, dict[str, np.ndarray]]:
    """Advance one clock through both schedules. Never save a fitted state or individual output."""
    groups = Groups.from_cases(cases, view)
    calendar = Calendar.between(int(view.opened.min()), int(view.opened[view.rows].max() + LIMIT))
    history = RiskHistory(groups, calendar)
    schedules = {key: view.schedule(delay) for delay, key in enumerate(SCHEDULES)}
    moments = {key: s.mornings[s.index] for key, s in schedules.items()}
    if first_window is not None:
        first, check = first_window
        require(first.shape == view.rows.shape and first.dtype == bool and first.any(), "Missing pilot window")
        checkpoint = int(moments["scheduled"][first].max())
    result = {key: {model: np.full((len(view.rows), 4), np.nan) for model in (PLAIN, CLOCK, ROTATED)}
              for key in schedules}
    for morning in np.unique(np.concatenate(list(moments.values()))):
        history.advance(view, int(morning))
        plain, calendar_rates = history.fit()
        for key, times in moments.items():
            match = np.flatnonzero(times == morning)
            for offset in range(0, len(match), BATCH):
                positions = match[offset:offset + BATCH]
                source_rows = view.rows[positions]
                args = view.opened[source_rows], view.groups["service"][source_rows], groups.area[source_rows], calendar
                for model, rates in ((PLAIN, plain), (CLOCK, calendar_rates), (ROTATED, calendar_rates)):
                    result[key][model][positions] = integrate(rates, *args, rotate=model == ROTATED)[:, :, 0]
        if first_window is not None and morning == checkpoint:
            check({key: {name: curve[first] for name, curve in values.items()} for key, values in result.items()})
    for values in result.values():
        require(all(np.isfinite(p).all() for p in values.values()), "Incomplete chronological coverage")
    return result
