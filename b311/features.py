"""Features that exist at the moment a resident asks.

Every input the model sees is one of three kinds.

1. What the resident tells us: the issue type and the neighborhood.
2. The clock: Boston time at the moment of the request.
3. The state of the 311 system as last published by the City: how many
   cases of this type are open, how many arrived and closed recently, and
   how quickly recent ones were closed.

Kind 3 is where forecasts usually cheat, so it follows one rule.

The information cutoff
----------------------
The City exports its data once a day. The export written in the morning
holds events up to about 08:30. We do not rely on it until noon, which
leaves time for the City's export and for our own download. So:

    a request at or after 12:00 uses the state as of 08:30 the same day;
    a request before 12:00 uses the state as of 08:30 the previous day.

A request at 9 am therefore never sees what arrives at 4 pm, and nothing
that happens after a request is opened can reach its features: every
cutoff lies in the past. The live service computes the state table once
per snapshot with the same code that builds the training data.

What a state number means
-------------------------
For a cutoff c and a key (a service, a neighborhood, or everything):

``open_now``            cases opened before c and not yet closed at c
``opened_7d/28d``       cases opened in the 7 or 28 days before c
``closed_7d/28d``       closures recorded in the 7 or 28 days before c
``mean_log_days_28d``   average of log(1 + days) over those closures
``rate_{h}d``           of the cases opened between c-h-56 days and c-h
                        days, the share already observed closed within h
                        elapsed days. A spring change can shorten the final
                        calendar day, so the exit must independently predate
                        the cutoff. The rate is a feature. It is shrunk
                        toward the all-services share when there are few.
``n_{h}d``              how many cases that share is based on
``history_days``        days since the key's first case

All cases count, whatever happened to them later. A day with no events
gives a count of zero. A day with no *data* is different: see
``StateTable.valid_until``.

Cutoffs here are exclusive, as everywhere (see ``b311.asof``): an event
exactly at a cutoff is not counted until the next one. Counting is done on
the Boston wall clock so that "the last 7 days" means seven calendar days.
Because schedule times are never between 01:00 and 03:00, this orders
events exactly as the UTC timeline does, and a test checks that the counts
equal those obtained from ``as_of`` on the days the clocks change.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from b311.clock import local_to_utc
from b311.config import HORIZON_DAYS
from b311.target import CLOSED, COMPETING, outcome_frame

DAY = np.timedelta64(1, "D")
RATE_WINDOW_DAYS = 56
SHRINKAGE_CASES = 20.0  # a service's share is pulled toward the overall share as if 20 typical cases were added

ALL_KEY = "__all__"
UNKNOWN = "unknown"


@dataclass(frozen=True)
class PublicationSchedule:
    """When each day's City export can be relied on."""

    data_cutoff: time = time(8, 30)     # the export holds events up to about this time
    available_from: time = time(12, 0)  # from this time the same day we use it

    def __post_init__(self) -> None:
        # Clocks change at 02:00. A wall-clock time between 01:00 and 03:00 can be skipped or
        # repeated, and then "before the cutoff" would depend on which clock is used. Every
        # other time of day orders events identically on the wall clock and in UTC, which is
        # what lets the state table count on the wall clock and still agree with as_of.
        for moment in (self.data_cutoff, self.available_from):
            if time(1, 0) <= moment < time(3, 0):
                raise ValueError("schedule times between 01:00 and 03:00 are not allowed (daylight-saving changes)")
        if self.available_from < self.data_cutoff:
            raise ValueError("data cannot be available before its own cutoff")


DEFAULT_SCHEDULE = PublicationSchedule()


def information_cutoff(moments: pd.Series, schedule: PublicationSchedule = DEFAULT_SCHEDULE) -> pd.Series:
    """For each request time, the latest data cutoff already available then."""
    moments = pd.to_datetime(moments)
    day = moments.dt.normalize()
    seconds = (moments - day).dt.total_seconds()
    available = schedule.available_from.hour * 3600 + schedule.available_from.minute * 60
    use_today = seconds >= available
    cutoff_offset = pd.Timedelta(hours=schedule.data_cutoff.hour, minutes=schedule.data_cutoff.minute)
    cutoff = day + cutoff_offset
    return cutoff.where(use_today, cutoff - pd.Timedelta(days=1))


def daily_cutoffs(first: pd.Timestamp, last: pd.Timestamp, schedule: PublicationSchedule = DEFAULT_SCHEDULE) -> pd.DatetimeIndex:
    """Every daily data cutoff between two dates, inclusive."""
    offset = pd.Timedelta(hours=schedule.data_cutoff.hour, minutes=schedule.data_cutoff.minute)
    days = pd.date_range(pd.Timestamp(first).normalize() - pd.Timedelta(days=1), pd.Timestamp(last).normalize(), freq="D")
    return pd.DatetimeIndex(days + offset)


# ---------------------------------------------------------------------------
# State table
# ---------------------------------------------------------------------------

def _counts_before(sorted_times: np.ndarray, moments: np.ndarray) -> np.ndarray:
    """How many of ``sorted_times`` are strictly before each moment."""
    return np.searchsorted(sorted_times, moments, side="left")


def _key_state(opened: np.ndarray, closed: np.ndarray, time_days: np.ndarray, state: np.ndarray,
               cutoffs: np.ndarray, horizons: Sequence[float]) -> Dict[str, np.ndarray]:
    """State numbers of one key at every cutoff. All inputs are for that key's cases."""
    order = np.argsort(opened, kind="stable")
    opened = opened[order]; closed = closed[order]; time_days = time_days[order]; state = state[order]
    any_close = np.sort(closed[~np.isnat(closed)])
    event_mask = state == CLOSED
    event_close_order = np.argsort(closed[event_mask], kind="stable")
    event_close = closed[event_mask][event_close_order]
    log_days = np.log1p(time_days[event_mask][event_close_order])
    cum_log = np.concatenate([[0.0], np.cumsum(log_days)])

    out: Dict[str, np.ndarray] = {}
    opened_before = _counts_before(opened, cutoffs)
    out["open_now"] = (opened_before - _counts_before(any_close, cutoffs)).astype("float64")
    for days in (7, 28):
        start = cutoffs - days * DAY
        out[f"opened_{days}d"] = (opened_before - _counts_before(opened, start)).astype("float64")
        hi = _counts_before(event_close, cutoffs); lo = _counts_before(event_close, start)
        out[f"closed_{days}d"] = (hi - lo).astype("float64")
        if days == 28:
            n = hi - lo
            with np.errstate(invalid="ignore", divide="ignore"):
                out["mean_log_days_28d"] = np.where(n > 0, (cum_log[hi] - cum_log[lo]) / np.maximum(n, 1), np.nan)
    for h in horizons:
        hd = np.timedelta64(int(round(h * 86400)), "s")
        window_end = cutoffs - hd
        window_start = window_end - RATE_WINDOW_DAYS * DAY
        n = _counts_before(opened, window_end) - _counts_before(opened, window_start)
        # Keep the historical calendar support window. A contribution
        # enters only after both the calendar boundary and the qualifying
        # exit are strictly past. They can be in either order around DST.
        fast = event_mask & (time_days <= h) & ~np.isnat(closed)
        enters = np.maximum(opened[fast] + hd, closed[fast])
        leaves = opened[fast] + hd + RATE_WINDOW_DAYS * DAY
        usable = enters < leaves
        k = _counts_before(np.sort(enters[usable]), cutoffs) - _counts_before(np.sort(leaves[usable]), cutoffs)
        out[f"n_{int(h)}d"] = n.astype("float64")
        out[f"k_{int(h)}d"] = k.astype("float64")
    first = opened[0] if len(opened) else np.datetime64("NaT")
    history = (cutoffs - first) / DAY if len(opened) else np.full(len(cutoffs), np.nan)
    out["history_days"] = np.where(history > 0, history, np.nan)
    return out


@dataclass
class StateTable:
    """Per-cutoff state of the system, by service, by neighborhood and overall."""

    cutoffs: pd.DatetimeIndex
    service: pd.DataFrame        # index (cutoff, key)
    neighborhood: pd.DataFrame   # index (cutoff, key)
    overall: pd.DataFrame        # index cutoff
    valid_until: pd.Timestamp    # the data were recording up to here; later cutoffs are unknown, not zero
    horizons: Sequence[float] = HORIZON_DAYS

    def latest_valid_cutoff(self) -> pd.Timestamp:
        usable = self.cutoffs[self.cutoffs <= self.valid_until]
        if len(usable) == 0:
            raise ValueError("no cutoff lies within the period the data cover")
        return usable.max()


def _build_level(cases: pd.DataFrame, outcomes: pd.DataFrame, key_column: Optional[str],
                 cutoffs: pd.DatetimeIndex, horizons: Sequence[float]) -> pd.DataFrame:
    cut = cutoffs.to_numpy(dtype="datetime64[ns]")
    opened_all = cases["opened_at"].to_numpy(dtype="datetime64[ns]")
    closed_all = cases["closed_at"].to_numpy(dtype="datetime64[ns]")
    time_all = outcomes["time_days"].to_numpy()
    state_all = outcomes["state"].to_numpy()
    if key_column is None:
        groups = {ALL_KEY: np.arange(len(cases))}
    else:
        keys = cases[key_column].astype("object").where(cases[key_column].notna(), UNKNOWN).to_numpy()
        frame = pd.DataFrame({"key": keys, "pos": np.arange(len(cases))})
        groups = {k: g["pos"].to_numpy() for k, g in frame.groupby("key", sort=True)}
    pieces = []
    for key, pos in groups.items():
        stats = _key_state(opened_all[pos], closed_all[pos], time_all[pos], state_all[pos], cut, horizons)
        piece = pd.DataFrame(stats)
        piece.insert(0, "key", key); piece.insert(0, "cutoff", cutoffs)
        pieces.append(piece)
    table = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=["cutoff", "key"])
    return table


def build_state(cases: pd.DataFrame, cutoffs: Iterable[pd.Timestamp], valid_until: Optional[pd.Timestamp] = None,
                horizons: Sequence[float] = HORIZON_DAYS) -> StateTable:
    """Compute the state of the system at each cutoff from a case table.

    ``cases`` must already be the right view for the latest cutoff asked
    for (in training, ``as_of`` the training cutoff or the full development
    table; in serving, the latest snapshot). For every earlier cutoff the
    arithmetic itself ignores later events, so one table serves all
    cutoffs: counts use only cases opened before the cutoff and closures
    recorded before it.

    ``valid_until`` is the last moment the data cover. A cutoff after it
    cannot be answered and is marked invalid instead of returning zeros.
    """
    cutoffs = pd.DatetimeIndex(sorted(pd.to_datetime(list(cutoffs))))
    if valid_until is None:
        valid_until = max(cases["opened_at"].max(), cases["closed_at"].max())
    valid_until = pd.Timestamp(valid_until)
    # The durations needed here are open-to-close for closed cases only, so the
    # observation end passed to outcome_frame does not affect any number used.
    outcomes = outcome_frame(cases, valid_until)
    overall = _build_level(cases, outcomes, None, cutoffs, horizons).drop(columns=["key"])
    service = _build_level(cases, outcomes, "service_raw", cutoffs, horizons)
    neighborhood = _build_level(cases, outcomes, "neighborhood", cutoffs, horizons)

    # Shrink each key's "closed within h days" share toward the overall share.
    overall = overall.set_index("cutoff")
    for h in horizons:
        hk = int(h)
        with np.errstate(invalid="ignore", divide="ignore"):
            overall[f"rate_{hk}d"] = np.where(overall[f"n_{hk}d"] > 0, overall[f"k_{hk}d"] / overall[f"n_{hk}d"], np.nan)
    for table in (service, neighborhood):
        base = overall.reindex(table["cutoff"])
        for h in horizons:
            hk = int(h)
            prior = base[f"rate_{hk}d"].to_numpy()
            n = table[f"n_{hk}d"].to_numpy(); k = table[f"k_{hk}d"].to_numpy()
            with np.errstate(invalid="ignore", divide="ignore"):
                shrunk = (k + SHRINKAGE_CASES * prior) / (n + SHRINKAGE_CASES)
            table[f"rate_{hk}d"] = np.where(np.isnan(prior), np.where(n > 0, k / np.maximum(n, 1), np.nan), shrunk)
    invalid = cutoffs > valid_until
    if invalid.any():
        bad = set(cutoffs[invalid])
        overall.loc[overall.index.isin(bad), :] = np.nan
        for table in (service, neighborhood):
            columns = [c for c in table.columns if c not in ("cutoff", "key")]
            table.loc[table["cutoff"].isin(bad), columns] = np.nan
    return StateTable(
        cutoffs=cutoffs,
        service=service.set_index(["cutoff", "key"]).sort_index(),
        neighborhood=neighborhood.set_index(["cutoff", "key"]).sort_index(),
        overall=overall.sort_index(),
        valid_until=valid_until,
        horizons=tuple(horizons),
    )


def support_table(cases: pd.DataFrame, cutoffs: Iterable[pd.Timestamp], horizons: Sequence[float] = HORIZON_DAYS) -> pd.DataFrame:
    """Support of each service at each cutoff, from opening times alone.

    For a horizon of h days, support is the number of the service's cases
    opened in the 56 days ending h days before the cutoff: the cases that
    have been watched for at least h days. It decides whether the product
    answers a request. No closure is read here, so the table can be
    computed for any period, including one whose outcomes are reserved.

    The numbers equal the ``n_{h}d`` columns of ``build_state``.
    """
    cutoffs = pd.DatetimeIndex(sorted(pd.to_datetime(list(cutoffs))))
    cut = cutoffs.to_numpy(dtype="datetime64[ns]")
    keys = cases["service_raw"].astype("object").where(cases["service_raw"].notna(), UNKNOWN).to_numpy()
    opened = cases["opened_at"].to_numpy(dtype="datetime64[ns]")
    frame = pd.DataFrame({"key": keys, "opened": opened})
    pieces = []
    for key, group in frame.groupby("key", sort=True):
        times = np.sort(group["opened"].to_numpy())
        piece = {"cutoff": cutoffs, "key": key}
        for h in horizons:
            end = cut - np.timedelta64(int(round(h * 86400)), "s")
            piece[f"n_{int(h)}d"] = (_counts_before(times, end) - _counts_before(times, end - RATE_WINDOW_DAYS * DAY)).astype("float64")
        pieces.append(pd.DataFrame(piece))
    return pd.concat(pieces, ignore_index=True).set_index(["cutoff", "key"]).sort_index()


def support_status(support: pd.DataFrame, full_cases: int, min_cases: int, headline: Sequence[int] = (1, 3, 7),
                   month_old_cases: int = 30) -> pd.Series:
    """'supported', 'limited' or 'unsupported' for each row of a support table.

    supported     at least ``full_cases`` for each headline horizon, and at least
                  ``month_old_cases`` cases that are a month old (so the service has
                  real history, not just a busy first fortnight)
    limited       at least ``min_cases`` for the shortest horizon
    unsupported   anything less
    """
    full = np.ones(len(support), dtype=bool)
    for h in headline:
        full &= support[f"n_{int(h)}d"].to_numpy() >= full_cases
    full &= support["n_30d"].to_numpy() >= month_old_cases
    some = support[f"n_{int(min(headline))}d"].to_numpy() >= min_cases
    return pd.Series(np.where(full, "supported", np.where(some, "limited", "unsupported")), index=support.index)


# ---------------------------------------------------------------------------
# Request features
# ---------------------------------------------------------------------------

_HOLIDAYS = USFederalHolidayCalendar()
STATE_COLUMNS = (["open_now", "opened_7d", "opened_28d", "closed_7d", "closed_28d", "mean_log_days_28d", "history_days"])


def state_feature_names(horizons: Sequence[float] = HORIZON_DAYS) -> List[str]:
    names = []
    for prefix in ("svc", "nbhd", "all"):
        for column in STATE_COLUMNS:
            if prefix != "svc" and column == "history_days":
                continue
            names.append(f"{prefix}_{column}")
        for h in horizons:
            names.append(f"{prefix}_rate_{int(h)}d")
            if prefix == "svc":
                names.append(f"{prefix}_n_{int(h)}d")
    return names


CALENDAR_FEATURES = ["hour", "day_of_week", "is_weekend", "is_holiday", "month", "day_of_year_sin", "day_of_year_cos",
                     "minute_of_day_sin", "minute_of_day_cos", "state_age_hours"]
CATEGORICAL_FEATURES = ["service", "neighborhood"]


def feature_names(horizons: Sequence[float] = HORIZON_DAYS) -> List[str]:
    return CATEGORICAL_FEATURES + CALENDAR_FEATURES + state_feature_names(horizons)


def calendar_features(opened_at: pd.Series) -> pd.DataFrame:
    """Features of the clock alone."""
    moments = pd.to_datetime(opened_at)
    minute = moments.dt.hour * 60 + moments.dt.minute
    day = moments.dt.dayofyear
    holidays = _HOLIDAYS.holidays(start=moments.min().normalize() - pd.Timedelta(days=1), end=moments.max().normalize() + pd.Timedelta(days=1)) if len(moments) else []
    return pd.DataFrame(
        {
            "hour": moments.dt.hour.astype("float64"),
            "day_of_week": moments.dt.dayofweek.astype("float64"),
            "is_weekend": (moments.dt.dayofweek >= 5).astype("float64"),
            "is_holiday": moments.dt.normalize().isin(holidays).astype("float64"),
            "month": moments.dt.month.astype("float64"),
            "day_of_year_sin": np.sin(2 * np.pi * day / 365.25),
            "day_of_year_cos": np.cos(2 * np.pi * day / 365.25),
            "minute_of_day_sin": np.sin(2 * np.pi * minute / 1440),
            "minute_of_day_cos": np.cos(2 * np.pi * minute / 1440),
        },
        index=opened_at.index,
    )


def effective_cutoff(opened_at: pd.Series, state: StateTable, schedule: PublicationSchedule = DEFAULT_SCHEDULE) -> pd.Series:
    """The data cutoff each request really uses: the scheduled one, or the latest the data cover if that is earlier."""
    cutoff = information_cutoff(pd.to_datetime(opened_at), schedule)
    latest = state.latest_valid_cutoff()
    return cutoff.where(cutoff <= latest, latest)


def build_features(requests: pd.DataFrame, state: StateTable, schedule: PublicationSchedule = DEFAULT_SCHEDULE, live: bool = False) -> pd.DataFrame:
    """Features for requests with columns ``service``, ``neighborhood`` and ``opened_at``.

    The same function serves training (requests are historical cases) and
    the live API (one request, opened now). A request whose cutoff falls
    after the data end uses the latest cutoff the data do cover, and
    ``state_age_hours`` grows accordingly, so stale data are visible to the
    model and to the caller instead of being read as "nothing happened".

    ``live`` is for a service holding one state, the one it was last given.
    Every request then uses that state, whatever the clock says. In replay
    the schedule decides which day's export a request could have seen; in
    service the answer is simply "the one that is loaded". The two agree
    whenever a day's export is put in service at the scheduled time.
    """
    requests = requests.reset_index(drop=True)
    opened = pd.to_datetime(requests["opened_at"])
    cutoff = pd.Series(state.latest_valid_cutoff(), index=opened.index) if live else effective_cutoff(opened, state, schedule)
    before_table = cutoff < state.cutoffs.min()
    service = requests["service"].astype("object").where(requests["service"].notna(), UNKNOWN)
    neighborhood = requests["neighborhood"].astype("object").where(requests["neighborhood"].notna(), UNKNOWN)

    features = calendar_features(opened)
    features["state_age_hours"] = (local_to_utc(opened) - local_to_utc(cutoff)).dt.total_seconds() / 3600.0
    horizons = state.horizons

    def lookup(table: pd.DataFrame, keys: Optional[pd.Series], prefix: str) -> None:
        if keys is None:
            picked = table.reindex(cutoff)
        else:
            picked = table.reindex(pd.MultiIndex.from_arrays([cutoff, keys]))
            # A group present only in later history must look exactly as
            # it did in an earlier snapshot where it did not exist at all.
            if "history_days" in picked:
                picked = picked.where(picked["history_days"].notna(), axis=0)
        for column in STATE_COLUMNS:
            if prefix != "svc" and column == "history_days":
                continue
            features[f"{prefix}_{column}"] = picked[column].to_numpy() if column in picked else np.nan
        for h in horizons:
            features[f"{prefix}_rate_{int(h)}d"] = picked[f"rate_{int(h)}d"].to_numpy()
            if prefix == "svc":
                features[f"{prefix}_n_{int(h)}d"] = picked[f"n_{int(h)}d"].to_numpy()

    lookup(state.service, service, "svc")
    lookup(state.neighborhood, neighborhood, "nbhd")
    lookup(state.overall, None, "all")
    # A service never seen by the cutoff has no history: counts are zero, shares fall back to the overall share.
    unseen = features["svc_open_now"].isna() & ~before_table.to_numpy()
    for column in ("open_now", "opened_7d", "opened_28d", "closed_7d", "closed_28d"):
        features.loc[unseen, f"svc_{column}"] = 0.0
    for h in horizons:
        features.loc[unseen, f"svc_n_{int(h)}d"] = 0.0
        features.loc[unseen, f"svc_rate_{int(h)}d"] = features.loc[unseen, f"all_rate_{int(h)}d"]
    features.insert(0, "neighborhood", neighborhood.to_numpy())
    features.insert(0, "service", service.to_numpy())
    ordered = features[feature_names(horizons)]
    # Match the finite input precision in this generated training and
    # serving example. Trigonometry and sums of logs can differ in their
    # last bits by math library, splitting otherwise identical thresholds.
    return ordered.round(9)
