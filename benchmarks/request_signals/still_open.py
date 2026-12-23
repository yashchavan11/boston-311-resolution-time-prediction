"""A request that is already open: what are the chances from here?

The product answers at the moment of filing. A resident who comes back on
day five asks a different question: mine is still open, what now? This
study measures how well that question can be answered, on development
requests only.

Who is asked about
------------------
Every supportable request of the scored period that was still open 1, 2,
3, 5, 7, 10, 14, 21 or 30 days after it was filed. The question is asked
at the same clock time as the filing, that many days later. The answer
wanted is whether the City records it closed within the next 1, 3 and 7
days. A request counts at an age only if all three answers are known by
the end of development, which depends on the calendar alone. A request
handed off (transferred, marked duplicate) in the window counts as not
closed, as everywhere in the product.

The score is the product's primary score moved to this question: the mean
squared gap over the next 1, 3 and 7 days. The headline pools the nine
ages with every still-open request counted once at each age it reaches.
Intervals come from resampling calendar weeks of filing, so the several
ages of one request are always drawn together.

What is compared
----------------
mistakes            the new-request forecast shown again as if the request had just been filed, and the
                    original forecast for the same calendar day. Neither uses the fact that it is still open.
counting forecasts  (closed by then - closed by now) / (still open now), from a closing curve and a hand-off
                    curve counted on the morning of asking: per service on two time scales (the locked simple
                    forecast), and the same split by the weekday of filing, which makes the weekend visible.
                    Between the curve's twenty points the chance of ending is taken as constant per day.
                    A third one multiplies the weekday forecast by what happened over what was forecast in
                    the eight weeks before the fold, for each horizon (added after the trial, see below).
released recipe     the stored forecast made at filing by the released blend, turned into "given still open"
                    with the service's hand-off curve. Nothing in it is newer than the filing.
landmark trees      trees fitted to the same question on earlier requests: was a request still open at this
                    age closed within the next 1, 3, 7 days? Their inputs are known at the moment of asking.
                    Four nested sets:
                      age       service, neighborhood, age, the clock of the asking moment, and the two counting
                                forecasts and the share still open at this age
                      state     + the 39 system-state numbers and their age, as of the asking moment
                      queue     + where the request stands in its service's queue (below)
                      place     + whether it is in a park, and whether it was filed in the app
                    then the "queue" trees started from the weekday counting forecast, so that they learn
                    only a correction to it, and the average of the "queue" trees with the comparator.

The queue inputs, all from what the City had published by the cutoff of the asking moment: how many requests
of the service are open, how many of those were filed before this one, that share, and how many requests at
least this old the service closed in the last 7 and 28 days.

Rules fixed before the run
--------------------------
1. The simple comparator for this question is the counting forecast with the lowest headline score. Forecasts
   within 0.1% of each other count as equal, and the simpler one is taken: the plain one before the weekday one,
   the weekday one before its rescaled version.
2. Tree settings are the product's "careful" settings (learning rate 0.03, 15 leaves, at least 200 requests
   per leaf, 400 rounds) and were not tuned here. The four input sets above are the whole list.
3. Trees for a fold see only landmark rows whose answer was on record a day before the fold began.
4. The team the City assigned is not an input: the file shows only today's team, so its value on the day of
   asking is not known.

What a trial run changed (23 December 2026, 30 rounds, nothing written)
----------------------------------------------------------------------
The trial showed that both counting forecasts say too much: on average 0.071, 0.134 and 0.196 for the next 1, 3
and 7 days where 0.061, 0.115 and 0.169 of the requests were closed. Three things were added after seeing that,
and before the full run: the rescaled counting forecast with its place in rule 1, the weekday forecast as an
input of the trees beside the plain one, and trees started from the weekday forecast. They were chosen on the
development requests they are then scored on, like everything in this study. None of it is a result until it has
been checked on requests that did not exist when it was chosen.

What a later question added (23 December 2026, after the first full run)
------------------------------------------------------------------------
The local prototype lets a resident name the neighborhood. To know whether that should change the answer, two more
counting forecasts were added: the service curve split by neighborhood, and the comparator's own recipe with the
neighborhood as one more split below the weekday. Both are scored like everything else and neither is a candidate
under rule 1, whose three candidates were fixed before the first full run.

The prototype also showed that a middle of the remaining time read off the unrescaled curve can contradict the
rescaled chances shown beside it. remaining_time.csv therefore reports a second middle, read off the rescaled
forecast: each fold's ratios for 1, 3 and 7 days, joined by straight lines and held constant beyond 7 days.

Three more questions from the owner's list were then added, all reported and none a candidate under rule 1:

the department    a fifth set of tree inputs, "department": the queue inputs plus the state of the service's usual
                  team and usual department as of the asking moment (22 numbers, built as department_state.py builds
                  them for the moment of filing). Whether the people behind a request are busier now.
unusual delays    delayed.csv: the same scores by how unusual the wait is for its service, measured by the share of
                  the service's requests that are still open this long. A request among the last one in twenty of
                  its service is an unusually delayed one.
how much history  support.csv: the same scores by how many earlier requests of the service had stayed open this long
                  when the question was asked. With each band the comparator is set against a forecast that ignores
                  the service altogether, to see from how much history on the service's own curve starts to pay.

What the table by delay then prompted: the comparator says about twice too much for the most unusually delayed
requests. One more counting forecast was added for that, the weekday forecast rescaled to the last eight weeks
separately for each of the four bands of delay, with the fold's overall ratio where a band has under 200 rows on
record. It was designed after seeing where the comparator fails on the very requests it is scored on, so its
score is the most flattering in this study. It is reported, and it is no candidate under rule 1.

Tables in reports/request_signals/still_open/
---------------------------------------------
cohorts.csv, scores.csv, by_horizon.csv, calibration.csv, by_service.csv, by_channel.csv, other_horizons.csv,
remaining_time.csv, inputs.csv, delayed.csv, support.csv

Run:  python benchmarks/request_signals/still_open.py
"""
import argparse
import copy
import sys
import time
from pathlib import Path
from typing import Dict, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.config import FINAL_HOLDOUT_START
from b311.experiments import make_folds
from b311.features import build_features, build_state, daily_cutoffs, effective_cutoff, information_cutoff
from b311.models import CAREFUL_GBM
from b311.target import CLOSED, STILL_OPEN
from benchmarks.next_model.tracking import cutoffs_ns, utc_ns
from benchmarks.request_signals import common, department_state, place, report_fields
from benchmarks.request_signals.baselines import supportable_status
from benchmarks.request_signals.common import REFERENCE, RELEASED
from benchmarks.request_signals.counting import EDGES, Level, Replay, stack

FOLDER = common.REPORTS / "still_open"
AGES = (1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 14.0, 21.0, 30.0)
HORIZONS = (1.0, 3.0, 7.0)
OTHER_HORIZONS = (2.0, 14.0, 30.0)                 # reported, not part of the score
MEDIAN_GRID = (0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 10.0, 14.0, 21.0, 30.0, 45.0, 60.0)
ROUNDS = 400
TIE_PCT = 0.1
RESCALE_DAYS, RESCALE_MIN_ROWS, RESCALE_RANGE = 56, 200, (0.5, 1.5)
NO_END = np.iinfo("int64").min          # how a missing moment is stored
DAY_NS = 86_400_000_000_000
QUEUE = ["q_open_on_record", "q_filed_before_and_open", "q_share_filed_before", "q_closed_this_old_7d", "q_closed_this_old_28d", "q_weekly_rate_this_old"]
PLACE = ["in_open_space", "filed_in_app"]
UNIT = [f"{prefix}_{column}" for prefix, _ in department_state.LEVELS for column in department_state.UNIT_COLUMNS]
DELAY_BANDS = ((0.5, 1.01, "more than half of its service is still open this long"), (0.2, 0.5, "a fifth to a half"), (0.05, 0.2, "one in twenty to a fifth"),
               (-0.01, 0.05, "fewer than one in twenty"))
SUPPORT_BANDS = ((0, 30, "under 30"), (30, 100, "30 to 99"), (100, 300, "100 to 299"), (300, 1000, "300 to 999"), (1000, float("inf"), "1,000 or more"))
EVERY_SERVICE = "counting: every service together, given still open"
BY_DELAY = "counting: service and weekday, rescaled by how unusual the wait is"


# ---------------------------------------------------------------------------
# The curve between its points
# ---------------------------------------------------------------------------

def at_time(closed: np.ndarray, exits: np.ndarray, t: float) -> Tuple[np.ndarray, np.ndarray]:
    """The share closed and the share still open ``t`` days after filing, for curves given at the twenty points.

    Inside an interval the chance of ending per day is taken as constant: the open share falls geometrically from
    its value at one point to its value at the next, and closures arrive in proportion to that fall. At a point of
    the curve this returns the curve. Before the first point (one hour) the same rule starts from "all open", and
    after the last (90 days) the curve is held.
    """
    closed = np.asarray(closed, dtype="float64"); exits = np.asarray(exits, dtype="float64")
    still = 1.0 - closed - exits
    if t >= EDGES[-1]:
        return closed[:, -1], np.clip(still[:, -1], 0.0, 1.0)
    k = int(np.searchsorted(EDGES, t, side="right"))                # the first point after t
    left_t = EDGES[k - 1] if k > 0 else 0.0
    c0 = closed[:, k - 1] if k > 0 else np.zeros(len(closed)); s0 = still[:, k - 1] if k > 0 else np.ones(len(closed))
    c1, s1 = closed[:, k], still[:, k]
    share = (t - left_t) / (EDGES[k] - left_t)
    if share <= 0:
        return c0, np.clip(s0, 0.0, 1.0)
    s0c, s1c = np.clip(s0, 1e-12, 1.0), np.clip(s1, 1e-12, 1.0)
    s_t = s0c * (s1c / s0c) ** share
    fall = s0c - s1c
    with np.errstate(invalid="ignore", divide="ignore"):
        part = np.where(fall > 1e-12, (s0c - s_t) / fall, share)      # with no fall in the open share, closures are spread evenly
    return c0 + (c1 - c0) * part, np.clip(s_t, 0.0, 1.0)


def chance_from_here(closed: np.ndarray, exits: np.ndarray, age: float, horizon: float, floor: float = 1e-6) -> np.ndarray:
    """The chance of being closed within ``horizon`` more days, for a request known to be open at ``age`` days.

    Missing where the curve says that nothing is left open at that age: there is then no ratio to take, and the
    caller uses a coarser curve.
    """
    c_now, s_now = at_time(closed, exits, age)
    c_then, _ = at_time(closed, exits, age + horizon)
    with np.errstate(invalid="ignore", divide="ignore"):
        chance = (c_then - c_now) / s_now
    return np.where(s_now >= floor, np.clip(chance, 0.0, 1.0), np.nan)


def given_still_open(closed: np.ndarray, exits: np.ndarray, age: np.ndarray, horizon: float,
                     coarser_closed: np.ndarray, coarser_exits: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The chance of closing within ``horizon`` more days for rows of several ages, each from its own pair of curves.

    ``age`` holds the age of every row. Where a row's curve says that nothing is left open at that age, the coarser
    curve of the same row is used, and the second array returned marks those rows. A row for which neither curve has
    anything left open gets zero.
    """
    age = np.asarray(age, dtype="float64")
    chance = np.full(len(age), np.nan)
    used_coarser = np.zeros(len(age), dtype=bool)
    for a in np.unique(age):
        m = np.flatnonzero(age == a)
        mine = chance_from_here(closed[m], exits[m], float(a), horizon)
        gone = np.isnan(mine)
        if gone.any():
            mine[gone] = chance_from_here(coarser_closed[m[gone]], coarser_exits[m[gone]], float(a), horizon)
            used_coarser[m[gone]] = True
        chance[m] = np.nan_to_num(mine, nan=0.0)
    return chance, used_coarser


# ---------------------------------------------------------------------------
# Who is still open, and when they ask
# ---------------------------------------------------------------------------

def landmark_rows(time_days: np.ndarray, state: np.ndarray, follow: np.ndarray, ages: Sequence[float] = AGES) -> pd.DataFrame:
    """One row per request and age at which it was still open: neither closed nor handed off, and watched that long."""
    pieces = []
    for age in ages:
        still = ((state == STILL_OPEN) & (follow >= age)) | ((state != STILL_OPEN) & (time_days > age))
        index = np.flatnonzero(still)
        pieces.append(pd.DataFrame({"row": index, "age": age}))
    return pd.concat(pieces, ignore_index=True)


def answers(table: pd.DataFrame, time_days: np.ndarray, state: np.ndarray, follow: np.ndarray, horizons: Sequence[float] = HORIZONS) -> pd.DataFrame:
    """For each landmark row and horizon: 1 if closed within that many more days, 0 if not, missing if it could not be watched that long."""
    out = {}
    row, age = table["row"].to_numpy(), table["age"].to_numpy()
    for h in horizons:
        y = ((state[row] == CLOSED) & (time_days[row] <= age + h)).astype("float64")
        y[follow[row] < age + h] = np.nan
        out[f"y{int(h)}"] = y
    return pd.DataFrame(out)


def queue_features(service: np.ndarray, opened_ns: np.ndarray, ended_ns: np.ndarray, closed: np.ndarray, duration_days: np.ndarray,
                   q_case: np.ndarray, q_age: np.ndarray, q_cutoff_ns: np.ndarray) -> pd.DataFrame:
    """Where a request stands in its service's queue, from what was on record at a cutoff.

    ``service``, ``opened_ns``, ``ended_ns`` (``NO_END`` where the request has no end on record), ``closed`` (ended by
    a closure, not a hand-off) and ``duration_days`` describe every request. Each query is a request (``q_case``), the
    age it is asked at and the cutoff of what the City had published. Only requests filed up to the cutoff and endings
    up to the cutoff are counted, so anything that happens later cannot change a row.

    q_open_on_record          requests of the service filed by the cutoff and not ended by it
    q_filed_before_and_open   of those, the ones filed before this request
    q_share_filed_before      the second over the first
    q_closed_this_old_7d/28d  requests of the service closed in the 7 or 28 days before the cutoff when they were at
                              least as old as this request is now
    q_weekly_rate_this_old    closed this old in 7 days / (those + filed before and open): the weekly pace at which
                              the service has been clearing requests of this age
    """
    service = np.asarray(service); q_case = np.asarray(q_case); q_age = np.asarray(q_age, dtype="float64"); q_cutoff_ns = np.asarray(q_cutoff_ns, dtype="int64")
    n_q = len(q_case)
    on_record = np.zeros(n_q); before_open = np.zeros(n_q); old7 = np.zeros(n_q); old28 = np.zeros(n_q)
    q_service = service[q_case]
    for s in np.unique(q_service):
        mine = np.flatnonzero(service == s)
        order = np.argsort(opened_ns[mine], kind="stable")
        mine = mine[order]
        opened_s, ended_s = opened_ns[mine], ended_ns[mine]
        has_end = ended_s != NO_END
        closed_s = closed[mine] & has_end
        queries = np.flatnonzero(q_service == s)
        own_opening = opened_ns[q_case[queries]]
        cutoff = q_cutoff_ns[queries]
        filed_before = np.searchsorted(opened_s, np.minimum(own_opening, cutoff), side="left")      # on record, and filed before this one
        for c in np.unique(cutoff):
            sel = np.flatnonzero(cutoff == c)
            ended_positions = np.flatnonzero(has_end & (ended_s <= c))                             # in filing order, so already ascending
            filed_by_cutoff = int(np.searchsorted(opened_s, c, side="right"))
            ended_by_cutoff = int(np.searchsorted(ended_positions, filed_by_cutoff, side="left"))
            on_record[queries[sel]] = filed_by_cutoff - ended_by_cutoff
            before_open[queries[sel]] = filed_before[sel] - np.searchsorted(ended_positions, filed_before[sel], side="left")
        for age in np.unique(q_age[queries]):
            sel = np.flatnonzero(q_age[queries] == age)
            ends = np.sort(ended_s[closed_s & (duration_days[mine] >= age)])
            upto = np.searchsorted(ends, cutoff[sel], side="right")
            old7[queries[sel]] = upto - np.searchsorted(ends, cutoff[sel] - 7 * DAY_NS, side="right")
            old28[queries[sel]] = upto - np.searchsorted(ends, cutoff[sel] - 28 * DAY_NS, side="right")
    return pd.DataFrame({"q_open_on_record": on_record, "q_filed_before_and_open": before_open,
                         "q_share_filed_before": before_open / np.maximum(on_record, 1.0),
                         "q_closed_this_old_7d": old7, "q_closed_this_old_28d": old28,
                         "q_weekly_rate_this_old": old7 / np.maximum(old7 + before_open, 1.0)})


def old_enough(service: np.ndarray, opened_ns: np.ndarray, q_case: np.ndarray, q_age: np.ndarray, q_cutoff_ns: np.ndarray) -> np.ndarray:
    """For each query: how many requests of the same service had been filed at least ``age`` days before the cutoff.

    Those are the requests that could have been seen reaching this age by then. Times the share of the service still
    open at this age, it is how many earlier requests stand behind the forecast for a request this old.
    """
    service = np.asarray(service); q_case = np.asarray(q_case)
    reach = np.asarray(q_cutoff_ns, dtype="int64") - np.rint(np.asarray(q_age, dtype="float64") * DAY_NS).astype("int64")
    out = np.zeros(len(q_case))
    q_service = service[q_case]
    for s in np.unique(q_service):
        filed = np.sort(opened_ns[service == s])
        queries = np.flatnonzero(q_service == s)
        out[queries] = np.searchsorted(filed, reach[queries], side="right")
    return out


def unit_state_at(cases: pd.DataFrame, development_end: pd.Timestamp, q_case: np.ndarray, asked: pd.Series, column: str, prefix: str) -> pd.DataFrame:
    """The state of the usual team or department of each asked-about request, as of the asking moment.

    The same arithmetic as ``department_state.unit_features``, read at the cutoff of the asking moment and not of
    the filing. A request counts on its service's usual unit only once the service's first cases were on record.
    """
    cases = cases.reset_index(drop=True)
    service = cases["service_raw"].astype("object").fillna("unknown")
    units = department_state.usual_unit(cases, column)
    unit_of_case = service.map(units["unit"]).fillna(department_state.UNKNOWN_UNIT)
    cutoffs = daily_cutoffs(cases["opened_at"].min(), development_end)
    state = build_state(cases.assign(neighborhood=unit_of_case.to_numpy()), cutoffs, valid_until=development_end)
    cutoff = effective_cutoff(pd.Series(pd.to_datetime(asked)).reset_index(drop=True), state)
    picked = state.neighborhood.reindex(pd.MultiIndex.from_arrays([cutoff, unit_of_case.iloc[q_case].to_numpy()]))
    out = pd.DataFrame({f"{prefix}_{c}": picked[c].to_numpy() for c in department_state.UNIT_COLUMNS})
    known_from = service.iloc[q_case].map(units["known_from"])
    not_yet = (known_from.isna().to_numpy() | (cutoff.to_numpy() <= known_from.to_numpy()))
    out.loc[not_yet, :] = np.nan
    return out


def fold_of(asked: pd.Series, folds) -> np.ndarray:
    """The index of the fold whose two weeks hold each asking moment, or -1."""
    asked = pd.to_datetime(pd.Series(asked)).reset_index(drop=True)
    out = np.full(len(asked), -1, dtype="int64")
    for i, fold in enumerate(folds):
        out[((asked >= fold.train_cutoff) & (asked < fold.test_end)).to_numpy()] = i
    return out


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype="float64"), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def monotone(columns: Sequence[np.ndarray]) -> list:
    """Chances for growing horizons that never fall as the horizon grows."""
    out, top = [], np.zeros(len(columns[0]))
    for column in columns:
        top = np.maximum(top, np.clip(column, 0.0, 1.0))
        out.append(top.copy())
    return out


def pick_comparator(headline: Dict[str, float], *candidates: str, tie_pct: float = TIE_PCT) -> str:
    """Rule 1: the counting forecast with the lowest headline score. ``candidates`` are given from the simplest on,
    and a later one replaces an earlier one only if it is better by more than ``tie_pct`` percent."""
    chosen = candidates[0]
    for name in candidates[1:]:
        if headline[name] < headline[chosen] * (1 - tie_pct / 100.0):
            chosen = name
    return chosen


def recent_ratio(forecast: np.ndarray, happened: np.ndarray, minimum: int = RESCALE_MIN_ROWS, limits: Tuple[float, float] = RESCALE_RANGE,
                 otherwise: float = 1.0) -> float:
    """What happened over what was forecast, on rows whose answer is on record. ``otherwise`` with too few rows, and never outside ``limits``."""
    known = ~np.isnan(happened) & ~np.isnan(forecast)
    if known.sum() < minimum or forecast[known].sum() <= 0:
        return float(otherwise)
    return float(np.clip(happened[known].sum() / forecast[known].sum(), *limits))


def delay_band(still_share: np.ndarray) -> np.ndarray:
    """Which of the four bands of ``DELAY_BANDS`` a wait falls in, by the share of its service still open that long. 0 is the usual wait, 3 the most unusual."""
    share = np.asarray(still_share, dtype="float64")
    out = np.full(len(share), -1, dtype="int64")
    for code, (low, high, _) in enumerate(DELAY_BANDS):
        out[(share > low) & (share <= high)] = code
    return out


def ratio_on(grid: Sequence[float], ratios: Sequence[float], horizons: Sequence[float] = HORIZONS) -> np.ndarray:
    """A rescaling ratio for every point of ``grid`` from the ratios known at ``horizons``: a straight line between two
    known horizons, and the nearest known one before the first and after the last."""
    return np.interp(np.asarray(grid, dtype="float64"), np.asarray(horizons, dtype="float64"), np.asarray(ratios, dtype="float64"))


def median_more_days(closed: np.ndarray, exits: np.ndarray, age: float, grid: Sequence[float] = MEDIAN_GRID, scale=None) -> np.ndarray:
    """After how many more days half of the requests still open at ``age`` are closed, by the curve. Missing where the
    curve does not get there within the last point of ``grid``: the honest answer is then "not within that time".

    ``scale`` multiplies the chance at every point of ``grid`` first (one row for all requests, or one row each). It is
    how the middle is read off a rescaled forecast, so that it agrees with the chances shown beside it."""
    chances = np.column_stack([np.nan_to_num(chance_from_here(closed, exits, age, h), nan=0.0) for h in grid])
    if scale is not None:
        chances = np.clip(chances * np.asarray(scale, dtype="float64"), 0.0, 1.0)
    chances = np.maximum.accumulate(chances, axis=1)
    out = np.full(len(chances), np.nan)
    reached = chances >= 0.5
    first = reached.argmax(axis=1)
    has = reached.any(axis=1)
    days = np.asarray(grid, dtype="float64")
    for i in np.flatnonzero(has):
        k = first[i]
        if k == 0:
            out[i] = days[0] * 0.5 / max(chances[i, 0], 1e-12)                   # reached before the first point: a straight line from zero
        else:
            lower, upper = chances[i, k - 1], chances[i, k]
            out[i] = days[k - 1] + (days[k] - days[k - 1]) * (0.5 - lower) / max(upper - lower, 1e-12)
    return out


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=ROUNDS, help="400 is the setting of the study; fewer is for a trial run only, which writes nothing")
    args = parser.parse_args(argv)
    trial = args.rounds != ROUNDS
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
    started = time.time()
    import lightgbm as lgb

    prep = common.load_new_system(log=lambda m: print(m, flush=True))
    cases, outcomes = prep.cases, prep.outcomes
    stored = common.stored_forecasts("e4_strategies", [REFERENCE, RELEASED], with_curves=True)
    scored_rows = stored[REFERENCE].index.to_numpy()
    time_days = outcomes["time_days"].to_numpy(); state = outcomes["state"].to_numpy(); follow = outcomes["follow_up_days"].to_numpy()
    opened = pd.to_datetime(cases["opened_at"]).reset_index(drop=True)
    service_names = cases["service_raw"].astype("object").fillna("unknown").reset_index(drop=True)
    supportable = supportable_status(prep) == "supported"
    folds = make_folds()

    table = landmark_rows(time_days, state, follow)
    table["asked"] = (opened.iloc[table["row"].to_numpy()] + pd.to_timedelta(table["age"].to_numpy(), unit="D")).to_numpy()
    table = table[table["asked"] < FINAL_HOLDOUT_START].reset_index(drop=True)
    table = pd.concat([table, answers(table, time_days, state, follow)], axis=1)
    row = table["row"].to_numpy(); age = table["age"].to_numpy()
    asked = pd.to_datetime(table["asked"])
    table["fold"] = fold_of(asked, folds)
    in_scored = np.isin(row, scored_rows)
    all_known = table[[f"y{int(h)}" for h in HORIZONS]].notna().all(axis=1).to_numpy()
    evaluate = in_scored & supportable[row] & all_known & (table["fold"].to_numpy() >= 0)
    print(f"{len(table):,} landmark rows from {len(np.unique(row)):,} requests; {int(evaluate.sum()):,} are scored", flush=True)

    # ---- counting forecasts, as of the morning of asking ----------------------------------------------------------
    t = time.time()
    mornings = daily_cutoffs(opened.min(), FINAL_HOLDOUT_START)
    replay = Replay(prep, row, mornings, forecast_at=asked)
    closed_s, exit_s = replay.nested([], recent_half_life=28.0, recent_strength=200.0, with_exits=True)
    weekday = Level("weekday of filing", opened.dt.dayofweek.to_numpy(dtype="int64"), 7)
    closed_w, exit_w = replay.nested([weekday], recent_half_life=28.0, recent_strength=200.0, with_exits=True)
    everything = copy.copy(prep)
    everything.cases = cases.assign(service_raw="every service")
    closed_e, exit_e = Replay(everything, row, mornings, forecast_at=asked).nested([], recent_half_life=28.0, recent_strength=200.0, with_exits=True)
    neighborhood = replay.column_level("neighborhood", cases["neighborhood"])
    closed_n, exit_n = replay.nested([neighborhood], recent_half_life=28.0, recent_strength=200.0, with_exits=True)
    closed_wn, exit_wn = replay.nested([weekday, neighborhood], recent_half_life=28.0, recent_strength=200.0, with_exits=True, mornings_per_pass=8)
    print(f"  five curves replayed for every row in {time.time() - t:.0f} s", flush=True)

    names = {"plain": "counting: service curve, given still open", "weekday": "counting: service and weekday of filing, given still open",
             "rescaled": "counting: service and weekday, rescaled to the last eight weeks",
             "neighborhood": "counting: service and neighborhood, given still open",
             "weekday_neighborhood": "counting: service, weekday and neighborhood, rescaled to the last eight weeks",
             "blend": "released blend as of filing, given still open", "as_new": "mistake: the new-request forecast shown again",
             "original": "mistake: the original forecast for the same day"}
    forecasts: Dict[str, list] = {}
    others: Dict[str, Dict[float, np.ndarray]] = {}          # the counting forecasts at the horizons that are reported and not scored
    medians: Dict[str, np.ndarray] = {}
    fell_back = 0

    def conditional(c: np.ndarray, x: np.ndarray, horizon: float, count_fallbacks: bool = False) -> np.ndarray:
        """The chance of closing within ``horizon`` more days for every landmark row, from one pair of curves."""
        nonlocal fell_back
        p, used_all_services = given_still_open(c, x, age, horizon, closed_e, exit_e)     # where a curve has nothing left open: the curve of all services
        if count_fallbacks:
            fell_back += int(evaluate[used_all_services].sum())
        return p

    for key, (c, x) in (("plain", (closed_s, exit_s)), ("weekday", (closed_w, exit_w))):
        forecasts[names[key]] = monotone([conditional(c, x, h, count_fallbacks=(key == "plain" and h == HORIZONS[0])) for h in HORIZONS])
        others[names[key]] = {h: conditional(c, x, h) for h in OTHER_HORIZONS}
        middle = np.full(len(table), np.nan)
        for a in AGES:
            m = np.flatnonzero(age == a)
            middle[m] = median_more_days(c[m], x[m], a)
        medians[names[key]] = middle
    forecasts[EVERY_SERVICE] = monotone([conditional(closed_e, exit_e, h) for h in HORIZONS])
    as_new, original, still_share = [], [], np.full(len(table), np.nan)
    for h in HORIZONS:
        fresh = np.full(len(table), np.nan); first = np.full(len(table), np.nan)
        for a in AGES:
            m = age == a
            fresh[m] = at_time(closed_s[m], exit_s[m], h)[0]
            first[m] = at_time(closed_s[m], exit_s[m], a + h)[0]
            still_share[m] = at_time(closed_s[m], exit_s[m], a)[1]
        as_new.append(fresh); original.append(first)
    forecasts[names["as_new"]] = as_new; forecasts[names["original"]] = original

    # ---- the weekday forecast, rescaled to what the last eight weeks showed ------------------------------------------------
    fold_index = table["fold"].to_numpy()
    asked_ns = asked.to_numpy().astype("datetime64[ns]")

    def on_record(fold, horizon: float, last_days=None) -> np.ndarray:
        """Landmark rows whose answer for this horizon was on record a day before the fold began (rule 3)."""
        known_by = np.datetime64(fold.train_cutoff - pd.Timedelta(days=1 + horizon))
        mask = asked_ns <= known_by
        if last_days is not None:
            mask &= asked_ns > known_by - np.timedelta64(int(last_days), "D")
        return mask

    def rescale(columns: list, within=None) -> Tuple[list, list]:
        """A forecast multiplied, fold by fold and horizon by horizon, by what happened over what it said in the eight weeks before the fold.

        With ``within`` (a code per row) the ratio is taken separately for the rows of each code, and is the fold's
        overall ratio where a code has too few rows on record.
        """
        out, used = [column.copy() for column in columns], []
        for i, h in enumerate(HORIZONS):
            y_h = table[f"y{int(h)}"].to_numpy()
            for k, fold in enumerate(folds):
                recent = on_record(fold, h, RESCALE_DAYS) & supportable[row]
                ratio = recent_ratio(columns[i][recent], y_h[recent])
                used.append(ratio)
                if within is None:
                    out[i][fold_index == k] = np.clip(columns[i][fold_index == k] * ratio, 0.0, 1.0)
                    continue
                for code in np.unique(within):
                    mine = recent & (within == code)
                    own = recent_ratio(columns[i][mine], y_h[mine], otherwise=ratio)
                    sel = (fold_index == k) & (within == code)
                    out[i][sel] = np.clip(columns[i][sel] * own, 0.0, 1.0)
        return monotone(out), used

    forecasts[names["rescaled"]], ratios = rescale(forecasts[names["weekday"]])
    print(f"  rescaling ratios over the folds and horizons: {min(ratios):.2f} to {max(ratios):.2f}", flush=True)     # safe: ratios of sums over hundreds of rows or more, or exactly 1

    # The middle of the remaining time read off the rescaled forecast: each fold's three ratios, stretched over the grid of further days.
    by_fold = np.asarray(ratios, dtype="float64").reshape(len(HORIZONS), len(folds)).T
    grid_ratio = np.vstack([ratio_on(MEDIAN_GRID, by_fold[k]) for k in range(len(folds))] + [np.ones(len(MEDIAN_GRID))])     # the last row is for rows outside every fold
    rescaled_middle = np.full(len(table), np.nan)
    for a in AGES:
        m = np.flatnonzero(age == a)
        rescaled_middle[m] = median_more_days(closed_w[m], exit_w[m], a, scale=grid_ratio[fold_index[m]])

    # ---- does the neighborhood change the answer? Added after the first full run, and no candidate under rule 1 ------------------
    forecasts[names["neighborhood"]] = monotone([conditional(closed_n, exit_n, h) for h in HORIZONS])
    forecasts[names["weekday_neighborhood"]], _ = rescale(monotone([conditional(closed_wn, exit_wn, h) for h in HORIZONS]))

    # ---- rescaled separately by how unusual the wait is. Added after the table by delay, and no candidate under rule 1 ------------
    forecasts[BY_DELAY], _ = rescale(forecasts[names["weekday"]], within=delay_band(still_share))

    # ---- the released recipe's forecast made at filing, given still open -------------------------------------------
    blend = stack(stored[RELEASED])
    position = pd.Index(stored[RELEASED].index.to_numpy()).get_indexer(row)
    has_blend = position >= 0
    at_filing = Replay(prep, row[has_blend], mornings)
    _, exit_f = at_filing.nested([], recent_half_life=28.0, recent_strength=200.0, with_exits=True)
    columns = []
    for h in HORIZONS:
        p = np.full(len(table), np.nan)
        sub_age = age[has_blend]
        values = np.full(int(has_blend.sum()), np.nan)
        for a in AGES:
            m = sub_age == a
            b = blend[position[has_blend][m]]
            x = np.minimum(exit_f[m], 1.0 - b)                      # the two curves come from different models: keep their sum at or under one
            values[m] = chance_from_here(b, x, a, h)
        p[has_blend] = values
        p = np.where(np.isnan(p), forecasts[names["plain"]][HORIZONS.index(h)], p)
        columns.append(p)
    forecasts[names["blend"]] = monotone(columns)

    # ---- inputs known at the moment of asking --------------------------------------------------------------------------
    t = time.time()
    state_table = build_state(cases, mornings, valid_until=FINAL_HOLDOUT_START)
    requests = pd.DataFrame({"service": service_names.iloc[row].to_numpy(), "neighborhood": cases["neighborhood"].astype("object").iloc[row].to_numpy(),
                             "opened_at": asked.to_numpy()})
    features = build_features(requests, state_table).reset_index(drop=True)
    state_columns = [c for c in features.columns if c.startswith(("svc_", "nbhd_", "all_")) or c == "state_age_hours"]
    clock_columns = [c for c in features.columns if c not in state_columns and c not in ("service", "neighborhood")]
    for name in ("service", "neighborhood"):
        features[name] = pd.Categorical(features[name].astype("object"), categories=sorted(pd.unique(features[name].astype("object").dropna()))).codes
    features["age_days"] = age
    for i, h in enumerate(HORIZONS):
        features[f"counting_logit_{int(h)}d"] = logit(forecasts[names["plain"]][i])
        features[f"weekday_logit_{int(h)}d"] = logit(forecasts[names["weekday"]][i])
    features["share_still_open_at_this_age"] = still_share
    cutoff_of_row = information_cutoff(asked)
    each = pd.DatetimeIndex(sorted(cutoff_of_row.unique()))
    cutoff_ns = pd.Series(cutoffs_ns(each), index=each).reindex(cutoff_of_row).to_numpy()
    service_code = pd.Categorical(service_names).codes.astype("int64")
    queue = queue_features(service_code, utc_ns(cases["opened_at_utc"]), utc_ns(cases["closed_at_utc"]), state == CLOSED, time_days, row, age, cutoff_ns)
    labels = place.load_labels(cases["case_id"])
    has_point = labels["has_point"].fillna(False).to_numpy(dtype=bool); inside = labels["in_open_space"].fillna(False).to_numpy(dtype=bool)
    where = np.where(~has_point, np.nan, inside.astype("float64"))
    in_app = (cases["channel_raw"].astype(str) == "BOS311").to_numpy(dtype="float64")       # the label the City's file gives to requests filed in its app
    unit = pd.concat([unit_state_at(cases, FINAL_HOLDOUT_START, row, asked, column, prefix) for prefix, column in department_state.LEVELS], axis=1)
    features = pd.concat([features, queue, unit], axis=1)
    features["in_open_space"] = where[row]; features["filed_in_app"] = in_app[row]
    seen_this_old = old_enough(service_code, utc_ns(cases["opened_at_utc"]), row, age, cutoff_ns) * still_share
    base_inputs = ["service", "neighborhood", "age_days", "share_still_open_at_this_age"] + clock_columns
    input_sets = {"age": base_inputs, "state": base_inputs + state_columns, "queue": base_inputs + state_columns + QUEUE,
                  "place": base_inputs + state_columns + QUEUE + PLACE, "department": base_inputs + state_columns + QUEUE + UNIT}
    print(f"  inputs built in {time.time() - t:.0f} s: {len(clock_columns)} clock, {len(state_columns)} state, {len(QUEUE)} queue, {len(PLACE)} place, {len(UNIT)} team and department",
          flush=True)

    # ---- landmark trees ------------------------------------------------------------------------------------------------
    params = dict(objective="binary", verbose=-1, num_threads=args.threads, seed=42, max_cat_to_onehot=4, cat_smooth=20.0, min_data_per_group=50, **CAREFUL_GBM)
    corrections = "queue, as corrections to the counting forecast"
    variants = {**{name: (inputs, False) for name, inputs in input_sets.items()}, corrections: (input_sets["queue"], True)}
    gains = {}
    for set_name, (inputs, from_counting) in variants.items():
        t = time.time()
        per_h, train_sizes = [], []
        for i, h in enumerate(HORIZONS):
            y_h = table[f"y{int(h)}"].to_numpy()
            use = inputs + [f"counting_logit_{int(h)}d", f"weekday_logit_{int(h)}d"]
            start = features[f"weekday_logit_{int(h)}d"].to_numpy() if from_counting else None
            p = np.full(len(table), np.nan)
            gain = pd.Series(0.0, index=use)
            for k, fold in enumerate(folds):
                train = np.flatnonzero(on_record(fold, h) & ~np.isnan(y_h))
                test = np.flatnonzero((fold_index == k) & evaluate)
                if len(test) == 0:
                    continue
                data = lgb.Dataset(features.iloc[train][use], label=y_h[train], categorical_feature=["service", "neighborhood"], free_raw_data=True,
                                   init_score=None if start is None else start[train])
                model = lgb.train(params, data, num_boost_round=args.rounds)
                if start is None:
                    p[test] = model.predict(features.iloc[test][use])
                else:                                                # the trees learned what to add to the counting forecast's log-odds
                    p[test] = 1.0 / (1.0 + np.exp(-(model.predict(features.iloc[test][use], raw_score=True) + start[test])))
                gain += pd.Series(model.feature_importance(importance_type="gain"), index=use)
                train_sizes.append(len(train))
            per_h.append(p)
            gains[(set_name, h)] = gain
        forecasts[f"landmark trees: {set_name}"] = monotone([np.where(np.isnan(c), 0.0, c) for c in per_h])
        print(f"  trees with the inputs '{set_name}': {len(inputs) + 2} inputs, training rows {min(train_sizes):,} to {max(train_sizes):,}, {time.time() - t:5.1f} s", flush=True)

    # ---- scores ------------------------------------------------------------------------------------------------------------
    y = np.column_stack([table[f"y{int(h)}"].to_numpy() for h in HORIZONS])
    opened_of_row = opened.iloc[row].reset_index(drop=True)

    def loss_of(name: str, horizon=None) -> np.ndarray:
        p = np.column_stack(forecasts[name])
        gaps = (p - y) ** 2
        return gaps.mean(axis=1) if horizon is None else gaps[:, HORIZONS.index(horizon)]

    headline = {name: float(loss_of(name)[evaluate].mean()) for name in forecasts}
    comparator = pick_comparator(headline, names["plain"], names["weekday"], names["rescaled"])
    print(f"\ncomparator by rule 1: {comparator}", flush=True)
    best_trees = "landmark trees: queue"
    forecasts["average of the queue trees and the comparator"] = [(a + b) / 2.0 for a, b in zip(forecasts[best_trees], forecasts[comparator])]
    headline["average of the queue trees and the comparator"] = float(loss_of("average of the queue trees and the comparator")[evaluate].mean())

    def against(name: str, mask: np.ndarray, horizon=None) -> Dict[str, float]:
        out = common.paired_weighted(loss_of(name, horizon)[mask], loss_of(comparator, horizon)[mask], np.ones(int(mask.sum())), opened_of_row[mask])
        return {"vs_comparator_pct": out["difference_pct"], "ci_low_pct": out["ci_low_pct"], "ci_high_pct": out["ci_high_pct"]}

    score_rows, horizon_rows, calibration_rows = [], [], []
    for label, mask in [("all nine ages", evaluate)] + [(f"{int(a)} days", evaluate & (age == a)) for a in AGES]:
        for name in forecasts:
            entry = {"still_open_after": label, "forecast": name, "rows": int(mask.sum()), "score": float(loss_of(name)[mask].mean())}
            if name != comparator:
                entry.update(against(name, mask))
            score_rows.append(entry)
        for i, h in enumerate(HORIZONS):
            for name in forecasts:
                calibration_rows.append({"still_open_after": label, "next_days": int(h), "forecast": name, "rows": int(mask.sum()),
                                         "share_closed": float(y[mask, i].mean()), "average_forecast": float(forecasts[name][i][mask].mean())})
    for h in HORIZONS:
        for name in forecasts:
            entry = {"next_days": int(h), "forecast": name, "rows": int(evaluate.sum()), "score": float(loss_of(name, h)[evaluate].mean())}
            if name != comparator:
                entry.update(against(name, evaluate, h))
            horizon_rows.append(entry)
    scores, by_horizon, calibration = pd.DataFrame(score_rows), pd.DataFrame(horizon_rows), pd.DataFrame(calibration_rows)

    cohort_rows = []
    for a in AGES:
        m = evaluate & (age == a)
        cohort_rows.append({"still_open_after_days": int(a), "requests": int(m.sum()), **{f"closed_within_next_{int(h)}_days": float(y[m, i].mean()) for i, h in enumerate(HORIZONS)},
                            "what_a_new_request_is_told_for_7_days": float(forecasts[names["as_new"]][2][m].mean())})
    cohorts = pd.DataFrame(cohort_rows)

    service_rows = []
    svc = service_names.iloc[row].to_numpy()
    large_services = [name for name, count in pd.Series(svc[evaluate]).value_counts().items() if count >= 300]
    for name in large_services:
        m = evaluate & (svc == name)
        out = common.paired_weighted(loss_of(best_trees)[m], loss_of(comparator)[m], np.ones(int(m.sum())), opened_of_row[m])
        service_rows.append({"service": name, "rows": int(m.sum()), "closed_within_next_7_days": float(y[m, 2].mean()),
                             "new_request_forecast_for_7_days": float(forecasts[names["as_new"]][2][m].mean()),
                             "counting_forecast": float(forecasts[comparator][2][m].mean()), "queue_trees_forecast": float(forecasts[best_trees][2][m].mean()),
                             "comparator_score": out["reference"], "queue_trees_vs_comparator_pct": out["difference_pct"], "ci_low_pct": out["ci_low_pct"], "ci_high_pct": out["ci_high_pct"]})
    by_service = pd.DataFrame(service_rows)

    channel_rows = []
    channel = np.where(in_app[row] == 1.0, "filed in the app", "phoned in or other")
    for value in ("filed in the app", "phoned in or other"):
        m = evaluate & (channel == value)
        for name in (comparator, best_trees, names["blend"], names["as_new"]):
            entry = {"channel": value, "forecast": name, "rows": int(m.sum()), "closed_within_next_7_days": float(y[m, 2].mean()),
                     "average_forecast_for_7_days": float(forecasts[name][2][m].mean()), "score": float(loss_of(name)[m].mean())}
            if name != comparator:
                entry.update(against(name, m))
            channel_rows.append(entry)
    by_channel = pd.DataFrame(channel_rows)

    # ---- unusually delayed requests, and how much history stands behind an answer -------------------------------------------------
    def banded(bands, value: np.ndarray, column: str, pooled: bool) -> pd.DataFrame:
        out_rows = []
        for low, high, label in bands:
            m = evaluate & (value > low) & (value <= high) if not pooled else evaluate & (value >= low) & (value < high)
            entry = {column: label, "rows": int(m.sum())}
            if m.sum() >= common.SMALL_GROUP:
                entry.update({"closed_within_next_7_days": float(y[m, 2].mean()), "comparator_forecast_for_7_days": float(forecasts[comparator][2][m].mean()),
                              "comparator_score": float(loss_of(comparator)[m].mean())})
                found = against(best_trees, m)
                entry.update({"queue_trees_vs_comparator_pct": found["vs_comparator_pct"], "trees_ci_low_pct": found["ci_low_pct"], "trees_ci_high_pct": found["ci_high_pct"]})
                found = against(BY_DELAY, m)
                entry.update({"by_delay_forecast_for_7_days": float(forecasts[BY_DELAY][2][m].mean()), "by_delay_vs_comparator_pct": found["vs_comparator_pct"],
                              "by_delay_ci_low_pct": found["ci_low_pct"], "by_delay_ci_high_pct": found["ci_high_pct"]})
                if pooled:                       # is the service's own curve better than one curve for every service, with this much history behind it?
                    versus = common.paired_weighted(loss_of(comparator)[m], loss_of(EVERY_SERVICE)[m], np.ones(int(m.sum())), opened_of_row[m])
                    entry.update({"every_service_score": versus["reference"], "comparator_vs_every_service_pct": versus["difference_pct"],
                                  "pooled_ci_low_pct": versus["ci_low_pct"], "pooled_ci_high_pct": versus["ci_high_pct"]})
            out_rows.append(entry)
        return pd.DataFrame(out_rows)

    delayed = banded(DELAY_BANDS, still_share, "how_unusual_the_wait_is", pooled=False)
    support = banded(SUPPORT_BANDS, seen_this_old, "earlier_requests_still_open_this_long", pooled=True)

    # ---- the horizons that are reported and not scored: the next 2, 14 and 30 days ---------------------------------------------
    extra = answers(table, time_days, state, follow, OTHER_HORIZONS)
    could_be_scored = in_scored & supportable[row] & (fold_index >= 0)
    other_rows = []
    for a in AGES:
        for h in OTHER_HORIZONS:
            y_h = extra[f"y{int(h)}"].to_numpy()
            m = could_be_scored & (age == a) & ~np.isnan(y_h)
            entry = {"still_open_after_days": int(a), "next_days": int(h), "rows": int(m.sum())}
            if m.any():
                entry["share_closed"] = float(y_h[m].mean())
                for key in ("plain", "weekday"):
                    p = others[names[key]][h][m]
                    entry[f"{key}_counting_forecast"] = float(p.mean()); entry[f"{key}_counting_score"] = float(((p - y_h[m]) ** 2).mean())
            other_rows.append(entry)
    other_horizons = pd.DataFrame(other_rows)

    # ---- how much longer: the middle of the remaining time, where it can be given ---------------------------------------------
    y30 = extra["y30"].to_numpy()
    remaining = np.where(state[row] == CLOSED, time_days[row] - age, np.inf)                 # more days until closure, for requests the City closed
    forecast_middle = medians[names["weekday"]]
    time_rows = []
    for name in ["every service"] + large_services:
        for a in AGES:
            m = could_be_scored & (age == a) & ~np.isnan(y30) & ((svc == name) if name != "every service" else True)
            entry = {"service": name, "still_open_after_days": int(a), "rows": int(m.sum())}
            if m.any():
                for h in (7.0, 14.0, 30.0):
                    entry[f"share_closed_within_{int(h)}_more_days"] = float((remaining[m] <= h).mean())
                entry["median_more_days"] = float(np.median(remaining[m])) if (remaining[m] <= 30.0).mean() >= 0.5 else np.nan
                given = m & ~np.isnan(forecast_middle) & (forecast_middle <= 30.0)       # the curve names a middle that the 30 days of watching can check
                entry["_with_forecast_middle"] = int(given.sum())
                entry["share_with_a_forecast_middle_within_30_days"] = float(given.sum() / m.sum())
                entry["_closed_by_the_forecast_middle"] = int((remaining[given] <= forecast_middle[given]).sum())
                entry["share_closed_by_the_forecast_middle"] = float((remaining[given] <= forecast_middle[given]).mean()) if given.any() else np.nan
                entry["typical_forecast_middle_more_days"] = float(np.median(forecast_middle[given])) if given.any() else np.nan
                named = m & ~np.isnan(rescaled_middle) & (rescaled_middle <= 30.0)       # the same for the middle read off the rescaled forecast
                entry["_with_rescaled_middle"] = int(named.sum())
                entry["share_with_a_rescaled_middle_within_30_days"] = float(named.sum() / m.sum())
                entry["_closed_by_the_rescaled_middle"] = int((remaining[named] <= rescaled_middle[named]).sum())
                entry["share_closed_by_the_rescaled_middle"] = float((remaining[named] <= rescaled_middle[named]).mean()) if named.any() else np.nan
                entry["typical_rescaled_middle_more_days"] = float(np.median(rescaled_middle[named])) if named.any() else np.nan
            time_rows.append(entry)
    remaining_time = pd.DataFrame(time_rows)

    input_rows = []
    groups = {"the counting forecasts": [f"counting_logit_{int(h)}d" for h in HORIZONS] + [f"weekday_logit_{int(h)}d" for h in HORIZONS] + ["share_still_open_at_this_age"],
              "age": ["age_days"], "service": ["service"], "neighborhood": ["neighborhood"], "clock of the asking moment": clock_columns, "system state": state_columns,
              "queue": QUEUE, "place and channel": PLACE, "usual team and department": UNIT}
    for (set_name, h), gain in gains.items():
        total = float(gain.sum())
        for group, members in groups.items():
            input_rows.append({"inputs": set_name, "next_days": int(h), "group": group, "share_of_what_the_trees_learn": float(gain.reindex(members).fillna(0.0).sum() / total) if total else 0.0})
    inputs_table = pd.DataFrame(input_rows)

    # ---- written under the rule, then shown from what was written ---------------------------------------------------------------
    folder = common.OUTPUTS / "still_open_trial" if trial else FOLDER
    folder.mkdir(parents=True, exist_ok=True)

    def put(table_: pd.DataFrame, name: str) -> pd.DataFrame:
        return common.write(table_, folder, name, spec=report_fields.REGISTRY[f"still_open/{name}.csv"])

    def key(name: str) -> str:
        return common.report_name(folder, name)

    scores = put(scores, "scores"); by_horizon = put(by_horizon, "by_horizon"); calibration = put(calibration, "calibration"); cohorts = put(cohorts, "cohorts")
    by_service = put(by_service, "by_service"); by_channel = put(by_channel, "by_channel"); other_horizons = put(other_horizons, "other_horizons")
    remaining_time = put(remaining_time, "remaining_time"); inputs_table = put(inputs_table, "inputs")
    delayed = put(delayed, "delayed"); support = put(support, "support")

    view = scores[scores["still_open_after"] == "all nine ages"][["forecast", "rows", "score", "vs_comparator_pct", "ci_low_pct", "ci_high_pct"]]
    print("\nall nine ages, mean squared gap over the next 1, 3 and 7 days"); common.show(view, view_of=key("scores"))
    print("\n% against the comparator by age")
    common.show(scores.pivot(index="forecast", columns="still_open_after", values="vs_comparator_pct")[[f"{int(a)} days" for a in AGES]], view_of=key("scores"), index=True)
    print("\n% against the comparator by horizon, all ages"); common.show(by_horizon.pivot(index="forecast", columns="next_days", values="vs_comparator_pct"), view_of=key("by_horizon"), index=True)
    print("\nwho is still open, and what happens next"); common.show(cohorts, view_of=key("cohorts"))
    everyone = calibration[calibration["still_open_after"] == "all nine ages"]
    print("\naverage forecast and share closed, all ages")
    common.show(everyone.pivot(index="forecast", columns="next_days", values="average_forecast"), view_of=key("calibration"), index=True)
    common.show(everyone.drop_duplicates("next_days")[["next_days", "rows", "share_closed"]], view_of=key("calibration"))
    print("\nby service"); common.show(by_service, view_of=key("by_service"))
    print("\nby channel"); common.show(by_channel, view_of=key("by_channel"))
    print("\nby how unusual the wait is for its service"); common.show(delayed, view_of=key("delayed"))
    print("\nby how many earlier requests of the service had stayed open this long"); common.show(support, view_of=key("support"))
    print("\nthe next 2, 14 and 30 days"); common.show(other_horizons, view_of=key("other_horizons"))
    print("\nhow much longer, every service"); common.show(remaining_time[remaining_time["service"] == "every service"], view_of=key("remaining_time"))
    print("\nwhat the queue trees learn from")
    common.show(inputs_table[inputs_table["inputs"] == "queue"].pivot(index="group", columns="next_days", values="share_of_what_the_trees_learn"), view_of=key("inputs"), index=True)
    print(f"\nrows where the service curve had nothing left open and the all-services curve was used: {common.count_text(fell_back)}")      # safe: count_text holds back 1 to 10

    if trial:
        print(f"trial run with {args.rounds} rounds: its tables are private, in outputs/. {time.time() - started:.0f} s")       # safe: a setting and a timing
        return 0
    top = scores[scores["still_open_after"] == "all nine ages"].set_index("forecast")
    common.record_run("still_open", prep.snapshot,
                      {"ages": list(AGES), "horizons": list(HORIZONS), "rounds": args.rounds, "tree_settings": CAREFUL_GBM, "input_sets": {k: len(v[0]) + 2 for k, v in variants.items()},
                       "comparator_rule": f"lowest headline score of the three counting forecasts; the simpler one within {TIE_PCT}%"},
                      {"comparator": comparator, "scored_rows": int(evaluate.sum()), "headline_scores": {k: round(v, 6) for k, v in headline.items()},
                       "vs_comparator_pct": {k: (None if pd.isna(v) else round(float(v), 3)) for k, v in pd.to_numeric(top["vs_comparator_pct"], errors="coerce").items()}},
                      time.time() - started)
    print(f"done in {time.time() - started:.0f} s")                              # safe: a timing
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
