"""What a resident whose request is already open can be told, and how good each line is.

Development requests only. Exploratory: the methods here were written after the still-open study had been read,
and they are scored on the requests that study was scored on. Nothing here is a result until it has been checked
on requests that did not exist when it was written.

Why this exists
---------------
The still-open study (``still_open.py``) chose a counting forecast as its comparator and found two things wrong
with it: without a correction it says about a fifth too much, and for requests that have waited unusually long it
says about twice too much. The protocol's rehearsal found the same in other words: of requests still open after a
day, 20.5% were closed by day 3 where the shared forecast said 28.3%. This script asks why, tries two repairs,
and measures what the page would actually show: a number of days, a sentence, or nothing.

Who is asked about
------------------
The moments of the still-open study: every supportable request of the scored period that was still open 1, 2, 3,
5, 7, 10, 14, 21 or 30 days after filing, asked at the clock time of filing that many days later. The comparator
is recomputed here exactly as there, and the run stops if its score is not the published one.

Four forecasts
--------------
comparator      counting by service and weekday of filing, given still open, times one ratio per question (what
                happened over what it said in the eight weeks before the fold). The still-open study's choice.
by service      the same counting forecast, with the ratio taken where the request is: for its service and its
and age         age, pulled toward the ratio of its usual department at that age, pulled toward the ratio of all
                services at that age, pulled toward the fold's one ratio. Each level counts as PRIOR_EVENTS
                expected closings of the level above. "Age-specific recalibration with pooling."
by forecast     the same counting forecast, with the ratio taken by how high the forecast is (eight bands, each
level           pulled toward the fold's one ratio). Added after a trial run's reliability table showed the
                comparator saying too much mostly where it says a lot. The usual repair of a miscalibrated
                forecast, and chosen on the requests it is scored on.
recent pace     no curve at all for the level: for the request's service, the closings of the last eight weeks
                among requests of each age, over the request-days spent at that age in those weeks. A period
                life table. Each band of further days (0-1, 1-3, 3-7, 7-14, 14-30) is pulled toward what the
                comparator implies for it as if PRIOR_REQUESTS requests had passed through the band at that
                rate. Hand-offs end a request's time in a band and are otherwise left out.

Fixed before the first run that wrote a table: the eight weeks (the still-open study's own window), PRIOR_EVENTS
= 20, PRIOR_REQUESTS = 50, ratios kept within 0.1 to 3, the five bands of further days, the rounding of the
displayed number, four rule sets of the coverage table. None was tuned.

Changed after the first recorded run (commit c3af8bd), and why. Three tables of that run were regrouped before
anything was published, because a count under 11 could be worked out from them by subtraction: the crossed table
had a cell under 11 whose row and column totals are in the still-open study's tables, the worded numbers of days
had a wording under 11 beside the total of all wordings, and a service's three periods had a share held back
beside that service's published share for the whole period. They are now three bands by three, "1 to 3 days" as
one wording, and only services with all three periods fit to show. A fifth rule set was added at the same time
(the delay rule with a floor of 100 earlier requests), after the tables showed the history rule of 300 adding
refusals and no accuracy.

Rule sets are groups of moments that lie inside one another, so two rows that differ only in their rules can be
subtracted from each other. The delay rule alone and the fifth rule set differ by a few hundred moments, and by
far fewer once they are split by what the page would show. The delay rule alone is therefore computed and not
published, and the worded days and the worded chances are published for the proposed rules only. The four
measures of a worded number of days are taken on one set of moments, those watched for three times the stated
time, so that their counts do not differ by a handful of moments watched a little less. Before anything is written
``small_differences`` looks at every pair of published rows that differ only in their rules or in how long the
moments had to be watched. The run stops if the moments, the closings or the non-closings by which one exceeds
the other number 1 to 10.

Why the counting forecast says too much (the hypothesis the tables test)
-------------------------------------------------------------------------
A closing curve is counted point by point: the share closed by day 7 comes from requests at least 7 days old, the
share closed by day 30 from requests at least 30 days old. Each point can be right within the product's
tolerance while the steps between points are too large, because a later point always rests on older requests than
an earlier one. A forecast for an open request is a step divided by what is left, so an error of a point or two
in a step becomes an error of a quarter in the answer. ``increments.csv`` measures the steps, and "recent pace"
is the forecast that does not take steps of a curve at all.

Tables in reports/request_signals/open_answer/
----------------------------------------------
scores.csv            the four forecasts on the next 1, 3 and 7 days, on 14 days and on 30 days, for all moments
                      and by how unusual the wait is, by how much history stands behind it, and by age
reliability.csv       by band of the forecast: what was said and what happened
delay_by_history.csv  the two groupings of the still-open study, crossed
ratios_by_fold.csv    fold by fold: the ratio the comparator took from the eight weeks before, and the ratio that held
by_period.csv         the same two ratios before, during and after the six weeks of the rehearsal, for each large service
increments.csv        the steps of the service curve at filing against what happened, for the rehearsal's window
rehearsal_cohorts.csv the protocol's five still-open cohorts on the rehearsal's window, under every forecast
shown.csv             what the page would show under each set of rules: a number of days, no number of days, or
                      no estimate, with how many moments get each and how the 7-day chance held up
days_shown.csv        the rounded number of days as worded: closed by then, by half, by twice and by three times
                      the stated time, on the moments watched for three times the stated time
chance_words.csv      "about N in 10 are closed within a week" and "within a month": the words against what happened
wait_statement.csv    "N in 10 are closed by now": the stated share against what happened, for every request
stability.csv         the same request at two successive ages: does the stated time slip

Run:  python benchmarks/request_signals/open_answer.py            (add --trial for a private run that records nothing)
"""
import argparse
import copy
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.config import FINAL_HOLDOUT_START
from b311.experiments import make_folds
from b311.features import daily_cutoffs, information_cutoff
from b311.target import CLOSED, STILL_OPEN
from benchmarks.next_model.tracking import cutoffs_ns, utc_ns
from benchmarks.request_signals import common, department_state, report_fields
from benchmarks.request_signals import still_open as so
from benchmarks.request_signals.baselines import supportable_status
from benchmarks.request_signals.common import REFERENCE
from benchmarks.request_signals.counting import EDGES, Level, Replay, stack

FOLDER = common.REPORTS / "open_answer"
AGES = so.AGES
HORIZONS = so.HORIZONS                                  # 1, 3 and 7 more days: the score
LONG = (14.0, 30.0)                                     # reported beside it
ALL_H = HORIZONS + LONG
BANDS = ((0.0, 1.0), (1.0, 3.0), (3.0, 7.0), (7.0, 14.0), (14.0, 30.0))      # further days after the age asked at
WINDOW_DAYS = float(so.RESCALE_DAYS)                    # the eight weeks every recent count looks back
PRIOR_EVENTS = 20.0
PRIOR_REQUESTS = 50.0
RATIO_LIMITS = (0.1, 3.0)
LONGEST_NUMBER = 30.0                                   # no number of days beyond this many more days
HISTORY_RULE = 300.0                                    # the contract's rule 6
HISTORY_FLOOR = 100.0                                   # the floor proposed for contract 0.2
DELAY_RULE = 0.2                                        # the contract's rule 7: at most this share of the service still open
REHEARSAL_WINDOW = (pd.Timestamp("2026-09-28"), pd.Timestamp("2026-11-09"))      # six whole weeks, as rehearse.py says
COHORTS = ((1.0, 3.0), (3.0, 7.0), (5.0, 7.0), (7.0, 14.0), (14.0, 30.0))        # the protocol's pairs: still open after, closed by day
PROTOCOL_FLOOR = 0.02
PUBLISHED_COMPARATOR_SCORE = 0.081289                   # still_open/scores.csv, all nine ages
COMPARATOR, BY_CELL, BY_LEVEL, PACE = "comparator", "by service and age", "by forecast level", "recent pace"
PLAIN, WEEKDAY, SHARED = "service curve, recent weeks counted more", "service and weekday curve", "the protocol's shared forecast"
FORECAST_BANDS = ((0.0, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 0.35), (0.35, 0.50), (0.50, 0.70), (0.70, 1.0001))
STATED_BANDS = ((0.95, 1.0001, "at least 19 in 20 closed by now"), (0.80, 0.95, "4 in 5 to 19 in 20"), (0.50, 0.80, "half to 4 in 5"), (-0.01, 0.50, "under half"))
RULES = ("every moment gets an estimate", "contract 0.1: history and delay rules", "history rule alone", "delay rule alone",
         "contract 0.2: delay rule and a floor of 100 earlier requests")
PUBLISHED_RULES = (RULES[0], RULES[1], RULES[2], RULES[4])          # the delay rule alone differs from the last by too few moments to be shown beside it
WORDED_RULES = (RULES[4],)
CROSS_DELAY = ((0.2, 1.01, "more than a fifth of its service is still open this long"), (0.05, 0.2, "one in twenty to a fifth"), (-0.01, 0.05, "fewer than one in twenty"))
CROSS_HISTORY = ((0.0, 100.0, "under 100"), (100.0, 300.0, "100 to 299"), (300.0, float("inf"), "300 or more"))
LINE_A, LINE_B, LINE_C = "a number of days", "no number of days: most are still open a month on", "no estimate"


# ---------------------------------------------------------------------------
# Pieces that can be checked by hand
# ---------------------------------------------------------------------------

def chain_ratio(forecast: np.ndarray, happened: np.ndarray, use: np.ndarray, codes: Sequence[np.ndarray], prior: float = PRIOR_EVENTS,
                limits: Tuple[float, float] = RATIO_LIMITS, minimum: int = so.RESCALE_MIN_ROWS) -> np.ndarray:
    """What happened over what was forecast, for every row, from the rows in ``use`` that share its cells.

    ``codes`` are whole-number codes per row from the coarsest grouping to the finest, each nested in the one before.
    The ratio of a cell is (closings + prior x the ratio of the cell above) / (forecast closings + prior): a cell with
    no history has its parent's ratio, and a cell with a great deal has its own. The top is the ratio over all rows
    in ``use``, or 1 with fewer than ``minimum`` of them.
    """
    forecast = np.asarray(forecast, dtype="float64"); happened = np.asarray(happened, dtype="float64")
    known = np.asarray(use, dtype=bool) & ~np.isnan(happened) & ~np.isnan(forecast)
    said, came = float(forecast[known].sum()), float(happened[known].sum())
    top = float(np.clip(came / said, *limits)) if known.sum() >= minimum and said > 0 else 1.0
    ratio = np.full(len(forecast), top)
    for code in codes:
        code = np.asarray(code, dtype="int64")
        cells = int(code.max()) + 1 if len(code) else 0
        said_in = np.bincount(code[known], weights=forecast[known], minlength=cells)
        came_in = np.bincount(code[known], weights=happened[known], minlength=cells)
        above = np.full(cells, top)
        above[code] = ratio                                   # the codes are nested, so every row of a cell carries the same ratio from above
        ratio = np.clip((came_in + prior * above) / (said_in + prior), *limits)[code]
    return ratio


def band_counts(opened: np.ndarray, ended: np.ndarray, closed: np.ndarray, low: float, high: float, moments: np.ndarray,
                window: float = WINDOW_DAYS) -> Tuple[np.ndarray, np.ndarray]:
    """For one group of requests and ages from ``low`` up to ``high`` days: the request-days spent at those ages in the
    ``window`` days before each of ``moments``, and the closings at those ages in the same days.

    Times are in days on one clock. ``ended`` is infinite for a request with no end on record, and ``closed`` says
    whether an end was a closure (a hand-off ends the time at risk and is not counted as a closing). Only what had
    happened by a moment is counted for it: a request still open at the moment has spent time up to the moment, and
    an end after the moment is not seen.
    """
    opened = np.asarray(opened, dtype="float64"); ended = np.asarray(ended, dtype="float64"); closed = np.asarray(closed, dtype=bool)
    moments = np.asarray(moments, dtype="float64")
    lasted = ended - opened
    length = np.minimum(high - low, np.maximum(lasted - low, 0.0))          # days this request could spend in the band, by its own end
    live = length > 0
    start, length = opened[live] + low, length[live]
    finish = start + length
    by_start = np.sort(start)
    order = np.argsort(finish, kind="stable")
    finish_sorted, start_by_finish, length_by_finish = finish[order], start[order], length[order]
    sum_start = np.concatenate([[0.0], np.cumsum(by_start)])
    sum_start_f = np.concatenate([[0.0], np.cumsum(start_by_finish)])
    sum_length_f = np.concatenate([[0.0], np.cumsum(length_by_finish)])

    def spent_by(t: np.ndarray) -> np.ndarray:
        """Request-days spent in the band up to each time ``t``: whole stays that are over, and the part of stays under way."""
        begun = np.searchsorted(by_start, t, side="right")
        over = np.searchsorted(finish_sorted, t, side="right")
        return sum_length_f[over] + t * (begun - over) - (sum_start[begun] - sum_start_f[over])

    exposure = spent_by(moments) - spent_by(moments - window)
    in_band = closed & np.isfinite(ended) & (lasted >= low) & (lasted < high)
    ends = np.sort(ended[in_band])
    events = np.searchsorted(ends, moments, side="right") - np.searchsorted(ends, moments - window, side="right")
    return np.maximum(exposure, 0.0), events.astype("float64")


def pace_chances(exposure: np.ndarray, events: np.ndarray, prior_chances: np.ndarray, bands: Sequence[Tuple[float, float]] = BANDS,
                 prior_requests: float = PRIOR_REQUESTS) -> np.ndarray:
    """The chance of closing by the end of each band of further days, from recent closings per request-day.

    ``exposure`` and ``events`` have one column per band. ``prior_chances`` are another forecast's chances by the end
    of each band: in each band the rate is (closings + what that forecast implies for ``prior_requests`` requests
    passing through) / (request-days + ``prior_requests`` x the band's length). With nothing observed the answer is
    the other forecast, and with a great deal observed it is the observed rate.
    """
    prior = np.clip(np.asarray(prior_chances, dtype="float64"), 0.0, 0.999)
    hazard_before = -np.log1p(-prior)                                   # the other forecast as a cumulated rate
    steps = np.diff(np.column_stack([np.zeros(len(prior)), hazard_before]), axis=1).clip(min=0.0)
    length = np.asarray([high - low for low, high in bands], dtype="float64")
    rate = (np.asarray(events, dtype="float64") + prior_requests * steps) / (np.asarray(exposure, dtype="float64") + prior_requests * length)
    return 1.0 - np.exp(-np.cumsum(rate * length, axis=1))


def middle_on(chances: np.ndarray, days: Sequence[float] = ALL_H, level: float = 0.5) -> np.ndarray:
    """After how many more days the chance reaches ``level``, on straight lines between the given days and from zero at day zero.
    Missing where it does not reach it by the last of ``days``."""
    grid = np.concatenate([[0.0], np.asarray(days, dtype="float64")])
    values = np.column_stack([np.zeros(len(chances)), np.maximum.accumulate(np.asarray(chances, dtype="float64"), axis=1)])
    reached = values >= level
    has = reached[:, 1:].any(axis=1)
    first = reached[:, 1:].argmax(axis=1) + 1
    out = np.full(len(values), np.nan)
    rows = np.flatnonzero(has)
    lower, upper = values[rows, first[rows] - 1], values[rows, first[rows]]
    out[rows] = grid[first[rows] - 1] + (grid[first[rows]] - grid[first[rows] - 1]) * (level - lower) / np.maximum(upper - lower, 1e-12)
    return out


def days_shown(middle: np.ndarray, longest: float = LONGEST_NUMBER) -> np.ndarray:
    """The number of days the page would word, from the middle of the remaining time. Missing where the page gives no number.

    Under 1.5 days: 1. Up to 10.5: the nearest whole day (a half goes up). Then "2 weeks" (14) up to 17.5, "3 weeks" (21)
    up to 24.5, and "a month" (30) up to ``longest``.
    """
    middle = np.asarray(middle, dtype="float64")
    out = np.full(len(middle), np.nan)
    ok = ~np.isnan(middle) & (middle <= longest)
    m = middle[ok]
    shown = np.where(m < 1.5, 1.0, np.where(m < 10.5, np.floor(m + 0.5), np.where(m < 17.5, 14.0, np.where(m < 24.5, 21.0, 30.0))))
    out[ok] = shown
    return out


def closed_within(remaining: np.ndarray, watched: np.ndarray, days: np.ndarray) -> np.ndarray:
    """1 if closed within ``days`` more days, 0 if not, missing where the request was not watched that long (and so cannot be known)."""
    days = np.broadcast_to(np.asarray(days, dtype="float64"), np.shape(remaining))
    out = (np.asarray(remaining, dtype="float64") <= days).astype("float64")
    out[(np.asarray(watched, dtype="float64") < days) | np.isnan(days)] = np.nan
    return out


def tenths_shown(chance: np.ndarray) -> np.ndarray:
    """How a chance would be worded as "about N in 10": 0 for under one in twenty ("very few"), 1 to 9 for the nearest
    tenth (at least 1), and 10 for nineteen in twenty or more ("nearly all")."""
    chance = np.asarray(chance, dtype="float64")
    return np.where(chance < 0.05, 0, np.where(chance >= 0.95, 10, np.clip(np.floor(chance * 10 + 0.5), 1, 9))).astype("int64")


def small_differences(cells: Sequence[Tuple[object, np.ndarray, np.ndarray]], small: int = common.SMALL_GROUP) -> list:
    """The pairs of published cells that could be subtracted from each other to give something small, each named by what the two share.

    A cell is (what it shares with the cells it may be compared with, the moments in it, their answers as 1, 0 or
    missing). Two cells with the same first part, one inside the other, give away their difference: the moments
    by which the larger exceeds the smaller, and the closings and non-closings among them. A pair counts if any of
    the three is from 1 to ``small`` - 1.
    """
    groups: Dict[object, list] = {}
    for shared, mask, answer in cells:
        groups.setdefault(shared, []).append((np.asarray(mask, dtype=bool), np.asarray(answer, dtype="float64")))
    found = []
    for shared, members in groups.items():
        for i, (inner, _) in enumerate(members):
            for j, (outer, answer) in enumerate(members):
                if i == j or not inner.any() or (inner & ~outer).any():
                    continue
                extra = outer & ~inner
                moments = int(extra.sum())
                if moments == 0:
                    continue
                closings = float(np.nansum(answer[extra]))
                known = float((~np.isnan(answer[extra])).sum())
                if moments < small or 0 < closings < small or 0 < known - closings < small:
                    found.append(shared)
    return found


def band_of(value: np.ndarray, bands) -> np.ndarray:
    """The index of the band (low, high, ...) with low <= value < high, or -1."""
    value = np.asarray(value, dtype="float64")
    out = np.full(len(value), -1, dtype="int64")
    for code, band in enumerate(bands):
        out[(value >= band[0]) & (value < band[1])] = code
    return out


def interpolation_weights(grid: Sequence[float], knots: Sequence[float]) -> np.ndarray:
    """A matrix W with values_on_grid = values_at_knots @ W.T, for straight lines between knots and the nearest knot outside them."""
    grid = np.asarray(grid, dtype="float64"); knots = np.asarray(knots, dtype="float64")
    out = np.zeros((len(grid), len(knots)))
    for i, g in enumerate(grid):
        if g <= knots[0]:
            out[i, 0] = 1.0
        elif g >= knots[-1]:
            out[i, -1] = 1.0
        else:
            k = int(np.searchsorted(knots, g, side="right"))
            share = (g - knots[k - 1]) / (knots[k] - knots[k - 1])
            out[i, k - 1], out[i, k] = 1.0 - share, share
    return out


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--trial", action="store_true", help="a private run: tables go to outputs/ and nothing is recorded")
    args = parser.parse_args(argv)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
    started = time.time()

    prep = common.load_new_system(log=lambda m: print(m, flush=True))
    cases, outcomes = prep.cases, prep.outcomes
    stored = common.stored_forecasts("e4_strategies", [REFERENCE], with_curves=True)
    scored_rows = stored[REFERENCE].index.to_numpy()
    time_days = outcomes["time_days"].to_numpy(); state = outcomes["state"].to_numpy(); follow = outcomes["follow_up_days"].to_numpy()
    opened = pd.to_datetime(cases["opened_at"]).reset_index(drop=True)
    service_names = cases["service_raw"].astype("object").fillna("unknown").reset_index(drop=True)
    supportable = supportable_status(prep) == "supported"
    folds = make_folds()

    # ---- the moments, exactly as the still-open study builds them --------------------------------------------------------------
    table = so.landmark_rows(time_days, state, follow)
    table["asked"] = (opened.iloc[table["row"].to_numpy()] + pd.to_timedelta(table["age"].to_numpy(), unit="D")).to_numpy()
    table = table[table["asked"] < FINAL_HOLDOUT_START].reset_index(drop=True)
    table = pd.concat([table, so.answers(table, time_days, state, follow, ALL_H)], axis=1)
    row = table["row"].to_numpy(); age = table["age"].to_numpy()
    asked = pd.to_datetime(table["asked"])
    fold_index = so.fold_of(asked, folds)
    in_scored = np.isin(row, scored_rows)
    known_score = table[[f"y{int(h)}" for h in HORIZONS]].notna().all(axis=1).to_numpy()
    could_be_scored = in_scored & supportable[row] & (fold_index >= 0)
    evaluate = could_be_scored & known_score
    y = {h: table[f"y{int(h)}"].to_numpy() for h in ALL_H}
    print(f"{len(table):,} moments from {len(np.unique(row)):,} requests; {int(evaluate.sum()):,} are scored", flush=True)

    # ---- the counting curves, as of the morning of asking ------------------------------------------------------------------------
    t = time.time()
    mornings = daily_cutoffs(opened.min(), FINAL_HOLDOUT_START)
    replay = Replay(prep, row, mornings, forecast_at=asked)
    closed_s, exit_s = replay.nested([], recent_half_life=28.0, recent_strength=200.0, with_exits=True)
    weekday = Level("weekday of filing", opened.dt.dayofweek.to_numpy(dtype="int64"), 7)
    closed_w, exit_w = replay.nested([weekday], recent_half_life=28.0, recent_strength=200.0, with_exits=True)
    everything = copy.copy(prep)
    everything.cases = cases.assign(service_raw="every service")
    closed_e, exit_e = Replay(everything, row, mornings, forecast_at=asked).nested([], recent_half_life=28.0, recent_strength=200.0, with_exits=True)
    print(f"  three curves replayed for every moment in {time.time() - t:.0f} s", flush=True)                # safe: a timing

    def conditional(c: np.ndarray, x: np.ndarray, horizon: float) -> np.ndarray:
        return so.given_still_open(c, x, age, horizon, closed_e, exit_e)[0]

    raw = {name: so.monotone([conditional(c, x, h) for h in ALL_H]) for name, (c, x) in ((PLAIN, (closed_s, exit_s)), (WEEKDAY, (closed_w, exit_w)))}
    still_share = np.full(len(table), np.nan)
    for a in AGES:
        m = age == a
        still_share[m] = so.at_time(closed_s[m], exit_s[m], a)[1]

    asked_ns = asked.to_numpy().astype("datetime64[ns]")

    def on_record(fold, horizon: float, last_days=None) -> np.ndarray:
        """Moments whose answer for this horizon was on record a day before the fold began (the still-open study's rule 3)."""
        known_by = np.datetime64(fold.train_cutoff - pd.Timedelta(days=1 + horizon))
        mask = asked_ns <= known_by
        if last_days is not None:
            mask &= asked_ns > known_by - np.timedelta64(int(last_days), "D")
        return mask

    # ---- the comparator: one ratio per fold and question, and the 7-day ratio beyond 7 days ----------------------------------------
    forecasts: Dict[str, List[np.ndarray]] = {}
    fold_ratio = np.ones((len(folds) + 1, len(HORIZONS)))                # the last row is for moments outside every fold
    for i, h in enumerate(HORIZONS):
        for k, fold in enumerate(folds):
            recent = on_record(fold, h, so.RESCALE_DAYS) & supportable[row]
            fold_ratio[k, i] = so.recent_ratio(raw[WEEKDAY][i][recent], y[h][recent])
    on_all = np.column_stack([fold_ratio, fold_ratio[:, -1], fold_ratio[:, -1]])          # for 14 and 30 days: the 7-day ratio, as the prototype does
    forecasts[COMPARATOR] = so.monotone([np.clip(raw[WEEKDAY][i] * on_all[fold_index, i], 0.0, 1.0) for i in range(len(ALL_H))])
    grid_ratio = np.vstack([so.ratio_on(so.MEDIAN_GRID, fold_ratio[k]) for k in range(len(folds) + 1)])
    middle = {COMPARATOR: np.full(len(table), np.nan)}
    for a in AGES:
        m = np.flatnonzero(age == a)
        middle[COMPARATOR][m] = so.median_more_days(closed_w[m], exit_w[m], a, scale=grid_ratio[fold_index[m]])

    def loss_of(name: str, horizons: Sequence[float] = HORIZONS) -> np.ndarray:
        gaps = [(forecasts[name][ALL_H.index(h)] - y[h]) ** 2 for h in horizons]
        return np.mean(gaps, axis=0)

    comparator_score = float(loss_of(COMPARATOR)[evaluate].mean())
    print(f"  comparator: {comparator_score:.6f} on {int(evaluate.sum()):,} moments (published: {PUBLISHED_COMPARATOR_SCORE})", flush=True)     # safe: a mean over tens of thousands
    if abs(comparator_score - PUBLISHED_COMPARATOR_SCORE) > 5e-7 or int(evaluate.sum()) != 72426:
        raise SystemExit("the comparator of the still-open study was not reproduced: nothing is written")

    # ---- repair 1: the ratio where the request is, pooled upward --------------------------------------------------------------------
    t = time.time()
    service_code = pd.Categorical(service_names).codes.astype("int64")
    usual = department_state.usual_unit(cases, "department_raw")
    department = pd.Categorical(service_names.map(usual["unit"]).fillna(department_state.UNKNOWN_UNIT)).codes.astype("int64")
    age_code = np.searchsorted(np.asarray(AGES), age).astype("int64")
    n_age = len(AGES)
    codes = [age_code, department[row] * n_age + age_code, service_code[row] * n_age + age_code]
    cell_ratio = np.ones((len(table), len(ALL_H)))
    for i, h in enumerate(ALL_H):
        for k, fold in enumerate(folds):
            recent = on_record(fold, h, so.RESCALE_DAYS) & supportable[row]
            mine = fold_index == k
            cell_ratio[mine, i] = chain_ratio(raw[WEEKDAY][i], y[h], recent, codes)[mine]
    forecasts[BY_CELL] = so.monotone([np.clip(raw[WEEKDAY][i] * cell_ratio[:, i], 0.0, 1.0) for i in range(len(ALL_H))])
    on_grid = np.clip(cell_ratio @ interpolation_weights(so.MEDIAN_GRID, ALL_H).T, *RATIO_LIMITS)
    middle[BY_CELL] = np.full(len(table), np.nan)
    for a in AGES:
        m = np.flatnonzero(age == a)
        middle[BY_CELL][m] = so.median_more_days(closed_w[m], exit_w[m], a, scale=on_grid[m])
    level_ratio = np.ones((len(table), len(ALL_H)))
    for i, h in enumerate(ALL_H):
        level_code = band_of(raw[WEEKDAY][i], FORECAST_BANDS)
        for k, fold in enumerate(folds):
            recent = on_record(fold, h, so.RESCALE_DAYS) & supportable[row]
            mine = fold_index == k
            level_ratio[mine, i] = chain_ratio(raw[WEEKDAY][i], y[h], recent, [level_code])[mine]
    forecasts[BY_LEVEL] = so.monotone([np.clip(raw[WEEKDAY][i] * level_ratio[:, i], 0.0, 1.0) for i in range(len(ALL_H))])
    on_grid = np.clip(level_ratio @ interpolation_weights(so.MEDIAN_GRID, ALL_H).T, *RATIO_LIMITS)
    middle[BY_LEVEL] = np.full(len(table), np.nan)
    for a in AGES:
        m = np.flatnonzero(age == a)
        middle[BY_LEVEL][m] = so.median_more_days(closed_w[m], exit_w[m], a, scale=on_grid[m])
    print(f"  ratios by service and age, and by forecast level, in {time.time() - t:.0f} s", flush=True)       # safe: a timing

    # ---- repair 2: the recent pace at each age, from request-days ---------------------------------------------------------------------
    t = time.time()
    cutoff_of_row = information_cutoff(asked)
    each = pd.DatetimeIndex(sorted(cutoff_of_row.unique()))
    cutoff_days = pd.Series(cutoffs_ns(each), index=each).reindex(cutoff_of_row).to_numpy().astype("float64") / so.DAY_NS
    opened_days = utc_ns(cases["opened_at_utc"]).astype("float64") / so.DAY_NS
    ended_ns = utc_ns(cases["closed_at_utc"])
    ended_days = np.where(ended_ns == so.NO_END, np.inf, ended_ns.astype("float64") / so.DAY_NS)
    was_closed = state == CLOSED
    exposure = np.zeros((len(table), len(BANDS))); events = np.zeros((len(table), len(BANDS)))
    row_service = service_code[row]
    for s in np.unique(row_service):
        members = np.flatnonzero(service_code == s)
        for a in AGES:
            queries = np.flatnonzero((row_service == s) & (age == a))
            if len(queries) == 0:
                continue
            moments, back = np.unique(cutoff_days[queries], return_inverse=True)
            for j, (low, high) in enumerate(BANDS):
                spent, came = band_counts(opened_days[members], ended_days[members], was_closed[members], a + low, a + high, moments)
                exposure[queries, j], events[queries, j] = spent[back], came[back]
    pace = pace_chances(exposure, events, np.column_stack(forecasts[COMPARATOR]))
    forecasts[PACE] = [pace[:, i] for i in range(len(ALL_H))]
    middle[PACE] = middle_on(pace)
    print(f"  recent pace from request-days in {time.time() - t:.0f} s", flush=True)                           # safe: a timing

    methods = (COMPARATOR, BY_CELL, BY_LEVEL, PACE)
    opened_of_row = opened.iloc[row].reset_index(drop=True)
    seen_this_old = so.old_enough(service_code, utc_ns(cases["opened_at_utc"]), row, age,
                                  pd.Series(cutoffs_ns(each), index=each).reindex(cutoff_of_row).to_numpy()) * still_share
    delay = so.delay_band(still_share)
    history = band_of(seen_this_old, so.SUPPORT_BANDS)

    # ---- scores ---------------------------------------------------------------------------------------------------------------------
    def against(name: str, mask: np.ndarray, horizons: Sequence[float]) -> Dict[str, float]:
        out = common.paired_weighted(loss_of(name, horizons)[mask], loss_of(COMPARATOR, horizons)[mask], np.ones(int(mask.sum())), opened_of_row[mask])
        return {"vs_comparator_pct": out["difference_pct"], "ci_low_pct": out["ci_low_pct"], "ci_high_pct": out["ci_high_pct"]}

    groups = [("all moments", "all moments", np.ones(len(table), dtype=bool))]
    groups += [("how unusual the wait is", label, delay == code) for code, (_, _, label) in enumerate(so.DELAY_BANDS)]
    groups += [("earlier requests still open this long", label, history == code) for code, (_, _, label) in enumerate(so.SUPPORT_BANDS)]
    groups += [("still open after", f"{int(a)} days", age == a) for a in AGES]
    questions = [("the next 1, 3 and 7 days", HORIZONS, 7.0), ("the next 14 days", (14.0,), 14.0), ("the next 30 days", (30.0,), 30.0)]
    score_rows, scored_cells = [], []
    for question, horizons, shown_h in questions:
        known = np.all([~np.isnan(y[h]) for h in horizons], axis=0)
        base = could_be_scored & known
        for kind, label, in_group in groups:
            mask = base & in_group
            scored_cells.append((("scores", kind, label), mask, np.full(len(table), np.nan)))
            for name in (WEEKDAY,) + methods:
                entry = {"question": question, "grouped_by": kind, "group": label, "forecast": name, "rows": int(mask.sum())}
                if mask.sum() >= common.SMALL_GROUP:
                    p = (raw[WEEKDAY] if name == WEEKDAY else forecasts[name])
                    gaps = np.mean([(p[ALL_H.index(h)] - y[h]) ** 2 for h in horizons], axis=0)
                    entry.update({"score": float(gaps[mask].mean()), "share_closed": float(y[shown_h][mask].mean()),
                                  "average_forecast": float(p[ALL_H.index(shown_h)][mask].mean())})
                    if name in methods and name != COMPARATOR:
                        entry.update(against(name, mask, horizons))
                score_rows.append(entry)
    scores = pd.DataFrame(score_rows)

    reliability_rows = []
    for h in (7.0, 30.0):
        base = could_be_scored & ~np.isnan(y[h])
        for name in methods:
            p = forecasts[name][ALL_H.index(h)]
            which = band_of(p, FORECAST_BANDS)
            for code, (low, high) in enumerate(FORECAST_BANDS):
                mask = base & (which == code)
                entry = {"next_days": int(h), "forecast": name, "forecast_from": low, "forecast_under": min(high, 1.0), "rows": int(mask.sum())}
                if mask.sum() >= common.SMALL_GROUP:
                    entry.update({"share_closed": float(y[h][mask].mean()), "average_forecast": float(p[mask].mean())})
                reliability_rows.append(entry)
    reliability = pd.DataFrame(reliability_rows)

    crossed_rows = []
    for d_low, d_high, d_label in CROSS_DELAY:
        for h_low, h_high, h_label in CROSS_HISTORY:
            mask = evaluate & (still_share > d_low) & (still_share <= d_high) & (seen_this_old >= h_low) & (seen_this_old < h_high)
            if 0 < mask.sum() < common.SMALL_GROUP:
                # Both margins of this table are published by the still-open study, so one small cell could be worked out from them.
                raise SystemExit("a cell of the crossed table holds fewer than 11 moments: its bands have to be made coarser before anything is written")
            entry = {"how_unusual_the_wait_is": d_label, "earlier_requests_still_open_this_long": h_label, "rows": int(mask.sum())}
            if mask.sum() >= common.SMALL_GROUP:
                entry["closed_within_next_7_days"] = float(y[7.0][mask].mean())
                for name in methods:
                    entry[f"{name.replace(' ', '_')}_forecast_for_7_days"] = float(forecasts[name][2][mask].mean())
            crossed_rows.append(entry)
    crossed = pd.DataFrame(crossed_rows)

    # ---- fold by fold: the ratio the comparator was given, and the ratio that held ---------------------------------------------------
    fold_rows = []
    for k, fold in enumerate(folds):
        for i, h in enumerate(HORIZONS):
            mask = evaluate & (fold_index == k)
            entry = {"fold_begins": str(pd.Timestamp(fold.train_cutoff).date()), "next_days": int(h), "rows": int(mask.sum())}
            if mask.sum() >= common.SMALL_GROUP:
                said = float(raw[WEEKDAY][i][mask].mean())
                entry.update({"share_closed": float(y[h][mask].mean()), "counting_forecast_before_any_ratio": said,
                              "ratio_from_the_eight_weeks_before": float(fold_ratio[k, i]), "ratio_that_held_in_the_fold": float(y[h][mask].mean() / said) if said > 0 else np.nan})
            fold_rows.append(entry)
    by_fold = pd.DataFrame(fold_rows)

    # ---- before, during and after the rehearsal's six weeks, service by service: is the slow stretch one service or all of them? -------
    periods = (("3 August to 27 September", pd.Timestamp("2026-08-03"), REHEARSAL_WINDOW[0]), ("28 September to 8 November", *REHEARSAL_WINDOW),
               ("9 to 22 November", REHEARSAL_WINDOW[1], FINAL_HOLDOUT_START))
    svc = service_names.iloc[row].to_numpy()
    large = [name for name, n in pd.Series(svc[evaluate]).value_counts().items() if n >= 1000]
    period_rows = []
    for name in ["every service"] + large:
        for label, begins, ends in periods:
            mask = evaluate & ((asked >= begins) & (asked < ends)).to_numpy() & ((svc == name) if name != "every service" else True)
            entry = {"service": name, "asked": label, "rows": int(mask.sum())}
            fit_to_show = mask.sum() == 0 or report_fields.share_is_safe(float(y[7.0][mask].sum()), float(mask.sum()))
            if mask.sum() >= common.SMALL_GROUP:
                said = float(raw[WEEKDAY][2][mask].mean())
                entry.update({"closed_within_next_7_days": float(y[7.0][mask].mean()), "counting_forecast_before_any_ratio": said,
                              "what_happened_over_the_forecast": float(y[7.0][mask].mean() / said) if said > 0 else np.nan})
            period_rows.append({**entry, "_fit": bool(fit_to_show)})
    by_period = pd.DataFrame(period_rows)
    # A service's share for the whole scored period is published by the still-open study. If one of its three periods had to be
    # held back here, it could be worked out from the other two. Such a service is left out whole.
    whole_service = by_period.groupby("service")["_fit"].transform("all")
    by_period = by_period[whole_service].drop(columns="_fit").reset_index(drop=True)

    # ---- the rehearsal's window: the steps of the curve at filing, and the protocol's five cohorts --------------------------------
    in_window = ((opened >= REHEARSAL_WINDOW[0]) & (opened < REHEARSAL_WINDOW[1])).to_numpy()
    at_filing = stack(stored[REFERENCE])
    position = pd.Index(scored_rows)
    scored_in_window = np.flatnonzero(in_window[scored_rows] & supportable[scored_rows])
    step_rows = []
    edge = {float(e): k for k, e in enumerate(EDGES)}
    for low, high in ((0.0, 1.0),) + tuple((low, high) for low, high in BANDS[1:]):
        rows_here = scored_rows[scored_in_window]
        watched = follow[rows_here] >= high
        took = (state[rows_here] == CLOSED) & (time_days[rows_here] > low) & (time_days[rows_here] <= high)
        said = at_filing[scored_in_window, edge[high]] - (at_filing[scored_in_window, edge[low]] if low > 0 else 0.0)
        entry = {"closed_after_days": low, "and_by_day": high, "requests": int(watched.sum())}
        if watched.sum() >= common.SMALL_GROUP:
            entry.update({"share_closed_in_the_step": float(took[watched].mean()), "step_of_the_curve_at_filing": float(said[watched].mean())})
            entry["what_happened_over_the_step"] = entry["share_closed_in_the_step"] / entry["step_of_the_curve_at_filing"] if entry["step_of_the_curve_at_filing"] > 0 else np.nan
        step_rows.append(entry)
    increments = pd.DataFrame(step_rows)

    # The protocol's shared forecast: the all-history service curve of the day asked, with a floor of 0.02 under what is left.
    t = time.time()
    cohort_moment = in_window[row] & supportable[row] & np.isin(age, [a for a, _ in COHORTS])
    shared = np.full(len(table), np.nan)
    whole_closed, whole_exits = Replay(prep, row[cohort_moment], mornings, forecast_at=asked[cohort_moment]).nested([], with_exits=True)
    sub_age = age[cohort_moment]
    cohort_rows = []
    hazard = {name: -np.log1p(-np.clip(np.column_stack(forecasts[name]), 0.0, 0.999)) for name in methods}
    for a, until in COHORTS:
        h = until - a
        mask = cohort_moment & (age == a) & (follow[row] >= until)
        happened = ((state[row] == CLOSED) & (time_days[row] <= until)).astype("float64")
        sub = (sub_age == a)
        value = np.clip((whole_closed[sub][:, edge[until]] - whole_closed[sub][:, edge[a]]) / np.maximum(1.0 - whole_closed[sub][:, edge[a]] - whole_exits[sub][:, edge[a]], PROTOCOL_FLOOR), 0.0, 1.0)
        shared[np.flatnonzero(cohort_moment)[sub]] = value
        entry = {"still_open_after_days": a, "closed_by_day": until, "requests": int(mask.sum())}
        if mask.sum() >= common.SMALL_GROUP:
            entry["share_closed"] = float(happened[mask].mean())
            entry[SHARED.replace(" ", "_").replace("'", "")] = float(shared[mask].mean())
            for name, (c, x) in ((PLAIN, (closed_s, exit_s)), (WEEKDAY, (closed_w, exit_w))):
                entry[name.replace(" ", "_").replace(",", "")] = float(conditional(c, x, h)[mask].mean())
            ratio_h = np.asarray([np.interp(h, HORIZONS, fold_ratio[k]) for k in range(len(folds) + 1)])[fold_index]
            entry[COMPARATOR] = float(np.clip(conditional(closed_w, exit_w, h) * ratio_h, 0.0, 1.0)[mask].mean())
            cell_h = cell_ratio @ interpolation_weights([h], ALL_H).T
            entry[BY_CELL.replace(" ", "_")] = float(np.clip(conditional(closed_w, exit_w, h) * cell_h[:, 0], 0.0, 1.0)[mask].mean())
            level_h = level_ratio @ interpolation_weights([h], ALL_H).T
            entry[BY_LEVEL.replace(" ", "_")] = float(np.clip(conditional(closed_w, exit_w, h) * level_h[:, 0], 0.0, 1.0)[mask].mean())
            pace_h = 1.0 - np.exp(-(np.column_stack([np.zeros(len(table)), hazard[PACE]]) @ interpolation_weights([h], (0.0,) + ALL_H).T)[:, 0])
            entry[PACE.replace(" ", "_")] = float(pace_h[mask].mean())
        cohort_rows.append(entry)
    cohorts = pd.DataFrame(cohort_rows)
    print(f"  the protocol's cohorts in {time.time() - t:.0f} s", flush=True)                                   # safe: a timing

    # ---- what the page would show -----------------------------------------------------------------------------------------------------
    remaining = np.where(state[row] == CLOSED, time_days[row] - age, np.inf)
    watched = follow[row] - age
    allowed = {RULES[0]: np.ones(len(table), dtype=bool), RULES[1]: (seen_this_old >= HISTORY_RULE) & (still_share > DELAY_RULE),
               RULES[2]: seen_this_old >= HISTORY_RULE, RULES[3]: still_share > DELAY_RULE,
               RULES[4]: (seen_this_old >= HISTORY_FLOOR) & (still_share > DELAY_RULE)}
    shown_rows, days_rows = [], []
    line = {}
    published = []                                           # every published cell that differs from another only in its rules
    for name in methods:
        number = days_shown(middle[name])
        for rules in RULES:
            ok = allowed[rules]
            which = np.where(~ok, LINE_C, np.where(~np.isnan(number), LINE_A, LINE_B))
            line[(name, rules)] = (which, np.where(which == LINE_A, number, np.nan))
            if rules not in PUBLISHED_RULES:
                continue
            for label in (LINE_A, LINE_B, LINE_C):
                mask = evaluate & (which == label)
                published.append((("shown", name, label), mask, y[7.0]))
                entry = {"forecast": name, "rules": rules, "line": label, "moments": int(evaluate.sum()), "rows": int(mask.sum()),
                         "share_of_moments": float(mask.sum() / evaluate.sum())}
                if mask.sum() >= common.SMALL_GROUP:
                    entry["closed_within_next_7_days"] = float(y[7.0][mask].mean())
                    if label != LINE_C:
                        entry["forecast_for_7_days"] = float(forecasts[name][2][mask].mean()); entry["score"] = float(loss_of(name)[mask].mean())
                    month = mask & ~np.isnan(y[30.0])
                    entry["_watched_30_days"] = int(month.sum())
                    entry["closed_within_next_30_days"] = float(y[30.0][month].mean()) if month.sum() >= common.SMALL_GROUP else np.nan
                shown_rows.append(entry)

    wording = [("1 to 3 days", (1.0, 2.0, 3.0)), ("4 to 7 days", (4.0, 5.0, 6.0, 7.0)), ("8 to 10 days", (8.0, 9.0, 10.0)), ("2 weeks", (14.0,)),
               ("3 weeks", (21.0,)), ("a month", (30.0,)), ("every number shown", None)]
    multiples = (("closed within half the stated time", 0.5), ("closed within the stated time", 1.0), ("closed within twice the stated time", 2.0),
                 ("closed within three times the stated time", 3.0))
    for name in methods:
        for rules in WORDED_RULES:
            which, number = line[(name, rules)]
            base = could_be_scored & (which == LINE_A)
            subsets = [("every wait", np.ones(len(table), dtype=bool))] + [(f"open {label}", np.isin(age, ages)) for label, ages in
                                                                         (("1 or 2 days", (1.0, 2.0)), ("3 or 5 days", (3.0, 5.0)), ("7 to 30 days", (7.0, 10.0, 14.0, 21.0, 30.0)))]
            for subset, in_subset in subsets:
                for label, values in wording:
                    if subset != "every wait" and values is not None:
                        continue
                    mine = base & in_subset & (np.isin(number, values) if values is not None else True)
                    longest = closed_within(remaining, watched, number * multiples[-1][1])
                    for measure, multiple in multiples:
                        answer = closed_within(remaining, watched, number * multiple)
                        known = mine & ~np.isnan(longest)        # one set of moments for the four measures: watched for three times the stated time
                        published.append((("days", name, subset, label, measure), known, answer))
                        entry = {"forecast": name, "rules": rules, "wait": subset, "stated": label, "measure": measure, "rows": int(known.sum())}
                        if known.sum() >= common.SMALL_GROUP:
                            entry["share"] = float(answer[known].mean())
                        days_rows.append(entry)
    shown, days_table = pd.DataFrame(shown_rows), pd.DataFrame(days_rows)

    # ---- "about N in 10 are closed within a week": the words against what happened ----------------------------------------------------------
    word_rows = []
    for rules in WORDED_RULES:
        for h in (7.0, 30.0):
            said = tenths_shown(forecasts[COMPARATOR][ALL_H.index(h)])
            base = could_be_scored & allowed[rules] & ~np.isnan(y[h])
            for tenths in range(11):
                mask = base & (said == tenths)
                published.append((("words", h, tenths), mask, y[h]))
                entry = {"rules": rules, "next_days": int(h), "worded_as_in_ten": tenths, "rows": int(mask.sum())}
                if mask.sum() >= common.SMALL_GROUP:
                    entry.update({"share_closed": float(y[h][mask].mean()), "average_forecast": float(forecasts[COMPARATOR][ALL_H.index(h)][mask].mean())})
                word_rows.append(entry)
    words = pd.DataFrame(word_rows)

    given_away = small_differences(published + scored_cells)
    print(f"  pairs of published rows whose difference would be small: {len(given_away)}", flush=True)      # safe: a count of pairs of table rows, not of requests
    for shared in sorted(set(map(str, given_away))):
        print(f"    {shared}", flush=True)                           # safe: the names of a table, a forecast and a wording
    if given_away:
        raise SystemExit("two published rows that differ only in their rules could be subtracted to give something under 11: regroup before anything is written")

    # ---- "N in 10 are closed by now": the stated share against what happened, for every scored request ----------------------------------
    statement_rows = []
    everyone = np.flatnonzero(supportable[scored_rows])
    for a in AGES:
        rows_here = scored_rows[everyone]
        stated = at_filing[everyone, edge[a]]
        seen = follow[rows_here] >= a
        happened = (state[rows_here] == CLOSED) & (time_days[rows_here] <= a)
        which = band_of(stated, [(low, high) for low, high, _ in STATED_BANDS])
        for code, (_, _, label) in enumerate(STATED_BANDS):
            mask = seen & (which == code)
            entry = {"days_after_filing": int(a), "stated": label, "requests": int(mask.sum())}
            if mask.sum() >= common.SMALL_GROUP:
                entry.update({"share_closed_by_then": float(happened[mask].mean()), "average_stated_share": float(stated[mask].mean())})
            statement_rows.append(entry)
    statement = pd.DataFrame(statement_rows)

    # ---- the same request at two successive ages -----------------------------------------------------------------------------------------
    order = np.lexsort((age, row))
    same = (row[order][1:] == row[order][:-1])
    first, second = order[:-1][same], order[1:][same]
    both = evaluate[first] & evaluate[second]
    first, second = first[both], second[both]
    stability_rows = []
    for name in methods:
        which, number = line[(name, RULES[0])]
        a_first, a_second = which[first] == LINE_A, which[second] == LINE_A
        entry = {"forecast": name, "pairs": int(len(first)), "_number_first": int(a_first.sum()), "share_with_a_number_at_the_earlier_age": float(a_first.mean())}
        entry["_number_then_none"] = int((a_first & ~a_second).sum())
        entry["share_of_those_with_no_number_at_the_later_age"] = float((a_first & ~a_second).sum() / max(a_first.sum(), 1))
        twice = a_first & a_second
        entry["_number_twice"] = int(twice.sum())
        if twice.sum() >= common.SMALL_GROUP:
            earlier_end, later_end = age[first][twice] + number[first][twice], age[second][twice] + number[second][twice]
            slip = later_end - earlier_end
            margin = np.maximum(2.0, 0.5 * number[first][twice])
            entry["_slipped"] = int((slip > margin).sum()); entry["share_whose_stated_end_moved_later"] = float((slip > margin).mean())
            entry["_came_forward"] = int((slip < -margin).sum()); entry["share_whose_stated_end_moved_earlier"] = float((slip < -margin).mean())
            entry["typical_move_of_the_stated_end_days"] = float(np.median(slip))
        stability_rows.append(entry)
    stability = pd.DataFrame(stability_rows)

    # ---- written under the rule, then shown from what was written -------------------------------------------------------------------------
    folder = common.OUTPUTS / "open_answer_trial" if args.trial else FOLDER
    folder.mkdir(parents=True, exist_ok=True)

    def put(table_: pd.DataFrame, name: str) -> pd.DataFrame:
        return common.write(table_, folder, name, spec=report_fields.REGISTRY[f"open_answer/{name}.csv"])

    def key(name: str) -> str:
        return common.report_name(folder, name)

    scores = put(scores, "scores"); reliability = put(reliability, "reliability"); crossed = put(crossed, "delay_by_history")
    increments = put(increments, "increments"); cohorts = put(cohorts, "rehearsal_cohorts"); shown = put(shown, "shown")
    days_table = put(days_table, "days_shown"); statement = put(statement, "wait_statement"); stability = put(stability, "stability")
    by_fold = put(by_fold, "ratios_by_fold"); words = put(words, "chance_words"); by_period = put(by_period, "by_period")

    headline = scores[(scores["question"] == questions[0][0])]
    print("\nthe next 1, 3 and 7 days, all moments"); common.show(headline[headline["group"] == "all moments"].drop(columns=["question", "grouped_by", "group"]), view_of=key("scores"))
    print("\n% against the comparator, by group")
    wide = headline[headline["forecast"].isin([BY_CELL, BY_LEVEL, PACE])].pivot(index=["grouped_by", "group"], columns="forecast", values=["vs_comparator_pct", "ci_low_pct", "ci_high_pct"])
    common.show(wide, view_of=key("scores"), index=True)
    print("\naverage forecast for 7 days and share closed, by group")
    common.show(headline.pivot(index=["grouped_by", "group"], columns="forecast", values="average_forecast"), view_of=key("scores"), index=True)
    common.show(headline[headline["forecast"] == COMPARATOR][["grouped_by", "group", "rows", "share_closed"]], view_of=key("scores"))
    for question, _, _ in questions[1:]:
        part = scores[(scores["question"] == question) & (scores["group"] == "all moments")]
        print(f"\n{question}, all moments"); common.show(part.drop(columns=["question", "grouped_by", "group"]), view_of=key("scores"))
    print("\nby band of the forecast"); common.show(reliability, view_of=key("reliability"))
    print("\nhow unusual the wait is, by how much history stands behind it"); common.show(crossed, view_of=key("delay_by_history"))
    print("\nfold by fold: the ratio given and the ratio that held"); common.show(by_fold, view_of=key("ratios_by_fold"))
    print("\nbefore, during and after the rehearsal's six weeks"); common.show(by_period, view_of=key("by_period"))
    print("\nthe steps of the curve at filing, rehearsal window"); common.show(increments, view_of=key("increments"))
    print("\nthe protocol's cohorts, rehearsal window"); common.show(cohorts, view_of=key("rehearsal_cohorts"))
    print("\nwhat the page would show"); common.show(shown, view_of=key("shown"))
    print("\nthe number of days as worded"); common.show(days_table[days_table["wait"] == "every wait"], view_of=key("days_shown"))
    common.show(days_table[(days_table["wait"] != "every wait")], view_of=key("days_shown"))
    print("\n'about N in 10 are closed within a week, within a month'"); common.show(words, view_of=key("chance_words"))
    print("\n'N in 10 are closed by now'"); common.show(statement, view_of=key("wait_statement"))
    print("\nthe same request at two successive ages"); common.show(stability, view_of=key("stability"))

    if args.trial:
        print(f"trial run: its tables are private, in outputs/. {time.time() - started:.0f} s")                 # safe: a timing
        return 0
    top = scores[(scores["question"] == questions[0][0]) & (scores["group"] == "all moments")].set_index("forecast")
    common.record_run("open_answer", prep.snapshot,
                      {"ages": list(AGES), "horizons": list(ALL_H), "bands_of_further_days": [list(b) for b in BANDS], "window_days": WINDOW_DAYS,
                       "prior_events": PRIOR_EVENTS, "prior_requests": PRIOR_REQUESTS, "ratio_limits": list(RATIO_LIMITS), "history_rule": HISTORY_RULE,
                       "history_floor": HISTORY_FLOOR,
                       "delay_rule": DELAY_RULE, "longest_number_days": LONGEST_NUMBER},
                      {"scored_rows": int(evaluate.sum()), "comparator_score": round(comparator_score, 6),
                       "headline_scores": {k: round(float(v), 6) for k, v in top["score"].items()},
                       "vs_comparator_pct": {k: (None if pd.isna(v) else round(float(v), 3)) for k, v in pd.to_numeric(top["vs_comparator_pct"], errors="coerce").items()}},
                      time.time() - started)
    print(f"done in {time.time() - started:.0f} s")                                                               # safe: a timing
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
