"""Do the sentences a resident with an open request reads turn out true?

    python benchmarks/request_signals/open_wording.py [--trial]

The question
------------
``open_answer.py`` scored the quantities behind the answer. This study scores
the answer as it is shown: the sentences are produced by the functions of
``open_screens.py``, which are the contract in code, and every distinct
sentence is checked against what then happened. It also covers what was open
until now: waits between the nine that had been checked, and waits under a day.

Development requests only, the same moments, folds and counting method as
``still_open.py`` and ``open_answer.py``. Exploratory: the method was chosen on
these requests.

Fixed before anything here was scored
-------------------------------------
1. A sentence *holds* where what happened, put into words by the same rule,
   gives the same sentence. "More than half" holds where more than half were
   closed. It is judged only where at least 500 moments stand behind it.
2. The contract withholds the weekly estimate for requests open less than a day
   (rule 8), because nothing under a day had been checked. The rule is dropped
   if both hold for waits of 1, 3, 6, 12 and 18 hours:
   a. every sentence seen at 500 or more such moments holds, and
   b. issue type by issue type (those with 500 or more such moments), what was
      said is on average no further from what happened than for requests open
      a day or more.
   The recent ratio may be the one already in use, counted on requests open 1
   to 30 days, or one of its own, counted the same way on requests open less
   than a day. The first of the two that passes is taken. If neither does, the
   rule stays.
3. "More than half" is the contract's wording for a chance of 65% or more,
   because higher tenths had hardly been seen. "About 7, 8 or 9 in 10" and
   "Nearly all" replace it where each of them holds at 500 or more moments that
   the rules would show an estimate for.
4. Waits between the nine keep the contract as it is unless a sentence fails.

What is left out, and why
-------------------------
Illegal Graffiti gets no estimate (rule 3 of the contract), so it is in no
table here. Whether a request is really still open is taken as known: this
study cannot say how often a resident believes so and is wrong.
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.config import FINAL_HOLDOUT_START
from b311.experiments import make_folds
from b311.features import daily_cutoffs, information_cutoff
from b311.target import CLOSED, STILL_OPEN
from benchmarks.next_model.tracking import cutoffs_ns, utc_ns
from benchmarks.request_signals import common, open_answer, open_screens, report_fields
from benchmarks.request_signals import still_open as so
from benchmarks.request_signals.baselines import REFERENCE, supportable_status
from benchmarks.request_signals.counting import Level, Replay

FOLDER = common.REPORTS / "open_wording"
HELD_BACK = ("Illegal Graffiti",)                                    # rule 3: answered with counts only
CHECKED = "one of the nine waits checked before"
BETWEEN = "a wait between those nine"
UNDER_A_DAY = "less than a day"
WAITS: Dict[str, Tuple[float, ...]] = {CHECKED: so.AGES, BETWEEN: (4.0, 6.0, 8.0, 12.0, 17.0, 25.0),
                                       UNDER_A_DAY: (1 / 24, 3 / 24, 6 / 24, 12 / 24, 18 / 24)}
MIN_JUDGED = 500                                                     # a sentence is judged from this many moments on
MIN_ACTUAL = 30                                                      # requests behind the share a primary answer is compared with
AS_NOW, OWN = "the ratio in use, counted on requests open 1 to 30 days", "a ratio of its own, counted on requests open less than a day"
FULL_TENTHS = (7, 8, 9, 10)                                          # 10 is "Nearly all"
CLOSE_BY = 0.05


def words_of(chances: np.ndarray, sentence) -> np.ndarray:
    """The sentence for every chance, from the contract's own function. Each distinct value is worded once."""
    chances = np.asarray(chances, dtype="float64")
    values, back = np.unique(chances, return_inverse=True)
    return np.asarray([sentence(float(v)) for v in values], dtype=object)[back]


def full_weekly_sentence(chance: float) -> str:
    """The weekly sentence with every tenth worded, to see whether the higher ones hold."""
    if chance >= open_screens.NEARLY_ALL_FROM:
        return "Nearly all similar requests that were still open this long were closed within the next week."
    if chance >= open_screens.MORE_THAN_HALF_FROM:
        return f"About {open_screens.tenths(chance)} in 10 similar requests that were still open this long were closed within the next week."
    return open_screens.weekly_sentence(chance)


def holds(sentence_shown: str, happened: float, sentence) -> bool:
    """Rule 1: what happened gives the same sentence. "More than half" asks only for more than half."""
    if sentence_shown.startswith("More than half"):
        return happened > 0.5
    return sentence(float(happened)) == sentence_shown


def value_of(sentence_shown: str) -> float:
    """The number a reader would take from a sentence: 0.025 for "very few", N/10, 0.975 for "nearly all", 0.8 for "more than half"."""
    if sentence_shown.startswith("Very few"):
        return 0.025
    if sentence_shown.startswith("Nearly all"):
        return 0.975
    return 0.8 if sentence_shown.startswith("More than half") else int(sentence_shown.split()[1]) / 10.0


def interval(answer: np.ndarray, opened: pd.Series, draws: int = 2000, seed: int = 0) -> Tuple[float, float]:
    """A 95% interval for a share, resampling whole weeks of filing, so that several moments of one request always move together."""
    week = pd.to_datetime(pd.Series(opened)).dt.to_period("W-SUN").astype(str).to_numpy()
    codes, _ = pd.factorize(week)
    hits, size = np.bincount(codes, weights=answer), np.bincount(codes)
    picks = np.random.default_rng(seed).integers(0, len(size), size=(draws, len(size)))
    shares = hits[picks].sum(axis=1) / np.maximum(size[picks].sum(axis=1), 1)
    return float(np.quantile(shares, 0.025)), float(np.quantile(shares, 0.975))


def distance_by_type(said: np.ndarray, answer: np.ndarray, service: np.ndarray, mask: np.ndarray, minimum: int = MIN_JUDGED) -> Tuple[float, int]:
    """Rule 2b: over issue types with enough moments, the average distance between what was said and what happened, weighted by moments."""
    frame = pd.DataFrame({"service": service[mask], "said": said[mask], "answer": answer[mask]})
    each = frame.groupby("service").agg(n=("answer", "size"), said=("said", "mean"), happened=("answer", "mean"))
    each = each[each["n"] >= minimum]
    if each.empty:
        return float("nan"), 0
    return float(np.average((each["said"] - each["happened"]).abs(), weights=each["n"])), int(len(each))


class Moments:
    """Every request of one group of waits at every age at which it was still open, with what the counting curves say then."""

    def __init__(self, prep, ages: Sequence[float], first_needed: pd.Timestamp, keep: np.ndarray):
        cases, outcomes = prep.cases, prep.outcomes
        self.opened = pd.to_datetime(cases["opened_at"]).reset_index(drop=True)
        time_days, state, follow = (outcomes[c].to_numpy() for c in ("time_days", "state", "follow_up_days"))
        table = so.landmark_rows(time_days, state, follow, ages)
        table["asked"] = (self.opened.iloc[table["row"].to_numpy()] + pd.to_timedelta(table["age"].to_numpy(), unit="D")).to_numpy()
        table = table[(table["asked"] < FINAL_HOLDOUT_START) & (table["asked"] >= first_needed) & keep[table["row"].to_numpy()]].reset_index(drop=True)
        table = pd.concat([table, so.answers(table, time_days, state, follow, (7.0, 30.0))], axis=1)
        self.ages = tuple(ages)
        self.row, self.age, self.asked = table["row"].to_numpy(), table["age"].to_numpy(), pd.to_datetime(table["asked"])
        self.week, self.month = table["y7"].to_numpy(), table["y30"].to_numpy()
        mornings = daily_cutoffs(self.opened.min(), FINAL_HOLDOUT_START)
        replay = Replay(prep, self.row, mornings, forecast_at=self.asked)
        scales = dict(recent_half_life=28.0, recent_strength=200.0, with_exits=True)
        weekday = Level("weekday of filing", self.opened.dt.dayofweek.to_numpy(dtype="int64"), 7)
        by_type, by_weekday = replay.nested([], **scales), replay.nested([weekday], **scales)
        everything = copy.copy(prep)
        everything.cases = cases.assign(service_raw="every service")
        coarser = Replay(everything, self.row, mornings, forecast_at=self.asked).nested([], **scales)
        self.closed_by_now, self.still = np.full(len(table), np.nan), np.full(len(table), np.nan)
        for a in self.ages:
            m = self.age == a
            self.closed_by_now[m], self.still[m] = so.at_time(by_type[0][m], by_type[1][m], a)
        self.raw_week = so.given_still_open(*by_weekday, self.age, 7.0, *coarser)[0]
        self.raw_month = np.maximum(self.raw_week, so.given_still_open(*by_weekday, self.age, 30.0, *coarser)[0])
        morning_of = information_cutoff(self.asked)
        each = pd.DatetimeIndex(sorted(morning_of.unique()))
        self.stayed = so.old_enough(replay.service_code, utc_ns(cases["opened_at_utc"]), self.row, self.age,
                                    pd.Series(cutoffs_ns(each), index=each).reindex(morning_of).to_numpy()) * self.still
        self.by_weekday = by_weekday
        self.by_type = by_type


def ratios(moments: Moments, folds, supportable: np.ndarray) -> np.ndarray:
    """What happened over what was forecast for the next week, per fold, from answers on record a day before the fold began, in the eight weeks before."""
    asked = moments.asked.to_numpy().astype("datetime64[ns]")
    out = np.ones(len(folds) + 1)                                    # the last entry is for moments outside every fold
    for k, fold in enumerate(folds):
        known_by = np.datetime64(fold.train_cutoff - pd.Timedelta(days=8))
        recent = (asked <= known_by) & (asked > known_by - np.timedelta64(so.RESCALE_DAYS, "D")) & supportable[moments.row]
        out[k] = so.recent_ratio(moments.raw_week[recent], moments.week[recent])
    return out


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--trial", action="store_true", help="a private run: tables go to outputs/ and nothing is recorded")
    args = parser.parse_args(argv)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400); pd.set_option("display.max_colwidth", 110)
    started = time.time()

    prep = common.load_new_system(log=lambda m: print(m, flush=True))
    scored_rows = common.stored_forecasts("e4_strategies", [REFERENCE], with_curves=True)[REFERENCE].index.to_numpy()
    names = prep.cases["service_raw"].astype("object").fillna("unknown").to_numpy()
    supportable = supportable_status(prep) == "supported"
    folds = make_folds()
    first_needed = folds[0].train_cutoff - pd.Timedelta(days=8 + so.RESCALE_DAYS + 1)
    time_days, state, follow = (prep.outcomes[c].to_numpy() for c in ("time_days", "state", "follow_up_days"))
    opened = pd.to_datetime(prep.cases["opened_at"]).reset_index(drop=True)
    may_estimate = ~np.isin(names, HELD_BACK)

    group: Dict[str, Moments] = {label: Moments(prep, ages, first_needed, supportable) for label, ages in WAITS.items()}
    fold_of = {label: so.fold_of(m.asked, folds) for label, m in group.items()}
    scored = {label: np.isin(m.row, scored_rows) & supportable[m.row] & (fold_of[label] >= 0) & ~np.isnan(m.week) for label, m in group.items()}
    in_use, own = ratios(group[CHECKED], folds, supportable), ratios(group[UNDER_A_DAY], folds, supportable)
    print(f"  curves for {sum(len(m.row) for m in group.values()):,} moments in {time.time() - started:.0f} s", flush=True)        # safe: a count of hundreds of thousands and a timing

    # The comparator of the still-open study, recomputed: if these are not its moments and its chances, nothing is written.
    known = scored[CHECKED]
    again = float(np.mean((np.clip(group[CHECKED].raw_week * in_use[fold_of[CHECKED]], 0, 1) - group[CHECKED].week)[known] ** 2))
    published = pd.read_csv(common.REPORTS / "open_answer" / "scores.csv")
    print(f"  {int(known.sum()):,} moments at the nine waits, 7-day score {again:.6f}", flush=True)                                   # safe: tens of thousands of moments
    if int(known.sum()) != 72426 or int(published["rows"].max()) != 72426:
        raise SystemExit("these are not the moments of the still-open study: nothing is written")

    # ---- which screen every moment gets, by the contract's own rules ------------------------------------------------------------------
    chance = {(label, AS_NOW): np.clip(m.raw_week * in_use[fold_of[label]], 0.0, 1.0) for label, m in group.items()}
    chance[(UNDER_A_DAY, OWN)] = np.clip(group[UNDER_A_DAY].raw_week * own[fold_of[UNDER_A_DAY]], 0.0, 1.0)
    month = {label: np.clip(m.raw_month * in_use[fold_of[label]], 0.0, 1.0) for label, m in group.items()}

    def screens_of(label: str, estimate_from: float) -> np.ndarray:
        """The rule that decides for every moment. ``estimate_from`` stands in for the contract's age limit, to see what is behind it."""
        m, before = group[label], open_screens.ESTIMATE_FROM_DAYS
        open_screens.ESTIMATE_FROM_DAYS = estimate_from
        try:
            return np.asarray([open_screens.choose(a, s, n, type_has_estimate=bool(e)).rule for a, s, n, e in zip(m.age, m.still, m.stayed, may_estimate[m.row])])
        finally:
            open_screens.ESTIMATE_FROM_DAYS = before

    rule = {label: screens_of(label, 0.0) for label in WAITS}        # rule 9 here means: would get an estimate if rule 8 did not exist
    estimate = {label: scored[label] & (rule[label] == 9) for label in WAITS}

    # The scalar functions of the contract against the study's own arithmetic, on a sample.
    pick = np.random.default_rng(0).choice(np.flatnonzero(estimate[BETWEEN]), size=2000, replace=False)
    m = group[BETWEEN]
    widest = max(abs(open_screens.chance_closed_within(so.EDGES, m.by_weekday[0][i], m.by_weekday[1][i], m.age[i], 7.0) - m.raw_week[i]) for i in pick)
    widest = max(widest, *(abs(open_screens.shares_at(so.EDGES, m.by_type[0][i], m.by_type[1][i], m.age[i])[1] - m.still[i]) for i in pick))
    print(f"  the contract's functions against the study's arithmetic on 2,000 moments: largest difference {widest:.1e}", flush=True)
    if widest > 1e-9:
        raise SystemExit("the contract's functions do not give the study's numbers: nothing is written")

    cells: List[Tuple[object, np.ndarray, np.ndarray]] = []          # every published set of moments, for the check against subtraction
    service = {label: names[m.row] for label, m in group.items()}
    week_of = {label: opened.iloc[m.row].reset_index(drop=True) for label, m in group.items()}

    # ---- the weekly sentence, sentence by sentence -------------------------------------------------------------------------------------
    def sentence_rows(label: str, ratio: str, sentence, wording: str) -> List[dict]:
        shown, y = words_of(chance[(label, ratio)], sentence), group[label].week
        out = []
        for text in sorted(set(shown[estimate[label]]), key=value_of):
            mask = estimate[label] & (shown == text)
            cells.append(((label, "week"), mask, y))
            entry = {"open_for": label, "ratio": ratio, "wording": wording, "sentence": text, "rows": int(mask.sum())}
            if mask.sum() >= common.SMALL_GROUP:
                low, high = interval(y[mask], week_of[label][mask])
                happened = float(y[mask].mean())
                entry.update({"share_closed": happened, "ci_low": low, "ci_high": high, "average_chance": float(chance[(label, ratio)][mask].mean()),
                              "verdict": "too few to judge" if mask.sum() < MIN_JUDGED else "holds" if holds(text, happened, sentence) else "does not hold"})
            out.append(entry)
        return out

    contract, every_tenth = "the contract's", "with every tenth worded"
    options = [(CHECKED, AS_NOW), (BETWEEN, AS_NOW), (UNDER_A_DAY, AS_NOW), (UNDER_A_DAY, OWN)]
    weekly = pd.DataFrame([row for label, ratio in options for wording, sentence in ((contract, open_screens.weekly_sentence), (every_tenth, full_weekly_sentence))
                           for row in sentence_rows(label, ratio, sentence, wording)])

    # ---- rule 2: may a request open less than a day get the estimate? -----------------------------------------------------------------
    day_or_more = [distance_by_type(np.asarray([value_of(t) for t in words_of(chance[(label, AS_NOW)], open_screens.weekly_sentence)]), group[label].week, service[label], estimate[label])
                   for label in (CHECKED, BETWEEN)]
    allowed_distance = max(d for d, _ in day_or_more)
    decision_rows, taken = [], None
    for label, ratio in options:
        said = np.asarray([value_of(t) for t in words_of(chance[(label, ratio)], full_weekly_sentence)])
        distance, types = distance_by_type(said, group[label].week, service[label], estimate[label])
        mine = weekly[(weekly["open_for"] == label) & (weekly["ratio"] == ratio) & (weekly["wording"] == every_tenth)]
        failed = int((mine["verdict"] == "does not hold").sum())
        passes = failed == 0 and distance <= allowed_distance + 1e-12
        if label == UNDER_A_DAY and passes and taken is None:
            taken = ratio
        decision_rows.append({"open_for": label, "ratio": ratio, "rows": int(estimate[label].sum()), "sentences_judged": int((mine["verdict"] != "too few to judge").sum()),
                              "sentences_that_do_not_hold": failed, "issue_types": types, "average_distance_by_issue_type": distance,
                              "verdict": ("passes" if passes else "does not pass") if label == UNDER_A_DAY else "the measure to meet"})
    decision = pd.DataFrame(decision_rows)

    # ---- coverage: which screen, and what became of the requests on it -----------------------------------------------------------------
    names_of = {3: open_screens.NO_ESTIMATE_FOR_TYPE, 6: open_screens.UNUSUAL, 7: "primary answer only: too few similar requests", 9: open_screens.ESTIMATE}
    screen_rows = []
    for label in WAITS:
        base = scored[label] & (rule[label] != 3)
        for code in (9, 6, 7):
            mask = base & (rule[label] == code)
            cells.append(((label, "week"), mask, group[label].week))
            entry = {"open_for": label, "screen": names_of[code], "moments": int(base.sum()), "rows": int(mask.sum()), "share_of_moments": float(mask.sum() / base.sum())}
            if mask.sum() >= common.SMALL_GROUP:
                entry["closed_within_next_7_days"] = float(group[label].week[mask].mean())
                entry["average_chance"] = float(chance[(label, AS_NOW)][mask].mean())
            screen_rows.append(entry)
    screens = pd.DataFrame(screen_rows)

    # ---- the primary answer against what became of requests of the same type filed in the same two weeks ------------------------------------
    filed_fold = so.fold_of(opened, folds)
    primary_rows = []
    order = (open_screens.USUAL_WAIT, open_screens.LONGER, open_screens.MUCH_LONGER)
    band = {open_screens.USUAL_WAIT: (0.5, 1.0), open_screens.LONGER: (0.2, 0.5), open_screens.MUCH_LONGER: (0.0, 0.2)}
    for label, m in group.items():
        actual = np.full(len(m.row), np.nan)
        for a in m.ages:
            watched = scored_rows[(follow[scored_rows] >= a) & supportable[scored_rows]]
            open_then = ((state[watched] == STILL_OPEN) | (time_days[watched] > a)).astype("float64")
            each = pd.DataFrame({"service": names[watched], "fold": filed_fold[watched], "open": open_then}).groupby(["service", "fold"])["open"].agg(["mean", "size"])
            mine = np.flatnonzero(m.age == a)
            found = each.reindex(pd.MultiIndex.from_arrays([names[m.row[mine]], filed_fold[m.row[mine]]]))
            actual[mine] = np.where(found["size"].to_numpy() >= MIN_ACTUAL, found["mean"].to_numpy(), np.nan)
        base = scored[label] & (rule[label] != 3) & ~np.isnan(actual)
        said = words_of(m.still, open_screens.primary_answer)
        for text in order:
            mask = base & (said == text)
            low, high = band[text]
            right = (actual > low) & (actual <= high) | ((text == open_screens.MUCH_LONGER) & (actual <= high))
            close = (actual > low - CLOSE_BY) & (actual <= high + CLOSE_BY)
            cells.append(((label, "week"), mask, m.week))
            cells.append(((label, "primary answer right"), mask, right.astype("float64")))
            entry = {"open_for": label, "primary_answer": text, "rows": int(mask.sum())}
            if mask.sum() >= common.SMALL_GROUP:
                entry.update({"share_right": float(right[mask].mean()), "share_right_or_within_5_points": float(close[mask].mean()),
                              "average_share_still_open_stated": float(m.still[mask].mean()), "average_share_still_open_that_held": float(actual[mask].mean())})
            primary_rows.append(entry)
    primary = pd.DataFrame(primary_rows)

    # ---- by two weeks of asking, and by issue type --------------------------------------------------------------------------------------
    said_value = {key: np.asarray([value_of(t) for t in words_of(values, open_screens.weekly_sentence)]) for key, values in chance.items()}
    period_rows, type_rows, left_out = [], [], 0
    for label, ratio in ((CHECKED, AS_NOW), (BETWEEN, AS_NOW), (UNDER_A_DAY, taken or AS_NOW)):
        y, value = group[label].week, chance[(label, ratio)]
        for k, fold in enumerate(folds):
            mask = estimate[label] & (fold_of[label] == k)
            cells.append(((label, "week"), mask, y))
            entry = {"open_for": label, "two_weeks_from": str(pd.Timestamp(fold.train_cutoff).date()), "rows": int(mask.sum())}
            if mask.sum() >= common.SMALL_GROUP:
                entry.update({"share_closed": float(y[mask].mean()), "average_chance": float(value[mask].mean()), "average_as_worded": float(said_value[(label, ratio)][mask].mean())})
            period_rows.append(entry)
        for name, n in pd.Series(service[label][estimate[label]]).value_counts().items():
            if n < MIN_JUDGED:
                continue
            mask = estimate[label] & (service[label] == name)
            rest = scored[label] & (service[label] == name) & ~mask     # what another table, which holds all moments of this type, would give away
            safe = report_fields.share_is_safe(float(y[mask].sum()), float(mask.sum())) and (not rest.any() or report_fields.share_is_safe(float(y[rest].sum()), float(rest.sum())))
            if not safe:
                left_out += 1
                continue
            type_rows.append({"open_for": label, "service": name, "rows": int(mask.sum()), "share_closed": float(y[mask].mean()), "average_chance": float(value[mask].mean()),
                              "average_as_worded": float(said_value[(label, ratio)][mask].mean())})
    by_period, by_type = pd.DataFrame(period_rows), pd.DataFrame(type_rows)
    for label in WAITS:                                              # the listed types together: what is left of the group could be worked out from them
        listed = [row["service"] for row in type_rows if row["open_for"] == label]
        cells.append(((label, "week"), estimate[label] & np.isin(service[label], listed), group[label].week))

    # ---- behind "More details": the month, and how many of the issue type are closed by now ------------------------------------------------------
    detail_rows = []
    for label, m in group.items():
        shown = words_of(np.maximum(month[label], chance[(label, AS_NOW)]), open_screens.monthly_sentence)
        for text in sorted(set(shown[estimate[label] & ~np.isnan(m.month)]), key=value_of):
            mask = estimate[label] & ~np.isnan(m.month) & (shown == text)
            cells.append(((label, "month"), mask, m.month))
            entry = {"open_for": label, "line": "within a month", "sentence": text, "rows": int(mask.sum())}
            if mask.sum() >= common.SMALL_GROUP:
                happened = float(m.month[mask].mean())
                entry.update({"share": happened, "verdict": "too few to judge" if mask.sum() < MIN_JUDGED else "holds" if holds(text, happened, open_screens.monthly_sentence) else "does not hold"})
            detail_rows.append(entry)
    details = pd.DataFrame(detail_rows)

    # ---- what the words cost, against the chance itself and against one number for everybody ----------------------------------------------------------
    cost_rows = []
    for label, ratio in ((CHECKED, AS_NOW), (BETWEEN, AS_NOW), (UNDER_A_DAY, taken or AS_NOW)):
        m, mask, y = group[label], estimate[label], group[label].week
        asked = m.asked.to_numpy().astype("datetime64[ns]")
        flat = np.full(len(folds) + 1, np.nan)
        for k, fold in enumerate(folds):
            known_by = np.datetime64(fold.train_cutoff - pd.Timedelta(days=8))
            recent = (asked <= known_by) & (asked > known_by - np.timedelta64(so.RESCALE_DAYS, "D")) & supportable[m.row] & ~np.isnan(y)
            flat[k] = float(y[recent].mean())
        exact = (chance[(label, ratio)][mask] - y[mask]) ** 2
        for what, value in (("the chance itself", chance[(label, ratio)]), ("the sentence, read as a number", said_value[(label, ratio)]),
                            ("one number for every request, from the eight weeks before", flat[fold_of[label]])):
            loss = (value[mask] - y[mask]) ** 2
            entry = {"open_for": label, "what_is_shown": what, "rows": int(mask.sum()), "score": float(loss.mean())}
            if what != "the chance itself":
                out = common.paired_weighted(loss, exact, np.ones(int(mask.sum())), week_of[label][mask].reset_index(drop=True))
                entry.update({"worse_by_pct": out["difference_pct"], "ci_low_pct": out["ci_low_pct"], "ci_high_pct": out["ci_high_pct"]})
            cost_rows.append(entry)
    cost = pd.DataFrame(cost_rows)

    # ---- the same request at the next wait: does the sentence jump about? ---------------------------------------------------------------------------
    both = {k: np.concatenate([np.asarray(v[CHECKED]), np.asarray(v[BETWEEN])]) for k, v in
            {"row": {g: group[g].row for g in WAITS}, "age": {g: group[g].age for g in WAITS}, "fit": estimate, "scored": scored,
             "value": {g: said_value[(g, AS_NOW)] for g in (CHECKED, BETWEEN)}}.items()}
    sort = np.lexsort((both["age"], both["row"]))
    first, second = sort[:-1], sort[1:]
    pair = (both["row"][first] == both["row"][second]) & both["fit"][first] & both["scored"][second]
    first, second = first[pair], second[pair]
    stable_rows = []
    for low, high, text in ((1.0, 3.0, "1 to 3 days"), (4.0, 7.0, "4 to 7 days"), (8.0, 14.0, "8 to 14 days"), (17.0, 30.0, "17 to 25 days")):
        here = (both["age"][first] >= low) & (both["age"][first] <= high)
        kept = here & both["fit"][second]
        step = np.abs(np.rint((both["value"][second] - both["value"][first]) * 10))
        n = int(here.sum())
        entry = {"first_seen_at": text, "pairs": n}
        if n >= common.SMALL_GROUP:
            entry.update({"_no_estimate_later": int((here & ~kept).sum()), "share_with_no_estimate_at_the_next_wait": float((here & ~kept).sum() / n),
                          "_same": int((kept & (step == 0)).sum()), "share_with_the_same_sentence": float((kept & (step == 0)).sum() / n),
                          "_one": int((kept & (step == 1)).sum()), "share_one_tenth_apart": float((kept & (step == 1)).sum() / n),
                          "_more": int((kept & (step >= 2)).sum()), "share_two_or_more_tenths_apart": float((kept & (step >= 2)).sum() / n)})
        stable_rows.append(entry)
    stable = pd.DataFrame(stable_rows)

    # ---- nothing small may be left when two published sets of moments are subtracted ------------------------------------------------------------------
    m, y = group[CHECKED], group[CHECKED].week                       # what earlier studies published on the nine waits
    all_known = scored[CHECKED]
    old_allowed = all_known & (m.still > open_answer.DELAY_RULE) & (m.stayed >= open_answer.HISTORY_FLOOR)
    old = [all_known] + [all_known & (m.age == a) for a in m.ages] + [all_known & (so.delay_band(m.still) == c) for c in range(len(so.DELAY_BANDS))]
    old += [old_allowed & (open_answer.tenths_shown(chance[(CHECKED, AS_NOW)]) == t) for t in range(11)] + [all_known & ~old_allowed]
    old += [all_known & (fold_of[CHECKED] == k) for k in range(len(folds))]
    cells += [((CHECKED, "week"), mask, y) for mask in old]
    unique, seen = [], set()
    for shared, mask, answer in cells:
        key = (shared, np.packbits(mask).tobytes())
        if key not in seen:
            seen.add(key); unique.append((shared, mask, answer))
    given_away = open_answer.small_differences(unique)
    print(f"  published sets of moments: {len(unique)}; pairs whose difference would be small: {len(given_away)}; issue types left out of the table by type: {left_out}", flush=True)
    for shared in sorted(set(map(str, given_away))):
        print(f"    {shared}", flush=True)                           # safe: the names of a group of waits and of a measure
    if given_away:
        raise SystemExit("two published sets of moments could be subtracted to give something under 11: regroup before anything is written")

    # ---- written under the rule, then shown from what was written ------------------------------------------------------------------------------------------
    folder = common.OUTPUTS / "open_wording_trial" if args.trial else FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    tables = {"weekly_sentences": weekly, "under_a_day": decision, "screens": screens, "primary_answers": primary, "by_period": by_period, "by_type": by_type,
              "details": details, "cost_of_words": cost, "next_wait": stable}
    for name, table in tables.items():
        kept = common.write(table, folder, name, spec=report_fields.REGISTRY[f"open_wording/{name}.csv"])
        print(f"\n{name}"); common.show(kept, view_of=common.report_name(folder, name))
    print(f"\n  under a day: {'the weekly estimate may be shown, with ' + taken if taken else 'rule 8 stays, no weekly estimate'}", flush=True)       # safe: the outcome of a rule
    print("  ratio per fold, requests open 1 to 30 days: " + ", ".join(f"{r:.2f}" for r in in_use[:-1]), flush=True)                                      # safe: ratios of sums over thousands
    print("  ratio per fold, requests open less than a day: " + ", ".join(f"{r:.2f}" for r in own[:-1]), flush=True)                                      # safe: the same

    if args.trial:
        print(f"trial run: its tables are private, in outputs/. {time.time() - started:.0f} s")                                                             # safe: a timing
        return 0
    judged = weekly[(weekly["wording"] == contract) & (weekly["verdict"] != "too few to judge")]
    common.record_run("open_wording", prep.snapshot,
                      {"contract_version": open_screens.VERSION, "waits_days": {k: [round(a, 4) for a in v] for k, v in WAITS.items()}, "min_judged": MIN_JUDGED,
                       "min_actual": MIN_ACTUAL, "held_back": list(HELD_BACK)},
                      {"scored_rows": int(sum(s.sum() for s in scored.values())), "sentences_judged": int(len(judged)),
                       "sentences_that_do_not_hold": int((judged["verdict"] == "does not hold").sum()), "under_a_day": taken or "rule 8 stays"},
                      time.time() - started)
    print(f"done in {time.time() - started:.0f} s")                                                                                                          # safe: a timing
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
