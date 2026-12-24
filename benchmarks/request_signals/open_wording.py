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

First round: fixed before anything here was scored (commit bd229bf)
------------------------------------------------------------------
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

What the first round showed
---------------------------
At the nine waits every sentence judged holds. At the waits between them "About
4 in 10" does not: from the fourth day on, a chance of 35% or more was too
hopeful, whichever set of waits one looks at. The nine waits pooled had hidden
it behind the first three days, where such chances are common and right. Issue
type by issue type, one was far off: abandoned vehicles.

Under a day, with a ratio of its own, all sentences of the contract hold. The
code that applied rule 2 asked for more than the rule says: it also tested
"Nearly all", which is not a sentence of the contract, and that one fails. The
table gives both readings. The rule as written is met.

Second round: fixed after the first and before anything of it was run
---------------------------------------------------------------------
Exploratory by construction, because it answers what the first round showed.

5. Under a day the estimate is given, with a ratio of its own.
6. An issue type gets no estimate while its recent ones were too far off: over
   the requests whose answer became known in the eight weeks before, at least 30
   different ones, what was said and what happened differ by more than 10
   points. Counted apart for requests open less than a day and a day or more.
   The rule is kept only if it finds something: on the estimates it withholds,
   the distance between said and happened (issue type by issue type, two weeks
   by two weeks) must be at least twice that on the estimates it leaves, and it
   may withhold at most one estimate in ten.
7. An estimate is worded with no higher tenth than held: up to 9 in 10 under a
   day, 6 in 10 for 1 to 3 days, 3 in 10 for more than 3 days. The last limit is
   looked at in the first and the second eight weeks separately. It stays only
   if in both a chance of 35% or more came true less than 35% of the time.
8. The line about a month, behind "More details", is given only for those
   groups of waits where every judged sentence of it holds.

What the second round showed, and what was chosen after it
----------------------------------------------------------
Rules 5 and 7 hold. Rule 6 does not meet its own condition and is not kept: that
an issue type was off in the last eight weeks says little about the next two.
No group of waits passes rule 8, so the line about a month is gone.

The issue types that were far off turned out to be new ones. The City moves
issue types into its current system one after another, and in the first weeks
nobody has seen yet how their long waits end.

9. No estimate for an issue type that has been on record for less than six
   weeks, counted from its twentieth request. This rule was found by looking at
   the same requests it is measured on. Its length was not tuned: a request open
   30 days asks about day 37, and six weeks is the first whole number of weeks
   beyond that. ``short_history.csv`` shows both sides of the line.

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
from typing import Callable, Dict, List, Sequence, Tuple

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
FEW_DAYS, LONGER_THAN = "1 to 3 days", "more than 3 days"
GROUPS = (UNDER_A_DAY, FEW_DAYS, LONGER_THAN)                        # the second round: the groups the words depend on
A_DAY_OR_MORE = "a day or more"
MIN_JUDGED = 500                                                     # a sentence is judged from this many moments on
MIN_ACTUAL = 30                                                      # with fewer requests filed in the same two weeks, all sixteen weeks are compared with
AS_NOW, OWN = "the ratio in use, counted on requests open 1 to 30 days", "a ratio of its own, counted on requests open less than a day"
REST = " similar requests that were still open this long were closed within the next week."
CLOSE_BY = 0.05
HIGH = 0.35                                                          # from here on a chance is worded as 4 in 10 or more
RECENTLY_OFF_BY, RECENTLY_OFF_REQUESTS = 0.10, 30                    # rule 6: ten points, judged from thirty different requests on
WORTH_IT, AT_MOST = 2.0, 0.10                                        # rule 6: how much worse the withheld estimates must be, and how many may go
ARRIVED_AT = 20                                                      # rule 9: an issue type is on record from its twentieth request on


def words_of(chances: np.ndarray, sentence: Callable[..., str], ages=None) -> np.ndarray:
    """The sentence for every chance (and age), from the function that words it. Each distinct pair is worded once."""
    chances = np.asarray(chances, dtype="float64")
    if ages is None:
        values, back = np.unique(chances, return_inverse=True)
        return np.asarray([sentence(float(v)) for v in values], dtype=object)[back]
    out = np.empty(len(chances), dtype=object)
    ages = np.asarray(ages, dtype="float64")
    for a in np.unique(ages):
        mine = ages == a
        out[mine] = words_of(chances[mine], lambda c: sentence(c, float(a)))
    return out


def first_round_sentence(chance: float) -> str:
    """The weekly sentence of contract 0.3: "More than half" from 65% on."""
    if chance < 0.05:
        return "Very few" + REST
    return ("More than half of" if chance >= 0.65 else f"About {open_screens.tenths(chance)} in 10") + REST


def every_tenth_sentence(chance: float) -> str:
    """The same with every tenth worded, to see which of the higher ones hold."""
    if chance >= 0.95:
        return "Nearly all" + REST
    return first_round_sentence(chance) if chance < 0.65 else f"About {open_screens.tenths(chance)} in 10" + REST


def monthly_sentence(chance: float, age: float) -> str:
    """The line about a month that version 0.3 of the contract had behind "More details". No longer in the contract."""
    return "Very few were closed within a month." if chance < 0.05 else f"About {min(open_screens.tenths(chance), open_screens.highest_tenth(age))} in 10 were closed within a month."


def recently_off(said: float, happened: float, requests: int) -> bool:
    """Rule 6: whether the recent estimates for an issue type were too far off to give another."""
    return requests >= RECENTLY_OFF_REQUESTS and abs(said - happened) > RECENTLY_OFF_BY


def on_record_since(opened: pd.Series, service: np.ndarray, nth: int = ARRIVED_AT) -> pd.Series:
    """Rule 9: when each issue type had its ``nth`` request. Missing for a type with fewer."""
    order = np.argsort(pd.to_datetime(opened).to_numpy(), kind="stable")
    frame = pd.DataFrame({"service": np.asarray(service)[order], "opened": pd.to_datetime(opened).to_numpy()[order]})
    return frame[frame.groupby("service").cumcount() == nth - 1].set_index("service")["opened"]


def holds(sentence_shown: str, happened: float, sentence: Callable[[float], str]) -> bool:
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
    frame = pd.DataFrame({"service": np.asarray(service)[mask], "said": said[mask], "answer": answer[mask]})
    each = frame.groupby("service").agg(n=("answer", "size"), said=("said", "mean"), happened=("answer", "mean"))
    each = each[each["n"] >= minimum]
    if each.empty:
        return float("nan"), 0
    return float(np.average((each["said"] - each["happened"]).abs(), weights=each["n"])), int(len(each))


def pairs_given_away(cells: Sequence[Tuple[object, np.ndarray, np.ndarray, str]]) -> List[str]:
    """The names of the pairs of published sets, one inside the other, whose difference would be small (``open_answer.small_differences``)."""
    out = []
    for i, (shared, mask, answer, name) in enumerate(cells):
        for other_shared, other_mask, other_answer, other_name in cells[i + 1:]:
            if shared == other_shared and open_answer.small_differences([(shared, mask, answer), (shared, other_mask, other_answer)]):
                out.append(f"{shared}: {name} | {other_name}")
    return out


def recently_off_types(service: np.ndarray, request: np.ndarray, said: np.ndarray, answer: np.ndarray) -> List[str]:
    """Rule 6 on one build's recent moments: the issue types whose estimates were too far off."""
    frame = pd.DataFrame({"service": service, "request": request, "said": said, "answer": answer})
    each = frame.groupby("service").agg(said=("said", "mean"), happened=("answer", "mean"), requests=("request", "nunique"))
    return [name for name, row in each.iterrows() if recently_off(row["said"], row["happened"], int(row["requests"]))]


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


def recent_moments(asked: np.ndarray, fold) -> np.ndarray:
    """Moments whose answer for the next week was on record a day before the fold began, in the eight weeks before."""
    known_by = np.datetime64(fold.train_cutoff - pd.Timedelta(days=8))
    return (asked <= known_by) & (asked > known_by - np.timedelta64(so.RESCALE_DAYS, "D"))


def ratios(moments: Moments, folds, use: np.ndarray) -> np.ndarray:
    """What happened over what was forecast for the next week, per fold, on the recent moments among ``use``."""
    asked = moments.asked.to_numpy().astype("datetime64[ns]")
    out = np.ones(len(folds) + 1)                                    # the last entry is for moments outside every fold
    for k, fold in enumerate(folds):
        recent = recent_moments(asked, fold) & use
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
    time_days, state, follow = (prep.outcomes[c].to_numpy() for c in ("time_days", "state", "follow_up_days"))
    opened = pd.to_datetime(prep.cases["opened_at"]).reset_index(drop=True)

    # Every wait in one table, so that any two published sets of moments can be compared.
    m = Moments(prep, tuple(sorted(a for ages in WAITS.values() for a in ages)), folds[0].train_cutoff - pd.Timedelta(days=8 + so.RESCALE_DAYS + 1), supportable)
    asked, service, y = m.asked.to_numpy().astype("datetime64[ns]"), names[m.row], m.week
    fold = so.fold_of(m.asked, folds)
    filed = opened.iloc[m.row].reset_index(drop=True)
    in_set = {label: np.isin(m.age, ages) for label, ages in WAITS.items()}
    young = in_set[UNDER_A_DAY]
    in_group = {UNDER_A_DAY: young, FEW_DAYS: ~young & (m.age <= 3.0), LONGER_THAN: m.age > 3.0}
    has_estimate = ~np.isin(service, HELD_BACK)
    scored = np.isin(m.row, scored_rows) & (fold >= 0) & ~np.isnan(y)
    print(f"  curves for {len(m.row):,} moments in {time.time() - started:.0f} s", flush=True)                          # safe: a count of hundreds of thousands and a timing

    # ---- the moments and the ratios of the earlier studies have to come out again -------------------------------------------------------
    in_use, own = ratios(m, folds, in_set[CHECKED]), ratios(m, folds, young)
    before = pd.read_csv(common.REPORTS / "open_answer" / "ratios_by_fold.csv")
    before = pd.to_numeric(before[before["next_days"] == 7]["ratio_from_the_eight_weeks_before"]).to_numpy()
    gap = float(np.max(np.abs(before - in_use[:-1])))
    n_nine = int((scored & in_set[CHECKED]).sum())
    print(f"  {n_nine:,} moments at the nine waits; largest difference to the ratios published before {gap:.1e}", flush=True)   # safe: tens of thousands of moments, and a gap between ratios
    if n_nine != 72426 or gap > 1e-9:
        raise SystemExit("the moments or the ratios of the still-open study were not reproduced: nothing is written")

    def worded_value(texts: np.ndarray) -> np.ndarray:
        kinds = {t: value_of(t) for t in set(texts)}
        return np.asarray([kinds[t] for t in texts])

    chance_in_use = np.clip(m.raw_week * in_use[fold], 0.0, 1.0)
    chance = np.where(young, np.clip(m.raw_week * own[fold], 0.0, 1.0), chance_in_use)
    month = np.maximum(chance, np.clip(m.raw_month * np.where(young, own[fold], in_use[fold]), 0.0, 1.0))
    since = on_record_since(opened, names)
    on_record = (m.asked - pd.to_datetime(pd.Series(service).map(since))).dt.total_seconds().to_numpy() / 86400.0
    on_record = np.where(np.isnan(on_record), 0.0, on_record)
    # The rules of the contract, by the contract's own function. The first two rounds came before the rule about new issue types.
    rule = np.asarray([open_screens.choose(a, s, n, float("inf"), type_has_estimate=bool(e)).rule for a, s, n, e in zip(m.age, m.still, m.stayed, has_estimate)])
    could = rule == 9
    first = scored & could

    pick = np.random.default_rng(0).choice(np.flatnonzero(first), size=3000, replace=False)
    widest = max(max(abs(open_screens.chance_closed_within(so.EDGES, m.by_weekday[0][i], m.by_weekday[1][i], m.age[i], 7.0) - m.raw_week[i]),
                     abs(open_screens.shares_at(so.EDGES, m.by_type[0][i], m.by_type[1][i], m.age[i])[1] - m.still[i])) for i in pick)
    print(f"  the contract's functions against the study's arithmetic on 3,000 moments: largest difference {widest:.1e}", flush=True)
    if widest > 1e-9:
        raise SystemExit("the contract's functions do not give the study's numbers: nothing is written")

    cells: List[Tuple[object, np.ndarray, np.ndarray, str]] = []     # every published set of moments, for the check against subtraction

    def publish(mask: np.ndarray, answer: np.ndarray, name: str, shared: str = "week") -> int:
        cells.append((shared, mask, answer, name))
        return int(mask.sum())

    def judged(mask: np.ndarray, text: str, answer: np.ndarray, sentence, enough: int = MIN_JUDGED) -> str:
        return "too few to judge" if mask.sum() < enough else "holds" if holds(text, float(answer[mask].mean()), sentence) else "does not hold"

    # ==== first round: the sentences of contract 0.3, and the rule about requests open less than a day =========================================
    first_rows, texts = [], words_of(chance, every_tenth_sentence)
    for label in WAITS:
        base = first & in_set[label]
        for text in sorted(set(texts[base]), key=value_of):
            mask = base & (texts == text)
            entry = {"open_for": label, "sentence": text, "rows": publish(mask, y, f"first round, {label}, {text[:13]}")}
            if mask.sum() >= common.SMALL_GROUP:
                low, high = interval(y[mask], filed[mask])
                entry.update({"share_closed": float(y[mask].mean()), "ci_low": low, "ci_high": high, "average_chance": float(chance[mask].mean()),
                              "verdict": judged(mask, text, y, every_tenth_sentence)})
            first_rows.append(entry)
    for text in sorted(set(texts[first & ~young]), key=value_of):    # the two sets of waits added up, which a reader can do
        publish(first & ~young & (texts == text), y, f"first round, nine and between, {text[:13]}")
    first_test = pd.DataFrame(first_rows)

    decision_rows = []
    for label, ratio, value in ((CHECKED, AS_NOW, chance_in_use), (BETWEEN, AS_NOW, chance_in_use), (UNDER_A_DAY, AS_NOW, chance_in_use), (UNDER_A_DAY, OWN, chance)):
        base, failing = first & in_set[label], {}
        for how, sentence in (("contract", first_round_sentence), ("every_tenth", every_tenth_sentence)):
            shown = words_of(value, sentence)
            verdicts = [judged(base & (shown == text), text, y, sentence) for text in set(shown[base])]
            failing[how] = (sum(v != "too few to judge" for v in verdicts), sum(v == "does not hold" for v in verdicts))
        distance, types = distance_by_type(worded_value(words_of(value, every_tenth_sentence)), y, service, base)
        decision_rows.append({"open_for": label, "ratio": ratio, "rows": int(base.sum()), "contract_sentences_judged": failing["contract"][0],
                              "contract_sentences_that_do_not_hold": failing["contract"][1], "sentences_judged_with_every_tenth": failing["every_tenth"][0],
                              "that_do_not_hold_with_every_tenth": failing["every_tenth"][1], "issue_types": types, "average_distance_by_issue_type": distance})
    decision = pd.DataFrame(decision_rows)
    to_meet = decision[decision["open_for"] != UNDER_A_DAY]["average_distance_by_issue_type"].max()
    near = decision["average_distance_by_issue_type"] <= to_meet + 1e-12
    is_young = decision["open_for"] == UNDER_A_DAY
    for column, failing in (("as_the_rule_is_written", "contract_sentences_that_do_not_hold"), ("as_the_first_code_read_it", "that_do_not_hold_with_every_tenth")):
        decision[column] = np.where(~is_young, "the measure to meet", np.where((decision[failing] == 0) & near, "passes", "does not pass"))

    # ==== second round: rule 6, an issue type whose recent estimates were too far off ==========================================================
    off = np.zeros(len(m.row), dtype=bool)
    withheld_types: List[Tuple[int, str, str]] = []
    for k, one in enumerate(folds):
        for part, which in ((UNDER_A_DAY, young), (A_DAY_OR_MORE, ~young)):
            recent = recent_moments(asked, one) & which & could & ~np.isnan(y)
            ratio = own[k] if part == UNDER_A_DAY else in_use[k]
            bad = recently_off_types(service[recent], m.row[recent], np.clip(m.raw_week[recent] * ratio, 0.0, 1.0), y[recent])
            off |= (fold == k) & which & np.isin(service, bad)
            withheld_types += [(k, part, name) for name in bad]

    def distance_by_type_and_period(mask: np.ndarray) -> float:
        frame = pd.DataFrame({"service": service[mask], "fold": fold[mask], "said": chance[mask], "answer": y[mask]})
        each = frame.groupby(["service", "fold"]).agg(n=("answer", "size"), said=("said", "mean"), happened=("answer", "mean"))
        each = each[each["n"] >= MIN_ACTUAL]
        return float(np.average((each["said"] - each["happened"]).abs(), weights=each["n"]))

    gate_rows, keep_gate = [], {}
    for part, which in ((UNDER_A_DAY, young), (A_DAY_OR_MORE, ~young)):
        base = first & which
        apart = {}
        for what, mask in (("withheld", base & off), ("given", base & ~off)):
            entry = {"open_for": part, "estimate": what, "all_estimates": publish(base, y, f"rule 6, {part}, all"), "rows": publish(mask, y, f"rule 6, {part}, {what}"),
                     "share_of_estimates": float(mask.sum() / base.sum())}
            if mask.sum() >= common.SMALL_GROUP:
                apart[what] = distance_by_type_and_period(mask)
                entry.update({"share_closed": float(y[mask].mean()), "average_chance": float(chance[mask].mean()), "distance_by_issue_type_and_period": apart[what]})
            gate_rows.append(entry)
        keep_gate[part] = bool((base & off).sum() <= AT_MOST * base.sum() and apart.get("withheld", 0.0) >= WORTH_IT * apart["given"])
        for entry in gate_rows[-2:]:
            entry["the_rule"] = "kept" if keep_gate[part] else "not kept"
    gate = pd.DataFrame(gate_rows)
    off &= np.where(young, keep_gate[UNDER_A_DAY], keep_gate[A_DAY_OR_MORE])
    given = first & ~off

    # ---- rule 7: the limit from the fourth day on, in each half of the sixteen weeks ------------------------------------------------------------
    half_rows = []
    for text, mine in (("first eight weeks", fold < 4), ("last eight weeks", fold >= 4)):
        for band, low, high in (("25% to 35%, worded as 3 in 10", 0.25, HIGH), ("35% or more, worded as 3 in 10 because of the limit", HIGH, 1.01)):
            mask = given & in_group[LONGER_THAN] & mine & (chance >= low) & (chance < high)
            entry = {"asked_in": text, "chance": band, "rows": publish(mask, y, f"rule 7, {text}, {band[:12]}")}
            if mask.sum() >= common.SMALL_GROUP:
                entry.update({"share_closed": float(y[mask].mean()), "average_chance": float(chance[mask].mean())})
            half_rows.append(entry)
    halves = pd.DataFrame(half_rows)
    limit_stays = bool((halves[halves["chance"].str.startswith("35%")]["share_closed"] < HIGH).all())

    # ==== the contract as it comes out: every table below is about its own sentences ================================================================
    final_rule = np.asarray([open_screens.choose(a, s, n, d, type_has_estimate=bool(e)).rule for a, s, n, d, e in zip(m.age, m.still, m.stayed, on_record, has_estimate)])
    second_round, given = given, scored & (final_rule == 9)
    shown = words_of(chance, open_screens.weekly_sentence, m.age)
    value = worded_value(shown)
    by_age = {UNDER_A_DAY: 0.5, FEW_DAYS: 2.0, LONGER_THAN: 10.0}      # any age of the group words a share the same way

    def sentence_table(texts_: np.ndarray, answer: np.ndarray, base: np.ndarray, sentence, kind: str) -> pd.DataFrame:
        rows = []
        for label in GROUPS:
            for text in sorted(set(texts_[base & in_group[label]]), key=value_of):
                mask = base & in_group[label] & (texts_ == text)
                entry = {"open_for": label, "sentence": text, "rows": publish(mask, answer, f"{kind}, {label}, {text[:13]}", kind)}
                if mask.sum() >= common.SMALL_GROUP:
                    low, high = interval(answer[mask], filed[mask])
                    entry.update({"share_closed": float(answer[mask].mean()), "ci_low": low, "ci_high": high,
                                  "verdict": judged(mask, text, answer, lambda c, label=label: sentence(c, by_age[label]))})
                rows.append(entry)
        return pd.DataFrame(rows)

    sentences = sentence_table(shown, y, given, open_screens.weekly_sentence, "week")
    for text in sorted(set(shown[given & ~young]), key=value_of):
        publish(given & ~young & (shown == text), y, f"a day or more, {text[:13]}")
    said_month = words_of(month, monthly_sentence, m.age)
    months = sentence_table(said_month, m.month, given & ~np.isnan(m.month), monthly_sentence, "month")
    month_given = {label: not (months[months["open_for"] == label]["verdict"] == "does not hold").any() for label in GROUPS}
    months["the_line"] = months["open_for"].map({label: "given" if ok else "not given" for label, ok in month_given.items()})

    # ---- coverage: which screen, and what became of the requests on it ------------------------------------------------------------------------------
    reasons = {9: "primary answer and weekly estimate", 6: "unusually long wait", 7: "primary answer only: too few similar requests", 8: "primary answer only: an issue type new on record"}
    screen_rows = []
    for label in GROUPS:
        base = scored & has_estimate & in_group[label]
        for code in (9, 6, 8, 7):
            mask = base & (final_rule == code)
            entry = {"open_for": label, "screen": reasons[code], "moments": int(base.sum()), "rows": publish(mask, y, f"screen, {label}, {reasons[code][:30]}"),
                     "share_of_moments": float(mask.sum() / base.sum())}
            if mask.sum() >= common.SMALL_GROUP:
                entry["closed_within_next_7_days"] = float(y[mask].mean())
            screen_rows.append(entry)
    screens = pd.DataFrame(screen_rows)

    # ---- the primary answer, and "N in 10 are closed by now", against requests of the same type filed in the same two weeks -------------------------------
    # Where fewer than 30 were filed in those two weeks, against the issue type's requests of all sixteen weeks.
    filed_fold = so.fold_of(opened, folds)
    actual_open, actual_closed = np.full(len(m.row), np.nan), np.full(len(m.row), np.nan)
    for a in m.ages:
        watched = scored_rows[(follow[scored_rows] >= a) & supportable[scored_rows]]
        frame = pd.DataFrame({"service": names[watched], "fold": filed_fold[watched], "open": ((state[watched] == STILL_OPEN) | (time_days[watched] > a)).astype("float64"),
                              "closed": ((state[watched] == CLOSED) & (time_days[watched] <= a)).astype("float64")})
        each, whole = frame.groupby(["service", "fold"]).agg(open=("open", "mean"), closed=("closed", "mean"), n=("open", "size")), frame.groupby("service")[["open", "closed"]].mean()
        mine = np.flatnonzero(m.age == a)
        found, fallback = each.reindex(pd.MultiIndex.from_arrays([service[mine], filed_fold[m.row[mine]]])), whole.reindex(service[mine])
        enough = found["n"].to_numpy() >= MIN_ACTUAL
        actual_open[mine] = np.where(enough, found["open"].to_numpy(), fallback["open"].to_numpy())
        actual_closed[mine] = np.where(enough, found["closed"].to_numpy(), fallback["closed"].to_numpy())
    compared = scored & has_estimate
    if np.isnan(actual_open[compared]).any():
        raise SystemExit("a scored moment has no share to compare its primary answer with: nothing is written")
    said_primary = words_of(m.still, open_screens.primary_answer)
    limits = {open_screens.USUAL_WAIT: (open_screens.USUAL_ABOVE, 1.0), open_screens.LONGER: (open_screens.UNUSUAL_AT_MOST, open_screens.USUAL_ABOVE),
              open_screens.MUCH_LONGER: (-1.0, open_screens.UNUSUAL_AT_MOST)}
    said_closed, was_closed = (np.rint(10 * worded_value(words_of(np.nan_to_num(v), open_screens.closed_by_now_sentence))) for v in (m.closed_by_now, actual_closed))
    primary_rows, closed_rows = [], []
    for label in GROUPS:
        base = compared & in_group[label]
        for text, (low, high) in limits.items():
            mask = base & (said_primary == text)
            right = (actual_open > low) & (actual_open <= high)
            close = (actual_open > low - CLOSE_BY) & (actual_open <= high + CLOSE_BY)
            publish(mask, y, f"primary, {label}, {text[8:24]}"); publish(mask, right.astype("float64"), f"{label}, {text[8:24]}", "primary answer right")
            entry = {"open_for": label, "primary_answer": text, "rows": int(mask.sum())}
            if mask.sum() >= common.SMALL_GROUP:
                entry.update({"share_right": float(right[mask].mean()), "share_right_or_within_5_points": float(close[mask].mean()),
                              "average_share_still_open_stated": float(m.still[mask].mean()), "average_share_still_open_that_held": float(actual_open[mask].mean())})
            primary_rows.append(entry)
        step = np.abs(said_closed[base] - was_closed[base])
        closed_rows.append({"open_for": label, "rows": int(base.sum()), "share_with_the_same_words": float((step == 0).mean()), "share_within_one_tenth": float((step <= 1).mean())})
    primary, closed_by_now = pd.DataFrame(primary_rows), pd.DataFrame(closed_rows)

    # ---- rule 9: estimates for issue types new on record, against all others, and what the primary answer does for them -----------------------------------------
    new_type = on_record < open_screens.MIN_DAYS_ON_RECORD
    right_band = np.zeros(len(m.row), dtype=bool)
    for text, (low, high) in limits.items():
        right_band |= (said_primary == text) & (actual_open > low) & (actual_open <= high)
    history_rows = []
    for part, which in ((UNDER_A_DAY, young), (A_DAY_OR_MORE, ~young)):
        for what, mine in (("less than six weeks", new_type), ("six weeks or more", ~new_type)):
            mask = second_round & which & mine
            entry = {"open_for": part, "issue_type_on_record_for": what, "service": "every issue type", "rows": publish(mask, y, f"rule 9, {part}, {what}")}
            publish(mask, right_band.astype("float64"), f"rule 9, {part}, {what}", "primary answer right")
            if mask.sum() >= common.SMALL_GROUP:
                entry.update({"share_closed": float(y[mask].mean()), "average_as_worded": float(value[mask].mean()), "distance_by_issue_type_and_period": distance_by_type_and_period(mask),
                              "primary_answer_right": float(right_band[mask].mean())})
            history_rows.append(entry)
        for name, n in pd.Series(service[second_round & which & new_type]).value_counts().items():
            mask, rest = second_round & which & new_type & (service == name), scored & which & (service == name) & ~(second_round & new_type)
            if n < MIN_JUDGED or (rest.any() and not report_fields.share_is_safe(float(y[rest].sum()), float(rest.sum()))):
                continue
            publish(mask, y, f"rule 9, {part}, new type {name}"); publish(mask, right_band.astype("float64"), f"rule 9, {part}, new type {name}", "primary answer right")
            history_rows.append({"open_for": part, "issue_type_on_record_for": "less than six weeks", "service": name, "rows": int(mask.sum()), "share_closed": float(y[mask].mean()),
                                 "average_as_worded": float(value[mask].mean()), "primary_answer_right": float(right_band[mask].mean())})
    short_history = pd.DataFrame(history_rows)

    # ---- by two weeks of asking, and by issue type ------------------------------------------------------------------------------------------------------------
    period_rows, type_rows, left_out = [], [], 0
    for label in GROUPS:
        for k, one in enumerate(folds):
            mask = given & in_group[label] & (fold == k)
            entry = {"open_for": label, "two_weeks_from": str(pd.Timestamp(one.train_cutoff).date()), "rows": publish(mask, y, f"period, {label}, {k + 1}")}
            if mask.sum() >= common.SMALL_GROUP:
                entry.update({"share_closed": float(y[mask].mean()), "average_chance": float(chance[mask].mean()), "average_as_worded": float(value[mask].mean())})
            period_rows.append(entry)
    for part, which in ((UNDER_A_DAY, young), (A_DAY_OR_MORE, ~young)):
        listed = np.zeros(len(m.row), dtype=bool)
        for name, n in pd.Series(service[given & which]).value_counts().items():
            if n < MIN_JUDGED:
                continue
            mask = given & which & (service == name)
            rest = scored & which & (service == name) & ~mask         # what a table that holds all moments of this type would give away
            safe = report_fields.share_is_safe(float(y[mask].sum()), float(mask.sum())) and (not rest.any() or report_fields.share_is_safe(float(y[rest].sum()), float(rest.sum())))
            if not safe:
                left_out += 1
                continue
            listed |= mask
            type_rows.append({"open_for": part, "service": name, "rows": publish(mask, y, f"type, {part}, {name}"), "share_closed": float(y[mask].mean()),
                              "average_chance": float(chance[mask].mean()), "average_as_worded": float(value[mask].mean())})
        publish(listed, y, f"the listed issue types together, {part}")
    by_period, by_type = pd.DataFrame(period_rows), pd.DataFrame(type_rows)

    # ---- what the words cost, against the chance itself and against one number for everybody ----------------------------------------------------------------------
    flat = np.full(len(m.row), np.nan)
    for k, one in enumerate(folds):
        for which in (young, ~young):
            recent = recent_moments(asked, one) & which & ~np.isnan(y)
            flat[(fold == k) & which] = float(y[recent].mean())
    cost_rows = []
    for label in GROUPS:
        mask = given & in_group[label]
        exact = (chance[mask] - y[mask]) ** 2
        for what, number in (("the chance itself", chance), ("the sentence, read as a number", value), ("one number for every request, from the eight weeks before", flat)):
            loss = (number[mask] - y[mask]) ** 2
            entry = {"open_for": label, "what_is_shown": what, "rows": int(mask.sum()), "score": float(loss.mean())}
            if what != "the chance itself":
                out = common.paired_weighted(loss, exact, np.ones(int(mask.sum())), filed[mask].reset_index(drop=True))
                entry.update({"worse_by_pct": out["difference_pct"], "ci_low_pct": out["ci_low_pct"], "ci_high_pct": out["ci_high_pct"]})
            cost_rows.append(entry)
    cost = pd.DataFrame(cost_rows)

    # ---- the same request at the next wait: does the sentence jump about? -------------------------------------------------------------------------------------------
    order = np.lexsort((m.age, m.row))
    one, two = order[:-1], order[1:]
    pair = (m.row[one] == m.row[two]) & given[one] & scored[two] & ~young[one]
    one, two = one[pair], two[pair]
    stable_rows = []
    for low, high, text in ((1.0, 3.0, "1 to 3 days"), (4.0, 7.0, "4 to 7 days"), (8.0, 14.0, "8 to 14 days"), (17.0, 30.0, "17 to 25 days")):
        here = (m.age[one] >= low) & (m.age[one] <= high)
        kept, step, n = here & given[two], np.abs(np.rint((value[two] - value[one]) * 10)), int(here.sum())
        entry = {"first_seen_at": text, "pairs": n}
        if n >= common.SMALL_GROUP:
            for name, hits in (("_no_estimate_later", here & ~kept), ("_same", kept & (step == 0)), ("_one", kept & (step == 1)), ("_more", kept & (step >= 2))):
                entry[name] = int(hits.sum())
            entry.update({"share_with_no_estimate_at_the_next_wait": entry["_no_estimate_later"] / n, "share_with_the_same_sentence": entry["_same"] / n,
                          "share_one_tenth_apart": entry["_one"] / n, "share_two_or_more_tenths_apart": entry["_more"] / n})
        stable_rows.append(entry)
    stable = pd.DataFrame(stable_rows)

    # ---- nothing small may be left when two published sets of moments are subtracted -------------------------------------------------------------------------------------
    nine = scored & in_set[CHECKED]                                  # what earlier studies published on the nine waits, Illegal Graffiti included
    allowed = nine & (m.still > open_answer.DELAY_RULE) & (m.stayed >= open_answer.HISTORY_FLOOR)
    old = [("all", nine), ("no estimate", nine & ~allowed)] + [(f"{a:.0f} days", nine & (m.age == a)) for a in so.AGES]
    old += [(f"delay {c}", nine & (so.delay_band(m.still) == c)) for c in range(len(so.DELAY_BANDS))] + [(f"period {k + 1}", nine & (fold == k)) for k in range(len(folds))]
    old += [(f"worded {t}", allowed & (open_answer.tenths_shown(chance_in_use) == t)) for t in range(11)]
    for name, mask in old:
        publish(mask, y, "published before, " + name)
    unique, seen = [], set()
    for shared, mask, answer, name in cells:
        key = (shared, np.packbits(mask).tobytes())
        if key not in seen:
            seen.add(key); unique.append((shared, mask, answer, name))
    given_away = pairs_given_away(unique)
    print(f"  published sets of moments: {len(unique)}; pairs whose difference would be small: {len(given_away)}; issue types left out of the table by type: {left_out}", flush=True)
    for line in given_away:
        print(f"    {line}", flush=True)                             # safe: the names of two rows of a table
    if given_away:
        raise SystemExit("two published sets of moments could be subtracted to give something under 11: regroup before anything is written")

    # ---- written under the rule, then shown from what was written ---------------------------------------------------------------------------------------------------------
    folder = common.OUTPUTS / "open_wording_trial" if args.trial else FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    tables = {"first_test": first_test, "under_a_day": decision, "recently_off": gate, "limit_by_half": halves, "sentences": sentences, "months": months, "screens": screens,
              "primary_answers": primary, "short_history": short_history, "closed_by_now": closed_by_now, "by_period": by_period, "by_type": by_type, "cost_of_words": cost, "next_wait": stable}
    for name, table in tables.items():
        kept = common.write(table, folder, name, spec=report_fields.REGISTRY[f"open_wording/{name}.csv"])
        for column in ("sentence", "ratio", "chance", "screen", "primary_answer"):
            if column in kept:
                kept[column] = kept[column].astype(str).str.replace(REST, "", regex=False).str[:52]
        print(f"\n{name}"); common.show(kept, view_of=common.report_name(folder, name))
    print(f"\n  rule 6 is kept: {keep_gate}; the limit from the fourth day on stays: {limit_stays}; the month line: {month_given}", flush=True)              # safe: outcomes of rules
    print("  ratio per fold, a day or more: " + ", ".join(f"{r:.2f}" for r in in_use[:-1]) + " | less than a day: " + ", ".join(f"{r:.2f}" for r in own[:-1]), flush=True)   # safe: ratios of sums over thousands
    print("  issue types withheld by rule 6, two weeks by two weeks: " + "; ".join(f"{k + 1} {part}: {name}" for k, part, name in withheld_types), flush=True)              # safe: names of issue types

    if args.trial:
        print(f"trial run: its tables are private, in outputs/. {time.time() - started:.0f} s")                                                                          # safe: a timing
        return 0
    enough = sentences[sentences["verdict"].isin(["holds", "does not hold"])]
    common.record_run("open_wording", prep.snapshot,
                      {"contract_version": open_screens.VERSION, "waits_days": {k: [round(a, 4) for a in v] for k, v in WAITS.items()}, "min_judged": MIN_JUDGED,
                       "min_actual": MIN_ACTUAL, "held_back": list(HELD_BACK), "recently_off_by": RECENTLY_OFF_BY, "recently_off_requests": RECENTLY_OFF_REQUESTS,
                       "min_days_on_record": open_screens.MIN_DAYS_ON_RECORD},
                      {"scored_rows": int(scored.sum()), "sentences_judged": int(len(enough)), "sentences_that_do_not_hold": int((enough["verdict"] == "does not hold").sum()),
                       "rule_6": str(keep_gate), "limit_from_the_fourth_day": str(limit_stays), "month_line": str(month_given)},
                      time.time() - started)
    print(f"done in {time.time() - started:.0f} s")                                                                                                                       # safe: a timing
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
