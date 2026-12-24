"""Which services may show a new request one typical duration ("About 2 days"), checked as a resident reads it.

Yash's decision of 24 December 2026: "For new requests, retain a single typical duration only where its accuracy as
displayed has been validated." This script says what "validated" means, applies it service by service, and tests the
rule itself: the services are chosen with requests whose outcome was already known, and the choice is then checked on
the requests of the two weeks that follow.

What is scored is the wording on the page, not the number behind it. The words come from ``page_words.py``, an exact copy
of the product's own code. The number behind them is the product's: the middle of the released model's closing curve, cut
at the longest horizon the service supported that morning.

THE RULE, written down and committed before any service was scored
------------------------------------------------------------------
A service may show a single typical duration if, among its answered requests that would have been shown one and whose
check fell in the last eight weeks:

0. Enough evidence     at least 200 of them.
1. An honest middle    between 40% and 60% were closed by the stated time. "Typical" promises that half are.
2. Right as read       at least half were closed about then: between half and twice the stated time, or within a day of it.
3. Seldom badly late   at most one in five were still not closed after three times the stated time, and at least a day
                       past it.

Where the numbers come from. 200 requests and 10 points are the limits the evaluation plan already sets for one service
(R5). One in five is the limit the contract for open requests uses for an unusually long wait: if more than one in five
are still open after three times the stated time, the page would have to call a wait of that length usual. "At least half"
is what it takes for a number to describe most of the people who read it. "Within a day" is there because the City works
in days: a request said to take 3 hours and closed the next morning is not a failed forecast.

A request handed to another queue counts as never closed, as everywhere in the product.

THE FALLBACK, declared with it
------------------------------
A service that is answered but does not qualify gets the sentence Yash approved for open requests, put to a new one:
"About N in 10 requests like this are closed within a week." It is shown where, over the same eight weeks and at least
200 requests, the share the words state is within 10 points of the share that closed. Otherwise no number is shown.

ADDED AFTER THE FIRST RUN
-------------------------
The rule and the fallback above were committed at 48243f8, before any service was scored, and have not been changed. Two
things were added once the first results were known, and are weaker evidence for it.

1. ``what_broke.csv``: when a service that had qualified stopped meeting the rule, which condition failed.
2. A sentence that says more. "About 9 in 10 are closed within a week" is true of Illegal Parking and tells nobody
   anything, because most of it is closed within hours. The sentence can be asked of a day, of 3 days or of a week, all
   three of which the released model forecasts and was evaluated on. It takes the shortest of them by which at least
   "about 7 in 10" are said to close, and the week where none reaches that. It is checked like the weekly sentence: at
   least 200 requests in eight weeks, within 10 points.

THE STRICT RULE, after an independent review
--------------------------------------------
The review of 24 December 2026 found that the rule above lets an hour pass that nobody checked: "about 3 hours" counts as right if the
request is closed within a day of it, and only 40% of such requests are closed between half and twice the time said. The review is
right. Yash allows a duration only where it is accurate as displayed, and an hour that is displayed has to be right as an hour.

What follows was written down and committed before it was applied to any service. (The 40%, and 63% for durations of 12 hours to a day,
were known for all services together.)

A service keeps its typical duration only if, on the same requests and with no allowance of a day:
    1. at least 200 requests could be checked;
    2. between 40% and 60% were closed by the stated time;
    3. at least half were closed between half and twice the stated time;
    4. at most one in five were still not closed after three times the stated time.
Every other answered service gets a sentence: "About N in 10 requests like this are closed within a day", or within 3 days or a week
where fewer than about 7 in 10 are said to close in a day. The sentence is held to the rule already in use: at least 200 requests in
eight weeks, and the share the words state within 10 points of what happened. How often it was within 5 points is reported beside it.

What a check needs
------------------
A request can be checked once it has been watched for three times the stated time, and at least a day past it. That
depends on the calendar alone, never on whether the request closed. A request still open then counts as badly late. It is
never left out.

Tables in reports/new_modeling/displayed_duration/
--------------------------------------------------
by_statement.csv      what was said against what happened, by the length said: the released model, the service's own
                      counting curve, and the City's target read as a duration
by_part_of_day.csv    the released model's durations by when the request was filed
by_service.csv        THE ANSWER: every answered service on 23 November 2026, the three measures, the verdict, the fallback
verdict_over_time.csv the verdict of every service at each of the six checks: does the list hold still?
later_requests.csv    the rule tested: requests of the two weeks after each choice, chosen services against the others
coverage.csv          what the page would have shown to the requests of those weeks: a duration, the weekly sentence, or no number
variants.csv          the same with other limits and other windows, all declared before the run
comparators.csv       the released model's duration against the service's own curve and the City's target, on the same requests
weekly_words.csv      the weekly sentence as worded against what happened, by what the page would have shown
what_broke.csv        (added) a qualified service in the two weeks after: did it still meet the rule, and if not, what failed
share_sentence.csv    (added) "about N in 10 are closed within a day / 3 days / a week", for requests not given a duration
sentence_by_service.csv (added) that sentence for every answered service without a typical duration, on 23 November 2026
coverage_now.csv      (added) what the choice of 23 November would show, on the mix of requests of the four weeks before it
strict_by_service.csv (after the review) every service that had a typical duration: the strict rule, the sentence, and which of the two to show
strict_later.csv      (after the review) the strict rule tested on the two weeks after each choice
strict_broke.csv      (after the review) service by service: did one that had qualified strictly still do so in the two weeks after
strict_over_time.csv  (after the review) at how many of the seven checks each service passed the strict rule
day_words.csv         (after the review) the sentence as worded, for all answered requests of services whose sentence had passed its check
day_words_later.csv   (after the review) how often a sentence that had passed was still right in the two weeks after
coverage_strict.csv   (after the review) what the page would show under the strict rule, on the requests of the four weeks before 23 November
more_than.csv         "More than a month" and its shorter forms: how many were closed before that
range_words.csv       the page's second sentence ("Most are closed in A to B") against what happened

Development requests only: the eight two-week test windows from 3 August to 22 November 2026, each forecast by a model
that had seen nothing after its window began. These windows have been used many times, so everything here is exploratory.

Run:  python benchmarks/new_modeling/displayed_duration.py
      python benchmarks/new_modeling/displayed_duration.py --rehearse    outcomes shuffled within the week of filing,
                                                                         files outside the repository, nothing printed
"""
import argparse
import sys
import time as clock
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.asof import cutoff_to_utc
from b311.config import FINAL_HOLDOUT_START, HORIZON_DAYS, SUPPORT_FULL_CASES
from b311.evaluate import quantile_days
from b311.experiments import make_folds
from b311.features import daily_cutoffs, information_cutoff, support_table
from b311.models import TIME_SLOTS, time_slot
from b311.target import BIN_EDGES_DAYS, CLOSED, median_days
from benchmarks.new_modeling.common import (
    OUTPUTS, REFERENCE, RELEASED, REPORTS, SmallGroupFound, load_development, load_new_system, number, paired, record_run, request_status, rule as small_groups, say, show, snapshot_of,
    stored_forecasts, write,
)
from benchmarks.new_modeling.page_words import in_ten, shown_duration
from benchmarks.new_modeling.recoverable import Groups, hold_back_a_second, publish, safe_together, with_shares
from benchmarks.new_modeling.target_dates import new_system_requests

FOLDER = REPORTS / "displayed_duration"
EDGES = [float(e) for e in BIN_EDGES_DAYS]
HELD_BACK = ("Illegal Graffiti",)                  # counts only, by the final evaluation (b311/release_floor.json)
MODEL_NAMES = {RELEASED: "released model", REFERENCE: "the service's own curve", "target": "the City's target"}
STATED_BANDS = (("under 12 hours", 0.0, 0.5), ("12 hours to a day", 0.5, 1.25), ("2 or 3 days", 1.25, 3.5), ("4 to 7 days", 3.5, 7.5), ("8 to 13 days", 7.5, 13.5),
                ("2 or 3 weeks", 13.5, 24.5), ("a month or more", 24.5, np.inf))
SLOT_NAMES = {"working_hours": "Monday to Friday, 7 AM to 5 PM", "weekday_off_hours": "weekday evenings and nights", "weekend_or_holiday": "weekends and holidays"}
FIRST_CHECK = "2026-08-31"                         # the first choice is made with four weeks of forecasts behind it
WEEKLY_TOLERANCE = 0.10                            # the weekly sentence holds if the share it words is this close to the share that closed
DURATION, WEEKLY, NOTHING = "a typical duration", "the weekly sentence", "no number"
WITHIN = {1: "a day", 3: "3 days", 7: "a week"}    # added after the first run: what the sharper sentence can be asked of
MOST = 0.65                                        # the shortest of them by which at least "about 7 in 10" are said to close
HOLDS, OFF = "holds", "off by more than 10 points"
QUALIFIES, TOO_FEW, MIDDLE_OFF, NOT_AS_READ, BADLY_LATE = "qualifies", "too few to check", "middle off", "not right as read", "too often badly late"
NO_DURATION = "no typical duration to show"


@dataclass(frozen=True)
class Limits:
    """The rule's numbers. The defaults are the declared rule. ``variants`` holds the declared alternatives."""

    window_days: float = 56.0
    min_checked: int = 200
    middle_low: float = 0.40
    middle_high: float = 0.60
    about_then: float = 0.50
    badly_late: float = 0.20
    both_halves: bool = False                      # the measures must also hold in each half of the window (with half the evidence)


DECLARED = Limits()
VARIANTS = {
    "the declared rule": DECLARED,
    "four weeks instead of eight": replace(DECLARED, window_days=28.0),
    "everything known so far": replace(DECLARED, window_days=1000.0),
    "must hold in each half of the eight weeks": replace(DECLARED, both_halves=True),
    "at least 100 requests": replace(DECLARED, min_checked=100),
    "badly late at most 15%": replace(DECLARED, badly_late=0.15),
    "badly late at most 25%": replace(DECLARED, badly_late=0.25),
    "about then for at least 60%": replace(DECLARED, about_then=0.60),
    "middle between 45% and 55%": replace(DECLARED, middle_low=0.45, middle_high=0.55),
    "the middle alone": replace(DECLARED, about_then=0.0, badly_late=1.0),
    "no rule: every duration shown": replace(DECLARED, min_checked=0, middle_low=0.0, middle_high=1.0, about_then=0.0, badly_late=1.0),
}


# ---------------------------------------------------------------------------
# What was said, and what became of it
# ---------------------------------------------------------------------------

def stated_days(shown) -> float:
    """The number a reader takes from the words: "about 5 hours" is 5 hours, "about 2 weeks" 14 days, "under an hour" at most one hour."""
    return {"hour": max(shown.count, 1) / 24.0, "day": float(shown.count), "week": 7.0 * shown.count, "month": 30.0 * shown.count}[shown.unit]


def in_words(days: np.ndarray):
    """The words the page gives each duration, and the days a reader takes from them. No words where there is no duration."""
    phrases, stated = np.full(len(days), None, dtype=object), np.full(len(days), np.nan)
    for i in np.flatnonzero(~np.isnan(np.asarray(days, dtype="float64"))):
        shown = shown_duration(float(days[i]))
        phrases[i], stated[i] = shown.phrase, stated_days(shown)
    return phrases, stated


def typical_as_released(curves: np.ndarray, longest: np.ndarray, level: float = 0.5) -> np.ndarray:
    """The product's typical duration: where the curve reaches one half, looking no further than the longest horizon the service supports."""
    out = np.full(len(curves), np.nan)
    for limit in np.unique(longest[~np.isnan(longest)]):
        rows = np.flatnonzero(longest == limit)
        upto = EDGES.index(float(limit)) + 1
        out[rows] = median_days(curves[rows][:, :upto], EDGES[:upto]) if level == 0.5 else quantile_days(curves[rows][:, :upto], level, EDGES[:upto])
    return out


def check_after(stated: np.ndarray) -> np.ndarray:
    """How long a request has to be watched before the duration it was given can be judged."""
    return np.maximum(3.0 * stated, stated + 1.0)


def judged(stated: np.ndarray, closed_after: np.ndarray, watched: np.ndarray) -> pd.DataFrame:
    """Each request against the duration it was given.

    ``closed_after`` is the time to closure in days, infinite if the City did not close it (still open, or handed to another
    queue). ``watched`` is how long the request could be watched, whatever became of it. ``known`` says whether the
    duration can be judged. The other columns mean something only where it can.
    """
    stated, closed_after, watched = (np.asarray(v, dtype="float64") for v in (stated, closed_after, watched))
    until = check_after(stated)
    earliest, latest = np.maximum(np.minimum(stated / 2.0, stated - 1.0), 0.0), np.maximum(2.0 * stated, stated + 1.0)
    return pd.DataFrame({
        "known": ~np.isnan(stated) & (watched >= np.nan_to_num(until, nan=np.inf)),
        "by_half": closed_after <= 0.5 * stated, "by_stated": closed_after <= stated, "by_twice": closed_after <= 2.0 * stated, "by_three_times": closed_after <= 3.0 * stated,
        "about_then": (closed_after >= earliest) & (closed_after <= latest), "badly_late": closed_after > until,
        "half_to_twice": (closed_after > 0.5 * stated) & (closed_after <= 2.0 * stated), "after_three_times": closed_after > 3.0 * stated})


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------

def measures(part: pd.DataFrame) -> Dict[str, float]:
    return {"checked": len(part), **{name: float(part[name].mean()) if len(part) else np.nan for name in ("by_stated", "about_then", "badly_late")}}


def verdict_of(m: Dict[str, float], limits: Limits) -> str:
    """The first condition that fails, in the order of the rule, or ``QUALIFIES``."""
    if m["checked"] < limits.min_checked or m["checked"] == 0:
        return TOO_FEW
    if not limits.middle_low <= m["by_stated"] <= limits.middle_high:
        return MIDDLE_OFF
    if m["about_then"] < limits.about_then:
        return NOT_AS_READ
    return BADLY_LATE if m["badly_late"] > limits.badly_late else QUALIFIES


def tenths_said(chance: np.ndarray) -> np.ndarray:
    """The share a reader takes from the page's words for a chance (``page_words.in_ten``). "Almost all" and "very few" stand for the middle of what they cover."""
    p = np.asarray(chance, dtype="float64")
    return np.where(p >= 0.95, 0.975, np.where(p <= 0.05, 0.025, np.clip(np.floor(p * 10.0 + 0.5), 1, 9) / 10.0))


def sentence_days(chances: np.ndarray) -> np.ndarray:
    """What the sharper sentence is asked of, from the chances of closing within 1, 3 and 7 days: the shortest that reaches ``MOST``, else the week."""
    p = np.asarray(chances, dtype="float64")
    days = np.array(list(WITHIN), dtype="float64")
    return np.where((p >= MOST).any(axis=1), days[(p >= MOST).argmax(axis=1)], days[-1])


def weekly_verdict(said_share: np.ndarray, closed: np.ndarray, limits: "Limits") -> str:
    """Whether "about N in 10 requests like this are closed within a week" described the requests it would have been shown to."""
    if len(closed) < limits.min_checked or len(closed) == 0:
        return TOO_FEW
    return HOLDS if abs(float(np.mean(said_share)) - float(np.mean(closed))) <= WEEKLY_TOLERANCE else OFF


def strict_verdict(part: pd.DataFrame, min_checked: Optional[int] = None) -> str:
    """The strict rule: the same limits, with the hour held to the hour and no allowance of a day."""
    strict = {"checked": len(part), "by_stated": part["by_stated"].mean(), "about_then": part["half_to_twice"].mean(), "badly_late": part["after_three_times"].mean()}
    return verdict_of(strict, DECLARED if min_checked is None else replace(DECLARED, min_checked=min_checked))


def checked_by(said: pd.DataFrame, moment: pd.Timestamp, window_days: float) -> pd.DataFrame:
    """The durations whose check fell in the ``window_days`` before ``moment``. Nothing that was settled later is in it."""
    return said[said["known"] & (said["settled_at"] <= moment) & (said["settled_at"] > moment - pd.Timedelta(days=window_days))]


def choose(said: pd.DataFrame, moment: pd.Timestamp, limits: Limits = DECLARED) -> pd.DataFrame:
    """The rule applied at one moment: one row per service that had been given durations by then."""
    before = said[said["opened_utc"] < moment]
    window = checked_by(before, moment, limits.window_days)
    rows = []
    for name in sorted(before["service"].unique()):
        mine = window[window["service"] == name]
        m = measures(mine)
        verdict = verdict_of(m, limits)
        if verdict == QUALIFIES and limits.both_halves:
            middle = moment - pd.Timedelta(days=limits.window_days / 2.0)
            half = replace(limits, min_checked=limits.min_checked // 2)
            later = [verdict_of(measures(piece), half) for piece in (mine[mine["settled_at"] <= middle], mine[mine["settled_at"] > middle])]
            verdict = next((v for v in later if v != QUALIFIES), QUALIFIES)
        rows.append({"service": name, **m, "verdict": verdict})
    return pd.DataFrame(rows, columns=["service", "checked", "by_stated", "about_then", "badly_late", "verdict"])


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------

MEASURES = {"by_stated": "closed_by_the_stated_time", "about_then": "closed_about_then", "badly_late": "badly_late"}
IN_ORDER = ("badly_late", "by_stated", "about_then")
NESTED = {"by_half": "closed_by_half_the_time", "by_stated": "closed_by_the_stated_time", "by_twice": "closed_by_twice_the_time", "by_three_times": "closed_by_three_times",
          "about_then": "closed_about_then", "badly_late": "badly_late"}
NESTED_ORDER = ("by_stated", "badly_late", "about_then", "by_three_times", "by_twice", "by_half")


def interval(values: np.ndarray, opened: pd.Series) -> Dict[str, float]:
    """The average of a yes/no column with a 95% interval from resampling weeks of filing."""
    d = paired(np.asarray(values, dtype="float64"), np.zeros(len(values)), opened)
    return {"ci_low": d["ci_low"], "ci_high": d["ci_high"]}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rehearse", action="store_true", help="shuffle the outcomes, write outside the repository, print nothing but that it ran")
    rehearsal = parser.parse_args(argv).rehearse
    folder = OUTPUTS / "rehearsal" / "displayed_duration" if rehearsal else FOLDER
    tell = (lambda text: None) if rehearsal else say
    display = (lambda *args, **kwargs: None) if rehearsal else show

    started = clock.time()
    dev = load_development(log=lambda m: tell(m))
    snapshot = snapshot_of(dev)
    prep = load_new_system(dev, log=lambda m: None)
    stored = stored_forecasts("e4_strategies", [REFERENCE, RELEASED], with_curves=True)
    rows = stored[RELEASED].index.to_numpy()
    assert (stored[REFERENCE].index.to_numpy() == rows).all()
    cases, outcomes = prep.cases.iloc[rows].reset_index(drop=True), prep.outcomes.iloc[rows].reset_index(drop=True)
    assert cases["opened_at"].max() < FINAL_HOLDOUT_START
    folds = make_folds()

    # ---------------------------------------------------------------- what the page would have said to each request
    service = cases["service_raw"].astype("object").where(cases["service_raw"].notna(), "unknown")
    answered = (request_status(prep)[rows] == "supported") & ~service.isin(HELD_BACK).to_numpy() & (service != "unknown").to_numpy()
    everyone = prep.cases.assign(service_raw=prep.cases["service_raw"].astype("object").fillna("unknown"))
    support = support_table(everyone, daily_cutoffs(prep.cases["opened_at"].min(), FINAL_HOLDOUT_START))
    support = support.reindex(pd.MultiIndex.from_arrays([information_cutoff(cases["opened_at"]), service])).fillna(0.0)
    longest = np.full(len(rows), np.nan)
    for h in sorted(int(h) for h in HORIZON_DAYS):
        longest[answered & (support[f"n_{h}d"].to_numpy() >= SUPPORT_FULL_CASES)] = float(h)

    order = np.arange(len(rows))
    if rehearsal:                                                                            # which outcome belongs to which request is lost, within each week of filing
        rng = np.random.default_rng(0)
        weeks = cases["opened_at"].dt.to_period("W").astype(str)
        for index in weeks.groupby(weeks).groups.values():
            order[np.asarray(index)] = rng.permutation(np.asarray(index))
    state, time_days = outcomes["state"].to_numpy()[order], outcomes["time_days"].to_numpy()[order]
    closed_after = np.where(state == CLOSED, time_days, np.inf)
    watched = outcomes["follow_up_days"].to_numpy()
    closure_class = cases["closure_class"].astype(str).to_numpy()[order]

    curves = {name: np.vstack(stored[name]["cif"].to_numpy()).astype("float64") for name in (RELEASED, REFERENCE)}
    typical = {name: typical_as_released(curves[name], longest) for name in curves}
    typical["target"] = np.where(answered, new_system_requests(prep)["target_after_days"].to_numpy()[rows], np.nan)
    base = pd.DataFrame({"service": service.to_numpy(), "fold": stored[RELEASED]["fold"].to_numpy(), "opened": cases["opened_at"].to_numpy(), "opened_utc": cases["opened_at_utc"],
                         "slot": time_slot(prep.features.iloc[rows].reset_index(drop=True)), "answered": answered})
    said = {}
    for name, days in typical.items():
        phrases, stated = in_words(days)
        frame = pd.concat([base.assign(phrase=phrases, stated=stated), judged(stated, closed_after, watched)], axis=1)
        frame["settled_at"] = frame["opened_utc"] + pd.to_timedelta(check_after(stated), unit="D")
        said[name] = frame[frame["phrase"].notna()].copy()
    released = said[RELEASED]
    groups = Groups(len(base))                                                               # every group whose size is published, to be compared across the tables at the end

    def registered(table: str, name: str, part: pd.DataFrame, questions: Dict[str, str]) -> int:
        return groups.add(table, name, part.index.to_numpy(), {q: part[q].to_numpy() for q in questions})

    tell(f"{small_groups_text(len(released))} of {small_groups_text(int(answered.sum()))} answered requests would have been given a typical duration")

    # ---------------------------------------------------------------- what was said against what happened
    table_rows = []
    for name, frame in said.items():
        checked = frame[frame["known"]]
        for label, low, high in STATED_BANDS:
            part = checked[(checked["stated"] >= low) & (checked["stated"] < high)]
            if len(part):
                table_rows.append(with_shares({"model": MODEL_NAMES[name], "stated": label, "checked": len(part)}, part, NESTED, NESTED_ORDER))
                table_rows[-1]["_group"] = registered(f"by_statement, {MODEL_NAMES[name]}", label, part, NESTED)
    by_statement = hold_back_a_second(pd.DataFrame(table_rows), list(NESTED.values()), "checked", ["model"])
    display(publish(by_statement, folder, "by_statement", groups, "checked", NESTED, within=["model"]), view_of="displayed_duration/by_statement.csv", title="WHAT WAS SAID AGAINST WHAT HAPPENED (answered requests, eight two-week windows)")
    checked = released[released["known"]]
    table_rows = [with_shares({"filed": SLOT_NAMES[slot], "checked": int((checked["slot"] == slot).sum()),
                               "_group": registered("by_part_of_day", SLOT_NAMES[slot], checked[checked["slot"] == slot], MEASURES)}, checked[checked["slot"] == slot], MEASURES, IN_ORDER) for slot in TIME_SLOTS]
    by_part = hold_back_a_second(pd.DataFrame(table_rows), list(MEASURES.values()), "checked", [])
    display(publish(by_part, folder, "by_part_of_day", groups, "checked", MEASURES, within=[]), view_of="displayed_duration/by_part_of_day.csv", title="THE RELEASED MODEL'S DURATION BY WHEN THE REQUEST WAS FILED")

    # ---------------------------------------------------------------- the answer: every service at the end of development
    now = cutoff_to_utc(FINAL_HOLDOUT_START)
    final = choose(released, now)
    chosen_now = set(final.loc[final["verdict"] == QUALIFIES, "service"])
    week = stored[RELEASED]["closed_within_7d"].to_numpy(dtype="float64")
    said_week, words = tenths_said(week), np.array([in_ten(float(p)) for p in week], dtype=object)
    in_a_week = closed_after <= 7.0
    week_settled = base["opened_utc"] + pd.Timedelta(days=7)

    def weekly_rows(moment: pd.Timestamp) -> np.ndarray:
        """The answered requests whose first week ended in the eight weeks before a moment: what the weekly sentence can be checked on."""
        return (base["answered"] & (week_settled <= moment) & (week_settled > moment - pd.Timedelta(days=DECLARED.window_days))).to_numpy()

    def weekly_at(moment: pd.Timestamp) -> Dict[str, str]:
        mask = weekly_rows(moment)
        return {name: weekly_verdict(said_week[index], in_a_week[index], DECLARED) for name, index in base[mask].groupby("service").groups.items()}

    window, recent, weekly_now = checked_by(released, now, DECLARED.window_days), weekly_rows(now), weekly_at(now)
    verdict_now = final.set_index("service")["verdict"]
    lately = base["answered"] & (base["opened_utc"] > now - pd.Timedelta(days=DECLARED.window_days))
    given = base.index.isin(released.index)
    table_rows = []
    for name in sorted(base.loc[lately, "service"].unique()):
        mine, of_service = window[window["service"] == name], (base["service"] == name).to_numpy()
        some = int((lately & of_service & given).sum())
        verdict = NO_DURATION if some == 0 and len(mine) == 0 else verdict_now.get(name, TOO_FEW)      # its curve never reaches one half inside the horizon: the page says "more than ..."
        weekly = weekly_now.get(name, TOO_FEW)
        rows_now = recent & of_service
        closures = pd.DataFrame({"resolved": closure_class == "resolved", "noted": closure_class == "noted"})[rows_now & (state == CLOSED)]
        kinds = safe_together({k: closures[k].to_numpy() for k in closures}, ["resolved", "noted"])
        row = with_shares({"service": name, "show": DURATION if name in chosen_now else WEEKLY if weekly == HOLDS else NOTHING, "checked": len(mine),
                           "usual_wording": mine["phrase"].value_counts().index[0] if len(mine) else np.nan, "_group": registered("by_service", name, mine, MEASURES)}, mine, MEASURES, IN_ORDER)
        row.update({"verdict": verdict, "_lately": int((lately & of_service).sum()), "_given": some, "given_a_duration": some / int((lately & of_service).sum()),
                    "_week": int(rows_now.sum()), "said_closed_in_a_week": round(float(said_week[rows_now].mean()), 3) if rows_now.any() else np.nan,
                    "_in_a_week": int(in_a_week[rows_now].sum()), "closed_in_a_week": float(in_a_week[rows_now].mean()) if rows_now.any() else np.nan, "weekly_sentence": weekly,
                    "_closures": len(closures), "_resolved": int(closures["resolved"].sum()) if not np.isnan(kinds["resolved"]) else np.nan, "closures_marked_resolved": kinds["resolved"],
                    "_noted": int(closures["noted"].sum()) if not np.isnan(kinds["noted"]) else np.nan, "closures_marked_noted": kinds["noted"]})
        table_rows.append(row)
    sort = {DURATION: 0, WEEKLY: 1, NOTHING: 2}
    by_service = pd.DataFrame(table_rows)
    by_service = by_service.sort_values(["show", "checked"], key=lambda c: c.map(sort) if c.name == "show" else -c).reset_index(drop=True)
    display(publish(by_service, folder, "by_service", groups, "checked", MEASURES), view_of="displayed_duration/by_service.csv", title="THE ANSWER ON 23 NOVEMBER 2026, from the eight weeks before")

    # ---------------------------------------------------------------- the rule tested on the two weeks after each choice
    checks = [fold for fold in folds if fold.name >= FIRST_CHECK]
    verdicts = {fold.name: choose(released, cutoff_to_utc(fold.train_cutoff)).set_index("service")["verdict"] for fold in checks}
    verdicts["2026-11-23"] = final.set_index("service")["verdict"]
    over_time = pd.DataFrame(verdicts).fillna("not answered yet")
    long_form = over_time.rename_axis("service").reset_index().melt(id_vars="service", var_name="chosen_on", value_name="verdict")
    display(write(long_form, folder, "verdict_over_time")
            .assign(verdict=lambda t: t["verdict"].map({QUALIFIES: "yes", TOO_FEW: "few", MIDDLE_OFF: "middle", NOT_AS_READ: "as read", BADLY_LATE: "late", "not answered yet": ""}))
            .pivot(index="service", columns="chosen_on", values="verdict").reset_index(),
            view_of="displayed_duration/verdict_over_time.csv", title="THE VERDICT AT EACH CHECK (yes = qualifies; otherwise the first condition that failed)")

    def later(limits: Limits):
        """Every checkable duration of the six later windows, marked by whether its service had been chosen before the window began."""
        parts = []
        for fold in checks:
            chosen = choose(released, cutoff_to_utc(fold.train_cutoff), limits)
            chosen = set(chosen.loc[chosen["verdict"] == QUALIFIES, "service"])
            window_rows = released[released["fold"].astype(str) == fold.name]
            parts.append(window_rows.assign(chosen=window_rows["service"].isin(chosen), chosen_on=fold.name))
        return pd.concat(parts)

    tested = later(DECLARED)
    table_rows = []
    for when in [fold.name for fold in checks] + ["all six"]:
        for flag, label in ((True, "services that qualified"), (False, "services that did not")):
            part = tested[tested["known"] & (tested["chosen"] == flag) & ((tested["chosen_on"] == when) | (when == "all six"))]
            row = with_shares({"chosen_on": when, "group": label, "services": int(part["service"].nunique()), "checked": len(part),
                               "_group": registered(f"later_requests, {label}", when, part, MEASURES)}, part, MEASURES, IN_ORDER)
            if when == "all six" and len(part):
                for column, published in MEASURES.items():
                    row.update({f"{published}_{end}": value for end, value in zip(("low", "high"), interval(part[column], part["opened"]).values())})
            table_rows.append(row)
    later_requests = hold_back_a_second(pd.DataFrame(table_rows), list(MEASURES.values()), "checked", ["group"])
    display(publish(later_requests, folder, "later_requests", groups, "checked", MEASURES, within=["group"]), view_of="displayed_duration/later_requests.csv", title="THE RULE TESTED: requests filed in the two weeks after each choice")

    # Did a service that had qualified still meet the three conditions in the two weeks after? Only where the two weeks hold enough requests to say.
    kept = pd.DataFrame([{"service": name, "on": when, "still": verdict_of(measures(part), replace(DECLARED, min_checked=100))}
                         for (when, name), part in tested[tested["known"] & tested["chosen"]].groupby(["chosen_on", "service"])])
    enough = kept[kept["still"] != TOO_FEW] if len(kept) else kept
    broke = pd.DataFrame([{"in_the_two_weeks_after": what, "times": int((kept["still"] == what).sum()) if len(kept) else 0} for what in (QUALIFIES, MIDDLE_OFF, NOT_AS_READ, BADLY_LATE, TOO_FEW)])
    broke["in_the_two_weeks_after"] = broke["in_the_two_weeks_after"].replace({QUALIFIES: "still met the rule", TOO_FEW: "fewer than 100 requests to say"})
    display(write(broke, folder, "what_broke"), view_of="displayed_duration/what_broke.csv", title="A SERVICE THAT HAD QUALIFIED, IN THE TWO WEEKS AFTER (one count per service and window)")

    # ---------------------------------------------------------------- other limits, all declared above
    answered_later = base[base["answered"] & (base["fold"].astype(str) >= FIRST_CHECK)]
    table_rows = []
    for label, limits in VARIANTS.items():
        t = later(limits)
        part = t[t["known"] & t["chosen"]]
        m = measures(part)
        table_rows.append({"variant": label, "_checked": len(part), "services_on_23_november": int((choose(released, now, limits)["verdict"] == QUALIFIES).sum()),
                           "share_of_answered_requests": round(float(t["chosen"].sum() / len(answered_later)), 2),
                           **{published: round(m[column], 2) if len(part) else np.nan for column, published in MEASURES.items()}})
    display(write(pd.DataFrame(table_rows), folder, "variants"), view_of="displayed_duration/variants.csv", title="OTHER LIMITS: requests filed in the two weeks after each choice")

    # ---------------------------------------------------------------- against the service's own curve and the City's target, on the same requests
    table_rows = []
    full = {name: frame.reindex(base.index) for name, frame in said.items()}
    for name in (REFERENCE, "target"):
        both = full[RELEASED]["phrase"].notna() & full[name]["phrase"].notna()
        known = (both & full[RELEASED]["known"].fillna(False).astype(bool) & full[name]["known"].fillna(False).astype(bool)).to_numpy()
        for column, published in MEASURES.items():
            a, b = (full[m][column][known].astype("float64").to_numpy() for m in (RELEASED, name))
            for side in (a, b):
                assert small_groups.share_is_safe(side.sum(), len(side)), "a comparison over thousands of requests rests on a small group"
            table_rows.append({"compared_with": MODEL_NAMES[name], "measure": published, "requests": int(known.sum()), "released": a.mean(), "other": b.mean(), **difference(a, b, base["opened"][known])})
        for cap in (7.0, 30.0):
            old = both.to_numpy() & (watched >= cap)
            truth = np.minimum(closed_after, cap)[old]
            a, b = (np.abs(np.minimum(full[m]["stated"].to_numpy(dtype="float64")[old], cap) - truth) for m in (RELEASED, name))
            table_rows.append({"compared_with": MODEL_NAMES[name], "measure": f"average miss in days, capped at {int(cap)} days", "requests": int(old.sum()), "released": a.mean(), "other": b.mean(),
                               **difference(a, b, base["opened"][old])})
    display(write(pd.DataFrame(table_rows), folder, "comparators"), view_of="displayed_duration/comparators.csv", title="THE RELEASED MODEL'S DURATION AGAINST TWO SIMPLER ONES, on the same requests")

    # ---------------------------------------------------------------- what the page would have shown to each later request, and the weekly sentence as worded
    plan, kept_weekly = pd.Series(NOTHING, index=base.index, dtype=object), []
    has_duration = pd.Series(False, index=base.index)
    has_duration.loc[tested.index] = tested["chosen"].to_numpy()
    for fold in checks:
        held = weekly_at(cutoff_to_utc(fold.train_cutoff))
        mine = base["answered"] & (base["fold"].astype(str) == fold.name)
        plan[mine & base["service"].map(lambda s: held.get(s) == HOLDS)] = WEEKLY
        plan[mine & has_duration] = DURATION
        for name, index in base[mine & (plan == WEEKLY) & (watched >= 7.0)].groupby("service").groups.items():
            kept_weekly.append(weekly_verdict(said_week[index], in_a_week[index], replace(DECLARED, min_checked=100)))
    later_answered = base["answered"] & (base["fold"].astype(str) >= FIRST_CHECK)
    table_rows = []
    for when in [fold.name for fold in checks] + ["all six"]:
        mine = later_answered & ((base["fold"].astype(str) == when) | (when == "all six"))
        for what in (DURATION, WEEKLY, NOTHING):
            k = int((mine & (plan == what)).sum())
            table_rows.append({"chosen_on": when, "shown": what, "requests": k, "_all": int(mine.sum()), "share_of_answered_requests": k / int(mine.sum()),
                               "_group": groups.add(f"coverage, {what}", when, np.flatnonzero(mine & (plan == what)))})
    display(publish(pd.DataFrame(table_rows), folder, "coverage", groups, "requests"), view_of="displayed_duration/coverage.csv", title="WHAT THE PAGE WOULD HAVE SHOWN to answered requests of the later weeks")
    weekly_enough = [v for v in kept_weekly if v != TOO_FEW]

    scale = ["very few"] + [in_ten(k / 10.0) for k in range(1, 10)] + ["almost all"]
    table_rows = []
    for label in (DURATION, WEEKLY, NOTHING):
        for text in scale:
            part = (later_answered & (plan == label) & (watched >= 7.0)).to_numpy() & (words == text)
            if part.any():
                table_rows.append(with_shares({"shown": label, "worded": text, "requests": int(part.sum()), "_group": groups.add(f"weekly_words, {label}", text, np.flatnonzero(part), {"in a week": in_a_week[part]})},
                                              pd.DataFrame({"closed": in_a_week[part]}), {"closed": "closed_in_a_week"}, ["closed"]))
    weekly_words = hold_back_a_second(pd.DataFrame(table_rows), ["closed_in_a_week"], "requests", ["shown"])
    display(publish(weekly_words, folder, "weekly_words", groups, "requests", {"in a week": "closed_in_a_week"}, within=["shown"]), view_of="displayed_duration/weekly_words.csv", title="'ABOUT N IN 10 REQUESTS LIKE THIS ARE CLOSED WITHIN A WEEK': the words against what happened")

    # ---------------------------------------------------------------- added after the first run: the sentence asked of a day, 3 days or a week
    ahead = stored[RELEASED][[f"closed_within_{h}d" for h in WITHIN]].to_numpy(dtype="float64")
    asked = sentence_days(ahead)
    chance = ahead[np.arange(len(ahead)), [list(WITHIN).index(int(h)) for h in asked]]
    said_then, worded_then, in_that_time = tenths_said(chance), np.array([in_ten(float(p)) for p in chance], dtype=object), closed_after <= asked
    settled_then = base["opened_utc"] + pd.to_timedelta(asked, unit="D")

    def sentence_rows(moment: pd.Timestamp) -> np.ndarray:
        return (base["answered"] & (settled_then <= moment) & (settled_then > moment - pd.Timedelta(days=DECLARED.window_days))).to_numpy()

    def sentence_at(moment: pd.Timestamp) -> Dict[str, str]:
        mask = sentence_rows(moment)
        return {name: weekly_verdict(said_then[index], in_that_time[index], DECLARED) for name, index in base[mask].groupby("service").groups.items()}

    standing = pd.Series(TOO_FEW, index=base.index, dtype=object)
    for fold in checks:
        held = sentence_at(cutoff_to_utc(fold.train_cutoff))
        mine = base["answered"] & (base["fold"].astype(str) == fold.name)
        standing[mine] = base.loc[mine, "service"].map(lambda s: held.get(s, TOO_FEW))
    table_rows = []
    for label, group in ((HOLDS, standing == HOLDS), ("too few to check yet, or off", standing != HOLDS)):      # "off" was rare, and beside weekly_words.csv its size could be worked out
        for days, period in WITHIN.items():
            for text in scale:
                part = (later_answered & (plan != DURATION) & group & (watched >= asked)).to_numpy() & (asked == days) & (worded_then == text)
                if part.any():
                    answers = {"in that time": in_that_time[part], **({"in a week": in_a_week[part]} if days == 7 else {})}
                    table_rows.append(with_shares({"at_the_last_check": label, "within": period, "worded": text, "requests": int(part.sum()),
                                                   "_group": groups.add(f"share_sentence, {label}", f"{text} within {period}", np.flatnonzero(part), answers)},
                                                  pd.DataFrame({"closed": in_that_time[part]}), {"closed": "closed_in_that_time"}, ["closed"]))
    share_sentence = hold_back_a_second(pd.DataFrame(table_rows), ["closed_in_that_time"], "requests", ["at_the_last_check"])
    display(publish(share_sentence, folder, "share_sentence", groups, "requests", {"in that time": "closed_in_that_time", "in a week": "closed_in_that_time"}, within=["at_the_last_check"]), view_of="displayed_duration/share_sentence.csv", title="(ADDED) 'ABOUT N IN 10 ARE CLOSED WITHIN A DAY / 3 DAYS / A WEEK', requests not given a duration")
    rows_now, held_now = sentence_rows(now), sentence_at(now)
    table_rows = []
    for name in by_service.loc[by_service["show"] != DURATION, "service"]:
        mine = rows_now & (base["service"] == name).to_numpy()
        usual = pd.Series([f"{w} within {WITHIN[int(h)]}" for w, h in zip(worded_then[mine], asked[mine])]).value_counts()
        table_rows.append({"service": name, "_requests": int(mine.sum()), "usual_sentence": usual.index[0] if len(usual) else np.nan,
                           "said": round(float(said_then[mine].mean()), 3) if mine.any() else np.nan, "_closed": int(in_that_time[mine].sum()),
                           "closed_in_that_time": float(in_that_time[mine].mean()) if mine.any() else np.nan, "sentence": held_now.get(name, TOO_FEW)})
    # No count is written here: beside the count by_service.csv gives, which is of nearly the same requests, the difference would be a few.
    sentence_by_service = pd.DataFrame(table_rows).sort_values("_requests", ascending=False).reset_index(drop=True)
    display(write(sentence_by_service, folder, "sentence_by_service"), view_of="displayed_duration/sentence_by_service.csv", title="(ADDED) THAT SENTENCE FOR EACH SERVICE WITHOUT A TYPICAL DURATION, on 23 November 2026")

    month = (base["answered"] & (base["opened_utc"] > now - pd.Timedelta(days=28))).to_numpy()
    first, second = month & given & base["service"].isin(chosen_now).to_numpy(), month & base["service"].map(lambda s: held_now.get(s) == HOLDS).to_numpy()
    table_rows = [{"shown": what, "requests": int(mask.sum()), "_all": int(month.sum()), "share_of_answered_requests": float(mask.sum() / month.sum()),
                   "_group": groups.add("coverage_now", what, np.flatnonzero(mask))}
                  for what, mask in ((DURATION, first), ("the sentence, for a day, 3 days or a week", second & ~first), (NOTHING, month & ~first & ~second))]
    display(publish(pd.DataFrame(table_rows), folder, "coverage_now", groups, "requests"), view_of="displayed_duration/coverage_now.csv", title="(ADDED) WHAT THE CHOICE OF 23 NOVEMBER WOULD SHOW, on the requests of the four weeks before")

    # ---------------------------------------------------------------- after the review: the strict rule, and the sentence for every answered request
    strict_then = {}
    for moment_name, moment in [(fold.name, cutoff_to_utc(fold.train_cutoff)) for fold in checks] + [("2026-11-23", now)]:
        of_window = checked_by(released[released["opened_utc"] < moment], moment, DECLARED.window_days)
        strict_then[moment_name] = {name: strict_verdict(part) for name, part in of_window.groupby("service")}
    strict_now = strict_then["2026-11-23"]
    table_rows = []
    for name in sorted(window["service"].unique(), key=lambda s: -int((window["service"] == s).sum())):
        mine, rows_of = window[window["service"] == name], rows_now & (base["service"] == name).to_numpy()
        usual = pd.Series([f"{w} within {WITHIN[int(h)]}" for w, h in zip(worded_then[rows_of], asked[rows_of])]).value_counts()
        row = with_shares({"service": name, "show": DURATION if strict_now.get(name) == QUALIFIES else f"the sentence" if held_now.get(name) == HOLDS else NOTHING, "_checked": len(mine),
                           "usual_duration": mine["phrase"].value_counts().index[0]}, mine, {"by_stated": "closed_by_the_stated_time", "half_to_twice": "closed_between_half_and_twice", "after_three_times": "not_closed_after_three_times"},
                          ["half_to_twice", "after_three_times", "by_stated"])
        row.update({"strict_verdict": strict_now.get(name, TOO_FEW), "usual_sentence": usual.index[0] if len(usual) else np.nan, "_asked": int(rows_of.sum()),
                    "said": round(float(said_then[rows_of].mean()), 3) if rows_of.any() else np.nan, "_closed": int(in_that_time[rows_of].sum()),
                    "closed_in_that_time": float(in_that_time[rows_of].mean()) if rows_of.any() else np.nan, "sentence": held_now.get(name, TOO_FEW)})
        table_rows.append(row)
    display(write(pd.DataFrame(table_rows), folder, "strict_by_service"), view_of="displayed_duration/strict_by_service.csv", title="AFTER THE REVIEW: the hour held to the hour, and the sentence, on 23 November 2026")

    all_later = released[released["fold"].astype(str) >= FIRST_CHECK]
    strict_choice = pd.Series([strict_then[f].get(s) == QUALIFIES for f, s in zip(all_later["fold"].astype(str), all_later["service"])], index=all_later.index)
    part = all_later[all_later["known"] & strict_choice]
    table_rows = [with_shares({"group": "services that had qualified under the strict rule", "checked": len(part), "services": int(part["service"].nunique()),
                               "_group": groups.add("strict_later", "qualified", part.index.to_numpy(), {"by_stated": part["by_stated"].to_numpy()})}, part,
                              {"by_stated": "closed_by_the_stated_time", "half_to_twice": "closed_between_half_and_twice", "after_three_times": "not_closed_after_three_times"}, ["half_to_twice", "after_three_times", "by_stated"])]
    display(publish(pd.DataFrame(table_rows), folder, "strict_later", groups, "checked", {"by_stated": "closed_by_the_stated_time"}), view_of="displayed_duration/strict_later.csv", title="THE STRICT RULE TESTED on the two weeks after each choice")

    again = [(name, strict_verdict(piece, 100)) for (when, name), piece in all_later[all_later["known"] & strict_choice].groupby(["fold", "service"])]
    broke = pd.DataFrame([{"in_the_two_weeks_after": label, "times": sum(v == what for _, v in again)} for label, what in
                          (("still met the strict rule", QUALIFIES), (MIDDLE_OFF, MIDDLE_OFF), (NOT_AS_READ, NOT_AS_READ), (BADLY_LATE, BADLY_LATE), ("fewer than 100 requests to say", TOO_FEW))])
    display(write(broke, folder, "strict_broke"), view_of="displayed_duration/strict_broke.csv", title="A SERVICE THAT HAD QUALIFIED STRICTLY, IN THE TWO WEEKS AFTER (one count per service and window)")
    table_rows = []
    for name in sorted({s for verdicts_then in strict_then.values() for s, v in verdicts_then.items() if v == QUALIFIES}):
        seen_as = [verdicts_then.get(name, TOO_FEW) for verdicts_then in strict_then.values()]
        table_rows.append({"service": name, "checks_with_enough_requests": sum(v != TOO_FEW for v in seen_as), "passed": sum(v == QUALIFIES for v in seen_as), "passes_on_23_november": "yes" if seen_as[-1] == QUALIFIES else "no"})
    display(write(pd.DataFrame(table_rows), folder, "strict_over_time"), view_of="displayed_duration/strict_over_time.csv", title="AT HOW MANY OF THE SEVEN CHECKS EACH SERVICE PASSED THE STRICT RULE")

    passed = (standing == HOLDS).to_numpy() & later_answered.to_numpy() & (watched >= asked)
    table_rows = []
    for days, period in WITHIN.items():
        for text in scale:
            part = passed & (asked == days) & (worded_then == text)
            if part.any():
                table_rows.append(with_shares({"within": period, "worded": text, "requests": int(part.sum()), "_group": groups.add("day_words", f"{text} within {period}", np.flatnonzero(part), {"in that time": in_that_time[part]})},
                                              pd.DataFrame({"closed": in_that_time[part]}), {"closed": "closed_in_that_time"}, ["closed"]))
    display(publish(pd.DataFrame(table_rows), folder, "day_words", groups, "requests", {"in that time": "closed_in_that_time"}, within=[]), view_of="displayed_duration/day_words.csv",
            title="THE SENTENCE AS WORDED, for every answered request of a service whose sentence had passed its check")
    gaps = []
    for fold in checks:
        mine = passed & (base["fold"].astype(str) == fold.name).to_numpy()
        gaps += [abs(float(said_then[index].mean()) - float(in_that_time[index].mean())) for index in base[mine].groupby("service").groups.values() if len(index) >= 100]
    gaps = np.array(gaps)
    counted = pd.DataFrame([{"in_the_two_weeks_after": "within 5 points", "times": int((gaps <= 0.05).sum())}, {"in_the_two_weeks_after": "within 10 points", "times": int((gaps <= WEEKLY_TOLERANCE).sum())},
                            {"in_the_two_weeks_after": "all checks (a service with 100 or more requests in a window)", "times": len(gaps)}])
    display(write(counted, folder, "day_words_later"), view_of="displayed_duration/day_words_later.csv", title="A SENTENCE THAT HAD PASSED, IN THE TWO WEEKS AFTER")
    keeps = {name for name, verdict in strict_now.items() if verdict == QUALIFIES}
    first = month & given & base["service"].isin(keeps).to_numpy()
    table_rows = [{"shown": what, "requests": int(mask.sum()), "_all": int(month.sum()), "share_of_answered_requests": float(mask.sum() / month.sum()), "_group": groups.add("coverage_strict", what, np.flatnonzero(mask))}
                  for what, mask in ((DURATION, first), ("the sentence, for a day, 3 days or a week", second & ~first), (NOTHING, month & ~first & ~second))]
    display(publish(pd.DataFrame(table_rows), folder, "coverage_strict", groups, "requests"), view_of="displayed_duration/coverage_strict.csv", title="WHAT THE PAGE WOULD SHOW UNDER THE STRICT RULE, on the requests of the four weeks before 23 November")

    table_rows = []
    for limit in sorted({float(v) for v in longest[~np.isnan(longest)]}):
        told = answered & np.isnan(typical[RELEASED]) & (longest == limit) & (watched >= limit)
        if told.any():
            part = pd.DataFrame({"by_the_limit": closed_after[told] <= limit, "by_a_week": closed_after[told] <= min(7.0, limit)})
            table_rows.append(with_shares({"worded": "more than a month" if limit >= 28 else f"more than {int(limit)} days", "requests": int(told.sum()),
                                           "_group": groups.add("more_than", str(limit), np.flatnonzero(told), {"in a week": part["by_a_week"].to_numpy()})}, part,
                                          {"by_the_limit": "closed_before_that", "by_a_week": "closed_in_a_week"}, ["by_the_limit", "by_a_week"]))
    columns = None if table_rows else ["worded", "requests", "closed_before_that", "_closed_before_that", "closed_in_a_week", "_closed_in_a_week", "_group"]
    display(publish(pd.DataFrame(table_rows, columns=columns), folder, "more_than", groups, "requests", {"in a week": "closed_in_a_week"}),
            view_of="displayed_duration/more_than.csv", title="'MORE THAN ...', where no typical duration exists")

    low, high = typical_as_released(curves[RELEASED], longest, 0.1), typical_as_released(curves[RELEASED], longest, 0.9)
    ranged = np.flatnonzero(~np.isnan(typical[RELEASED]) & ~np.isnan(low) & ~np.isnan(high))
    ends = [(shown_duration(low[i]), shown_duration(high[i])) for i in ranged]
    first, last = np.array([0.0 if a.count == 0 else a.low_days for a, _ in ends]), np.array([b.high_days for _, b in ends])
    seen = watched[ranged] >= last
    part = pd.DataFrame({"inside": (closed_after[ranged] >= first) & (closed_after[ranged] <= last), "after": closed_after[ranged] > last})[seen]
    table_rows = [with_shares({"sentence": "Most are closed in A to B", "stands_for": "8 in 10", "requests": len(part), "_group": groups.add("range_words", "all", ranged[seen])}, part,
                              {"inside": "inside_the_range", "after": "after_the_range"}, ["inside", "after"])]
    display(publish(pd.DataFrame(table_rows), folder, "range_words", groups, "requests"), view_of="displayed_duration/range_words.csv", title="THE PAGE'S SECOND SENTENCE")

    # ---------------------------------------------------------------- can any small group be worked out from two of these tables together?
    left_over = groups.problems()
    if left_over:
        raise SmallGroupFound(f"{len(left_over)} small group(s) can be worked out by combining tables, the first: {left_over[0]}")

    # ---------------------------------------------------------------- the record of the run
    pooled = later_requests[(later_requests["chosen_on"] == "all six")].set_index("group")
    rounded = lambda value: None if pd.isna(value) else round(float(value), 3)
    still = int((enough["still"] == QUALIFIES).sum()) if len(enough) else 0
    listed = lambda what: sorted(by_service.loc[by_service["show"] == what, "service"])
    results = {"answered": int(answered.sum()), "with_a_duration": round(len(released) / float(answered.sum()), 4),
               "typical_duration": listed(DURATION), "weekly_sentence": listed(WEEKLY), "no_number": listed(NOTHING),
               "later_requests": {label: {"checked": int(pooled.loc[label, "checked"]), **{p: rounded(pooled.loc[label, p]) for p in MEASURES.values()}} for label in pooled.index},
               "qualified_service_windows_with_100_requests": int(len(enough)), "of_which_still_met_the_rule": still,
               "weekly_service_windows_with_100_requests": len(weekly_enough), "of_which_the_sentence_still_held": sum(v == HOLDS for v in weekly_enough)}
    if rehearsal:
        say(f"the rehearsal ran to the end in {clock.time() - started:.0f}s, on shuffled outcomes. Nothing it computed means anything, so nothing is shown.")
        return 0
    record_run("displayed_duration", snapshot, {"rule": DECLARED.__dict__, "variants": list(VARIANTS), "first_check": FIRST_CHECK, "held_back": list(HELD_BACK)}, results, clock.time() - started)
    say(f"\nof {len(enough)} times that a service had qualified and had 100 or more requests in the two weeks after, it still met the rule {still} times")
    say(f"of {len(weekly_enough)} times that a service was given the weekly sentence and had 100 or more requests in the two weeks after, the sentence still held {sum(v == HOLDS for v in weekly_enough)} times")
    say(f"under the strict rule these keep a typical duration: {', '.join(sorted(keeps)) or 'none'}")
    say(f"tables in {folder.relative_to(ROOT).as_posix()}; {clock.time() - started:.0f}s")
    return 0


def difference(a: np.ndarray, b: np.ndarray, opened: pd.Series) -> Dict[str, float]:
    d = paired(a, b, opened)
    return {"difference": d["difference"], "ci_low": d["ci_low"], "ci_high": d["ci_high"]}


def small_groups_text(n: int) -> str:
    from benchmarks.new_modeling.common import count_text
    return count_text(n)


if __name__ == "__main__":
    raise SystemExit(main())
