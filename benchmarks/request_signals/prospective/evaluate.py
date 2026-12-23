"""The preregistered comparison, from a table of cases and a set of forecasts to its tables and its report.

docs/product/request_signals_protocol.md fixes what is compared, on whom, by which measure, with which
correction and against which thresholds. This module carries that out and adds nothing to it. It is written for
any window, so that the same lines can be rehearsed on development requests and then run, once, on the requests
of 28 December 2026 to 21 February 2027.

What it will not do
-------------------
Score a request of the reserved period (23 November to 22 December 2026). ``guard`` checks the window before any
outcome is read: either it is the protocol's own window, or everything lies in development.

Run twice in silence. ``Log`` is the product's run-once log (``b311.holdout``) pointed at this evaluation's own
file: a run is recorded as started before any outcome is scored, as failed if it stops, and as completed only
after every result file has been written, read back and hashed. A second run needs a written reason. A run that
started and did not finish is never mistaken for a result.

Hold a result back from the small-group rule. Every table goes through ``common.write`` under its
classification in ``report_fields.py``.

Promote anything. The report ends with what the protocol's thresholds say, and nothing reads it to change a
release.

Three readings of the protocol made when this was written (23 December 2026, before the window)
------------------------------------------------------------------------------------------------
Holm's correction keeps the protocol's own rule for one test, a 95% interval entirely below zero, and widens the
interval for a family of nine (``measures.holm``). A test that cannot be run or is not valid stays in the family
of nine, so that the others are not judged more gently because of it.

"The challenger" in the research target means a recipe this research proposed: Place, Place in the blend and the
operational blend. The released blend passing T5 or T6 does not meet a research target.

"Every tolerance holds" is judged for the challenger in question, on supportable and on answered requests, and
for the still-open forecasts, which are the same whatever the recipe.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from b311 import holdout
from b311.config import FINAL_HOLDOUT_START
from b311.evaluate import restricted_duration_scores
from b311.experiments import Prepared
from b311.features import daily_cutoffs
from b311.target import CLOSED, STILL_OPEN, median_days
from benchmarks.request_signals import common, report_fields
from benchmarks.request_signals.prospective import measures
from benchmarks.request_signals.prospective.recipes import SCORED, Forecasts

PLACE_SERVICES = ("Dead Animal General", "Overflowing Trash", "Litter & Debris")
QUESTIONS = (("primary", None), ("8 hours", 8 / 24), ("4 hours", 4 / 24), ("1 day", 1.0), ("3 days", 3.0), ("7 days", 7.0), ("30 days", 30.0),
             ("1 hour", 1 / 24), ("2 hours", 2 / 24), ("12 hours", 0.5))
ROLE = {"primary": "primary", "8 hours": "primary of the 8-hour study", "4 hours": "secondary", "30 days": "secondary", "1 hour": "exploratory", "2 hours": "exploratory",
        "12 hours": "exploratory", "1 day": "part of the primary", "3 days": "part of the primary", "7 days": "part of the primary"}
STRONGEST_SIMPLE = {"primary": "simple_primary", "8 hours": "simple_8h"}        # the locked simple comparators (baselines/selection.json)
CHALLENGERS = ("place", "place_in_blend", "operational_blend")                  # the recipes this research proposed
POPULATIONS = ("supportable", "answered", "all")
CALIBRATED_AT = ("8 hours", "1 day", "3 days", "7 days")
MIN_SUPPORTABLE = 3000
MIN_SAME_DAY_COPIES = 28
MAX_CHANNEL_CHANGE = 0.001
TOLERANCE = {"average": 0.05, "band": 0.06, "service": 0.10, "still_open": 0.05}
SERVICE_MINIMUM = 200
COHORT_MINIMUM = 500


@dataclass(frozen=True)
class Window:
    first: pd.Timestamp                # the first moment a request of the window can be opened
    last: pd.Timestamp                 # the last
    cutoff: pd.Timestamp               # the earliest cutoff of a file the evaluation may be run on
    name: str = "the protocol's window"


PROTOCOL = Window(pd.Timestamp("2026-12-28 00:00:00"), pd.Timestamp("2027-02-21 23:59:59"), pd.Timestamp("2027-03-02 08:30:00"))


@dataclass(frozen=True)
class Test:
    name: str
    challenger: str
    comparator: str
    question: str
    population: str
    service: Optional[str] = None
    decides: str = ""


TESTS: Sequence[Test] = (
    Test("T1", "place", "simple_primary", "primary", "supportable", decides="Whether the place question has any measurable value on new requests"),
    Test("T2", "place_in_blend", "released_blend", "primary", "answered", decides="Whether the place split would help the released design"),
    *[Test(f"T3 {service}", "place", "simple_primary", "primary", "supportable", service=service, decides="For which services the question is worth asking") for service in PLACE_SERVICES],
    Test("T4", "simple_8h", "reference", "8 hours", "supportable", decides="Whether a same-day answer is better than a per-service average on new requests"),
    Test("T5", "released_blend", "simple_8h", "8 hours", "supportable", decides="Whether a same-day answer needs the trained model at all"),
    Test("T6", "released_blend", "simple_primary", "primary", "supportable", decides="Whether the released model beats the best simple model on today's mix"),
    Test("T7", "operational_blend", "released_refit", "primary", "supportable", decides="Whether the operational inputs are worth a shadow run"),
)


class NotScorable(RuntimeError):
    """The window asked for would score requests that this evaluation may not score."""


def guard(window: Window, prep: Prepared) -> str:
    """Refuse any window that touches the reserved period. Returns "protocol" or "rehearsal"."""
    if window.first == PROTOCOL.first and window.last == PROTOCOL.last:
        # A file's last event can be some minutes before its 08:30 cutoff, so the day is what is asked for, not the minute.
        if pd.Timestamp(prep.development_end).normalize() < PROTOCOL.cutoff.normalize():
            raise NotScorable(f"the protocol's window is evaluated on the file of {PROTOCOL.cutoff:%d %B %Y} or later, and this table ends on {pd.Timestamp(prep.development_end):%d %B %Y}")
        return "protocol"
    if pd.Timestamp(prep.development_end) <= FINAL_HOLDOUT_START and window.last < FINAL_HOLDOUT_START and prep.cases["opened_at"].max() < FINAL_HOLDOUT_START:
        return "rehearsal"
    raise NotScorable("a window is either the protocol's own (28 December 2026 to 21 February 2027) or lies entirely in development, before 23 November 2026. "
                      "Nothing opened in the reserved period is scored by this evaluation.")


class Log:
    """The run-once log of this evaluation: the product's own mechanism, on this evaluation's file."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.path = self.folder / "evaluation_log.jsonl"

    def state(self) -> Dict[str, Any]:
        return holdout.evaluation_state(self.path)

    def start(self, header: Dict[str, Any], rerun_reason: Optional[str] = None) -> int:
        return holdout.record_started(header, rerun_reason, self.path)

    def fail(self, run_number: int, error: BaseException) -> None:
        holdout.record_failed(run_number, error, self.path)

    def complete(self, run_number: int, files: Sequence[str], decision: Dict[str, Any], checks: Sequence[str]) -> Dict[str, Any]:
        return holdout.record_completed(run_number, files, decision=decision, checks=checks, log_path=self.path, root=self.folder)

    def verified(self) -> Dict[str, Any]:
        """The completion record of the latest run, if it finished and every file it names is intact. Raises otherwise."""
        return holdout.verify_completion(self.path, self.folder)


def populations(prep: Prepared, rows: np.ndarray, end: pd.Timestamp, not_answered: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Who is scored. A request filed after more than 96 hours without a file gets no forecast in service, so it is in neither of the first two."""
    served = np.ones(len(rows), dtype=bool) if not_answered is None else ~np.asarray(not_answered, dtype=bool)
    supportable = (measures.status_at_filing(prep, end, month_old=False)[rows] == "supported") & served
    answered = (measures.status_at_filing(prep, end, month_old=True)[rows] == "supported") & served
    known_service = prep.cases["service_raw"].iloc[rows].notna().to_numpy()
    return {"supportable": supportable, "answered": answered, "all": known_service}


def _pct(value: float, reference: float) -> float:
    return float(value) * 100.0 / reference if reference else np.nan


def run(prep: Prepared, window: Window, forecasts: Forecasts, where: np.ndarray, rows: np.ndarray, folder: Path, validity: Optional[Dict[str, Any]] = None,
        not_answered: Optional[np.ndarray] = None, extras: Optional[Dict[str, pd.DataFrame]] = None, log=lambda message: None) -> Dict[str, Any]:
    """Compute every table of the protocol for the requests at ``rows`` and write them to ``folder``. Returns the summary.

    ``rows`` are the positions in ``prep.cases`` of the window's requests, in the order of the forecasts.
    ``validity`` carries what the daily copies say (same-day copies, channel changes). Without it T7 is not valid.
    ``not_answered`` marks requests filed after more than 96 hours without a file from the City.
    ``extras`` are tables about the daily copies, written beside the others under the same rule.
    """
    mode = guard(window, prep)
    folder = Path(folder)

    def write(table: pd.DataFrame, name: str) -> pd.DataFrame:
        """Write one table under the evaluation's own classification, whatever the folder is called, and return it as written."""
        return common.write(table, folder, name, spec=report_fields.EVALUATION[f"{name}.csv"])

    rows = np.asarray(rows)
    cases = prep.cases.iloc[rows]
    opened = pd.to_datetime(cases["opened_at"]).reset_index(drop=True)
    if not ((opened >= window.first) & (opened <= window.last)).all():
        raise NotScorable("a request outside the window was passed for scoring")
    service = cases["service_raw"].astype("object").fillna("unknown").to_numpy()
    place = np.asarray(where)[rows]
    stale = np.zeros(len(rows), dtype=bool) if not_answered is None else np.asarray(not_answered, dtype=bool)
    people = populations(prep, rows, pd.Timestamp(prep.development_end), stale)
    validity = dict(validity or {})
    losses = {(name, label): measures.loss(forecasts.curve(name, horizon), prep, rows, horizon) for name in SCORED for label, horizon in QUESTIONS}
    horizon_of = dict(QUESTIONS)
    outcomes = prep.outcomes.iloc[rows].reset_index(drop=True)

    # ---- who is in the window, week by week ---------------------------------------------------------------------------
    weeks = measures.weeks_of(opened)
    coverage = pd.DataFrame({"week": weeks, "supportable": people["supportable"], "answered": people["answered"], "stale": stale}).groupby("week", sort=True).agg(
        requests=("stale", "size"), _supportable=("supportable", "sum"), _answered=("answered", "sum"), _no_file=("stale", "sum")).reset_index()
    coverage["share_supportable"] = coverage["_supportable"] / coverage["requests"]
    coverage["share_answered"] = coverage["_answered"] / coverage["requests"]
    coverage["share_filed_after_96_hours_without_a_file"] = coverage["_no_file"] / coverage["requests"]
    coverage = write(coverage, "coverage")

    # ---- every recipe on every question and population, and by service ------------------------------------------------------
    score_rows = []
    for population in POPULATIONS:
        for label, _ in QUESTIONS:
            known = people[population] & ~np.isnan(losses[("reference", label)])
            for name in SCORED:
                score_rows.append({"population": population, "question": label, "role": ROLE[label], "recipe": name, "requests": int(known.sum()),
                                   "score": float(losses[(name, label)][known].mean()) if known.any() else np.nan})
    write(pd.DataFrame(score_rows), "scores")
    large = [name for name, count in pd.Series(service[people["supportable"] & ~np.isnan(losses[("reference", "primary")])]).value_counts().items() if count >= SERVICE_MINIMUM]
    service_scores = []
    for one in sorted(large):
        for label in ("primary", "8 hours"):
            known = people["supportable"] & (service == one) & ~np.isnan(losses[("reference", label)])
            for name in SCORED:
                service_scores.append({"service": one, "question": label, "recipe": name, "requests": int(known.sum()), "score": float(losses[(name, label)][known].mean()) if known.any() else np.nan})
    write(pd.DataFrame(service_scores, columns=["service", "question", "recipe", "requests", "score"]), "scores_by_service")

    # ---- the nine tests ---------------------------------------------------------------------------------------------------
    primary_known = people["supportable"] & ~np.isnan(losses[("reference", "primary")])
    enough = int(primary_known.sum()) >= MIN_SUPPORTABLE
    same_day = validity.get("same_day_copies")
    channel_ok = validity.get("channel_change_within_the_limit")
    t7_valid = bool(same_day is not None and same_day >= MIN_SAME_DAY_COPIES and channel_ok is True)

    def mask_of(test: Test, population: Optional[str] = None) -> np.ndarray:
        mask = people[population or test.population] & ~np.isnan(losses[(test.comparator, test.question)])
        return mask & (service == test.service) if test.service is not None else mask

    test_rows, resamples = [], {}
    for test in TESTS:
        mask = mask_of(test)
        status = ("not run: fewer than 3,000 supportable requests" if not enough else "not run: too few requests" if mask.sum() < common.SMALL_GROUP else
                  "not valid: the daily copies do not show that the channel is fixed at filing" if test.name == "T7" and not t7_valid else "tested")
        entry: Dict[str, Any] = {"test": test.name, "challenger": test.challenger, "comparator": test.comparator, "question": test.question, "population": test.population,
                                 "service": test.service or "every service", "requests": int(mask.sum()), "decides": test.decides, "status": status, "passes": False}
        resamples[test.name] = None
        if not status.startswith("not run"):
            challenger, comparator = losses[(test.challenger, test.question)][mask], losses[(test.comparator, test.question)][mask]
            point, reference, diffs, blocks = measures.resampled(challenger, comparator, opened[mask])
            low, high = np.percentile(diffs, [2.5, 97.5])
            entry.update({"comparator_score": reference, "challenger_score": reference + point, "difference": point, "difference_pct": _pct(point, reference),
                          "ci_low_pct": _pct(low, reference), "ci_high_pct": _pct(high, reference), "share_of_resamples_not_better": float((diffs >= 0).mean()), "weeks": blocks,
                          "_reference": reference})
            simple = STRONGEST_SIMPLE[test.question]
            entry["strongest_simple_method"] = simple
            entry["challenger_against_it_pct"] = 0.0 if test.challenger == simple else measures.paired(challenger, losses[(simple, test.question)][mask], opened[mask])["difference_pct"]
            if status == "tested":
                resamples[test.name] = diffs
        test_rows.append(entry)
    corrected = measures.holm(resamples)
    for entry in test_rows:
        verdict = corrected[entry["test"]]
        entry["holm_rank"], entry["interval_coverage_after_correction"] = verdict["holm_rank"], verdict["interval_coverage_after_correction"]
        reference = entry.pop("_reference", None)
        if entry["status"] == "tested":
            entry["corrected_low_pct"], entry["corrected_high_pct"] = _pct(verdict["corrected_low"], reference), _pct(verdict["corrected_high"], reference)
            entry["passes"] = bool(verdict["passes"])
    raw_tests = pd.DataFrame(test_rows)
    tests = write(raw_tests, "tests")
    by_test = {row["test"]: row for row in test_rows}

    def passed(name: str) -> bool:
        return bool(by_test[name]["passes"])

    difference_rows = []
    for test in TESTS:
        for population in POPULATIONS:
            mask = mask_of(test, population)
            row = {"test": test.name, "population": population, "is_the_tested_population": population == test.population, "requests": int(mask.sum())}
            if enough and mask.sum() >= common.SMALL_GROUP:
                out = measures.paired(losses[(test.challenger, test.question)][mask], losses[(test.comparator, test.question)][mask], opened[mask])
                row.update({k: out[k] for k in ("comparator_score", "challenger_score", "difference_pct", "ci_low_pct", "ci_high_pct")})
            difference_rows.append(row)
    differences = pd.DataFrame(difference_rows)
    write(differences, "differences_by_population")

    # ---- calibration ----------------------------------------------------------------------------------------------------------
    cal_rows = []
    for population in POPULATIONS:
        for name in SCORED:
            for label in CALIBRATED_AT:
                c = measures.calibration(forecasts.curve(name, horizon_of[label]), prep, rows, horizon_of[label], people[population])
                cal_rows.append({"population": population, "recipe": name, "horizon": label, **c,
                                 "within_tolerance": bool(abs(c["gap"]) <= TOLERANCE["average"] and c["band_gap"] <= TOLERANCE["band"]) if c["requests"] else False})
    raw_calibration = pd.DataFrame(cal_rows)
    calibration = write(raw_calibration, "calibration")
    service_rows = []
    for name in SCORED:
        for one in sorted(large):
            c = measures.calibration(forecasts.curve(name, 7.0), prep, rows, 7.0, people["supportable"] & (service == one))
            if c["requests"] >= SERVICE_MINIMUM:
                service_rows.append({"recipe": name, "service": one, **{k: c[k] for k in ("requests", "_closed", "share_closed", "average_forecast", "gap")},
                                     "within_tolerance": bool(abs(c["gap"]) <= TOLERANCE["service"])})
    raw_by_service = pd.DataFrame(service_rows, columns=["recipe", "service", "requests", "_closed", "share_closed", "average_forecast", "gap", "within_tolerance"])
    write(raw_by_service, "calibration_by_service")
    mornings = daily_cutoffs(window.first - pd.Timedelta(days=2), pd.Timestamp(prep.development_end))
    raw_open = measures.still_open(prep, rows, people["supportable"], mornings)
    raw_open["tolerance_applies"] = raw_open["requests"] >= COHORT_MINIMUM
    raw_open["within_tolerance"] = raw_open["gap"].abs() <= TOLERANCE["still_open"]
    open_table = write(raw_open, "still_open")

    def tolerances(recipe: str) -> bool:
        """Every tolerance of the protocol, for one recipe. Judged on the numbers themselves, before any cell is held back for the small-group rule."""
        mine = raw_calibration[(raw_calibration["recipe"] == recipe) & raw_calibration["population"].isin(["supportable", "answered"]) & (raw_calibration["requests"] > 0)]
        services = raw_by_service[raw_by_service["recipe"] == recipe]
        cohorts = raw_open[raw_open["tolerance_applies"]]
        return bool(len(mine) and mine["within_tolerance"].all() and services["within_tolerance"].all() and cohorts["within_tolerance"].all())

    tolerance_of = {name: tolerances(name) for name in SCORED}

    # ---- subgroups, reported and not tested --------------------------------------------------------------------------------------
    groups = measures.subgroup_labels(prep, rows, where)
    sub_rows = []
    for test in TESTS:
        if test.service is not None or not enough:
            continue
        base_mask = mask_of(test)
        for kind, values in groups.items():
            for value, count in pd.Series(values[base_mask]).value_counts().items():
                if count < (SERVICE_MINIMUM if kind == "service" else common.SMALL_GROUP):
                    continue
                mask = base_mask & (values == value)
                out = measures.paired(losses[(test.challenger, test.question)][mask], losses[(test.comparator, test.question)][mask], opened[mask])
                sub_rows.append({"test": test.name, "group_kind": kind, "group": value, "requests": int(mask.sum()), "difference_pct": out["difference_pct"],
                                 "ci_low_pct": out["ci_low_pct"], "ci_high_pct": out["ci_high_pct"], "worse_by_more_than_5_pct": bool(out["difference_pct"] > 5.0)})
    subgroups = write(pd.DataFrame(sub_rows, columns=["test", "group_kind", "group", "requests", "difference_pct", "ci_low_pct", "ci_high_pct", "worse_by_more_than_5_pct"]), "subgroups")

    # ---- the 8-hour question: what the daily file could have shown, and what "8 hours" is not --------------------------------------------
    wait_hours = measures.hours_to_first_sight(opened)
    state = outcomes["state"].to_numpy(); lasted_hours = outcomes["time_days"].to_numpy() * 24.0; watched_hours = outcomes["follow_up_days"].to_numpy() * 24.0
    hours_left = ((opened.dt.normalize() + pd.Timedelta(days=1)) - opened).dt.total_seconds().to_numpy() / 3600.0
    eight = people["supportable"] & (watched_hours >= 8.0)
    seen = people["supportable"] & (watched_hours >= wait_hours)
    to_midnight = people["supportable"] & (watched_hours >= np.maximum(hours_left, 8.0))
    closed8, closed_today = (state == CLOSED) & (lasted_hours <= 8.0), (state == CLOSED) & (lasted_hours <= hours_left)
    late = (opened.dt.hour >= 16).to_numpy()
    fact_rows = [("first shown by the daily file more than 8 hours after filing", eight, wait_hours > 8.0),
                 ("already closed or handed off when the daily file first shows it", seen, (state != STILL_OPEN) & (lasted_hours < wait_hours)),
                 ("closed within 8 elapsed hours", eight, closed8),
                 ("closed by the end of the day of filing", to_midnight, closed_today),
                 ("the two answers differ", to_midnight, closed8 != closed_today),
                 ("the two answers differ, among requests filed after 4 pm", to_midnight & late, closed8 != closed_today)]
    eight_hours = write(pd.DataFrame([{"fact": name, "requests": int(of.sum()), "_count": int((of & what).sum()), "share": float((of & what).sum() / of.sum()) if of.any() else np.nan}
                                      for name, of, what in fact_rows]), "eight_hours")

    # ---- how often an answer changes something, capped time, cost -------------------------------------------------------------------
    write(pd.DataFrame([{"test": t.name, **measures.moved_and_confident(forecasts.curve(t.challenger, 1.0), forecasts.curve(t.comparator, 1.0), prep, rows, mask_of(t))} for t in TESTS]),
          "answers_that_change")
    capped_rows = []
    for name in SCORED:
        s = restricted_duration_scores(median_days(forecasts.curve(name, None))[people["supportable"]], outcomes[people["supportable"]].reset_index(drop=True), 7.0)
        capped_rows.append({"recipe": name, "requests": int(s.get("cases", 0)), "mean_absolute_error_days_capped_at_7": s.get("mae", np.nan), "bias_days": s.get("bias", np.nan)})
    write(pd.DataFrame(capped_rows), "capped_time")
    cost = write(pd.DataFrame([{"step": name, "amount": round(float(amount), 1), "unit": "megabytes" if "memory" in name else "seconds"} for name, amount in forecasts.seconds.items()],
                              columns=["step", "amount", "unit"]), "cost")
    written_extras = {name: write(table, name) for name, table in (extras or {}).items()}

    # ---- the thresholds, each as a plain statement ----------------------------------------------------------------------------------------
    answered_gain = {}
    for name in ("T2", "T7"):
        row = differences[(differences["test"] == name) & (differences["population"] == "answered")].iloc[0]
        answered_gain[name] = None if pd.isna(row.get("difference_pct", np.nan)) else float(row["difference_pct"])
    shadow = {name: bool(passed(name) and answered_gain[name] is not None and answered_gain[name] <= -2.0 and tolerance_of[by_test[name]["challenger"]]) for name in ("T2", "T7")}
    place_ok, place_said = {}, {}
    for one in PLACE_SERVICES:
        parts, fine = [], passed(f"T3 {one}")
        for inside, word in ((True, "in an open space"), (False, "elsewhere")):
            c = measures.calibration(forecasts.curve("place", 1.0), prep, rows, 1.0, people["supportable"] & (service == one) & ((place == 1) == inside))
            if not report_fields.share_is_safe(c["_closed"], c["requests"]):       # a gap would give away a share that the small-group rule holds back
                parts.append(f"{word}: too few requests on one side to say")
                fine = False
            else:
                parts.append(f"{word}: off by {abs(c['gap']):.3f}")
                fine = fine and abs(c["gap"]) <= 0.05
        place_ok[one] = bool(fine)
        place_said[one] = f"{one}: T3 {'passes' if passed(f'T3 {one}') else 'does not pass'}; 1-day forecast " + ", ".join(parts)
    research = {t.name: by_test[t.name].get("challenger_against_it_pct") for t in TESTS if t.challenger in CHALLENGERS and passed(t.name)}
    best = min(research.values()) if research else None
    t5 = by_test["T5"].get("difference_pct")
    thresholds = write(pd.DataFrame([
        {"outcome": "Research target met", "rule": "a challenger is at least 5% better than the strongest relevant simple method, and passes its test",
         "met": bool(best is not None and best <= -5.0),
         "basis": ("no test of a challenger passed" if best is None else
                   f"best passing challenger against the strongest simple method for its question: {best:+.2f}% ({min(research, key=research.get)})")},
        {"outcome": "Worth a shadow run", "rule": "in T2 or T7 the challenger is at least 2% better than its comparator on answered requests and passes, and every tolerance holds",
         "met": bool(any(shadow.values())),
         "basis": "; ".join(f"{name}: " + ("not computed" if answered_gain[name] is None else f"{answered_gain[name]:+.2f}% on answered requests") +
                            f", {'passes' if passed(name) else 'does not pass'}, tolerances {'hold' if tolerance_of[by_test[name]['challenger']] else 'do not hold'}" for name in ("T2", "T7"))},
        {"outcome": "A question worth asking", "rule": "T3 passes for a service, and its 1-day average forecast under Place is within 0.05 of the share closed, inside an open space and outside",
         "met": bool(any(place_ok.values())), "basis": ". ".join(place_said[k] + (" (yes)" if v else " (no)") for k, v in place_ok.items())},
        {"outcome": "Simple is enough at 8 hours", "rule": "in T5 the released blend is not at least 2% better with an interval below zero",
         "met": bool(not (passed("T5") and t5 is not None and t5 <= -2.0)), "basis": "T5: " + ("not computed" if t5 is None else f"{t5:+.2f}%") + f", {'passes' if passed('T5') else 'does not pass'}"},
        {"outcome": "Otherwise", "rule": "the release stays as it is", "met": True,
         "basis": "No result of this evaluation changes the release. A change of recipe needs the shadow run the evaluation plan requires."},
    ]), "thresholds")

    summary = {"mode": mode, "window": {"first": str(window.first), "last": str(window.last), "file_cutoff": str(pd.Timestamp(prep.development_end)), "name": window.name},
               "requests_in_the_window": int(len(rows)), "supportable_with_all_three_answers": int(primary_known.sum()), "enough_requests_for_the_tests": bool(enough),
               "weeks": int(len(set(weeks))), "validity": {**validity, "t7_valid": t7_valid, "same_day_copies_needed": MIN_SAME_DAY_COPIES,
                                                         "largest_channel_change_allowed": MAX_CHANNEL_CHANGE},
               "tests_passed": sorted(name for name in by_test if passed(name)), "tolerances_hold": {name: bool(value) for name, value in tolerance_of.items()},
               "thresholds": {row["outcome"]: bool(str(row["met"]) == "True") for row in thresholds.to_dict("records")},
               "promotion": "none: this evaluation promotes nothing and changes no release"}
    summary = common.write_json(summary, folder, "summary", spec=report_fields.EVALUATION["summary.json"])
    (folder / "report.md").write_text(report(summary, tests, thresholds, calibration, coverage, open_table, subgroups, cost, {**written_extras, "eight_hours": eight_hours}),
                                      encoding="utf-8", newline="\n")
    return summary


def report(summary: Dict[str, Any], tests: pd.DataFrame, thresholds: pd.DataFrame, calibration: pd.DataFrame, coverage: pd.DataFrame, open_table: pd.DataFrame,
           subgroups: pd.DataFrame, cost: pd.DataFrame, extras: Dict[str, pd.DataFrame]) -> str:
    """The report in plain words, built only from tables that have already been held to the small-group rule."""

    def cell(value, digits=2, sign=False) -> str:
        number = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
        if pd.isna(number):
            return "held back" if value is None or (isinstance(value, float) and np.isnan(value)) or str(value) in ("", "nan") else str(value)
        return f"{number:+.{digits}f}" if sign else f"{number:,.{digits}f}"

    def yes(value) -> str:
        return "yes" if str(value) == "True" else "no"

    w, v = summary["window"], summary["validity"]
    lines = [f"# Request signals on new requests: {w['name']}", "",
             f"Requests opened from {w['first']} to {w['last']}, scored on the City's file with the cutoff {w['file_cutoff']}.",
             ("This is the one run of the protocol." if summary["mode"] == "protocol" else
              "**This is a rehearsal on development requests.** It shows that the evaluation runs end to end. Its numbers are not results of the protocol."), "",
             f"- Requests in the window: {summary['requests_in_the_window']:,}", f"- Supportable, with all three answers known: {summary['supportable_with_all_three_answers']:,}",
             f"- Calendar weeks resampled: {summary['weeks']}. With so few blocks every interval is coarse.",
             f"- Enough requests for the tests (3,000): {'yes' if summary['enough_requests_for_the_tests'] else 'no. No test was run.'}",
             f"- Days of the window with a same-day copy of the City's file: {v.get('same_day_copies', 'not given')} of {v.get('days_in_the_window', 'not given')} (at least {v['same_day_copies_needed']} are needed for T7)",
             f"- A case's channel changed between two daily copies for at most 0.1% of the cases open on the earlier day: {v.get('channel_change_within_the_limit', 'not checked')}",
             f"- T7 valid: {'yes' if v['t7_valid'] else 'no'}", "",
             "## The nine tests", "",
             "A negative difference means the challenger is better. A test passes when its interval lies entirely below zero after Holm's correction over all nine: "
             "the tests are ordered by how often the challenger was not better in the resamples, and the test of each rank gets a wider interval than the next.", "",
             "| Test | Challenger against comparator | Requests | Difference | 95% interval | Interval after correction (coverage) | Passes |", "|---|---|---|---|---|---|---|"]
    for row in tests.to_dict("records"):
        tested = row.get("status") == "tested"
        verdict = "yes" if str(row.get("passes")) == "True" else ("no" if tested else str(row.get("status")))
        if str(row.get("status", "")).startswith("not run"):
            lines.append(f"| {row['test']} | {row['challenger']} against {row['comparator']}, {row['question']}, {row['population']} | {cell(row.get('requests'), 0)} | not computed | not computed | not computed | {verdict} |")
            continue
        after = (f"{cell(row.get('corrected_low_pct'), 2, True)} to {cell(row.get('corrected_high_pct'), 2, True)} ({cell(100 * float(row.get('interval_coverage_after_correction')), 1)}%)"
                 if tested else "not tested")
        lines.append(f"| {row['test']} | {row['challenger']} against {row['comparator']}, {row['question']}, {row['population']} | {cell(row.get('requests'), 0)} | "
                     f"{cell(row.get('difference_pct'), 2, True)}% | {cell(row.get('ci_low_pct'), 2, True)} to {cell(row.get('ci_high_pct'), 2, True)} | {after} | {verdict} |")
    lines += ["", "## What follows, line by line", ""]
    for row in thresholds.to_dict("records"):
        lines.append(f"- **{row['outcome']}**: {yes(row['met'])}. Rule: {row['rule']}. {row['basis']}")
    lines += ["", "## Tolerances, recipe by recipe", "", "Average forecast within 0.05 of the share closed and a gap across ten bands of at most 0.06 at 8 hours and 1, 3 and 7 days, on supportable and on "
              "answered requests. No service with 200 or more requests more than 0.10 off at 7 days. Still-open forecasts within 0.05 on each cohort of 500 or more.", ""]
    lines += [f"- {name}: {'hold' if value else 'do not hold'}" for name, value in summary["tolerances_hold"].items()]
    lines += ["", "## Calibration on supportable requests", "", "| Recipe | Horizon | Requests | Share closed | Average forecast | Gap across ten bands | Within tolerance |", "|---|---|---|---|---|---|---|"]
    for row in calibration[calibration["population"] == "supportable"].to_dict("records"):
        lines.append(f"| {row['recipe']} | {row['horizon']} | {cell(row['requests'], 0)} | {cell(row['share_closed'], 3)} | {cell(row['average_forecast'], 3)} | {cell(row['band_gap'], 3)} | "
                     f"{yes(row['within_tolerance'])} |")
    lines += ["", "## Requests still open", "", "| Still open after (days) | Closed by day | Requests | Share closed | Average forecast | Tolerance applies | Within it |", "|---|---|---|---|---|---|---|"]
    for row in open_table.to_dict("records"):
        lines.append(f"| {cell(row['still_open_after_days'], 0)} | {cell(row['closed_by_day'], 0)} | {cell(row['requests'], 0)} | {cell(row['share_closed'], 3)} | {cell(row['average_forecast'], 3)} | "
                     f"{yes(row['tolerance_applies'])} | {yes(row['within_tolerance']) if str(row['within_tolerance']) in ('True', 'False') else 'held back'} |")
    failures = subgroups[subgroups["worse_by_more_than_5_pct"].astype(str) == "True"] if len(subgroups) else subgroups
    lines += ["", "## Subgroups that did worse under a challenger by more than 5%", ""]
    lines += [f"- {row['test']}, {row['group_kind']}: {row['group']} ({cell(row['difference_pct'], 1, True)}%, {cell(row['requests'], 0)} requests)" for row in failures.to_dict("records")] or ["None."]
    lines += ["", "## Coverage by week", "", "| Week of | Requests | Supportable | Answered | Filed after 96 hours without a file |", "|---|---|---|---|---|"]
    for row in coverage.to_dict("records"):
        lines.append(f"| {row['week']} | {cell(row['requests'], 0)} | {cell(row['share_supportable'], 3)} | {cell(row['share_answered'], 3)} | {cell(row['share_filed_after_96_hours_without_a_file'], 3)} |")
    facts = extras.get("eight_hours")
    if facts is not None and len(facts):
        lines += ["", "## The 8-hour question", "", "An 8-hour forecast is an answer given before filing. The City's daily file shows most requests too late for anything else.", "",
                  "| Of supportable requests | Requests | Share |", "|---|---|---|"]
        lines += [f"| {row['fact']} | {cell(row['requests'], 0)} | {cell(row['share'], 3)} |" for row in facts.to_dict("records")]
    days = extras.get("days")
    if days is not None and len(days):
        odd = days[(days["city_published"].astype(str) != "yes") | (days["same_day_copy"].astype(str) != "yes") | (days["schema"].astype(str) != "as expected")]
        lines += ["", "## Days that were not ordinary", "", "A day is ordinary when the City published a file, a copy was made the same day, and the file had the expected columns. "
                  f"{len(days) - len(odd)} of the {len(days)} days listed were ordinary.", ""]
        kinds = odd.groupby(["city_published", "same_day_copy", "schema"], sort=False)["day"].agg(list)
        for (published, copied, columns), which in kinds.items():                # days of one kind on one line, so that a long run of them stays readable
            named = ", ".join(which) if len(which) <= 6 else f"{which[0]} to {which[-1]}, {len(which)} days" + ("" if _unbroken(which) else " (not all consecutive, see days.csv)")
            lines.append(f"- City published: {published}; same-day copy: {copied}; columns: {columns}. {named}")
        if not len(odd):
            lines.append("None.")
    changed = extras.get("copies_against_the_final_file")
    if changed is not None and len(changed):
        lines += ["", "## What changed between a case's first daily copy and the final file", "", "| Field | Cases compared | Cases whose value differs |", "|---|---|---|"]
        lines += [f"| {row['field']} | {cell(row['cases_compared'], 0)} | {cell(row['cases_that_differ'], 0)} |" for row in changed.to_dict("records")]
    lines += ["", "## Cost", "", "| Step | Amount | Unit |", "|---|---|---|"]
    lines += [f"| {row['step']} | {cell(row['amount'], 1)} | {row['unit']} |" for row in cost.to_dict("records")]
    lines += ["", "## What no test here can see", "",
              "Every score is computed from the City's file. On 14 sampled development days the file left out about one request in 25, and more often the ones that stayed open, "
              "so that the 7-day closing share counted from the file was 1.5 points above the share counted from both of the City's sources.", "",
              "The forecasts were computed after the window by recipes fixed before it. They are a replay, not a log of forecasts made live.", "",
              "This evaluation promotes nothing. A change of recipe needs the shadow run in service that the evaluation plan requires.", ""]
    return "\n".join(lines)


def _unbroken(days: Sequence[str]) -> bool:
    stamps = pd.to_datetime(pd.Series(list(days)))
    return bool(((stamps.diff().dropna()) == pd.Timedelta(days=1)).all())


def carry_out(log_folder: Path, header: Dict[str, Any], work, rerun_reason: Optional[str] = None) -> Dict[str, Any]:
    """Run ``work`` (which writes its result files into ``log_folder`` and returns the summary) under the run-once log.

    The run is on record as started before ``work`` is called. If ``work`` raises, the run is on record as failed and the
    error is raised again. Only when every result file has been written and read back is it recorded as completed.
    """
    log = Log(log_folder)
    run_number = log.start(header, rerun_reason)
    try:
        started = time.time()
        summary = work()
        files = sorted(p.name for p in Path(log_folder).iterdir() if p.is_file() and p.name != log.path.name)
        for name in files:                                                    # read every result back before calling the run finished
            path = Path(log_folder) / name
            pd.read_csv(path) if path.suffix == ".csv" else (json.loads(path.read_text(encoding="utf-8")) if path.suffix == ".json" else path.read_text(encoding="utf-8"))
        record = log.complete(run_number, files, decision={"thresholds": summary.get("thresholds"), "tests_passed": summary.get("tests_passed"), "promotion": summary.get("promotion")},
                              checks=["every table was written through the classification of report_fields.py", "every result file was read back from disk",
                                      f"finished in {time.time() - started:.0f} seconds"])
        log.verified()
        return {"run_number": run_number, "summary": summary, "completion": record}
    except BaseException as error:
        try:
            log.fail(run_number, error)
        except Exception:
            pass
        raise
