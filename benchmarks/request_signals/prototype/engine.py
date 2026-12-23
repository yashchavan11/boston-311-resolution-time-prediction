"""The answer logic of the local prototype: a new request with one optional question, and a request that is already open.

This is research code. It is not the released service and shares no code
path with it: the released site, its bundle and its answering rules are
untouched. The prototype exists to try the smallest thing a resident
could do that the evidence says is worth doing.

What it asks
------------
For three services, "Where is it?" with the choices street or sidewalk,
park, and skip. The development data show that the place decides which
crew gets the request, and that the answer changes the one-day chance by
tens of points (operations.py).

A second kind of question exists in this code and is switched off: an
adjustment to the 8-hour figure from a choice the resident makes, with
numbers that would come from what residents wrote. It was built from a
description pilot whose results have been withdrawn. The engine removes
any such question from whatever file it is given, so no number of that
kind can be shown. Two switches in ``pause.py`` each do this by
themselves: the question is withdrawn in its own right, and work on what
residents wrote is paused. Lifting the pause does not bring it back.

What it never asks
------------------
An address, a photo, a name, or anything typed freely. Every question has
a skip, and skipping gives exactly the answer the form gave before the
question existed.

How an answer is put together
-----------------------------
1, 3 and 7 days   the service curve on two scales (the locked simple comparator), or the same curve
                  for the chosen kind of place
8 hours           the hour-of-week curve for the service at the current Boston time, or the same
                  for the chosen kind of place
The four chances are then made non-decreasing: the chance of being closed within a day can never
be shown below the chance of being closed within eight hours.

A request that is already open
------------------------------
A second, separate answer: the resident names the issue type, when the request was filed and, if they wish, the
neighborhood. The answer is the chance that the City records it closed within the next 1, 3 and 7 days, given
that it is still open now. It is the counting forecast the study of that question found hardest to beat
(``still_open.py``): (closed by then - closed by now) / (still open now) from the curves of the issue type and the
weekday of filing, times what happened over what those curves said in the eight weeks before the build. With a
neighborhood, the curves of that neighborhood are used where at least 50 requests stand behind them, and the
answer without the neighborhood is returned beside it.

It never reuses the answer for a new request. That answer is returned only to be shown as what does not apply.
The middle of the remaining time is given only where the curve reaches one half, and otherwise the answer says
how many are closed within 30 more days.

The artifact is one JSON file of numbers (``build.py``). Loading it runs no code.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from benchmarks.request_signals import pause
from benchmarks.request_signals.still_open import MEDIAN_GRID, at_time, chance_from_here, median_more_days, ratio_on

BOSTON = ZoneInfo("America/New_York")
HORIZONS = ("8 hours", "1 day", "3 days", "7 days")
KINDS = ("Monday to Thursday", "Friday or the eve of a holiday", "Saturday", "Sunday or a holiday")
PARTS = ("before 6 am", "6 to 9 am", "9 am to noon", "noon to 3 pm", "3 to 6 pm", "after 6 pm")
SKIP = "skip"
_HOLIDAYS = USFederalHolidayCalendar()
OPEN_HORIZONS = (("1 day", 1.0), ("3 days", 3.0), ("7 days", 7.0))
YOUNGEST = 1.0 / 24.0                # below one hour the curve has no point: the answer for a new request is the right one
SMALL = 11                           # a count below this is not shown, as everywhere in this research

NOTICE = ("An independent research prototype. It is not a City of Boston service and filing here files nothing. "
          "It estimates when the City records a case as closed, which is not the same as the problem being fixed.")
OFFICIAL = "https://www.boston.gov/departments/boston-311"


def cell_of(moment: datetime) -> str:
    """The hour-of-week cell of a Boston wall-clock moment: kind of day and part of the day."""
    local = moment.astimezone(BOSTON) if moment.tzinfo else moment
    day = pd.Timestamp(local.date())
    holidays = set(_HOLIDAYS.holidays(start=day - pd.Timedelta(days=2), end=day + pd.Timedelta(days=2)))
    weekday = local.weekday()
    holiday = day in holidays
    eve = (day + pd.Timedelta(days=1)) in holidays and weekday <= 4
    kind = 3 if (weekday == 6 or holiday) else 2 if weekday == 5 else 1 if (weekday == 4 or eve) else 0
    part = sum(local.hour >= edge for edge in (6, 9, 12, 15, 18))
    return f"{kind}|{part}"


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _expit(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def withdraw_broken_questions(artifact: Dict[str, Any]) -> List[str]:
    """Take a question away from any issue type whose numbers for it are missing or impossible. Returns what was withdrawn and why.

    This is the prototype's rollback: when the place layer was not available at build time, or a cell came out
    empty or outside 0 to 1, the issue type goes back to exactly what it showed before the question existed.
    A missing input never becomes a guessed number.
    """
    withdrawn = []
    for name, entry in artifact.get("services", {}).items():
        question = entry.get("question")
        if not question:
            continue
        problem = None
        if question.get("pilot") and pause.pilot_question_withdrawn():
            problem = "a question built from the description pilot is withdrawn, and bringing it back is a separate research decision"
        elif question.get("pilot") and pause.paused():
            problem = "a question built from what residents wrote is switched off while that work is paused"
        elif question.get("id") == "place":
            cells = entry.get("place") or {}
            for key in question.get("choices", {}):
                cell = cells.get(key)
                if not cell or not cell.get("cases") or any(not (0.0 <= float(cell.get(h, -1)) <= 1.0) for h in ("1 day", "3 days", "7 days", "hours8_any")):
                    problem = f"no usable numbers for the answer {key!r}"
        elif question.get("id") == "blocked":
            if any("log_odds_8h" not in c or not math.isfinite(float(c["log_odds_8h"])) for c in question.get("choices", {}).values()):
                problem = "an adjustment is missing or not a number"
        else:
            problem = f"unknown kind of question {question.get('id')!r}"
        if not question.get("choices") and problem is None:
            problem = "no choices"
        if problem:
            entry["question"] = None
            entry.pop("place", None)
            withdrawn.append(f"{name}: {problem}")
    return withdrawn


class Prototype:
    def __init__(self, artifact: Dict[str, Any]):
        for key in ("services", "data_as_of", "label"):
            if key not in artifact:
                raise ValueError(f"the artifact has no {key!r}")
        self.withdrawn = withdraw_broken_questions(artifact)
        self.artifact = artifact
        self.services = artifact["services"]

    @classmethod
    def load(cls, path: Path) -> "Prototype":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def options(self) -> List[Dict[str, Any]]:
        """Every issue type with its status and, where there is one, its optional question."""
        out = []
        for name in sorted(self.services):
            entry = self.services[name]
            out.append({"service": name, "status": entry["status"], "question": entry.get("question")})
        return out

    def estimate(self, service: str, moment: Optional[datetime] = None, answer: Optional[str] = None) -> Dict[str, Any]:
        """The chances for one issue type at one moment, with and without the answer to its optional question."""
        if service not in self.services:
            return {"status": "unknown", "message": "This issue type is not in the prototype's data.", "notice": NOTICE, "official": OFFICIAL}
        entry = self.services[service]
        base = {"status": entry["status"], "service": service, "notice": NOTICE, "official": OFFICIAL, "data_as_of": self.artifact["data_as_of"],
                "label": self.artifact["label"]}
        if entry["status"] != "supported":
            base["message"] = entry.get("message", "There is not enough recent history for a forecast of this issue type.")
            return base
        moment = moment or datetime.now(tz=BOSTON)
        cell = cell_of(moment)
        question = entry.get("question")
        answer = None if answer in (None, "", SKIP) else answer
        if answer is not None and (question is None or answer not in question["choices"]):
            return {**base, "status": "invalid", "message": "That is not one of the choices for this issue type."}

        def chances(source: Dict[str, Any]) -> Dict[str, float]:
            raw = [source["hours8"].get(cell, source["hours8_any"]), source["1 day"], source["3 days"], source["7 days"]]
            return dict(zip(HORIZONS, raw))

        without = chances(entry["base"])
        used, pilot, cases = None, False, entry["base"]["cases"]
        with_answer = dict(without)
        if answer is not None:
            choice = question["choices"][answer]
            if question["id"] == "place":
                with_answer = chances(entry["place"][answer])
                cases = entry["place"][answer]["cases"]
            elif question["id"] == "blocked":
                with_answer["8 hours"] = _expit(_logit(without["8 hours"]) + float(choice["log_odds_8h"]))
                pilot, cases = True, int(choice["requests"])
            used = {"question": question["text"], "answer": choice["label"], "pilot": pilot, "requests_behind_it": cases}
        base.update({
            "asked_at": moment.strftime("%A %d %B %Y, %H:%M"), "chances": _monotone(with_answer), "without_your_answer": _monotone(without),
            "answer_used": used, "question": question,
            "note": ("Your answer changed the 8-hour figure only, and that change rests on 14 sampled days. Treat it as a pilot."
                     if pilot else None),
        })
        return base

    # -- a request that is already open -------------------------------------------------

    def neighborhoods(self) -> List[str]:
        """The neighborhoods a resident can name. Empty when this build has no numbers for open requests."""
        return list((self.artifact.get("open_question") or {}).get("neighborhoods", []))

    def open_estimate(self, service: str, filed: datetime, now: Optional[datetime] = None, neighborhood: Optional[str] = None) -> Dict[str, Any]:
        """The chances for a request that was filed at ``filed`` and is still open at ``now``."""
        if service not in self.services:
            return {"status": "unknown", "message": "This issue type is not in the prototype's data.", "notice": NOTICE, "official": OFFICIAL}
        entry = self.services[service]
        base = {"status": entry["status"], "service": service, "notice": NOTICE, "official": OFFICIAL, "data_as_of": self.artifact["data_as_of"],
                "label": self.artifact["label"], "kind": "already open"}
        if entry["status"] != "supported":
            base["message"] = entry.get("message", "There is not enough recent history for a forecast of this issue type.")
            return base
        meta, curves = self.artifact.get("open_question"), entry.get("open")
        if not meta or not curves or not curves.get("weekday"):
            return {**base, "status": "unavailable", "message": "This build of the prototype has no numbers for requests that are already open."}
        neighborhood = None if neighborhood in (None, "", SKIP) else neighborhood
        if neighborhood is not None and neighborhood not in meta.get("neighborhoods", []):
            return {**base, "status": "invalid", "message": "That is not one of the neighborhoods in the list."}
        now, filed = _aware(now or datetime.now(tz=BOSTON)), _aware(filed)
        # Elapsed time, not the difference of two wall clocks: Python subtracts two moments of the same zone as if no clock had changed between them.
        age = (now.astimezone(timezone.utc) - filed.astimezone(timezone.utc)).total_seconds() / 86400.0
        base.update({"filed": filed.strftime("%A %d %B %Y, %H:%M"), "asked_at": now.strftime("%A %d %B %Y, %H:%M"), "days_open": round(age, 2)})
        if age < 0:
            return {**base, "status": "invalid", "message": "That filing time is in the future."}
        edges = [float(e) for e in meta["edges_days"]]
        longest = max(h for _, h in OPEN_HORIZONS)
        if age < YOUNGEST:
            return {**base, "status": "out_of_range", "message": "This request was filed less than an hour ago. The estimate for a new request is the one to use."}
        if age + longest > edges[-1]:
            return {**base, "status": "out_of_range",
                    "message": f"This request has been open for {age:.0f} days. The City's records hold too few requests that old for an estimate."}
        weekday = str(filed.weekday())
        coarse = curves["weekday"].get(weekday)
        fine = ((curves.get("neighborhood") or {}).get(neighborhood) or {}).get(weekday) if neighborhood else None
        if coarse is None:
            return {**base, "status": "unavailable", "message": "No request of this issue type on record was filed on that day of the week."}

        def read(cell: Dict[str, Any], ratios: Dict[str, float]) -> Optional[Dict[str, Any]]:
            closed, exits = np.asarray([cell["closed"]], dtype="float64"), np.asarray([cell["exits"]], dtype="float64")
            raw = [float(chance_from_here(closed, exits, age, h)[0]) for _, h in OPEN_HORIZONS]
            if any(math.isnan(value) for value in raw):
                return None                                      # by this curve nothing is left open at this age: there is no ratio to take
            known = [float(ratios[str(int(h))]) for _, h in OPEN_HORIZONS]
            scaled = _rising([value * ratio for value, ratio in zip(_rising(raw), known)])
            # Everything else on the page is read off the same rescaled forecast, so that no sentence contradicts the percentages:
            # the ratios are joined by straight lines between 1, 3 and 7 days and held at the 7-day ratio beyond.
            middle = float(median_more_days(closed, exits, age, scale=ratio_on(MEDIAN_GRID, known, [h for _, h in OPEN_HORIZONS])[None, :])[0])
            month = float(chance_from_here(closed, exits, age, 30.0)[0]) * known[-1]
            return {"chances": {name: round(value, 3) for (name, _), value in zip(OPEN_HORIZONS, scaled)},
                    "still_open_at_this_age": round(float(at_time(closed, exits, age)[1][0]), 3),
                    "middle_more_days": None if math.isnan(middle) else round(middle, 1),
                    "closed_within_30_more_days": None if math.isnan(month) else round(min(max(month, 0.0), 1.0), 3),
                    "requests_behind_it": _shown_count(cell.get("cases"))}

        rescale = meta["rescale"]
        plain = read(coarse, rescale["weekday"])
        if plain is None:
            return {**base, "status": "out_of_range", "message": "No request of this kind on record was still open this long, so there is nothing to estimate from."}
        local = read(fine, rescale["weekday_and_neighborhood"]) if fine else None
        answer = local or plain
        used = None
        if neighborhood is not None:
            worth = (meta.get("what_the_neighborhood_is_worth") or {}).get("better_by_pct")
            used = {"neighborhood": neighborhood, "changed_the_answer": local is not None,
                    "requests_behind_it": local["requests_behind_it"] if local else None,
                    "measured_gain_pct": worth,          # how much naming a neighborhood improved these estimates on past requests: small
                    "why_not": None if local else f"Fewer than {int(meta.get('minimum_requests_for_a_neighborhood', 50))} requests of this kind from there were filed on that day of the week, so the answer is the one for the whole city."}
        low, high = (float(v) for v in meta.get("checked_for_days_open", (1, 30)))
        new_request = {name: round(float(entry["base"][name]), 3) for name, _ in OPEN_HORIZONS}
        base.update({**answer, "without_neighborhood": plain["chances"], "neighborhood_used": used,
                     "a_new_request_is_told": dict(zip(new_request, (round(v, 3) for v in _rising(list(new_request.values()))))),
                     "checked": low <= age <= high,
                     "note": (None if low <= age <= high else
                              f"These estimates were checked for requests that had been open for {low:.0f} to {high:.0f} days. This one is outside that range.")})
        return base


def _aware(moment: datetime) -> datetime:
    """A moment on the Boston clock: one without a time zone is taken as Boston wall-clock time."""
    return moment.replace(tzinfo=BOSTON) if moment.tzinfo is None else moment.astimezone(BOSTON)


def _rising(values: List[float]) -> List[float]:
    out, top = [], 0.0
    for value in values:
        top = max(top, min(max(float(value), 0.0), 1.0))
        out.append(top)
    return out


def _shown_count(count: Any) -> Optional[int]:
    return int(count) if count is not None and int(count) >= SMALL else None


def _monotone(chances: Dict[str, float]) -> Dict[str, float]:
    """Chances by horizon that never fall as the horizon grows, rounded for display."""
    out, top = {}, 0.0
    for name in HORIZONS:
        top = max(top, float(chances[name]))
        out[name] = round(min(max(top, 0.0), 1.0), 3)
    return out
