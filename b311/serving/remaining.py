"""What happens next, for a request that is already open: the arithmetic, and a stand-in method.

A resident whose request has been open for five days asks a different
question from one who is about to report. The forecast for a new request is
the wrong answer for them: the quick requests are already closed, so the
ones still open are a slower kind. On development requests still open after
five days, 13% were closed within seven more days, where a new request is
told about 50%.

The right quantity is conditional: of requests like this one that were
still open at the same age, what share was closed within the next week?
From a closing curve that is

    (closed by age + d  -  closed by age) / (still open at age)

where "still open" leaves out both the closed and the handed-off.

Three things are kept apart on purpose:

``OpenCurves``              the arithmetic above, on any pair of curves;
``b311.serving.open_contract``  when an estimate may be shown and in which words
                            (the research's contract, version 0.4);
``OpenRequestMethod``       where the curves come from.

THE METHOD IN THIS FILE IS A STAND-IN
-------------------------------------
``CountingGivenOpen`` reads the ratio off the counting curves the bundle
already carries (issue type and time of filing, recounted from every City
file). The contract's own method differs in three ways this bundle cannot
supply yet: its curves are split by weekday of filing, recent weeks count
more, and the result is multiplied by one of two ratios counted on the last
eight weeks, for requests open less than a day and for the others (between
0.8 and 1.02 on the builds checked: unrescaled, the counting forecast says
too much). Two numbers the rules need are not in the bundle either and are
estimated here from what is: how many earlier requests waited as long
(rule 7), from two totals, and how long the issue type has been on record
(rule 8), from its first request instead of its twentieth.

So the stand-in's numbers are too hopeful by about a fifth and must not be
shown to residents as real estimates. It exists so that the product's
pages, contract and tests can be built and reviewed. Every answer says
``validated: False``, and it is off unless a deployment asks for it
(``B311_OPEN_REQUESTS=standin``). Replacing it means providing another
``OpenRequestMethod``. Nothing else changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol, Sequence

import numpy as np
import pandas as pd

from b311.clock import BOSTON_TZ
from b311.features import calendar_features
from b311.serving import display, open_contract
from b311.target import BIN_EDGES_DAYS


def elapsed_days(start: pd.Timestamp, end: pd.Timestamp) -> float:
    """Days between two Boston wall-clock moments, measured on the clock that never jumps.

    Two wall-clock readings subtracted directly are off by an hour across a
    daylight-saving change. Both are placed on the UTC timeline first. A
    reading in the repeated hour of the autumn change is taken as its first
    occurrence, as everywhere in this project (``b311.clock``).
    """
    def utc(moment: pd.Timestamp) -> pd.Timestamp:
        stamp = pd.Timestamp(moment)
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize(BOSTON_TZ, ambiguous=True, nonexistent="shift_forward")
        return stamp.tz_convert("UTC")
    return float((utc(end) - utc(start)).total_seconds() / 86400.0)


@dataclass(frozen=True)
class OpenCurves:
    """What requests like this one did, by age: marked closed, handed off, or still open.

    Built from per-interval chances on a grid of ages. Between two grid
    points the closing rate is taken as constant, which is what the counting
    model itself assumes, so the share still open is interpolated on a log
    scale. A straight line would put the curve too low wherever it bends.
    """

    edges: np.ndarray     # ages in days, starting at 0
    open: np.ndarray      # share still open at each edge
    closed: np.ndarray    # share marked closed by each edge
    left: np.ndarray      # share handed off by each edge

    @classmethod
    def from_hazards(cls, hazard_closed: Sequence[float], hazard_left: Sequence[float], edges: Sequence[float] = BIN_EDGES_DAYS) -> "OpenCurves":
        closed_h = np.asarray(hazard_closed, dtype="float64"); left_h = np.asarray(hazard_left, dtype="float64")
        if closed_h.shape != left_h.shape or closed_h.shape != (len(edges),):
            raise ValueError("the chances do not match the grid of ages")
        if not (np.isfinite(closed_h).all() and np.isfinite(left_h).all() and (closed_h >= 0).all() and (left_h >= 0).all() and (closed_h + left_h <= 1 + 1e-9).all()):
            raise ValueError("the chances are not probabilities")
        stay = np.clip(1.0 - closed_h - left_h, 0.0, 1.0)
        open_end = np.cumprod(stay)
        open_start = np.concatenate([[1.0], open_end[:-1]])
        return cls(edges=np.concatenate([[0.0], np.asarray(edges, dtype="float64")]), open=np.concatenate([[1.0], open_end]),
                   closed=np.concatenate([[0.0], np.cumsum(open_start * closed_h)]), left=np.concatenate([[0.0], np.cumsum(open_start * left_h)]))

    @property
    def last_age(self) -> float:
        return float(self.edges[-1])

    def at(self, age_days: float) -> Dict[str, float]:
        """Shares still open, closed and handed off at an age. Beyond the grid the last known shares are returned."""
        age = float(age_days)
        if age <= 0.0:
            return {"open": 1.0, "closed": 0.0, "left": 0.0}
        if age >= self.last_age:
            return {"open": float(self.open[-1]), "closed": float(self.closed[-1]), "left": float(self.left[-1])}
        k = int(np.searchsorted(self.edges, age, side="right"))          # the age lies in (edges[k-1], edges[k]]
        before, after = float(self.open[k - 1]), float(self.open[k])
        share = (age - self.edges[k - 1]) / (self.edges[k] - self.edges[k - 1])
        if before <= 0.0:
            return {"open": 0.0, "closed": float(self.closed[k - 1]), "left": float(self.left[k - 1])}
        exits_whole = before - after
        exits = before * (1.0 - (after / before) ** share) if after > 0.0 else before * share
        as_closed = (float(self.closed[k]) - float(self.closed[k - 1])) / exits_whole if exits_whole > 0.0 else 0.0
        return {"open": before - exits, "closed": float(self.closed[k - 1]) + exits * as_closed, "left": float(self.left[k - 1]) + exits * (1.0 - as_closed)}

    def chance_closed_between(self, open_at_age: float, by_age: float) -> Optional[float]:
        """Of requests still open at ``open_at_age``, the share marked closed by ``by_age``. ``None`` beyond the grid or when none are left open."""
        if by_age > self.last_age + 1e-9 or by_age < open_at_age:
            return None
        start, end = self.at(open_at_age), self.at(by_age)
        if start["open"] <= 1e-9:
            return None
        return float(min(1.0, max(0.0, (end["closed"] - start["closed"]) / start["open"])))


class OpenRequestMethod(Protocol):
    """What a remaining-time method has to provide. The stand-in below is one. The validated method will be another."""

    id: str                 # a name that changes whenever the numbers could
    validated: bool         # True only once the method has passed its own evaluation on requests it was not chosen on
    label: str              # one sentence a resident can read under "about this estimate"

    def curves(self, service: str, opened_at: pd.Timestamp) -> Optional[OpenCurves]:
        """What requests like this one did, by age: the curves the chance of closing is read from. ``None`` when there are none."""

    def service_curves(self, service: str) -> Optional[OpenCurves]:
        """The issue type's own curves, whatever the time of filing: how unusual a wait is is read from these."""

    def earlier_requests(self, service: str, age_days: float) -> Optional[float]:
        """How many requests of the issue type were filed at least ``age_days`` before the data ends, or ``None`` if not known."""

    def days_on_record(self, service: str, at: pd.Timestamp) -> Optional[float]:
        """Days from the issue type's twentieth request in the City's current system to ``at``, or ``None`` if not known."""

    # Optional: ``withheld``. A method that watches how its estimates have turned out sets it to True while they run
    # too high (the contract's section 8), and the page then gives the primary answer only. Left out, it is taken as False.


class CountingGivenOpen:
    """THE STAND-IN: the bundle's counting curves by issue type and time of filing, read at the request's age.

    Not validated, known to say about a fifth too much (see the top of this
    file), and not to be shown to residents as a real estimate.
    """

    id = "standin-counting-given-open-v0"
    validated = False
    label = "This is counted from past requests of the same type and time of filing, by a stand-in method that has not been validated yet."

    def __init__(self, counting_model: Any, evidence: Optional[Dict[str, Dict[str, Any]]] = None):
        self.counting = counting_model
        self.evidence = evidence or {}

    @classmethod
    def from_predictor(cls, predictor: Any) -> Optional["CountingGivenOpen"]:
        counting = getattr(getattr(predictor, "model", None), "counting", None)
        if counting is None or not hasattr(counting, "predict_hazards"):
            return None
        return cls(counting, getattr(predictor.bundle, "evidence", None))

    def curves(self, service: str, opened_at: pd.Timestamp) -> Optional[OpenCurves]:
        features = calendar_features(pd.Series([pd.Timestamp(opened_at)]))
        features.insert(0, "service", service)
        hazard_closed, hazard_left = self.counting.predict_hazards(features)
        return OpenCurves.from_hazards(hazard_closed[0], hazard_left[0])

    def service_curves(self, service: str) -> Optional[OpenCurves]:
        whole = getattr(self.counting, "service_curve", self.counting)          # the layer above the split by time of filing
        hazard_closed, hazard_left = whole.predict_hazards(pd.DataFrame({"service": [service]}))
        return OpenCurves.from_hazards(hazard_closed[0], hazard_left[0])

    def earlier_requests(self, service: str, age_days: float) -> Optional[float]:
        """An estimate, not a count: every request of the type on record, less those of the last ``age_days`` at the recent daily rate."""
        facts = self.evidence.get(service) or {}
        if facts.get("cases_on_record") is None:
            return None
        recent_per_day = float(facts.get("opened_last_28_days") or 0.0) / 28.0
        return max(0.0, float(facts["cases_on_record"]) - recent_per_day * float(age_days))

    def days_on_record(self, service: str, at: pd.Timestamp) -> Optional[float]:
        """An estimate: since the type's first request on record. The contract counts from the twentieth, which the bundle does not carry."""
        since = (self.evidence.get(service) or {}).get("on_record_since")
        return None if not since else max(0.0, (pd.Timestamp(at) - pd.to_datetime(since, format="%d %b %Y")).total_seconds() / 86400.0)


def open_request(method: Optional[OpenRequestMethod], service: str, opened_at: pd.Timestamp, known_open_at: pd.Timestamp, *, status_line: str,
                 asked_at: Optional[pd.Timestamp] = None, record_lines: Sequence[str] = (), reopened: bool = False, new_answer_for=None) -> Dict[str, Any]:
    """The answer for one open request: the numbers from whichever method is in use, the rules and words from the contract.

    ``known_open_at`` is the moment the request is known to be open at, and
    every number is read at the age it had then: the moment of asking when
    the resident says it is open, and the time of the City's file when the
    file says so. ``asked_at`` is the moment of asking, if that is another.

    ``record_lines`` are sentences about the record itself for "More
    details". ``new_answer_for`` is a function from an issue type to the
    product's answer for a new request of that type. Only a request reported
    within the hour before the question gets that answer, so it is called
    only then: building it may compute a whole table of forecasts. A request
    that was minutes old when the file was written, and is older now, is
    read at one hour, the youngest age that was checked.
    """
    if method is None:
        return display.no_estimate_answer("not_switched_on", status_line=status_line)        # this part of the product is off: no rule was reached
    age = max(0.0, elapsed_days(opened_at, known_open_at))
    just_filed = elapsed_days(opened_at, asked_at if asked_at is not None else known_open_at) < open_contract.JUST_FILED_DAYS
    if not just_filed:
        age = max(age, open_contract.JUST_FILED_DAYS)
    leave_out = open_contract.left_out(service, pd.Timestamp(opened_at).date(), pd.Timestamp(known_open_at).date())
    curves, whole = method.curves(service, opened_at), method.service_curves(service)
    if curves is None or whole is None:
        return open_contract.tag(display.no_estimate_answer("too_few", status_line=status_line), 3, open_contract.ISSUE_TYPE)
    at_age = whole.at(age)
    earlier = method.earlier_requests(service, age)
    stayed_open = None if earlier is None else float(earlier) * float(at_age["open"])
    week = curves.chance_closed_between(age, age + open_contract.WEEK_DAYS)
    answer = open_contract.answer(
        age_days=min(age, open_contract.JUST_FILED_DAYS / 2.0) if just_filed else age, status_line=status_line, open_share=float(at_age["open"]),
        closed_share=float(at_age["closed"]), stayed_open=stayed_open, days_on_record=method.days_on_record(service, known_open_at), week_chance=week,
        record_lines=record_lines, leave_out=leave_out, reopened=reopened, withheld=bool(getattr(method, "withheld", False)),
        new_request_answer=new_answer_for(service) if just_filed and new_answer_for is not None else None,
        method={"id": method.id, "validated": method.validated, "label": method.label})
    # The numbers behind the answer, for whoever reads the API. What the contract does not let the page say is not given here
    # either: a figure left in the answer would still be read by someone.
    screen = answer["contract"]["screen"]
    compared = screen in (open_contract.WEEKLY, open_contract.PRIMARY_ONLY, open_contract.UNUSUAL_WAIT)
    answer["numbers"] = {"age_days": round(age, 3), "open_share_at_this_age": round(float(at_age["open"]), 3) if compared else None,
                         "closed_share_at_this_age": round(float(at_age["closed"]), 3) if compared else None,
                         "earlier_requests_that_waited_this_long": None if not compared or stayed_open is None or stayed_open < 11 else int(round(stayed_open, -1)),
                         "chance_within_a_week": round(float(week), 3) if screen == open_contract.WEEKLY else None}
    return answer
