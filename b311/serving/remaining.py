"""How much longer, for a request that is already open: the arithmetic, and a stand-in method.

A resident whose request has been open for five days asks a different
question from one who is about to report. The forecast for a new request is
the wrong answer for them: the quick requests are already closed, so the
ones still open are a slower kind. On development requests still open after
five days, 13% were closed within seven more days, where a new request is
told about 50%.

The right quantity is conditional: of requests like this one that were
still open at the same age, what share was closed within d more days?
From a closing curve that is

    (closed by age + d  -  closed by age) / (still open at age)

where "still open" leaves out both the closed and the handed-off.

Three things are kept apart on purpose:

``OpenCurves``              the arithmetic above, on any pair of curves;
``b311.serving.open_contract``  when an estimate may be shown and in which words
                            (the research's contract, version 0.2);
``OpenRequestMethod``       where the curves come from.

THE METHOD IN THIS FILE IS A STAND-IN
-------------------------------------
``CountingGivenOpen`` reads the ratio off the counting curves the bundle
already carries (issue type and time of filing, recounted from every City
file). The contract's own method differs in three ways this bundle cannot
supply yet: its curves are split by weekday of filing, recent weeks count
more, and the result is multiplied by a ratio counted on the last eight
weeks (0.79 to 0.81 on the build of 22 November 2026: unrescaled, the
counting forecast says about a fifth too much). The number of earlier
requests that waited as long, which rule 6 of the contract needs, is
estimated here from two totals the bundle carries and is not a count.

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

    def median_more(self, age: float, window_days: float) -> Optional[float]:
        """Further days after ``age`` by which half of the requests still open at ``age`` are marked closed.

        ``None`` when that does not happen within ``window_days`` or within the grid.
        """
        limit = min(float(window_days), self.last_age - age)
        if limit <= 0.0:
            return None
        at_limit = self.chance_closed_between(age, age + limit)
        if at_limit is None or at_limit < 0.5:
            return None
        low, high = 0.0, limit
        for _ in range(40):                                  # halving 40 times: far finer than any wording needs
            middle = (low + high) / 2.0
            if (self.chance_closed_between(age, age + middle) or 0.0) >= 0.5:
                high = middle
            else:
                low = middle
        return float(high)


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

    # Optional: ``line_two_paused``. A method that watches how its chances have turned out sets it to True while they
    # run too high (the contract's section 8), and the page then gives line 1 only. Left out, it is taken as False.


class CountingGivenOpen:
    """THE STAND-IN: the bundle's counting curves by issue type and time of filing, read at the request's age.

    Not validated, known to say about a fifth too much (see the top of this
    file), and not to be shown to residents as a real estimate.
    """

    id = "standin-counting-given-open-v0"
    validated = False
    label = ("A stand-in, not validated: among earlier requests of the same type and time of filing that were still open at the same age, "
             "the share the City went on to mark closed.")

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

    def facts(self) -> Dict[str, Any]:
        return {"id": self.id, "validated": self.validated, "label": self.label}


def open_request(method: Optional[OpenRequestMethod], service: str, opened_at: pd.Timestamp, now: pd.Timestamp, *,
                 opening: Optional[str] = None, new_request_answer: Optional[Dict[str, Any]] = None,
                 main_line: str = open_contract.COMPARISON) -> Dict[str, Any]:
    """The answer for one open request: the numbers from whichever method is in use, the rules and words from the contract.

    The request is taken as open at the moment of asking. For a request read
    from the City's file that is the file's word, up to a day old, and the
    page shows when the file was written. ``opening`` replaces the sentence
    that says how long the request has been open, for a request whose hour
    of reporting is not known. ``new_request_answer`` is the product's
    answer for a new request of the type, which the contract's rule 4 uses
    for a request less than an hour old. ``main_line`` is the owner's choice
    between the two recommended lines and a number of days.
    """
    if method is None:
        return display.no_estimate_answer("not_switched_on")          # this part of the product is off: no rule of the contract was reached
    age = max(0.0, elapsed_days(opened_at, now))
    leave_out = open_contract.left_out(service, pd.Timestamp(opened_at).date(), pd.Timestamp(now).date())
    curves, whole = method.curves(service, opened_at), method.service_curves(service)
    if curves is None or whole is None:
        return open_contract.tag(display.no_estimate_answer("too_few"), 3)
    at_age = whole.at(age)
    earlier = method.earlier_requests(service, age)
    stayed_open = None if earlier is None else float(earlier) * float(at_age["open"])
    window = float(open_contract.WINDOW_DAYS)
    in_range = age <= open_contract.MAX_AGE_DAYS and age + window <= curves.last_age
    chances: Dict[int, float] = {}
    median = still_open = None
    if in_range:
        for days in sorted({*open_contract.CHANCE_DAYS, open_contract.WEEK_DAYS, open_contract.WINDOW_DAYS}):
            chance = curves.chance_closed_between(age, age + days)
            if chance is not None:
                chances[int(days)] = round(chance, 3)
        median = curves.median_more(age, window)
        open_now, open_later = float(curves.at(age)["open"]), float(curves.at(age + window)["open"])
        still_open = open_later / open_now if open_now > 1e-9 else None
    answer = open_contract.answer(
        age_days=age, opening=opening or f"Open for {display.elapsed_phrase(age)}.", open_share=float(at_age["open"]), closed_share=float(at_age["closed"]),
        stayed_open=stayed_open, median_more_days=median, chances=chances, still_open_in_a_month=still_open, main_line=main_line,
        line_two_paused=bool(getattr(method, "line_two_paused", False)), leave_out=leave_out,
        method={"id": method.id, "validated": method.validated, "label": method.label}, new_request_answer=new_request_answer)
    lines = str(answer["contract"].get("line") or "")
    # The numbers behind the answer, for whoever reads the API. What the contract does not let the page say is not given here
    # either: a figure left in the answer would still be read by someone.
    compared = leave_out != open_contract.NO_COMPARISON             # where the wait may not be compared, the share behind a comparison is not given
    answer["numbers"] = {"age_days": round(age, 3), "open_share_at_this_age": round(float(at_age["open"]), 3) if compared else None,
                         "earlier_requests_that_waited_this_long": None if not compared or stayed_open is None or stayed_open < 11 else int(round(stayed_open, -1)),
                         "median_more_days": round(median, 2) if lines.startswith("days") and median is not None else None,
                         "chance_within_more_days": chances if answer["contract"]["rule"] == 8 and "2" in lines else {}}
    return answer
