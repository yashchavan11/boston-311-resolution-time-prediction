"""How much longer, for a request that is already open.

A resident whose request has been open for five days asks a different
question from one who is about to report. The forecast for a new request is
the wrong answer for them: the quick requests are already closed, so the
ones still open are a slower kind. On development requests still open after
five days, 13% were closed within seven more days, where a new request is
told about 50% (docs/product/request_signals.md, section 21, on the branch
research/request-signals).

The right quantity is conditional: of requests like this one that were
still open at the same age, what share was closed within d more days?
From a closing curve that is

    (closed by age + d  -  closed by age) / (still open at age)

where "still open" leaves out both the closed and the handed-off.

THE METHOD IN THIS FILE IS A STAND-IN
-------------------------------------
``CountingGivenOpen`` reads that ratio off the counting curves the bundle
already carries (issue type and time of filing, recounted from every City
file). It is the plainest version of what the research recommends, without
the two refinements that research found necessary: a split by weekday of
filing and a rescaling to what the last eight weeks showed. Unrescaled, the
ratio is known to say too much: on development requests it averaged 19.6%
for the next seven days where 16.9% were closed, and it was still a little
high at every age after rescaling. It is here so that the product's
interface, contract and tests can be built and reviewed. It is marked
``validated: False`` in every answer, and it is switched off unless a
deployment asks for it (``B311_OPEN_REQUESTS=standin``).

The method that will replace it is owned by the remaining-time work. It
has to provide what ``OpenRequestMethod`` describes and nothing else here
needs to change: the answer builder (``open_request``) and the wording
(``b311.serving.display``) take any method.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol, Sequence

import numpy as np
import pandas as pd

from b311.clock import BOSTON_TZ
from b311.features import calendar_features
from b311.serving import display
from b311.target import BIN_EDGES_DAYS

REMAINING_HORIZONS = (1, 3, 7, 30)     # further days for which a chance is given
MIN_AGE_DAYS = 1.0 / 24.0              # younger than this, a request is treated as new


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

    def chance_closed_between(self, known_open_age: float, by_age: float) -> Optional[float]:
        """Of requests still open at ``known_open_age``, the share marked closed by ``by_age``. ``None`` beyond the grid or when none are left open."""
        if by_age > self.last_age + 1e-9 or by_age < known_open_age:
            return None
        start, end = self.at(known_open_age), self.at(by_age)
        if start["open"] <= 1e-9:
            return None
        return float(min(1.0, max(0.0, (end["closed"] - start["closed"]) / start["open"])))

    def median_more(self, known_open_age: float, from_age: float, window_days: float) -> Optional[float]:
        """Further days after ``from_age`` by which half of those still open at ``known_open_age`` are marked closed.

        ``None`` when that does not happen within ``window_days`` or within
        the grid. Zero when half are already expected to be closed by
        ``from_age`` itself (the request was last seen open some time ago).
        """
        limit = min(float(window_days), self.last_age - from_age)
        if limit < 0.0:
            return None
        at_start = self.chance_closed_between(known_open_age, from_age)
        if at_start is None:
            return None
        if at_start >= 0.5:
            return 0.0
        at_limit = self.chance_closed_between(known_open_age, from_age + limit)
        if at_limit is None or at_limit < 0.5:
            return None
        low, high = 0.0, limit
        for _ in range(40):                                  # halving 40 times: far finer than any wording needs
            middle = (low + high) / 2.0
            if (self.chance_closed_between(known_open_age, from_age + middle) or 0.0) >= 0.5:
                high = middle
            else:
                low = middle
        return float(high)


class OpenRequestMethod(Protocol):
    """What a remaining-time method has to provide. The stand-in below is one. The validated method will be another."""

    id: str                 # a name that changes whenever the numbers could
    validated: bool         # True only once the method has passed its own evaluation on requests it was not chosen on
    label: str              # one sentence a resident can read under "about this estimate"
    max_age_days: float     # beyond this age the method gives no further time
    window_days: int        # how far ahead a "half are closed within" figure may reach

    def curves(self, service: str, opened_at: pd.Timestamp) -> Optional[OpenCurves]:
        """What requests like this one did, by age. ``None`` when the method has nothing for this issue type."""


class CountingGivenOpen:
    """THE STAND-IN: the bundle's counting curves by issue type and time of filing, read at the request's age.

    Not validated, known to say too much (see the top of this file), and not
    to be shown to residents as a real estimate.
    """

    id = "standin-counting-given-open-v0"
    validated = False
    label = ("Preview method, not yet validated: among earlier requests of the same type and time of filing that were still open at the same age, "
             "the share the City went on to mark closed.")
    max_age_days = 30.0      # the ages the development study looked at
    window_days = 30

    def __init__(self, counting_model: Any):
        self.counting = counting_model

    @classmethod
    def from_predictor(cls, predictor: Any) -> Optional["CountingGivenOpen"]:
        counting = getattr(getattr(predictor, "model", None), "counting", None)
        return cls(counting) if counting is not None and hasattr(counting, "predict_hazards") else None

    def curves(self, service: str, opened_at: pd.Timestamp) -> Optional[OpenCurves]:
        features = calendar_features(pd.Series([pd.Timestamp(opened_at)]))
        features.insert(0, "service", service)
        hazard_closed, hazard_left = self.counting.predict_hazards(features)
        return OpenCurves.from_hazards(hazard_closed[0], hazard_left[0])

    def facts(self) -> Dict[str, Any]:
        return {"id": self.id, "validated": self.validated, "label": self.label}


def open_request(method: Optional[OpenRequestMethod], service: str, opened_at: pd.Timestamp, now: pd.Timestamp, *,
                 known_open_at: Optional[pd.Timestamp] = None, updated_text: Optional[str] = None,
                 typical_new_days: Optional[float] = None, opening: Optional[str] = None) -> Dict[str, Any]:
    """The answer for one open request, from whichever method is in use.

    ``known_open_at`` is the last moment the request is known to have been
    open. For a request read from the City's records that is the time the
    records were written. Left out, the resident is telling us it is open
    now. Everything is conditioned on that moment and counted from ``now``,
    so "about 4 more days" means four days from when the resident asks.
    ``opening`` replaces the sentence that says how long the request has
    been open, for a request whose hour of reporting is not known.
    """
    if method is None:
        return display.no_estimate_answer("not_switched_on")
    age_now = max(0.0, elapsed_days(opened_at, now))
    known = now if known_open_at is None else min(pd.Timestamp(known_open_at), now)
    age_known = min(age_now, max(0.0, elapsed_days(opened_at, known)))
    curves = method.curves(service, opened_at)
    if curves is None:
        return display.no_estimate_answer("too_few")
    covered = age_known <= float(method.max_age_days) and age_now + float(method.window_days) <= curves.last_age
    chances: Dict[int, float] = {}
    median = None
    closed_since = None
    if covered:
        for days in REMAINING_HORIZONS:
            if days <= method.window_days:
                chance = curves.chance_closed_between(age_known, age_now + days)
                if chance is not None:
                    chances[int(days)] = round(chance, 3)
        median = curves.median_more(age_known, age_now, float(method.window_days))
        if known_open_at is not None:
            closed_since = curves.chance_closed_between(age_known, age_now)
    answer = display.open_request_answer(
        age_days=age_now, open_share=float(curves.at(age_now)["open"]), median_more_days=median,
        chance_within_more=chances, window_days=int(method.window_days), covered=covered,
        method={"id": method.id, "validated": method.validated, "label": method.label}, typical_new_days=typical_new_days,
        closed_since_update=closed_since, updated_text=updated_text, opening=opening)
    answer["numbers"] = {"age_days": round(age_now, 3), "known_open_age_days": round(age_known, 3), "open_share_at_this_age": round(float(curves.at(age_now)["open"]), 3),
                         "median_more_days": None if median is None else round(median, 2), "chance_within_more_days": chances, "covered": bool(covered)}
    return answer
