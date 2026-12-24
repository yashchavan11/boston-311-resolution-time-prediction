"""What a resident whose request is already open is shown: the rules and the words of the contract, in code.

``docs/product/open_request_contract.md`` is the contract. This file is the
same thing as code, and it is the only place in the research where these
sentences are written. ``open_wording.py`` scores the sentences by calling
the functions here, so what was scored is what is shown.

It needs nothing but Python, so that a product can copy it as it is.

    edges, closed, handed_off     one curve: ages in days, and the share of requests closed, and handed to another
                                  queue, by each of them (``open_method.py`` counts them from the City's file)
    age                           days since filing, at the moment the request is known to be open: now, when the
                                  resident says so, and the time of the City's file, when the file says so
"""

from __future__ import annotations

import math
from bisect import bisect_right
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

VERSION = "0.4.2"

# ---- thresholds (section 4 of the contract) -------------------------------------------------------------------------
NEW_UNDER_DAYS = 1.0 / 24.0          # filed less than an hour ago: this is a new request
CHECKED_TO_DAYS = 30.0               # nothing was checked on longer waits
UNUSUAL_AT_MOST = 0.2                # at most one in five of the issue type still open: an unusually long wait
MIN_STAYED_OPEN = 100.0              # earlier requests of the issue type that had stayed open this long
MIN_DAYS_ON_RECORD = 42.0            # an issue type newer than this in the City's current system: at 30 days open the question
#                                      is about day 37, which nobody has seen yet for such a type
USUAL_ABOVE = 0.5                    # more than half of the issue type still open: a usual wait
WEEK = 7.0

# ---- the words of a chance (section 5) --------------------------------------------------------------------------------
VERY_FEW_UNDER = 0.05
NEARLY_ALL_FROM = 0.95               # only for "closed by now", never for an estimate
# The highest "N in 10" an estimate is worded with, by how long the request has been open. Higher ones did not hold when checked.
HIGHEST_TENTH = ((1.0, 9), (3.0, 6), (float("inf"), 3))      # (up to this age, highest N): under a day, 1 to 3 days, more than 3 days

# ---- screens ------------------------------------------------------------------------------------------------------------
CLOSED, OUT_OF_DATE, NO_ESTIMATE_FOR_TYPE = "closed", "data out of date", "no estimate for this issue type"
JUST_FILED, PRIMARY_ONLY, UNUSUAL, ESTIMATE = "just filed", "primary answer only", "unusually long wait", "primary answer and weekly estimate"
REOPENED = "closed and opened again"

USUAL_WAIT = "This is a usual wait for this kind of request."
LONGER = "This is taking longer than usual."
MUCH_LONGER = "This has been open much longer than usual."
UNUSUAL_WHY = "Our estimates for waits this long have not been reliable, so we do not show one."
OPENED_AGAIN = "The City closed this request and later opened it again."
OPENED_AGAIN_WHY = "Our comparisons count from the day a request was first filed, so they do not fit a request that was closed in between."
STALE_DATA = "Our copy of the City's records is out of date, so we cannot estimate this request right now."
CLOSED_MEANS = "Closed means the City has ended the case. It does not always mean the work was done."
NOT_A_PROMISE = "This is counted from past requests of the same kind. It is not a promise by the City."
WHY_NO_ESTIMATE = {5: "We have not checked our estimates for requests open more than 30 days.",
                   7: "Too few similar requests have waited this long to estimate from.",
                   8: "This kind of request is new in the City's current system, so we cannot estimate it yet."}
NEXT_ACTION = "Track your request with Boston 311"


class Choice(NamedTuple):
    rule: int              # the rule of section 4 that decided. The numbers are names: rule 10 is tried after rule 3
    screen: str


def shares_at(edges: Sequence[float], closed: Sequence[float], handed_off: Sequence[float], age: float) -> Tuple[float, float]:
    """The share closed and the share still open ``age`` days after filing.

    Between two points of the curve the chance of ending per day is taken as constant: the open share falls
    geometrically, and closings arrive in proportion to that fall. At a point this returns the curve. Before the
    first point the same rule starts from "all open", and after the last the curve is held.
    """
    if age <= 0.0:
        return 0.0, 1.0
    if age >= edges[-1]:
        return float(closed[-1]), min(max(1.0 - closed[-1] - handed_off[-1], 0.0), 1.0)
    k = bisect_right(edges, age)                                     # the first point after ``age``
    left = edges[k - 1] if k else 0.0
    c0, s0 = (float(closed[k - 1]), 1.0 - closed[k - 1] - handed_off[k - 1]) if k else (0.0, 1.0)
    c1, s1 = float(closed[k]), 1.0 - closed[k] - handed_off[k]
    share = (age - left) / (edges[k] - left)
    if share <= 0.0:
        return c0, min(max(s0, 0.0), 1.0)
    before, after = min(max(s0, 1e-12), 1.0), min(max(s1, 1e-12), 1.0)
    now = before * (after / before) ** share
    fall = before - after
    part = (before - now) / fall if fall > 1e-12 else share
    return c0 + (c1 - c0) * part, min(max(now, 0.0), 1.0)


def chance_closed_within(edges: Sequence[float], closed: Sequence[float], handed_off: Sequence[float], age: float, days: float) -> Optional[float]:
    """Of requests still open at ``age``, the share closed within ``days`` more days. None if the curve leaves nothing open at that age."""
    closed_now, open_now = shares_at(edges, closed, handed_off, age)
    if open_now < 1e-6:
        return None
    closed_then, _ = shares_at(edges, closed, handed_off, age + days)
    return min(max((closed_then - closed_now) / open_now, 0.0), 1.0)


def choose(age: float, still_open: float, stayed_open: float, days_on_record: float, *, closed: bool = False, out_of_date: bool = False,
           type_has_estimate: bool = True, reopened: bool = False) -> Choice:
    """Which screen a request gets: the rules of section 4, in order. The first that applies decides.

    ``still_open`` is the share of the issue type still open at this age, and ``stayed_open`` the number of earlier
    requests of the issue type that had stayed open this long. ``days_on_record`` is how long the issue type has been in
    the City's current system: the days since its twentieth request, so that a stray early one does not count.
    """
    if closed:
        return Choice(1, CLOSED)
    if out_of_date:
        return Choice(2, OUT_OF_DATE)
    if not type_has_estimate:
        return Choice(3, NO_ESTIMATE_FOR_TYPE)
    if reopened:
        return Choice(10, REOPENED)
    if age < NEW_UNDER_DAYS:
        return Choice(4, JUST_FILED)
    if age > CHECKED_TO_DAYS and still_open > UNUSUAL_AT_MOST:       # an unusually long wait is explained as one, however long it is
        return Choice(5, PRIMARY_ONLY)
    if still_open <= UNUSUAL_AT_MOST:
        return Choice(6, UNUSUAL)
    if stayed_open < MIN_STAYED_OPEN:
        return Choice(7, PRIMARY_ONLY)
    if days_on_record < MIN_DAYS_ON_RECORD:
        return Choice(8, PRIMARY_ONLY)
    return Choice(9, ESTIMATE)


def primary_answer(still_open: float) -> str:
    """How this wait compares, from the share of the issue type still open at this age."""
    if still_open > USUAL_ABOVE:
        return USUAL_WAIT
    return LONGER if still_open > UNUSUAL_AT_MOST else MUCH_LONGER


def tenths(chance: float) -> int:
    """The nearest tenth, a half rounded up, and never less than 1."""
    return max(1, int(math.floor(chance * 10.0 + 0.5)))


def highest_tenth(age: float) -> int:
    """The highest "N in 10" an estimate may be worded with at this age."""
    return 9 if age < HIGHEST_TENTH[0][0] else next(top for up_to, top in HIGHEST_TENTH[1:] if age <= up_to)


def _how_many(chance: float, age: float) -> str:
    return "Very few" if chance < VERY_FEW_UNDER else f"About {min(tenths(chance), highest_tenth(age))} in 10"


def weekly_sentence(chance: float, age: float) -> str:
    """The weekly estimate. It says what happened to earlier requests, not what will happen to this one."""
    return f"{_how_many(chance, age)} similar requests that were still open this long were closed within the next week."


def closed_by_now_sentence(share: float) -> str:
    """The share of the issue type closed by this age. Only ever behind "More details"."""
    if share < VERY_FEW_UNDER:
        return "Very few requests of this kind are closed by now."
    if share >= NEARLY_ALL_FROM:
        return "Nearly all requests of this kind are closed by now."
    return f"About {tenths(share)} in 10 requests of this kind are closed by now."


def status_line(age: float, as_of: Optional[str] = None) -> str:
    """How long the request has been open. ``as_of`` is the date of the City's file, given when that file is not today's."""
    if as_of:
        return f"Open as of {as_of}"
    days = int(math.floor(age + 1e-9))
    return "Open for less than a day" if days < 1 else f"Open for {days} day" + ("" if days == 1 else "s")


def screen(age: float, still_open: float, stayed_open: float, days_on_record: float, closed_by_now: float, week: Optional[float], *,
           closed: bool = False, closed_on: Optional[str] = None, out_of_date: bool = False, type_has_estimate: bool = True,
           reopened: bool = False, may_compare: bool = True, estimate_paused: bool = False, as_of: Optional[str] = None) -> Dict[str, Any]:
    """Everything one screen says, for one request that is known to be open (or closed) at ``age``.

    ``week`` is the chance of being closed within 7 more days, already multiplied by the recent ratio. ``may_compare`` is
    False where even the comparison would mislead (Illegal Graffiti during the City's winter pause). ``estimate_paused``
    withholds the weekly estimate while the forecasts are known to run too high (section 9). ``reopened`` is for a request
    that the City had closed and that is open again: its wait is not one wait, so it is neither compared nor estimated.
    """
    choice = choose(age, still_open, stayed_open, days_on_record, closed=closed, out_of_date=out_of_date, type_has_estimate=type_has_estimate, reopened=reopened)
    out: Dict[str, Any] = {"version": VERSION, "rule": choice.rule, "screen": choice.screen, "status": status_line(age, as_of), "primary": None,
                           "weekly": None, "explanation": None, "details": [], "next_action": NEXT_ACTION}
    if choice.screen == CLOSED:
        out.update({"status": None, "primary": "The City's records show this request as closed" + (f" on {closed_on}." if closed_on else "."),
                    "explanation": CLOSED_MEANS})
        return out
    if choice.screen == OUT_OF_DATE:
        out["primary"] = STALE_DATA
        return out
    if choice.screen == REOPENED:
        out.update({"status": f"Open as of {as_of}" if as_of else "Open again", "primary": OPENED_AGAIN, "explanation": OPENED_AGAIN_WHY, "details": [CLOSED_MEANS]})
        return out
    if choice.screen in (NO_ESTIMATE_FOR_TYPE, JUST_FILED):
        return out                                                   # the product's own message, or its answer for a new request
    details: List[str] = []
    if may_compare:
        out["primary"] = primary_answer(still_open)
        details.append(closed_by_now_sentence(closed_by_now))
    if choice.screen == UNUSUAL and may_compare:
        out["explanation"] = UNUSUAL_WHY
    elif choice.screen == PRIMARY_ONLY:
        details.append(WHY_NO_ESTIMATE[choice.rule])
    elif choice.screen == ESTIMATE and may_compare and not estimate_paused and week is not None:
        out["weekly"] = weekly_sentence(week, age)
        details.append(NOT_A_PROMISE)
    details.append(CLOSED_MEANS)
    out["details"] = details
    return out
