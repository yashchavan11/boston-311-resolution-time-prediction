"""What happens next, for a request that is already open: from the method's numbers to the contract's answer.

A resident whose request has been open for five days asks a different
question from one who is about to report. The forecast for a new request is
the wrong answer for them: the quick requests are already closed, so the
ones still open are a slower kind. On development requests still open after
five days, 13% were closed within seven more days, where a new request is
told about 50%.

Three things are kept apart on purpose:

``b311.open_method``            counts, once a day, what earlier requests did after they had been open just as long, and reads
                                the numbers for one request. Written and checked by the remaining-time research, copied unchanged
``b311.open_screens``           which screen a request gets and every sentence on it. From the same research, copied unchanged
``b311.serving.open_contract``  what stands around those words in the product

This file joins them for one request, and decides one thing itself: the
moment a request's age is counted to.

The numbers are part of the bundle (``open_requests.json``). They hold
curves for small groups of requests, so nothing here hands on a figure from
which a small group could be told.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Protocol, Sequence

import pandas as pd

from b311.clock import BOSTON_TZ
from b311.open_method import Reading
from b311.serving import display, open_contract

SMALLEST_GROUP = 11            # no share is given from which a count of 1 to 10 requests could be worked out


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


class OpenRequestMethod(Protocol):
    """What this file asks of a remaining-time method. ``b311.open_method.OpenMethod`` is the one there is."""

    id: str                 # a name that changes whenever the numbers could
    validated: bool         # True only once the method has passed its own evaluation on requests it was not chosen on
    label: str              # one sentence that says how the numbers were made

    def has(self, service: str) -> bool:
        """Whether there are numbers for this issue type."""

    def read(self, service: str, filed_at: Any, known_open_at: Any) -> Reading:
        """Everything the rules and the words need for one request."""


def public_numbers(one: Reading, screen: str) -> Dict[str, Any]:
    """The numbers behind an answer, for whoever reads the API.

    What the contract does not let the page say is not given here either: a
    figure left in the answer would still be read by someone. And no figure
    is given from which a group of 1 to 10 requests could be worked out.
    """
    compared = screen in (open_contract.WEEKLY, open_contract.PRIMARY_ONLY, open_contract.UNUSUAL_WAIT)
    ended = one.stayed_open / one.still_open - one.stayed_open if one.still_open > 0.0 else 0.0
    large_enough = compared and one.stayed_open >= SMALLEST_GROUP and ended >= SMALLEST_GROUP
    return {"age_days": round(one.age, 3), "open_share_at_this_age": round(one.still_open, 2) if large_enough else None,
            "closed_share_at_this_age": round(one.closed_by_now, 2) if large_enough else None,
            "earlier_requests_that_waited_this_long": int(round(one.stayed_open, -1)) if compared and one.stayed_open >= SMALLEST_GROUP else None,
            "chance_within_a_week": round(float(one.week), 3) if screen == open_contract.WEEKLY and one.week is not None else None}


def open_request(method: Optional[OpenRequestMethod], service: str, opened_at: pd.Timestamp, known_open_at: pd.Timestamp, *, status_line: str,
                 asked_at: Optional[pd.Timestamp] = None, record_lines: Sequence[str] = (), reopened: bool = False, new_answer_for=None) -> Dict[str, Any]:
    """The answer for one open request.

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
    if not method.has(service):
        return open_contract.tag(display.no_estimate_answer("too_few", status_line=status_line), 3, open_contract.ISSUE_TYPE)
    about = {"id": method.id, "validated": method.validated, "label": method.label}
    if reopened:
        return open_contract.reopened(status_line=status_line, method=about, record_lines=record_lines)
    opened, known = pd.Timestamp(opened_at), max(pd.Timestamp(known_open_at), pd.Timestamp(opened_at))
    just_filed = elapsed_days(opened, asked_at if asked_at is not None else known) < open_contract.JUST_FILED_DAYS
    if not just_filed and elapsed_days(opened, known) < open_contract.JUST_FILED_DAYS:
        known = opened + pd.Timedelta(hours=1)
    one = method.read(service, opened.to_pydatetime(), known.to_pydatetime())
    answer = open_contract.answer(
        one, status_line=status_line, record_lines=record_lines, leave_out=open_contract.left_out(service, opened.date(), known.date()),
        withheld=bool(getattr(method, "withheld", False)), new_request_answer=new_answer_for(service) if just_filed and new_answer_for is not None else None,
        method=about)
    answer["numbers"] = public_numbers(one, answer["contract"]["screen"])
    return answer
