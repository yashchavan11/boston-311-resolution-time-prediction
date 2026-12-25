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

from datetime import date
from typing import Any, Dict, Optional, Protocol, Sequence

import pandas as pd

from b311.clock import BOSTON_TZ
from b311.open_method import EDGES, OpenMethod, Reading
from b311.serving import display, open_contract


def checked_method(bundle) -> Optional[OpenMethod]:
    """Check bundle-specific invariants without changing the scored implementation."""
    data = bundle.open_requests
    if data is None:
        return None
    if data["counted_to"] != bundle.data_cutoff.strftime("%Y-%m-%d %H:%M") or data["edges_days"] != EDGES:
        raise ValueError("Mismatched open-request time or grid")
    expected = {"less_than_a_day", "a_day_or_more"}
    if set(data["ratio"]) != expected or set(data["ratio_seen"]) != expected:
        raise ValueError("Both age bands are required")
    if any(type(n) is not int or n < 0 for n in data["ratio_seen"].values()):
        raise ValueError("Invalid ratio history")
    if any(type(r) not in (int, float) for r in data["ratio"].values()):
        raise ValueError("Invalid ratio")
    allowed = {entry["name"] for entry in bundle.options["services"]
               if entry["status"] == "supported" and entry["name"] != "Illegal Graffiti"}
    if not data["types"] or not set(data["types"]).issubset(allowed):
        raise ValueError("Unavailable issue type")
    curves = [data["all_types"]]
    for entry in data["types"].values():
        if not isinstance(entry["weekday"], list) or len(entry["weekday"]) != 7:
            raise ValueError("Missing weekday curve")
        curves.extend([entry["curve"], *entry["weekday"]])
        counts = entry["filed_at_least_days_ago"]
        if (not isinstance(counts, list) or len(counts) != 32 or any(type(n) is not int or n < 0 for n in counts)
                or counts != sorted(counts, reverse=True)):
            raise ValueError("Invalid filing history")
        if date.fromisoformat(entry["on_record_since"]) > bundle.data_cutoff.date():
            raise ValueError("Invalid issue type history")
    for curve in curves:
        for field in ("closed", "handed_off"):
            if not isinstance(curve[field], list) or any(type(n) not in (int, float) for n in curve[field]):
                raise ValueError("Invalid probability value")
    return OpenMethod(data)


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
    only then. An old snapshot that observed less than an hour of waiting
    cannot establish that the request was still open at the first checked age.
    """
    if method is None:
        return display.no_estimate_answer("not_switched_on", status_line=status_line)        # this part of the product is off: no rule was reached
    if not method.has(service):
        return open_contract.tag(display.no_estimate_answer("too_few", status_line=status_line), 3, open_contract.ISSUE_TYPE)
    about = {"id": method.id, "validated": method.validated, "label": method.label}
    if reopened:
        return open_contract.reopened(status_line=status_line, method=about, record_lines=record_lines)
    opened, known = pd.Timestamp(opened_at), pd.Timestamp(known_open_at)
    asked = pd.Timestamp(asked_at) if asked_at is not None else known
    if elapsed_days(opened, known) < 0 or elapsed_days(known, asked) < 0:
        return open_contract.tag(display.no_estimate_answer("inconsistent_status"), None, open_contract.TOO_EARLY)
    just_filed = elapsed_days(opened, asked) < open_contract.JUST_FILED_DAYS
    if not just_filed and elapsed_days(opened, known) < open_contract.JUST_FILED_DAYS:
        return open_contract.tag(display.no_estimate_answer("status_too_early", status_line=status_line,
                                                            details=[display.text(line) for line in record_lines]),
                                 None, open_contract.TOO_EARLY)
    one = method.read(service, opened.to_pydatetime(), known.to_pydatetime())
    answer = open_contract.answer(
        one, status_line=status_line, record_lines=record_lines, leave_out=open_contract.left_out(service, opened.date(), known.date()),
        withheld=bool(getattr(method, "withheld", False)), new_request_answer=new_answer_for(service) if just_filed and new_answer_for is not None else None,
        method=about)
    # Never serialize the reader's weekly chance, shares, or effective counts.
    # The age is an input, and supports checks of the as-of clock.
    answer["numbers"] = {"age_days": round(one.age, 3)}
    return answer
