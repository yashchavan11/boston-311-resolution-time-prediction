"""Looking a request up by its reference number: the contract, on invented requests only.

A resident who has already reported something has a reference number from
the City, such as ``BCS-00123456``. Typing it should be enough to answer
"when will it be closed, and is it taking longer than usual". This module
holds everything about that lookup except the transport:

* reading what was typed into a reference (``parse_reference``),
* what an index of requests has to provide (``LookupIndex``, ``CaseRecord``),
* an index of INVENTED requests for development, tests and previews
  (``SyntheticIndex``),
* turning a reference into the answer the page shows (``answer_lookup``).

THERE IS NO REAL LOOKUP HERE, ON PURPOSE
----------------------------------------
No code in this module, or anywhere in the web service, reads a real
request by its number. The only index that exists is the synthetic one, and
it answers only for numbers from 90,000,000 up, which the City will not
reach for decades (its numbers were below one million in December 2026).
Asked about any other well-formed number it says, in words, that real
numbers are not looked up. Turning real lookup on needs a reviewed design
for the index, the owner's approval, and new code. A configuration value
cannot do it. The proposed design is in docs/product/resident_experience.md.

Privacy rules this module keeps
-------------------------------
* The reference is never logged, counted by value, stored, echoed in an
  answer or put into an error message. The page already has what was
  typed and shows its own copy.
* An answer holds the least that explains itself: issue type, the day it
  was reported, the City's status, the day it was closed. No address, no
  coordinates, no neighborhood, no team, no free text.
* A reference is not proof that the person asking owns the request. The
  answer therefore holds only what the City already publishes about the
  request, and offers no action on it.
* A miss is never read as "this request does not exist". The City's file
  shows a new request about a day late and leaves some out altogether.

Facts the parsing and the "not listed yet" rule rest on (the City's public
file of 22 December 2026, counts only): all 113,518 new-system numbers are
``BCS-`` and eight digits. Numbers are given out in time order: none is out
of order with the opening times by more than a day, and 0.07% by more than
an hour. So a number above the highest one in the file was almost certainly
issued after the file was written.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import pandas as pd

from b311.serving import display
from b311.serving.remaining import OpenRequestMethod, elapsed_days, open_request

NEW_SYSTEM, LEGACY = "new_system", "legacy"
MAX_INPUT_CHARS = 40
OFFICIAL_TRACKING_URL = "https://311.boston.gov/"      # where the City's own "Track your case" link leads (read 24 December 2026)
OFFICIAL_PHONE = "311 (or 617-635-4500)"
STALE_AFTER_HOURS = 48.0
EXPIRED_AFTER_HOURS = 96.0

# What is dropped before reading: spaces of the kinds a keyboard or a pasted message may hold, "#", and every kind of
# hyphen or dash. The characters are listed one by one, and digits are 0 to 9 only, so that the page's script, which
# applies the same rule in another language, cannot disagree about what counts as a space or a digit.
_IGNORED = re.compile("[ \t\n\r\u00a0\u2000-\u200a\u202f\u3000#\\-\u2010-\u2015\u2212]+")
_NEW = re.compile(r"(?:BCS)?([0-9]{6,8})")
_NEW_ANY_LENGTH = re.compile(r"BCS[0-9]*")
_LEGACY = re.compile(r"[0-9]{12}")


class InvalidReference(ValueError):
    """What was typed is not a reference number. ``reason`` says why, without repeating it."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class LookupUnavailable(RuntimeError):
    """The index cannot be read right now. Nothing is known about the request either way."""


@dataclass(frozen=True)
class Reference:
    kind: str          # NEW_SYSTEM or LEGACY
    number: int
    canonical: str     # "BCS-00123456", or the twelve digits of an older number


def parse_reference(text: Any) -> Reference:
    """Read what a resident typed as a reference number.

    Accepted: ``BCS-00123456`` in any letter case, with or without the
    hyphen, spaces or a leading ``#``; the digits alone; a number whose
    leading zeros were dropped (six to eight digits); and the twelve digits
    of the City's previous system, which are recognised so that the page
    can say they cannot be looked up.

    The page's own script applies the same rule before sending anything
    (static/core.js). tests/data/reference_numbers.json holds the cases both
    must agree on.
    """
    if not isinstance(text, str):
        raise InvalidReference("empty")
    if len(text) > MAX_INPUT_CHARS:
        raise InvalidReference("too_long")
    compact = _IGNORED.sub("", text).upper()
    if not compact:
        raise InvalidReference("empty")
    if _LEGACY.fullmatch(compact):
        return Reference(LEGACY, int(compact), compact)
    match = _NEW.fullmatch(compact)
    if match:
        number = int(match.group(1))
        if number == 0:
            raise InvalidReference("not_a_reference")
        return Reference(NEW_SYSTEM, number, f"BCS-{number:08d}")
    if _NEW_ANY_LENGTH.fullmatch(compact):
        raise InvalidReference("wrong_length")
    raise InvalidReference("not_a_reference")


# ---------------------------------------------------------------------------
# What an index holds
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CaseRecord:
    """The least an index keeps about one request. Nothing here says where the request is or who made it."""

    service: str                                    # issue type, as the City names it
    opened_at: pd.Timestamp                         # Boston wall-clock time
    as_of: pd.Timestamp                             # the City file this record was read from holds events up to here
    city_status: str = "In progress"                # the City's own word for the status
    closed_at: Optional[pd.Timestamp] = None
    closure_class: Optional[str] = None             # a b311.closure class, when closed
    times_reopened: int = 0
    reassignment: Optional[str] = None              # "waiting": the City's record says it awaits another team. "moved": it changed team since first seen
    last_listed_at: Optional[pd.Timestamp] = None   # set when the request is no longer in the City's latest file: the last file that had it


class LookupIndex(Protocol):
    synthetic: bool

    def updated_at(self) -> pd.Timestamp:
        """The City file behind the index holds events up to this Boston time."""

    def highest_number(self) -> Optional[int]:
        """The highest new-system number in that file. A higher number was issued after it was written."""

    def find(self, reference: Reference) -> Optional[CaseRecord]:
        """The record for a reference, or ``None``. Raises ``LookupUnavailable`` when the index cannot be read."""


# ---------------------------------------------------------------------------
# Invented requests
# ---------------------------------------------------------------------------

SYNTHETIC_FIRST = 90_000_000        # invented numbers start here. Real ones were below one million in December 2026
SYNTHETIC_HIGHEST = 90_000_999      # "the highest number in the file" of the invented world: anything above it is "not listed yet"

_QUICK = ("Missed Waste Pick-up", "Needle Pickup", "Illegal Parking", "Overflowing Trash")
_MIDDLE = ("Pothole", "Street Light Outage", "Litter & Debris", "Abandoned Vehicles")
_SLOW = ("Sidewalk Repair", "Pruning Request", "Traffic Signal Request", "Pothole")


@dataclass(frozen=True)
class _Sample:
    number: int
    label: str                       # what the sample shows, for the list of samples
    service: Tuple[str, Sequence[str]]   # (support status wanted, names in order of preference)
    opened_hours_ago: float
    closed_hours_ago: Optional[float] = None
    closure_class: Optional[str] = None
    city_status: str = "In progress"
    times_reopened: int = 0
    reassignment: Optional[str] = None
    last_listed_hours_ago: Optional[float] = None
    source_hours_old: Optional[float] = None    # pretend the City file behind this record is this old
    unavailable: bool = False                   # pretend the index cannot be read


SAMPLES: Tuple[_Sample, ...] = (
    _Sample(90_000_101, "Reported yesterday, still open", ("supported", _MIDDLE), 26),
    _Sample(90_000_102, "Open for 2 days", ("supported", _MIDDLE), 2 * 24 + 3),
    _Sample(90_000_103, "Open for 9 days", ("supported", _MIDDLE), 9 * 24 + 5),
    _Sample(90_000_104, "Open for 45 days, beyond what can be estimated", ("supported", _MIDDLE), 45 * 24 + 2),
    _Sample(90_000_105, "Open for 3 weeks, in a type where long waits are usual", ("supported", _SLOW), 21 * 24 + 4),
    _Sample(90_000_106, "Open, a quick type of request", ("supported", _QUICK), 30),
    _Sample(90_000_107, "Closed as resolved", ("supported", _MIDDLE), 6 * 24 + 2, 2 * 24 + 1, "resolved", "Closed"),
    _Sample(90_000_108, "Closed as noted, with no work recorded", ("supported", _MIDDLE), 12 * 24, 11 * 24, "noted", "Closed"),
    _Sample(90_000_109, "Closed by passing it to another team", ("supported", _MIDDLE), 5 * 24, 4 * 24 + 6, "transferred", "Closed"),
    _Sample(90_000_110, "Reopened by the City", ("supported", _MIDDLE), 20 * 24, times_reopened=1),
    _Sample(90_000_111, "Open, waiting to be reassigned", ("supported", _MIDDLE), 4 * 24 + 7, city_status="Needs Reallocation", reassignment="waiting"),
    _Sample(90_000_112, "No longer in the City's file", ("supported", _MIDDLE), 15 * 24, last_listed_hours_ago=3 * 24),
    _Sample(90_000_113, "An issue type with too little history", ("unsupported", ()), 3 * 24),
    _Sample(90_000_114, "An issue type that shows counts only", ("limited", ("Illegal Graffiti",)), 3 * 24),
    _Sample(90_000_115, "Open in the City's file, but probably closed since", ("supported", _QUICK), 22, source_hours_old=20),
    _Sample(90_000_120, "The City's records are several days old", ("supported", _MIDDLE), 6 * 24, source_hours_old=80),
    _Sample(90_000_121, "The lookup is temporarily unavailable", ("supported", _MIDDLE), 24, unavailable=True),
)
OTHER_SAMPLES = (
    ("BCS-90000500", "A number that is not in the City's file"),
    ("BCS-90001234", "A request filed so recently that it is not listed yet"),
    ("999900001234", "Twelve digits, as in the City's previous 311 system (an invented number)"),
    ("BCS-12", "Not a request number"),
)


class SyntheticIndex:
    """Invented requests, placed relative to the present so that their ages stay what their labels say.

    ``services`` is the bundle's list of issue types with their support
    status. Each sample takes the first issue type it prefers that the
    bundle has with the status it needs, so the samples work with the real
    bundle and with the small bundles tests build. A sample whose status no
    issue type has is left out.
    """

    synthetic = True

    def __init__(self, services: Sequence[Dict[str, Any]], now, data_cutoff):
        self._services = list(services)
        self._now, self._cutoff = now, data_cutoff

    def _service_for(self, wanted: Tuple[str, Sequence[str]]) -> Optional[str]:
        status, preferred = wanted
        having = sorted(s["name"] for s in self._services if s.get("status") == status)
        return next((name for name in preferred if name in having), having[0] if having else None)

    def updated_at(self) -> pd.Timestamp:
        return pd.Timestamp(self._cutoff())

    def highest_number(self) -> Optional[int]:
        return SYNTHETIC_HIGHEST

    def samples(self) -> List[Dict[str, str]]:
        """References to try and what each one shows. Offered by the service only when the index is this synthetic one."""
        listed = [{"reference": f"BCS-{s.number:08d}", "shows": s.label} for s in SAMPLES if self._service_for(s.service) is not None]
        return listed + [{"reference": reference, "shows": shows} for reference, shows in OTHER_SAMPLES]

    def find(self, reference: Reference) -> Optional[CaseRecord]:
        sample = next((s for s in SAMPLES if s.number == reference.number), None) if reference.kind == NEW_SYSTEM else None
        if sample is None:
            return None
        if sample.unavailable:
            raise LookupUnavailable("the index cannot be read (a sample that shows this state)")
        service = self._service_for(sample.service)
        if service is None:
            return None
        now, cutoff = pd.Timestamp(self._now()), self.updated_at()
        as_of = now - pd.Timedelta(hours=sample.source_hours_old) if sample.source_hours_old is not None else cutoff
        hours = pd.Timedelta(hours=1)
        return CaseRecord(
            service=service, opened_at=(now - sample.opened_hours_ago * hours).floor("min"), as_of=as_of, city_status=sample.city_status,
            closed_at=None if sample.closed_hours_ago is None else (now - sample.closed_hours_ago * hours).floor("min"),
            closure_class=sample.closure_class, times_reopened=sample.times_reopened, reassignment=sample.reassignment,
            last_listed_at=None if sample.last_listed_hours_ago is None else (now - sample.last_listed_hours_ago * hours).floor("min"))


# ---------------------------------------------------------------------------
# From a reference to the answer the page shows
# ---------------------------------------------------------------------------

def source_block(updated: pd.Timestamp, now: pd.Timestamp) -> Dict[str, Any]:
    age = max(0.0, elapsed_days(updated, now) * 24.0)
    return {"name": "City of Boston 311 public records", "updated_boston_time": pd.Timestamp(updated).strftime("%Y-%m-%dT%H:%M:%S"),
            "updated_text": display.moment_text(updated), "age_hours": round(age, 1), "is_stale": bool(age > STALE_AFTER_HOURS),
            "is_expired": bool(age > EXPIRED_AFTER_HOURS)}


def reported_text(opened_at: pd.Timestamp, now: pd.Timestamp) -> str:
    days = (pd.Timestamp(now).normalize() - pd.Timestamp(opened_at).normalize()).days
    ago = "today" if days <= 0 else "yesterday" if days == 1 else f"{days:,} days ago"
    year = f", {opened_at.year}" if opened_at.year != now.year else ""
    return f"{display.day_text(opened_at)}{year} ({ago})"


def track_action(label: str = "Track it on Boston 311") -> Dict[str, str]:
    return {"label": label, "url": OFFICIAL_TRACKING_URL}


def describe_action() -> Dict[str, str]:
    return {"label": "Tell us what you reported instead", "action": "describe"}


def unsupported_reason(info: Optional[Dict[str, Any]]) -> Optional[str]:
    """Why an issue type gets no estimate, as a reason ``display.no_estimate_answer`` knows, or ``None`` when it does get one."""
    status = (info or {}).get("status", "unsupported")
    if status == "supported":
        return None
    if status == "limited":
        return "held_back" if (info or {}).get("held_back_by_policy") else "too_new"
    return "too_few"


def answer_open(service: str, opened_at: pd.Timestamp, now: pd.Timestamp, *, services: Dict[str, Dict[str, Any]], method: Optional[OpenRequestMethod],
                source: Dict[str, Any], known_open_at: Optional[pd.Timestamp] = None, typical_new_days: Optional[float] = None,
                opening: Optional[str] = None) -> Dict[str, Any]:
    """The answer for a request that is open, whether it was looked up or described by hand."""
    reason = unsupported_reason(services.get(service))
    if reason is not None:
        return display.no_estimate_answer(reason)
    if source.get("is_expired"):
        return display.no_estimate_answer("data_too_old")
    return open_request(method, service, opened_at, now, known_open_at=known_open_at,
                        updated_text=source.get("updated_text") if known_open_at is not None else None, typical_new_days=typical_new_days, opening=opening)


def answer_lookup(text: Any, *, index: Optional[LookupIndex], services: Dict[str, Dict[str, Any]], method: Optional[OpenRequestMethod],
                  now: pd.Timestamp, typical_for=None) -> Dict[str, Any]:
    """Everything the page shows for a reference number.

    Raises ``InvalidReference`` for something that is not a reference, and
    ``LookupUnavailable`` when the index cannot be read. Every other case is
    an answer: found (open, closed, reopened, being reassigned, no longer
    listed), not found, not listed yet, an older number, or (with the
    synthetic index) a real-looking number that is not looked up.

    ``typical_for`` is a function from an issue type to the typical time, in
    days, for a new request of that type, or ``None``. It is shown beside an
    open request's answer for comparison.
    """
    reference = parse_reference(text)
    now = pd.Timestamp(now)
    tracker = track_action("Check Boston 311's tracker")
    if reference.kind == LEGACY:
        return {"result": "legacy_reference", "request": None, "source": None, "next": [tracker, describe_action()], "next_note": None,
                "answer": display.lookup_miss_answer("legacy_reference")}
    if index is None:
        raise LookupUnavailable("no index is loaded")
    record = index.find(reference)
    if record is None:
        if bool(getattr(index, "synthetic", False)) and reference.number < SYNTHETIC_FIRST:
            return {"result": "samples_only", "request": None, "source": None, "next": [describe_action(), tracker], "next_note": None,
                    "answer": display.lookup_miss_answer("samples_only")}
        source = source_block(index.updated_at(), now)
        highest = index.highest_number()
        kind = "not_listed_yet" if highest is not None and reference.number > highest else "not_found"
        return {"result": kind, "request": None, "source": source, "next": [tracker, describe_action()], "next_note": None,
                "answer": display.lookup_miss_answer(kind, updated=source["updated_text"])}

    source = source_block(record.as_of, now)
    closed = record.closed_at is not None
    request = {"issue": record.service, "reported_on": record.opened_at.strftime("%Y-%m-%d"), "reported_text": reported_text(record.opened_at, now),
               "city_status": record.city_status, "status": "closed" if closed else "open", "status_text": "Closed" if closed else "Open",
               "closed_on": record.closed_at.strftime("%Y-%m-%d") if closed else None}
    next_steps, note = [track_action()], None
    if record.last_listed_at is not None:
        request["status"], request["status_text"] = "no_longer_listed", "No longer listed"
        answer = display.lookup_miss_answer("no_longer_listed", last_listed=display.day_text(record.last_listed_at), last_status="closed" if closed else "still open")
        next_steps = [tracker]
    elif closed:
        answer = display.closed_request_answer(record.closure_class or "unclassified", max(0.0, elapsed_days(record.opened_at, record.closed_at)), record.closed_at, now)
        next_steps = [track_action("Go to Boston 311")]
        note = f"If the problem is still there, you can report it again or call {OFFICIAL_PHONE}."
    elif record.times_reopened > 0:
        request["status"], request["status_text"] = "reopened", "Open again"
        answer = display.no_estimate_answer("reopened")
    else:
        answer = answer_open(record.service, record.opened_at, now, services=services, method=method, source=source, known_open_at=record.as_of,
                             typical_new_days=typical_for(record.service) if typical_for is not None else None)
        if record.reassignment is not None:
            request["status"] = "reassigned"
            request["status_text"] = "Open, waiting to be reassigned" if record.reassignment == "waiting" else "Open, moved to another team"
            answer["sentences"].append("The City's record says this request is waiting to be given to another team." if record.reassignment == "waiting"
                                       else "The City has moved this request to another team since it was reported.")
        if answer.get("tone") in (display.LONGER, display.MUCH_LONGER):
            note = f"For an update, you can ask Boston 311: use its tracker or call {OFFICIAL_PHONE}."
    request["facts"] = [["Issue", record.service], ["Reported", request["reported_text"]], ["City's status", request["status_text"]]]
    if closed and record.last_listed_at is None:
        request["facts"].append(["Closed", display.day_text(record.closed_at) + (f", {record.closed_at.year}" if record.closed_at.year != now.year else "")])
    request["facts"].append(["City records updated", source["updated_text"]])
    if source["is_stale"] and request["status"] != "no_longer_listed":
        answer["caveats"].insert(0, "The City's records are older than usual, so this request may have changed since.")
    return {"result": "found", "request": request, "source": source, "next": next_steps, "next_note": note, "answer": answer}


def answer_described(service: str, opened_on: pd.Timestamp, now: pd.Timestamp, *, services: Dict[str, Dict[str, Any]], method: Optional[OpenRequestMethod],
                     data_cutoff: pd.Timestamp, typical_for=None) -> Dict[str, Any]:
    """The answer for a request the resident describes by hand: its issue type and the day it was reported.

    This is the fallback for when the number is not at hand or cannot be
    found. The resident is telling us the request is still open now, so
    nothing here says what the City's status is. Only a day is asked for.
    The request is taken as reported at noon that day, or one hour ago when
    that day is today and noon has not come yet. Being a few hours off
    matters little from the second day on. The sentence about how long the
    request has been open is written from the day alone, since the hour is
    a guess.
    """
    now = pd.Timestamp(now)
    day = pd.Timestamp(opened_on).normalize()
    opened_at = min(day + pd.Timedelta(hours=12), now - pd.Timedelta(hours=1)) if day == now.normalize() else day + pd.Timedelta(hours=12)
    days = (now.normalize() - day).days
    opening = "Reported today." if days <= 0 else "Open since yesterday." if days == 1 else f"Open for {days:,} days."
    source = source_block(data_cutoff, now)
    request = {"issue": service, "reported_on": day.strftime("%Y-%m-%d"), "reported_text": reported_text(day, now), "city_status": None,
               "status": "open", "status_text": "Open, as you told us", "closed_on": None}
    request["facts"] = [["Issue", service], ["Reported", request["reported_text"]]]
    answer = answer_open(service, opened_at, now, services=services, method=method, source=source, known_open_at=None,
                         typical_new_days=typical_for(service) if typical_for is not None else None, opening=opening)
    note = None
    if answer.get("tone") in (display.LONGER, display.MUCH_LONGER):
        note = f"For an update, you can ask Boston 311: use its tracker or call {OFFICIAL_PHONE}."
    if source["is_stale"] and answer.get("kind") == "open_request":
        answer["caveats"].insert(0, "The City's records behind this are older than usual.")
    return {"result": "described", "request": request, "source": source, "next": [track_action()], "next_note": note, "answer": answer}
