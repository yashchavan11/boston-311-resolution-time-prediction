"""Looking a request up by its reference number: the contract, on invented requests only.

A resident who has already reported something has a reference number from
the City, such as ``BCS-91234567`` (an invented one). Typing it should be enough to answer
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
  was reported, the City's status and the day that status is known for,
  the day it was closed. No address, no coordinates, no neighborhood, no
  team, no free text.
* A status is only as fresh as the file it came from. From today's file it
  reads "Open for 9 days". From an older file it reads "Open for 8 days as
  of December 23". Every figure is counted to the time of the file.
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

from b311 import open_screens
from b311.clock import BOSTON_TZ
from b311.open_method import OpenMethod
from b311.serving import display, open_contract
from b311.serving.remaining import OpenRequestMethod, elapsed_days, open_request

NEW_SYSTEM, LEGACY = "new_system", "legacy"
MAX_INPUT_CHARS = 40
OFFICIAL_TRACKING_URL = "https://311.boston.gov/"      # where the City's own "Track your case" link leads (read 24 December 2026)
STALE_AFTER_HOURS = 48.0                               # older than this the numbers are still shown, and "More details" says they are older than usual
EXPIRED_AFTER_HOURS = 96.0                             # the product's freshness limit: older than this, no estimate (rule 2 of the contract)

# What is dropped before reading: spaces of the kinds a keyboard or a pasted message may hold, "#", and every kind of
# hyphen or dash. The characters are listed one by one, and digits are 0 to 9 only, so that the page's script, which
# applies the same rule in another language, cannot disagree about what counts as a space or a digit.
# Also dropped: characters that take no room on the screen and come along when a number is copied out of a mail or a
# message (soft hyphen, zero-width space and joiners, direction marks, word joiner, byte-order mark). A number that
# looks right on the screen must read right.
_IGNORED = re.compile("[ \t\n\r\u00a0\u2000-\u200a\u202f\u3000#\\-\u2010-\u2015\u2212\u00ad\u200b-\u200f\u202a-\u202e\u2060\u2066-\u2069\ufeff]+")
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
    canonical: str     # "BCS-91234567", or the twelve digits of an older number


def parse_reference(text: Any) -> Reference:
    """Read what a resident typed as a reference number.

    Accepted: ``BCS-91234567`` in any letter case, with or without the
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

    def numbers_per_day(self) -> Optional[float]:
        """About how many numbers the City gives out in a day, counted on the file's last weeks. ``None`` if not known."""

    def find(self, reference: Reference) -> Optional[CaseRecord]:
        """The record for a reference, or ``None``. Raises ``LookupUnavailable`` when the index cannot be read."""


# ---------------------------------------------------------------------------
# Invented requests
# ---------------------------------------------------------------------------

SYNTHETIC_FIRST = 90_000_000        # invented numbers start here. Real ones were below one million in December 2026
SYNTHETIC_HIGHEST = 90_000_999      # "the highest number in the file" of the invented world
SYNTHETIC_NUMBERS_PER_DAY = 700.0   # how fast the invented world gives out numbers, about the City's own pace in late 2026

# The number shown as an example of what a request number looks like, on the page and in messages. It is far inside
# the invented range, so it is nobody's request, and typing it is answered with "that is the example". An example that
# could be somebody's request would be shown to everyone who tried it, once real requests are looked up.
EXAMPLE_NUMBER = 91_234_567
EXAMPLE_REFERENCE = f"BCS-{EXAMPLE_NUMBER:08d}"

# A number above the highest one in the file may be a request made since the file was written. Only so far above it,
# though: as many numbers as the City gives out in this many days. Beyond that the number is more likely mistyped, and
# "new requests take about a day to appear" would tell someone with a typing mistake to wait.
NOT_LISTED_MARGIN_DAYS = 7.0

_QUICK = ("Illegal Parking", "Missed Waste Pick-up", "Needle Pickup", "Overflowing Trash")
_RARE = ("Needle Pickup", "Abandoned Vehicles", "Dead Animal General", "Pruning Request")
_MIDDLE = ("Pothole", "Street Light Outage", "Litter & Debris", "Abandoned Vehicles")
_SLOW = ("Sidewalk Repair", "Pruning Request", "Traffic Signal Request", "Pothole")


@dataclass(frozen=True)
class _Sample:
    number: int
    label: str                           # what the sample shows, for the list of samples
    service: Tuple[str, Sequence[str]]   # (support status wanted, names in order of preference)
    days_ago: int = 0                    # reported this many days back on the calendar, at ``hour`` o'clock
    hour: float = 10.0
    hours_ago: Optional[float] = None    # or reported this many hours ago, for a request less than a day old
    closed_days_ago: Optional[int] = None
    closed_hour: float = 15.0
    closure_class: Optional[str] = None
    city_status: str = "In progress"
    times_reopened: int = 0
    reassignment: Optional[str] = None
    last_listed_days_ago: Optional[int] = None
    source_hours_old: Optional[float] = None    # pretend the City file behind this record is this old
    unavailable: bool = False                   # pretend the index cannot be read


SAMPLES: Tuple[_Sample, ...] = (
    _Sample(90_000_101, "Reported yesterday, still open", ("supported", _MIDDLE), days_ago=1),
    _Sample(90_000_102, "Open for 2 days", ("supported", _MIDDLE), days_ago=2),
    _Sample(90_000_103, "Open for 9 days", ("supported", _MIDDLE), days_ago=9),
    _Sample(90_000_104, "Open for 45 days, longer than our estimates were checked for", ("supported", _MIDDLE), days_ago=45),
    _Sample(90_000_105, "Open for 3 weeks, in a type where long waits are usual", ("supported", _SLOW), days_ago=21),
    _Sample(90_000_106, "A quick type of request, still open after half a day", ("supported", _QUICK), hours_ago=12),
    _Sample(90_000_107, "Closed as resolved", ("supported", _MIDDLE), days_ago=6, closed_days_ago=2, closure_class="resolved", city_status="Closed"),
    _Sample(90_000_108, "Closed as noted, with no work recorded", ("supported", _MIDDLE), days_ago=12, closed_days_ago=11, closure_class="noted", city_status="Closed"),
    _Sample(90_000_109, "Closed by passing it to another team", ("supported", _MIDDLE), days_ago=5, closed_days_ago=4, closure_class="transferred", city_status="Closed"),
    _Sample(90_000_110, "Reopened by the City", ("supported", ("Street Light Outage", "Pothole")), days_ago=20, times_reopened=1),
    _Sample(90_000_111, "Open, waiting to be reassigned", ("supported", _MIDDLE), days_ago=4, city_status="Needs Reallocation", reassignment="waiting"),
    _Sample(90_000_112, "No longer in the City's file", ("supported", _MIDDLE), days_ago=15, last_listed_days_ago=3),
    _Sample(90_000_113, "An issue type with too little history", ("unsupported", ()), days_ago=3),
    _Sample(90_000_114, "An issue type with no estimate", ("limited", ("Illegal Graffiti",)), days_ago=3),
    _Sample(90_000_115, "A quick type of request, still open after 2 days", ("supported", _QUICK), days_ago=2),
    _Sample(90_000_116, "A less common type, open for 3 days", ("supported", _RARE), days_ago=3),
    _Sample(90_000_117, "A type of request that is new in the City's system", ("supported", ("Abandoned Vehicles",)), days_ago=5),
    _Sample(90_000_120, "The City's records are 3 days old", ("supported", _MIDDLE), days_ago=9, source_hours_old=80),
    _Sample(90_000_121, "The lookup is temporarily unavailable", ("supported", _MIDDLE), days_ago=1, unavailable=True),
    _Sample(90_000_122, "The City's records are too old to estimate from", ("supported", _MIDDLE), days_ago=9, source_hours_old=120),
    _Sample(SYNTHETIC_FIRST + 123, "Just filed", ("supported", _MIDDLE), hours_ago=0.35, source_hours_old=0.1),
    _Sample(SYNTHETIC_FIRST + 124, "Status unknown", ("supported", _MIDDLE), days_ago=3, city_status="Unknown"),
)
OTHER_SAMPLES = (
    ("BCS-90000500", "A number that is not in the City's file"),
    ("BCS-90001234", "A request filed so recently that it is not listed yet"),
    ("BCS-95000000", "A number far above the newest requests, probably mistyped"),
    (EXAMPLE_REFERENCE, "The example number shown beside the field"),
    ("999900001234", "Twelve digits, as in the City's previous 311 system (an invented number)"),
    ("BCS-12", "Not a request number"),
)


# The browser deals only in these scenario labels. The invented identifiers stay
# inside the synthetic adapter. No value typed by a visitor can become one.
SCENARIOS = (
    "yesterday", "pothole", "longer", "over-month", "sidewalk", "parking", "resolved", "noted", "transferred",
    "reopened", "reassigned", "removed", "unsupported", "limited", "delayed", "rare", "new-service",
    "old-file", "offline", "expired", "just-filed", "unknown",
)
MISS_SCENARIOS = ("missing", "pending", "mistyped", "example", "legacy", "invalid")
EXAMPLE_INPUTS = {
    **{key: str(item.number) for key, item in zip(SCENARIOS, SAMPLES, strict=True)},
    **{key: ref for key, (ref, _) in zip(MISS_SCENARIOS, OTHER_SAMPLES, strict=True)},
}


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

    def numbers_per_day(self) -> Optional[float]:
        return SYNTHETIC_NUMBERS_PER_DAY

    def samples(self) -> List[Dict[str, str]]:
        """References to try and what each one shows. Offered by the service only when the index is this synthetic one."""
        listed = [{"reference": f"BCS-{s.number:08d}", "shows": s.label} for s in SAMPLES if self._service_for(s.service) is not None]
        return listed + [{"reference": reference, "shows": shows} for reference, shows in OTHER_SAMPLES]

    def examples(self) -> List[Dict[str, str]]:
        """A menu of named, invented situations, with no identifiers."""
        result = []
        for key, item in zip(SCENARIOS, SAMPLES, strict=True):
            service = self._service_for(item.service)
            if service:
                result.append({"id": key, "issue": service, "shows": item.label})
        for key, (_, label) in zip(MISS_SCENARIOS, OTHER_SAMPLES, strict=True):
            if key in ("missing", "pending"):
                result.append({"id": key, "issue": "Request status", "shows": label})
        return result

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
        today = now.normalize()

        def at(days_ago: int, hour: float) -> pd.Timestamp:
            return (today - pd.Timedelta(days=days_ago) + pd.Timedelta(hours=hour)).floor("min")

        if sample.hours_ago is not None:
            opened = (now - pd.Timedelta(hours=sample.hours_ago)).floor("min")
        elif sample.closed_days_ago is None and sample.source_hours_old is None:
            opened = (as_of - pd.Timedelta(days=sample.days_ago)).floor("min")
        else:
            opened = at(sample.days_ago, sample.hour)
        return CaseRecord(
            service=service, opened_at=opened, as_of=as_of, city_status=sample.city_status,
            closed_at=None if sample.closed_days_ago is None else at(sample.closed_days_ago, sample.closed_hour),
            closure_class=sample.closure_class, times_reopened=sample.times_reopened, reassignment=sample.reassignment,
            last_listed_at=None if sample.last_listed_days_ago is None else at(sample.last_listed_days_ago, 8.5))


# ---------------------------------------------------------------------------
# From a reference to the answer the page shows
# ---------------------------------------------------------------------------

def source_block(updated: pd.Timestamp, now: pd.Timestamp) -> Dict[str, Any]:
    """The City file something was read from: when it is current to, and how old that makes it."""
    age = elapsed_days(updated, now) * 24.0
    return {"name": "City of Boston 311 public records", "updated_boston_time": pd.Timestamp(updated).strftime("%Y-%m-%dT%H:%M:%S"),
            "updated_text": display.moment_text(updated), "age_hours": round(max(age, 0.0), 1), "is_from_today": age >= 0 and is_from_today(updated, now),
            "is_future": age < 0, "is_stale": age < 0 or age > STALE_AFTER_HOURS, "is_expired": age < 0 or age > EXPIRED_AFTER_HOURS}


def is_from_today(updated: pd.Timestamp, now: pd.Timestamp) -> bool:
    """Whether a file is from today, in Boston. Only then is a status read from it worded as the status now.

    The City replaces its file about once a day, lately around noon, and
    skips about one day in ten. So on an ordinary morning the newest file is
    yesterday's, and a status from it is worded as of yesterday.
    """
    return pd.Timestamp(updated).date() == pd.Timestamp(now).date()


def track_action() -> Dict[str, str]:
    """The one next action on every screen about a request: the City's own tracking page."""
    return {"label": open_contract.TRACK, "url": OFFICIAL_TRACKING_URL}


def describe_action() -> Dict[str, str]:
    """The manual path, offered where a number could not be used: the issue type and the day."""
    return {"label": "Enter the issue type and the day instead", "action": "describe"}


def unsupported_reason(info: Optional[Dict[str, Any]]) -> Optional[str]:
    """Why an issue type gets no estimate, as a reason ``display.no_estimate_answer`` knows, or ``None`` when it does get one."""
    status = (info or {}).get("status", "unsupported")
    if status == "supported":
        return None
    if status == "limited":
        return "held_back" if (info or {}).get("held_back_by_policy") else "too_new"
    return "too_few"


def reported_line(opened_at: pd.Timestamp, now: pd.Timestamp, told: bool = False) -> str:
    day = f"{display.day_text(opened_at)}{f', {opened_at.year}' if opened_at.year != now.year else ''}"
    return f"You told us it was reported on {day}. We did not check the City's records for this request." if told else f"It was reported on {day}."


def answer_open(service: str, opened_at: pd.Timestamp, known_open_at: pd.Timestamp, *, status_line: str, services: Dict[str, Dict[str, Any]],
                method: Optional[OpenRequestMethod], source: Dict[str, Any], record_lines: Sequence[str] = (), asked_at: Optional[pd.Timestamp] = None,
                reopened: bool = False, new_answer_for=None) -> Dict[str, Any]:
    """The answer for a request that is open, whether it was looked up or described by hand.

    Rules 2 and 3 of the contract are decided here, before any curve is
    read: data that is too old, and an issue type that gets no forecast.
    The rest is ``remaining.open_request``.
    """
    record = [display.text(sentence) for sentence in record_lines]
    counts_at = getattr(method, "counted_to", None)
    unusable = False
    if counts_at:
        stamp = pd.Timestamp(counts_at)
        current = asked_at if asked_at is not None else known_open_at
        # A weekly window starts at the known status, never at a later build.
        # Even a recent status cannot rescue a stale method, or vice versa.
        unusable = elapsed_days(stamp, known_open_at) < 0 or source_block(stamp, current)["is_stale"]
    if source.get("is_stale") or source.get("is_expired") or unusable:
        return open_contract.tag(display.no_estimate_answer("data_too_old", status_line=status_line, details=[*record, display.METHOD_LINK]), 2, open_contract.OUT_OF_DATE)
    reason = unsupported_reason(services.get(service))
    if reason is not None:
        return open_contract.tag(display.no_estimate_answer(reason, status_line=status_line, details=[display.WHAT_CLOSED_MEANS, *record, display.METHOD_LINK]),
                                 3, open_contract.ISSUE_TYPE)
    return open_request(method, service, opened_at, known_open_at, status_line=status_line, asked_at=asked_at, record_lines=record_lines, reopened=reopened,
                        new_answer_for=new_answer_for)


def answer_lookup(text: Any, *, index: Optional[LookupIndex], services: Dict[str, Dict[str, Any]], method: Optional[OpenRequestMethod],
                  now: pd.Timestamp, new_answer_for=None) -> Dict[str, Any]:
    """Everything the page shows for a reference number.

    Raises ``InvalidReference`` for something that is not a reference, and
    ``LookupUnavailable`` when the index cannot be read. Every other case is
    an answer: found (open, closed, reopened, being reassigned, no longer
    listed), not found, not listed yet, an older number, or (with the
    synthetic index) a real-looking number that is not looked up.

    Every answer carries one next action, the City's own tracking page. A
    number that could not be used also offers the manual path. A request
    that is not found is never said not to exist.

    ``new_answer_for`` is a function from an issue type to the product's
    answer for a new request of that type. Only rule 4 of the contract uses
    it, for a request less than an hour old.
    """
    reference = parse_reference(text)
    now = pd.Timestamp(now)

    def miss(kind: str, source: Optional[Dict[str, Any]] = None, absent: bool = False, **words: str) -> Dict[str, Any]:
        details = ([display.MISS_IS_NOT_ABSENCE, f"The City's latest public file is current to {source['updated_text']}."] if absent and source else [])
        return {"result": kind, "request": None, "source": source, "next": track_action(), "alternative": describe_action(),
                "answer": open_contract.tag(display.lookup_miss_answer(kind, details=details, **words), None, open_contract.NOT_FOUND)}

    if reference.kind == LEGACY:
        return miss("legacy_reference")
    if reference.number == EXAMPLE_NUMBER:
        return miss("example")
    if index is None:
        raise LookupUnavailable("no index is loaded")
    record = index.find(reference)
    if record is None:
        if bool(getattr(index, "synthetic", False)) and reference.number < SYNTHETIC_FIRST:
            return miss("samples_only")
        source = source_block(index.updated_at(), now)
        highest, per_day = index.highest_number(), index.numbers_per_day()
        if highest is not None and reference.number > highest:
            # Above the highest number in the file. A little above, it may have been issued since the file was written, and
            # the resident reads the same two sentences as for any request that is not found. Far above, it is more
            # likely a typing mistake. The results are kept apart so that they can be counted apart.
            near = per_day is None or reference.number <= highest + NOT_LISTED_MARGIN_DAYS * per_day
            return miss("not_listed_yet", source, absent=True) if near else miss("check_number", source)
        return miss("not_found", source, absent=True)

    source = source_block(record.as_of, now)
    closed = record.closed_at is not None
    current = source["is_from_today"]
    known_at = min(pd.Timestamp(record.as_of), now)               # the request is known to be open at the time of the City's file, and not later
    anchor = known_at
    if (source["is_future"] or record.opened_at > record.as_of
            or closed and (record.city_status != "Closed" or not record.opened_at <= record.closed_at <= record.as_of)
            or not closed and record.city_status not in ("In progress", "Needs Reallocation")):
        return {"result": "unknown_status", "request": None, "source": None, "next": track_action(),
                "alternative": describe_action(), "answer": open_contract.tag(
                    display.no_estimate_answer("inconsistent_status"), None, open_contract.UNKNOWN)}
    request = {"issue": record.service, "reported_on": record.opened_at.strftime("%Y-%m-%d"), "city_status": record.city_status,
               "status": "closed" if closed else "open", "status_as_of": anchor.strftime("%Y-%m-%d"), "status_is_from_today": bool(current),
               "closed_on": record.closed_at.strftime("%Y-%m-%d") if closed else None}
    lines = [reported_line(record.opened_at, now)]
    lines.append(f"The example status is current to {source['updated_text']} Boston time." if current else
                 f"The City's public file was last updated on {display.calendar_day(anchor, now)}, so the status and the days are counted to that date.")
    if record.last_listed_at is not None:
        # The City has stopped listing this request. It may have withdrawn the record on purpose, so nothing about the
        # request is repeated: not its issue type, not its dates, not its last status. Only that it was listed until then.
        return miss("no_longer_listed", last_listed=display.calendar_day(record.last_listed_at, now))
    alternative = None
    if closed:
        # A closed request can be opened again. Once the file is older than usual the answer says which day it speaks for,
        # at every age: this warning must not go away exactly when the records are oldest.
        answer = open_contract.tag(display.closed_request_answer(
            record.closure_class or "unclassified", max(0.0, elapsed_days(record.opened_at, record.closed_at)), record.closed_at, now,
            records_as_of=display.calendar_day(record.as_of, now) if source["is_stale"] else None,
            record_lines=[lines[0], f"This comes from the City's public file, which is current to {source['updated_text']}."]), 1, open_contract.CLOSED)
        if record.closure_class == "transferred":
            answer["status_line"] = "Transferred to another team"
    else:
        reopened = record.times_reopened > 0
        if reopened:
            request["status"] = "reopened"
        elif record.reassignment is not None:
            request["status"] = "reassigned"
            lines.append("The City's record says it is waiting to be assigned to another team." if record.reassignment == "waiting"
                         else "The City's record says it was moved to another team.")
        counted_to = getattr(method, "counted_to", None)
        if counted_to:
            lines.append(f"The comparison data runs through {display.moment_text(pd.Timestamp(counted_to))} Boston time.")
        line = (open_contract.reopened_status_line(anchor, as_of=not current, now=now) if reopened else
                open_contract.status_line(record.opened_at, anchor, elapsed_days(record.opened_at, anchor), as_of=not current, now=now))
        answer = answer_open(record.service, record.opened_at, known_at, status_line=line, services=services, method=method, source=source, record_lines=lines,
                             asked_at=now, reopened=reopened, new_answer_for=new_answer_for)
        if not reopened and answer.get("reason") in ("data_too_old", "status_too_early"):
            alternative = describe_action()
    return {"result": "found", "request": request, "source": source, "next": track_action(), "alternative": alternative, "answer": answer}


def answer_described(service: str, opened_on: pd.Timestamp, now: pd.Timestamp, *, services: Dict[str, Dict[str, Any]], method: Optional[OpenRequestMethod],
                     data_cutoff: pd.Timestamp, at_time: Optional[Tuple[int, int]] = None, new_answer_for=None) -> Dict[str, Any]:
    """The answer for a request the resident describes by hand: its issue type and the day it was reported.

    This is the manual path, for when the number is not at hand or cannot
    be found. Nothing here knows the City's status: the answer takes the
    resident's word that the request is still open, and "More details" says
    so.

    A known time means elapsed time in Boston. With a date alone the possible
    times are every local minute in that day, including a repeated hour. We give
    only the same answer at every possible time. A day spanning an important
    threshold can still yield a comparison without a weekly estimate.
    """
    now, day = pd.Timestamp(now), pd.Timestamp(opened_on).normalize()
    source = source_block(data_cutoff, now)
    lines = [reported_line(day, now, told=True),
             f"The numbers were counted from the City's public file, which is current to {source['updated_text']}."
             + (" That is older than usual." if source["is_stale"] and not source["is_expired"] else "")]
    request = {"issue": service, "reported_on": day.strftime("%Y-%m-%d"), "city_status": None, "status": "open", "status_as_of": None,
               "status_is_from_today": None, "closed_on": None}
    given = dict(services=services, method=method, source=source, record_lines=lines)

    def at(opened, line, new=None):
        return answer_open(service, opened, now, status_line=line, new_answer_for=new, **given)

    if at_time is not None:
        opened = day + pd.Timedelta(hours=at_time[0], minutes=at_time[1])
        if opened > now or pd.isna(opened.tz_localize(BOSTON_TZ, ambiguous="NaT", nonexistent="NaT")):
            raise ValueError("Not a unique, past Boston time")
        answer = at(opened, open_contract.status_line(opened, now, elapsed_days(opened, now)), new_answer_for)
    else:
        days = (now.normalize() - day).days
        line = ("Reported today" if days == 0 else "Open since yesterday" if days == 1
                else f"Open since {display.calendar_day(day, now)}")
        earliest = at(day, line, new_answer_for if elapsed_days(day, now) < open_contract.JUST_FILED_DAYS else None)
        if earliest["kind"] != "open_request" or method is None:
            answer = open_contract.without_hour(earliest)
        else:
            answer = _consistent_day(service, day, now, line, earliest, method, lines)
    hour_matters = at_time is None and any(block.get("text") == open_contract.WHY["hour_unknown"] for block in answer["details"])
    return {"result": "described", "request": request, "source": source, "next": track_action(), "answer": answer,
            "alternative": {"label": "Add the time you filed", "action": "time"} if hour_matters else None}


def _consistent_day(service, day, now, line, earliest, method, lines):
    """Check the complete range of possible filing minutes, starting with the extremes.

    The open share and the support count can only decrease with elapsed time.
    If their decisions disagree, stop early. A weekly conditional probability
    can change direction, so check its wording across the interior too.
    """
    def uncertain():
        return open_contract.too_early(status_line=line, method=earliest["method"], record_lines=lines)

    if day == now.normalize():
        # It may be a new request or an already-open request.
        return uncertain()
    end = day + pd.Timedelta(days=1)
    minutes = pd.date_range(day, end, inclusive="left", freq="min", tz=BOSTON_TZ)
    known = now.to_pydatetime()
    read = method.read
    first_rule = earliest["contract"]["rule"]
    checked = open_contract.without_hour(earliest)
    # There is no number to lose on a service withheld for the season.
    if first_rule == 0:
        return checked
    last = read(service, minutes[-1].to_pydatetime(), known)
    if last.age < open_contract.JUST_FILED_DAYS or open_screens.primary_answer(last.still_open) != earliest["headline"]:
        return uncertain()
    final_rule = open_screens.choose(last.age, last.still_open, last.stayed_open, last.days_on_record).rule
    if final_rule != first_rule:
        return open_contract.day_only(checked)
    if first_rule != 9 or not earliest["sentences"]:
        return checked
    sentence = earliest["sentences"][0]
    if not _same_week(method, service, minutes, known, last.age, sentence):
        return open_contract.day_only(checked)
    return checked


def _same_week(method, service, minutes, known, youngest, sentence):
    """Prove the wording is stable, down to each possible filing minute.

    For an age a between x and y, cumulative closures C and the open share S
    bound the unscaled chance from both sides:

        (C(x + 7) - C(y)) / S(x) <= (C(a + 7) - C(a)) / S(a)
                                  <= (C(y + 7) - C(x)) / S(y).

    C is nondecreasing and S is nonincreasing. The ratio changes only at
    one day, and the maximum displayed tenth only decreases with age.
    A range whose two extreme wordings agree needs no more work. Otherwise
    bisect and ultimately use the original reader. This shortcut applies only
    to the checked counting method, with one weekday of filing throughout.
    """
    def exact(index):
        reading = method.read(service, minutes[index].to_pydatetime(), known)
        return reading.week is not None and open_screens.weekly_sentence(reading.week, reading.age) == sentence

    if type(method) is not OpenMethod:
        return all(exact(i) for i in range(len(minutes) - 1, 0, -1))
    curve = method.types[service]["weekday"][minutes[0].weekday()]
    edges, closed, transferred = method.edges, curve["closed"], curve["handed_off"]

    def shares(age):
        return open_screens.shares_at(edges, closed, transferred, age)

    def certified(start, end):
        if end - start < 4:
            return all(exact(i) for i in range(start, end + 1))
        # date_range enumerates real elapsed minutes, including on both DST days.
        x, y = (youngest + (len(minutes) - 1 - i) / 1440 for i in (end, start))
        cx, sx = shares(x)
        cy, sy = shares(y)
        # Stay on this weekday's curve. A near-empty risk set uses the
        # method's own all-service fallback and must be checked directly.
        if 1.0 >= sx >= sy > 1e-6 and cy >= cx:
            ratios = method.ratio(x - 1e-9), method.ratio(y + 1e-9)
            lower = max(0.0, (shares(x + open_screens.WEEK)[0] - cy) * min(ratios) / sx - 1e-7)
            upper = min(1.0, (shares(y + open_screens.WEEK)[0] - cx) * max(ratios) / sy + 1e-7)
            if (open_screens.weekly_sentence(lower, y + 1e-9) == sentence
                    and open_screens.weekly_sentence(upper, x - 1e-9) == sentence):
                return True
        middle = (start + end) // 2
        return certified(start, middle) and certified(middle + 1, end)

    return certified(1, len(minutes) - 1)
