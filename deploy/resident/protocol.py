"""Narrow wire format shared by the public reader and the private model.

An inference request describes an uninterrupted, open queue. The City
reference and the response from Boston stay on the visitor's device.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from zoneinfo import ZoneInfo


BOSTON = ZoneInfo("America/New_York")
UTC = timezone.utc
CONTRACT = "610ee619e62e21fb283f25ce1ff24f482742f11c66c8f9dde17168771dbbda66"
VERSION = int(CONTRACT[:8], 16)
MAX_BYTES = 1400
MAX_WORDS = 230
SLOT = 300
MONTH = 30 * 86400
MAX_AGE = 90
# This list is checked against the protected runtime at startup. It contains
# labels, never training counts, credentials or arbitrary submitted strings.
SERVICES = (
    "Abandoned Vehicles", "Broken Park Equipment", "Construction Debris", "Dead Animal General",
    "Domestic Animal Issue", "Fallen Tree or Branches", "Illegal Dumping or Disposal", "Illegal Parking",
    "Illegally Blocked Sidewalk", "Improper Trash Storage", "Install New Signal", "Litter & Debris",
    "Missed Waste Pick-up", "Missing / Knocked Down Sign", "New / Modified Sign Request", "Overflowing Trash",
    "Overgrown Weeds", "Park Groundskeeping", "Pothole", "Pruning Request", "Sidewalk Repair", "Sticker Request",
    "Street Light Other", "Street Light Outage", "Traffic Signal Request", "Trash Placed Out Early",
    "Tree or Stump Removal", "Unauthorized Signage", "Utility Contractor Complaints", "Wild Animal Issue",
)


class Invalid(ValueError):
    def __init__(self):
        super().__init__("Unavailable")


def accept(condition):
    if not condition:
        raise Invalid()


def compact(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=True, allow_nan=False, sort_keys=True).encode("ascii")


def at(value):
    return datetime.fromtimestamp(value, UTC)


def checked_vocabulary(words):
    # A changed order needs a new contract, including for already open tabs.
    actual = hashlib.sha256(compact([SERVICES, words, MAX_WORDS])).hexdigest()
    accept(actual == CONTRACT)
    return actual


# Public labels only. Zero denotes a deliberate blank. The citywide catch-all
# and coordinates are never valid geographic categories.
NEIGHBORHOODS = (
    "Allston", "Back Bay", "Bay Village", "Beacon Hill", "Brighton", "Charlestown", "Chinatown",
    "Dorchester", "Downtown", "East Boston", "Fenway", "Hyde Park", "Jamaica Plain", "Leather District",
    "Longwood", "Mattapan", "Mission Hill", "North End", "Roslindale", "Roxbury", "South Boston",
    "South Boston Waterfront", "South End", "West End", "West Roxbury",
)
RESIDENT_SCHEMA = hashlib.sha256(compact([
    CONTRACT, "open-report-v2", NEIGHBORHOODS, [7, 1], [0, 3600, MONTH], "state-method-tenth-days-area",
    "minilm-ordered-terms", "remaining-language", "first-hour-area-only",
])).hexdigest()
RESIDENT_VERSION = int(RESIDENT_SCHEMA[:8], 16)
accept(RESIDENT_VERSION != VERSION)


@dataclass(frozen=True, slots=True, repr=False)
class Features:
    service: int
    slot: int
    age: int
    consent: bool
    terms: tuple[int, ...]
    area: int | None = None

    def data(self):
        parts = [self.service, self.slot, self.age, self.consent, list(self.terms)]
        return compact([VERSION, *parts] if self.area is None else [RESIDENT_VERSION, *parts, self.area])


def validate(raw: bytes, now: int, vocabulary_size: int) -> Features:
    """No names, user IDs, credentials, hidden fields or URLs. Deliberately no strings."""
    accept(type(raw) is bytes and 0 < len(raw) <= MAX_BYTES)
    accept(type(now) is int and 0 < now < 4102444800 and type(vocabulary_size) is int and 0 < vocabulary_size < 1000)
    accept(raw.count(b"[") == raw.count(b"]") == 2 and
           re.fullmatch(rb"\[[0-9]{1,10},[0-9]{1,2},[0-9]{7,8},[0-9]{1,7},(?:true|false),\[(?:[0-9]{1,3}(?:,[0-9]{1,3})*)?\](?:,[0-9]{1,2})?\]", raw))
    try:
        version, service, slot, age, consent, words, *extra = json.loads(raw)
    except (TypeError, ValueError, RecursionError):
        raise Invalid() from None
    accept(vocabulary_size == 660 and 0 <= service < len(SERVICES))
    area = None
    if version == RESIDENT_VERSION:
        accept(len(extra) == 1 and type(extra[0]) is int and 0 <= extra[0] <= len(NEIGHBORHOODS))
        area = extra[0]
        accept(age < 3600 or area == 0)
    else:
        accept(version == VERSION and not extra and age >= 300)
    accept(0 <= age <= MONTH and 0 <= slot < 4102444800 // SLOT)
    # Five-minute filing slot plus elapsed seconds are potentially identifying.
    # Never retain them. Allow slot rounding and time spent fetching two responses.
    accept(-10 <= now - (slot * SLOT + age) <= SLOT + MAX_AGE)
    opened = at(slot * SLOT)
    day = opened.astimezone(BOSTON).date().isoformat()
    # A dedicated serving rule, independent of the offline research calendar.
    # Everything at or before the completed holdout stays ineligible.
    accept(day >= "2026-12-23")
    accept(type(consent) is bool and (version == RESIDENT_VERSION or age < 3600 or not consent))
    accept(len(words) <= MAX_WORDS and (consent or not words))
    accept(all(type(i) is int and 0 <= i < vocabulary_size for i in words))
    parsed = Features(service, slot, age, consent, tuple(words), area)
    accept(parsed.data() == raw)
    return parsed


def route_name(features):
    if features.age >= 3600:
        return "remaining-language" if features.terms else "remaining"
    if not features.consent:
        return "structured"
    return "language" if features.terms else "missing"


def checked_answer(raw: bytes, features: Features):
    """A single tenth, its method, and only the negotiated deadline and area-use flag."""
    accept(type(raw) is bytes and 0 < len(raw) < 96)
    if raw == b'{"state":"limited"}':
        return raw
    try:
        item = json.loads(raw)
    except (TypeError, ValueError, RecursionError, UnicodeError):
        raise Invalid() from None
    keys = {"state", "method", "tenth"}
    if features.area is not None:
        keys.update(("days", "area"))
    accept(type(item) is dict and set(item) == keys and item["state"] == "ready")
    if features.area is not None:
        accept(0 <= features.age <= MONTH and type(item["days"]) is int and item["days"] in (1, 7))
        if features.age >= 3600:
            accept(item["days"] == 7 and features.area == 0)
        accept(type(item["area"]) is bool and (not item["area"] or features.area > 0))
        if item["days"] == 1:
            accept((not features.area or item["area"]) and (not features.consent or features.terms))
    maximum = 9 if features.age < 86400 else 6 if features.age <= 72 * 3600 else 3
    accept(type(item["tenth"]) is int and 1 <= item["tenth"] <= maximum)
    accept(item["method"] == route_name(features) and compact(item) == raw)
    return raw


async def read_body(scope, receive):
    def header(name):
        fields = [v for k, v in scope.get("headers", ()) if k.lower() == name]
        accept(len(fields) <= 1)
        return fields[0] if fields else None

    accept(header(b"content-type") == b"application/json")
    accept(all(header(k) is None for k in (b"transfer-encoding", b"content-encoding", b"expect")))
    length = header(b"content-length")
    accept(length and re.fullmatch(rb"[1-9][0-9]{0,3}", length) and int(length) <= MAX_BYTES)
    chunks = bytearray()
    for _ in range(16):
        event = await receive()
        accept(event["type"] == "http.request")
        block = event.get("body", b"")
        accept(len(chunks) + len(block) <= int(length))
        chunks.extend(block)
        if not event.get("more_body", False):
            break
    else:
        raise Invalid()
    accept(len(chunks) == int(length))
    return bytes(chunks)
