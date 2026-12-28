"""Shared time, eligibility and response types. This module has no transport."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
import re
from zoneinfo import ZoneInfo


BOSTON = ZoneInfo("America/New_York")
UTC = timezone.utc
# Never use wording from a service excluded by the historical text protocol.
# The installed roster is also filtered against the full training exclusion list.
HELD_SERVICES = frozenset({"Illegal Graffiti", "Needle Pickup"})
BLOCKED_WINDOWS = (
    (date(2026, 11, 23), date(2026, 12, 22)),
    (date(2026, 12, 28), date(2027, 2, 21)),
)


class Refused(Exception):
    """An intentionally small vocabulary of errors, never arbitrary upstream content."""

    def __init__(self, reason: str = "unavailable"):
        if reason not in {"invalid", "unavailable", "restricted", "cooldown", "stale", "time", "consent"}:
            reason = "unavailable"
        super().__init__(reason)
        self.reason = reason


def check_date(day: date, now: datetime) -> None:
    if type(day) is not date or now.tzinfo is None or not date(2011, 1, 1) <= day <= now.astimezone(BOSTON).date():
        raise Refused("time")
    if any(start <= day <= end for start, end in BLOCKED_WINDOWS):
        raise Refused("restricted")


def date_field(raw: str, now: datetime) -> date:
    if type(raw) is not str or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", raw):
        raise Refused("time")
    try:
        day = date.fromisoformat(raw)
    except ValueError:
        raise Refused("time") from None
    check_date(day, now)
    return day


def local_instant(day: date, raw: str, now: datetime) -> datetime:
    check_date(day, now)
    if type(raw) is not str or not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", raw, re.ASCII):
        raise Refused("time")
    naive = datetime.fromisoformat(day.isoformat() + "T" + raw)
    first = naive.replace(tzinfo=BOSTON, fold=0).astimezone(UTC)
    other = naive.replace(tzinfo=BOSTON, fold=1).astimezone(UTC)
    if first != other or first > now or first.astimezone(BOSTON).replace(tzinfo=None) != naive:
        raise Refused("time")
    return first


@dataclass(frozen=True, repr=False, slots=True)
class Observation:
    service: str | None
    filed: datetime
    checked: datetime
    state: str
    words: str = ""
    updated: datetime | None = None
    source: str = "manual"
