"""Single-request, read-only boundary for the owner-operated localhost companion.

The status service takes no arbitrary URL and has no listing, search, retry,
attachment or redirect capability. A public reference is not authentication.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import http.client
import json
import re
import ssl
import threading
import time
from zoneinfo import ZoneInfo


BOSTON = ZoneInfo("America/New_York")
UTC = timezone.utc
CITY = "311.boston.gov"
PAGES = "yashchavan11.github.io"
CITY_PATH = "/open311/v2/requests/"
BETA_PATH = "/boston-311-state/decisions.json"
# Never use wording from a service excluded by the historical text protocol.
# The installed roster is also filtered against the full training exclusion list.
HELD_SERVICES = frozenset({"Illegal Graffiti", "Needle Pickup"})
MAX_AGE_SECONDS = 90
TIMEOUT_SECONDS = 12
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


def connection(host, timeout):
    if host not in (CITY, PAGES):
        raise Refused()
    # Explicit certificate validation without implicit proxy or key-log settings.
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.load_default_certs(ssl.Purpose.SERVER_AUTH)
    return http.client.HTTPSConnection(host, timeout=timeout, context=ctx)


def canonical(raw: str) -> str:
    if type(raw) is not str or not raw.isascii() or len(raw) > 32:
        raise Refused("invalid")
    token = raw.strip().upper()
    current = re.fullmatch(r"(?:BCS[- ]?)?([0-9]{6,8})", token)
    if current and int(current[1]):
        return f"BCS-{int(current[1]):08d}"
    if re.fullmatch(r"[0-9]{12}", token) and int(token):
        return token
    if re.fullmatch(r"[0-9]{2}-[0-9]{5,10}", token) and int(token[3:]):
        return token
    raise Refused("invalid")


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


def instant(s: str) -> datetime:
    if type(s) is not str or len(s) > 40:
        raise Refused()
    try:
        parsed = datetime.fromisoformat(s)
        if parsed.tzinfo is None:
            raise Refused()
        return parsed.astimezone(UTC)
    except (ValueError, OverflowError):
        raise Refused() from None


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise Refused()
        result[key] = value
    return result


def rejected_constant(_name):
    raise Refused()


def public_fields(record: dict) -> bool:
    ext = record.get("extended_attributes")
    if ext is None:
        ext = {}
    if type(ext) is not dict:
        return False
    for part in (record, ext):
        for key in ("private", "is_private", "hidden", "is_hidden", "sensitive", "blocked", "internal",
                    "confidential", "redacted", "deleted"):
            if key in part and part[key] not in (0, False, "0", "false", "False"):
                return False
        for key in ("public", "is_public", "is_shared", "shared"):
            if key in part and part[key] not in (1, True, "1", "true", "True"):
                return False
    return True


@dataclass(frozen=True, repr=False, slots=True)
class Observation:
    service: str | None
    filed: datetime
    checked: datetime
    state: str
    words: str = ""
    updated: datetime | None = None
    source: str = "manual"


def read_case(body: bytes, requested: str, declared: date, observed: datetime, roster: frozenset[str],
              clean, *, include_text: bool) -> Observation:
    """Return only the status, clocks, a known service and an optional minimized text input."""
    check_date(declared, observed)
    if not isinstance(body, bytes) or not 0 < len(body) <= 524288:
        raise Refused()
    try:
        data = json.loads(body, object_pairs_hook=unique, parse_constant=rejected_constant)
    except (ValueError, UnicodeError, RecursionError):
        raise Refused() from None
    if type(data) is list and len(data) == 1:
        data = data[0]
    if type(data) is not dict:
        raise Refused()
    opened = instant(data.get("requested_datetime"))
    # A mistaken identifier must never reveal an unexpected or protected filing.
    # Do not use the status or text if the opening and local declaration disagree.
    if opened > observed or opened.astimezone(BOSTON).date() != declared:
        raise Refused()
    if data.get("service_request_id") != requested or not public_fields(data):
        raise Refused()
    service = data.get("service_name")
    if type(service) is not str or service not in roster:
        service = None
    change = data.get("updated_datetime")
    updated = instant(change) if change is not None else None
    if updated and (updated < opened or updated > observed):
        raise Refused()
    raw = data.get("status")
    state = {
        "open": "open", "in_progress": "open", "in progress": "open",
        "closed": "closed", "transferred": "transferred", "reopened": "reopened",
    }.get(raw.strip().lower(), "unknown") if type(raw) is str else "unknown"
    transferred = state == "transferred"
    reopened = state == "reopened"
    ambiguous = False
    for part in (data, data.get("extended_attributes") or {}):
        for name in ("transferred", "reopened"):
            if name not in part:
                continue
            val = part[name]
            if val in (1, True, "1", "true", "True"):
                if name == "transferred":
                    transferred = True
                else:
                    reopened = True
            elif val not in (0, False, "0", "false", "False"):
                ambiguous = True
        if "times_reopened" in part:
            count = str(part["times_reopened"])
            if not re.fullmatch(r"[0-9]{1,6}", count):
                ambiguous = True
            elif int(count) > 0:
                reopened = True
        reopened = reopened or bool(part.get("reopened_at"))
        transferred = transferred or bool(part.get("transferred_at"))
    if transferred and reopened:
        state = "unknown"
    elif transferred:
        state = "transferred"
    elif reopened and state == "open":
        state = "reopened"
    elif ambiguous and state == "open":
        state = "unknown"
    # Absence of a reopen field is never proof of continuity. That is a
    # separate required declaration in the request handler.
    words = ""
    elapsed = (observed - opened).total_seconds()
    if include_text and service and state == "open" and service not in HELD_SERVICES and 300 <= elapsed < 3600:
        words = clean(data.get("description"))
    return Observation(service, opened, observed, state, words, updated, "city")


class Limiter:
    """Small, process-wide budgets for one local user. Holds no identifiers."""

    def __init__(self):
        self.lock = threading.Lock()
        self.times = deque()
        self.after = 0.0

    def take(self):
        now = time.monotonic()
        with self.lock:
            while self.times and self.times[0] <= now - 3600:
                self.times.popleft()
            if (now < self.after or len(self.times) >= 20 or
                    sum(t > now - 60 for t in self.times) >= 4 or
                    (self.times and now - self.times[-1] < 3)):
                raise Refused("cooldown")
            self.times.append(now)

    def pause(self, value: str | None):
        try:
            wait = int(value) if value and value.isdecimal() else (parsedate_to_datetime(value or "").timestamp() - time.time())
        except (TypeError, ValueError, OSError, OverflowError):
            wait = 900
        with self.lock:
            self.after = max(self.after, time.monotonic() + max(60, wait))


def safe_body(resp, now: datetime, limit: int) -> bytes:
    if (resp.status != 200 or resp.getheader("Content-Encoding", "identity") != "identity" or
            resp.getheader("Content-Type", "").split(";")[0].strip().lower() != "application/json"):
        raise Refused()
    try:
        issued = parsedate_to_datetime(resp.getheader("Date", ""))
        lag = int(resp.getheader("Age", "0"))
        length = int(resp.getheader("Content-Length", "-1"))
        if issued.tzinfo is None or lag < 0:
            raise Refused("stale")
        elapsed = (now - issued).total_seconds()
        if elapsed < -5 or min(abs(elapsed), abs(elapsed - lag)) > MAX_AGE_SECONDS:
            raise Refused("stale")
        if limit > 131072 and max(lag, elapsed) > MAX_AGE_SECONDS:
            raise Refused("stale")
        if not -1 <= length <= limit:
            raise Refused()
        result = resp.read(limit + 1)
        if not 0 < len(result) <= limit or (length >= 0 and length != len(result)):
            raise Refused()
        return result
    except (ValueError, TypeError, OSError, OverflowError):
        raise Refused() from None


class SingleCase:
    """One direct HTTPS GET per explicit lookup. No proxies, redirects, retries or credentials."""

    def __init__(self, roster, clean, *, enabled=False):
        if type(enabled) is not bool:
            raise ValueError("Use an explicit lookup setting.")
        self.roster = frozenset(roster)
        self.clean = clean
        self.enabled = enabled
        self.rate = Limiter()
        self.gate = threading.Lock()

    def check(self, raw, day, permission, original, use_words, now=None):
        if not self.enabled or permission is not True:
            raise Refused("consent")
        clock = now or datetime.now(UTC)
        entered = date_field(day, clock)
        key = canonical(raw)
        if not self.gate.acquire(blocking=False):
            raise Refused("cooldown")
        try:
            self.rate.take()
            conn = connection(CITY, TIMEOUT_SECONDS)
            try:
                conn.request("GET", CITY_PATH + key + ".json", headers={
                    "Accept": "application/json", "Accept-Encoding": "identity", "Cache-Control": "no-cache",
                    "User-Agent": "Boston311IndependentLocalReader/1.0 (user-initiated status check)",
                })
                reply = conn.getresponse()
                if reply.status in (401, 403, 429, 451):
                    self.rate.pause(reply.getheader("Retry-After"))
                    raise Refused("cooldown")
                checked = now or datetime.now(UTC)
                payload = safe_body(reply, checked, 524288)
                issued = parsedate_to_datetime(reply.getheader("Date"))
                observed = min(checked, issued, checked - timedelta(seconds=int(reply.getheader("Age", "0"))))
                return read_case(payload, key, entered, observed.astimezone(UTC), self.roster, self.clean,
                                 include_text=original is True and use_words is True)
            finally:
                conn.close()
        except Refused:
            raise
        except Exception:
            raise Refused() from None
        finally:
            self.gate.release()
