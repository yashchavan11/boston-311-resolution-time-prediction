"""A fixed-origin relay for the public filing grid. No visitor input or model.

Keep one Board (or BoardReader) per gateway process. A new process knows only
the current TLS response unless given an independent release digest. The
browser must also enforce its own elapsed-time, expiry and rollback checks.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime, parsedate_to_datetime
import hashlib
import http.client
import json
import math
import re
import ssl
import threading
import time


HOST = "yashchavan11.github.io"
PATH = "/boston-311-state/decisions.json"
LIMIT = 128 * 1024
TTL = 30
DEADLINE = 8
UTC = timezone.utc
CLOCK = "%Y-%m-%dT%H:%M:%SZ"
STEP = timedelta(minutes=5)
MAX_AGE = timedelta(hours=36)
UNAVAILABLE = "Filing board unavailable"

DURATIONS = frozenset((
    "Improper Trash Storage", "Missed Waste Pick-up", "Needle Pickup",
    "Sticker Request", "Trash Placed Out Early",
))
FREQUENCIES = frozenset((
    "Construction Debris", "Dead Animal General", "Domestic Animal Issue", "Fallen Tree or Branches",
    "Illegal Dumping or Disposal", "Illegal Parking", "Illegally Blocked Sidewalk", "Litter & Debris",
    "Other", "Overflowing Trash", "Park Groundskeeping", "Pothole", "Pruning Request", "Sidewalk Repair",
    "Street Light Outage", "Utility Contractor Complaints", "Wild Animal Issue",
))
HELD = "Illegal Graffiti"
SERVICES = tuple(sorted(DURATIONS | FREQUENCIES | {HELD}))
SHARES = frozenset(f"f{h}-{n}" for h in (1, 3, 7) for n in range(11))
TIMES = frozenset([f"h{i}" for i in range(20)] + [f"d{i}" for i in range(1, 14)] + ["w2"])


def _require(ok):
    if not ok:
        raise ValueError(UNAVAILABLE)


def _now():
    return datetime.now(UTC)


def _time(value):
    _require(type(value) is str and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", value))
    stamp = datetime.strptime(value, CLOCK).replace(tzinfo=UTC)
    _require(stamp.strftime(CLOCK) == value)
    return stamp


def _unique(pairs):
    obj = dict(pairs)
    _require(len(obj) == len(pairs))
    return obj


def _pin(value):
    _require(type(value) is str and re.fullmatch("[0-9a-f]{64}", value) and value != "0" * 64)


@dataclass(frozen=True, slots=True, repr=False)
class _Grid:
    source: datetime
    start: datetime
    end: datetime
    rows: tuple
    raw: bytes


def _verified_grid(raw, expected, now):
    _require(type(raw) is bytes and 0 < len(raw) <= LIMIT)
    if expected is not None:
        _pin(expected)
        _require(hashlib.sha256(raw).hexdigest() == expected)
    data = json.loads(raw.decode("ascii"), object_pairs_hook=_unique)
    _require(type(data) is dict and set(data) == {"schema", "source_utc", "start_utc", "end_utc", "services"})
    _require(type(data["schema"]) is int and data["schema"] == 1)
    source, start, end = (_time(data[key]) for key in ("source_utc", "start_utc", "end_utc"))
    _require(source.second == 0 and source <= start < end <= source + MAX_AGE)
    _require(all(t.minute % 5 == 0 and t.second == 0 for t in (start, end)))
    _require(now.utcoffset() == timedelta(0) and start <= now < end)
    rows = data["services"]
    _require(type(rows) is dict and tuple(sorted(rows)) == SERVICES)
    offered = False
    for name, values in rows.items():
        _require(type(values) is list and len(values) == (end - start) // STEP)
        for value in values:
            _require(type(value) is str)
            if value != "x":
                _require(name != HELD and (value in SHARES or (name in DURATIONS and value in TIMES)))
                offered = True
    _require(offered)
    canonical = json.dumps(data, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":"))
    _require(canonical.encode("ascii") == raw)
    return _Grid(source, start, end, tuple(tuple(rows[name]) for name in SERVICES), raw)


class _History:
    """Keep the high-water mark across failures. Never use it as an expired fallback."""
    def __init__(self):
        self.latest = None
        self.conflict = False

    def accept(self, new):
        old = self.latest
        if old is not None:
            _require(new.source >= old.source and new.start >= old.start)
            if new.source == old.source:
                _require(not self.conflict)
                if new.start == old.start:
                    compatible = new.raw == old.raw
                else:
                    skip = (new.start - old.start) // STEP
                    compatible = new.end <= old.end and all(
                        x == "x" or x == earlier[i + skip]
                        for earlier, current in zip(old.rows, new.rows)
                        for i, x in enumerate(current)
                    )
                if not compatible:
                    self.conflict = True
                    raise ValueError(UNAVAILABLE)
        self.latest = new
        self.conflict = False


def _one(headers, name, default=None):
    values = headers.get_all(name, [])
    _require(len(values) <= 1)
    return values[0] if values else default


def _download():
    # No redirects, browser headers, proxies, cookies or secret configuration.
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.load_default_certs(ssl.Purpose.SERVER_AUTH)
    conn = http.client.HTTPSConnection(HOST, timeout=4, context=context)
    try:
        conn.request("GET", PATH, headers={"Accept": "application/json", "Accept-Encoding": "identity",
                                          "Cache-Control": "no-cache", "User-Agent": "IndependentFilingReader/1.0"})
        reply = conn.getresponse()
        headers = reply.headers
        _require(reply.status == 200 and not any(k in headers for k in
                 ("Location", "Content-Range", "Set-Cookie")))
        kind = _one(headers, "Content-Type", "").lower()
        _require(re.fullmatch(r'application/json(?:\s*;\s*charset=(?:utf-8|us-ascii|"utf-8"|"us-ascii"))?', kind))
        _require(_one(headers, "Content-Encoding", "identity").lower() == "identity")
        size = _one(headers, "Content-Length")
        transfer = _one(headers, "Transfer-Encoding")
        _require(transfer is None or (transfer.lower() == "chunked" and size is None))
        _require(size is None or (re.fullmatch("[0-9]{1,8}", size) and 0 < int(size) <= LIMIT))
        date, age = _one(headers, "Date"), _one(headers, "Age", "0")
        raw = reply.read(LIMIT + 1)
        _require(0 < len(raw) <= LIMIT and (size is None or len(raw) == int(size)))
        return raw, date, age
    finally:
        conn.close()


def _expiry(date, age, now):
    """Allow a CDN to retain or restamp Date. Every plausible time must agree."""
    _require(type(date) is str and len(date) == 29 and re.fullmatch("[0-9]{1,8}", age))
    stamp = parsedate_to_datetime(date)
    _require(format_datetime(stamp, usegmt=True) == date and int(age) < 36 * 3600)
    readings = [t for t in (stamp, stamp + timedelta(seconds=int(age))) if abs((t-now).total_seconds()) <= 30]
    slot = now.replace(minute=(now.minute // 5) * 5, second=0, microsecond=0)
    _require(readings and all(slot <= t < slot + STEP for t in readings))
    # Reconfirm at a slot boundary even if this process has a warm cache.
    ttl = min(TTL, (slot + STEP - max(now, *readings)).total_seconds())
    return now + timedelta(seconds=ttl), ttl


class Board:
    """Synchronous, single-flight reader. Use a dedicated worker from an async gateway."""
    def __init__(self, *, expected_digest: str | None = None):
        if expected_digest is not None:
            _pin(expected_digest)
        self.expected = expected_digest
        self._gate = threading.Lock()
        self._history = _History()
        self._last = None
        self._cache = None
        self._retry = None

    def _clock(self):
        now, tick = _now(), time.monotonic()
        _require(now.utcoffset() == timedelta(0) and math.isfinite(tick))
        if self._last:
            wall, prior = self._last
            _require(now >= wall and tick >= prior)
            if abs((now - wall).total_seconds() - (tick - prior)) > 5:
                self._last = now, tick
                raise ValueError(UNAVAILABLE)
        self._last = now, tick
        return now, tick

    def get(self) -> bytes:
        return self._read()[0]

    def _read(self):
        _require(self._gate.acquire(blocking=False))
        try:
            now, tick = self._clock()
            if self._cache:
                raw, boundary, deadline = self._cache
                if now < boundary and tick < deadline:
                    return self._cache
            self._cache = None
            _require(self._retry is None or tick >= self._retry)
            self._retry = tick + 3
            raw, date, age = _download()
            now, received = self._clock()
            boundary, ttl = _expiry(date, age, now)
            grid = _verified_grid(raw, self.expected, now)
            finished, elapsed = self._clock()
            _require(elapsed - tick < DEADLINE and elapsed < received + ttl and finished < boundary)
            self._history.accept(grid)
            self._cache = grid.raw, boundary, received + ttl
            self._retry = None
            return self._cache
        except Exception:
            self._cache = None
            raise ValueError(UNAVAILABLE) from None
        finally:
            self._gate.release()


class BoardReader:
    """One optional async slot independent of the inference queue. Takes no request data."""
    def __init__(self, fetch=None):
        self._fetch = Board()._read if fetch is None else fetch
        self._guard = None if fetch is None else _History()
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._gate = threading.Lock()
        self._closed = False

    def _run(self):
        if self._guard is None:
            return self._fetch()
        raw = self._fetch()
        grid = _verified_grid(raw, None, _now())
        self._guard.accept(grid)
        return raw, grid.end, time.monotonic() + TTL

    async def read(self) -> bytes:
        _require(not self._closed and self._gate.acquire(blocking=False))
        future = None
        try:
            start, tick = _now(), time.monotonic()
            future = self._pool.submit(self._run)
            wrapped = asyncio.wrap_future(future)
            wrapped.add_done_callback(lambda f: None if f.cancelled() else f.exception())
            done, _ = await asyncio.wait((wrapped,), timeout=DEADLINE)
            _require(done and not self._closed)
            raw, boundary, deadline = wrapped.result()
            _require(start <= _now() < boundary and tick <= time.monotonic() < min(deadline, tick + DEADLINE))
            return raw
        except Exception:
            raise ValueError(UNAVAILABLE) from None
        finally:
            if future is None:
                self._gate.release()
            else:
                future.add_done_callback(lambda _: self._gate.release())

    def close(self):
        self._closed = True
        self._pool.shutdown(wait=False, cancel_futures=True)
