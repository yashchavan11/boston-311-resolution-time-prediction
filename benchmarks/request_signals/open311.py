"""A polite, read-only client for the City's documented Open311 interface.

What it may do
--------------
Only the read calls the City documents at https://311.boston.gov/open311/docs
(read on 23 December 2026): service discovery, the service list, one
service definition, the request list and one request. It never sends a
write, never passes a key, and refuses any other path.

Rules it enforces, each taken from that documentation
-----------------------------------------------------
* "By default, all users of the Open311 API are limited to 10 requests per
  minute." The client spaces its calls ``MIN_INTERVAL_SECONDS`` apart
  (8 a minute), across every process that shares the same state folder.
* "if you receive an HTTP status response of 429 ... check the contents of
  the Retry-After header". A 429 is waited out for exactly that long (or a
  minute when the header is missing) and tried again, at most
  ``MAX_RETRIES_429`` times.
* A 401 or 403 is an access denial. The client writes a marker file and
  every later call, in any process, stops before it reaches the network.
  The marker is removed by hand, after someone has read why it is there.
* The request list returns at most 300 rows and date filters span at most
  90 days. Both are checked before a call is made.

What it keeps
-------------
A call log: when, which path, which filters, the status, the size and the
time taken. Nothing a resident wrote is logged. What a caller does with a
response is the caller's business. The collection scripts of this study
redact text in memory and keep no raw narrative (see ``private.py``).

The client sends a generic client name and no contact detail.
"""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from benchmarks.request_signals import pause

BASE_URL = "https://311.boston.gov/open311"
USER_AGENT = "open311-research-client/1.0"

DOCUMENTED_LIMIT_PER_MINUTE = 10
MIN_INTERVAL_SECONDS = 7.5          # 8 calls a minute, under the documented 10
MAX_RETRIES_429 = 3
MAX_PER_PAGE = 300
MAX_DATE_SPAN_DAYS = 90
TIMEOUT_SECONDS = 60

DATE_FILTERS = (("start_date", "end_date"), ("updated_after", "updated_before"))
ALLOWED_QUERY_KEYS = {"status", "service_code", "start_date", "end_date", "updated_after", "updated_before", "per_page", "page",
                      "service_request_id"}

_PATHS = (
    re.compile(r"^discovery\.json$"),
    re.compile(r"^v2/services\.json$"),
    re.compile(r"^v2/services/[A-Za-z0-9_\-:.]+\.json$"),
    re.compile(r"^v2/requests\.json$"),
    re.compile(r"^v2/requests/[A-Za-z0-9_\-]+\.json$"),
)


class AccessDenied(RuntimeError):
    """The server refused a read. Nothing more is sent until a person has looked at it."""


class RateLimited(RuntimeError):
    """Still answered 429 after waiting as long as the server asked, several times."""


class NotAllowed(ValueError):
    """A call outside the documented read interface was asked for."""


class ServerError(RuntimeError):
    """The server answered with a status this client does not expect. ``status`` holds it."""

    def __init__(self, status: int, path: str):
        super().__init__(f"HTTP {status} for {path}")
        self.status = int(status)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def retry_after_seconds(header: Optional[str], now: Optional[datetime] = None, default: float = 60.0, cap: float = 3600.0) -> float:
    """How long a 429 asks us to wait. The header is a number of seconds or an HTTP date."""
    if header is None or not str(header).strip():
        return default
    text = str(header).strip()
    try:
        seconds = float(text)
    except ValueError:
        try:
            moment = parsedate_to_datetime(text)
        except (TypeError, ValueError):
            return default
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        seconds = (moment - (now or _utc_now())).total_seconds()
    return float(min(max(seconds, 1.0), cap))


def check_call(path: str, params: Optional[Dict[str, Any]] = None) -> None:
    """Refuse anything that is not a documented read, before it is sent."""
    if not any(pattern.match(path) for pattern in _PATHS):
        raise NotAllowed(f"{path!r} is not one of the documented read calls")
    params = dict(params or {})
    unknown = set(params) - ALLOWED_QUERY_KEYS
    if unknown:
        raise NotAllowed(f"query keys {sorted(unknown)} are not used by this study")
    if "per_page" in params and not 1 <= int(params["per_page"]) <= MAX_PER_PAGE:
        raise NotAllowed(f"per_page must be between 1 and {MAX_PER_PAGE}")
    for first, last in DATE_FILTERS:
        if first in params and last in params:
            span = _parse_iso(params[last]) - _parse_iso(params[first])
            if span.total_seconds() < 0:
                raise NotAllowed(f"{first} is after {last}")
            if span.total_seconds() > MAX_DATE_SPAN_DAYS * 86400:
                raise NotAllowed(f"{first} to {last} spans more than {MAX_DATE_SPAN_DAYS} days")


def _parse_iso(text: str) -> datetime:
    moment = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


class Gate:
    """Spaces calls apart across processes, with a small file as the shared clock."""

    def __init__(self, folder: Path, min_interval: float = MIN_INTERVAL_SECONDS,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep):
        self.folder = Path(folder)
        self.min_interval = float(min_interval)
        self.clock = clock
        self.sleep = sleep
        self.stamp = self.folder / "last_call.txt"
        self.lock = self.folder / "gate.lock"

    def _acquire(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        waited = 0.0
        while True:
            try:
                os.close(os.open(str(self.lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                return
            except FileExistsError:
                try:
                    stale = self.clock() - self.lock.stat().st_mtime > 120
                except FileNotFoundError:
                    continue
                if stale:                                   # a process died while holding it
                    try:
                        self.lock.unlink()
                    except FileNotFoundError:
                        pass
                    continue
                self.sleep(0.2)
                waited += 0.2
                if waited > 600:
                    raise TimeoutError("could not take the Open311 call gate for ten minutes")

    def wait_turn(self) -> float:
        """Block until a call may be sent, and mark it as sent. Returns the seconds waited."""
        self._acquire()
        try:
            try:
                last = float(self.stamp.read_text().strip())
            except (FileNotFoundError, ValueError):
                last = 0.0
            wait = max(0.0, last + self.min_interval - self.clock())
            if wait > 0:
                self.sleep(wait)
            self.stamp.write_text(repr(self.clock()))
            return wait
        finally:
            try:
                self.lock.unlink()
            except FileNotFoundError:
                pass


Transport = Callable[[str, Dict[str, Any], Dict[str, str], float], Tuple[int, Dict[str, str], bytes]]


def _requests_transport(url: str, params: Dict[str, Any], headers: Dict[str, str], timeout: float) -> Tuple[int, Dict[str, str], bytes]:
    import requests
    response = requests.get(url, params=params, headers=headers, timeout=timeout, allow_redirects=False)
    return response.status_code, {k.lower(): v for k, v in response.headers.items()}, response.content


class Open311Client:
    """Read calls only, spaced apart, logged, and stopped for good by an access denial."""

    def __init__(self, state_folder: Path, transport: Optional[Transport] = None, min_interval: float = MIN_INTERVAL_SECONDS,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep, base_url: str = BASE_URL):
        self.state_folder = Path(state_folder)
        self.uses_network = transport is None          # a test hands in a stand-in; only the real thing is subject to the pause
        self.transport = transport or _requests_transport
        self.gate = Gate(self.state_folder, min_interval, clock, sleep)
        self.sleep = sleep
        self.clock = clock
        self.base_url = base_url.rstrip("/")
        self.denied_marker = self.state_folder / "ACCESS_DENIED"
        self.call_log = self.state_folder / "calls.jsonl"

    # -- the one way out to the network ------------------------------------------------
    def get(self, path: str, params: Optional[Dict[str, Any]] = None) -> Any:
        """One documented read call. Returns the parsed JSON, or ``None`` for a 404."""
        check_call(path, params)
        if self.uses_network:
            pause.require_not_paused("Reading through Open311")
        if self.denied_marker.exists():
            raise AccessDenied(f"an earlier call was refused ({self.denied_marker.read_text().strip()}); "
                               "nothing is sent until that marker has been read and removed by a person")
        params = {k: str(v) for k, v in (params or {}).items()}
        for attempt in range(MAX_RETRIES_429 + 1):
            self.gate.wait_turn()
            started = self.clock()
            status, headers, body = self.transport(f"{self.base_url}/{path}", params, {"User-Agent": USER_AGENT, "Accept": "application/json"},
                                                   TIMEOUT_SECONDS)
            entry = {"at_utc": _utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"), "path": _loggable_path(path), "params": _loggable_params(params),
                     "status": int(status), "bytes": len(body), "seconds": round(self.clock() - started, 3), "attempt": attempt}
            if status == 429:
                wait = retry_after_seconds(headers.get("retry-after"))
                entry["retry_after_seconds"] = wait
                self._log(entry)
                if attempt == MAX_RETRIES_429:
                    raise RateLimited(f"{path} was rate limited {MAX_RETRIES_429 + 1} times in a row")
                self.sleep(wait)
                continue
            self._log(entry)
            if status in (401, 403):
                self.state_folder.mkdir(parents=True, exist_ok=True)
                self.denied_marker.write_text(f"HTTP {status} for {_loggable_path(path)} at {entry['at_utc']}\n")
                raise AccessDenied(f"HTTP {status} for {_loggable_path(path)}: stopping all Open311 calls")
            if status == 404:
                return None
            if status != 200:
                raise ServerError(status, _loggable_path(path))
            return json.loads(body.decode("utf-8"))
        raise RateLimited(path)

    def _log(self, entry: Dict[str, Any]) -> None:
        self.state_folder.mkdir(parents=True, exist_ok=True)
        with open(self.call_log, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")

    # -- the documented calls ----------------------------------------------------------
    def discovery(self) -> Any:
        return self.get("discovery.json")

    def services(self) -> Any:
        return self.get("v2/services.json")

    def service_definition(self, service_code: str) -> Any:
        return self.get(f"v2/services/{service_code}.json")

    def requests(self, **filters: Any) -> Any:
        return self.get("v2/requests.json", filters)

    def request(self, service_request_id: str) -> Any:
        return self.get(f"v2/requests/{service_request_id}.json")

    def calls_made(self) -> int:
        if not self.call_log.exists():
            return 0
        with open(self.call_log, encoding="utf-8") as handle:
            return sum(1 for _ in handle)


def _loggable_path(path: str) -> str:
    """The path with a single request's identifier masked: case numbers stay out of logs."""
    return re.sub(r"^(v2/requests/)[^/]+(\.json)$", r"\1<id>\2", path)


def _loggable_params(params: Dict[str, str]) -> Dict[str, str]:
    return {k: ("<id>" if k == "service_request_id" else v) for k, v in params.items()}
