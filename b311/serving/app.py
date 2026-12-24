"""The web service: a small versioned API and the pages that use it.

Run locally::

    python -m b311.serving.app --bundle bundles/current

Design rules
------------
* A prediction never triggers a download from the City. Everything comes
  from a bundle that was verified when it was loaded.
* Training and scheduled jobs run elsewhere, never in this process.
* Nothing a visitor types is logged. Access lines hold the route, the
  status and the time taken. Unknown inputs are counted, not recorded.
* Using this estimator never files a 311 request.

Configuration (environment variables; secrets belong in the host's secret store)
--------------------------------------------------------------------------------
B311_BUNDLE_DIR          folder holding a bundle to start from (optional when a download address is set)
B311_BUNDLE_URL          https address of the folder the scheduled job publishes to
B311_BUNDLE_FOLDER       instead of an address: a local folder the job publishes to (same signature and hash checks)
B311_BUNDLE_RELEASE      instead of an address: a release of the private repository below, read with the read-only token.
                         For a staging copy whose bundle is not public (same signature and hash checks)
B311_BUNDLE_KEY          the key the job signs bundles with (secret)
B311_BUNDLE_CACHE        where downloaded bundles are unpacked (default: a temporary folder)
B311_REFRESH_SECONDS     how often to look for a new bundle (default 600)
B311_ADMIN_TOKEN         token for /admin and the operator page (secret)
B311_CLIENT_ADDRESS_HEADER  a header in which the host's own edge states the visitor's address, and which a visitor cannot
                         supply (on Render: cf-connecting-ip, set by Cloudflare, which refuses a request that brings its own).
                         When set and present, requests are counted per that address. See client_of
B311_TRUSTED_PROXY_HOPS  number of proxies in front of the service, for rate limiting by client address when no such header is set
B311_RATE_LIMIT          predictions per minute per client (default 60)
B311_ALLOWED_ORIGINS     which web pages may read the public API from a browser. Default "*": any page, since the API is public,
                         read-only and uses no cookies. A comma-separated list of addresses narrows it. The /admin routes are never opened
B311_FRESHNESS_HOURS     /api/v1/freshness answers 503 when the City data is older than this (default 36)
B311_STATE_REPO          private repository (owner/name) that holds the monitoring summary, for the operator page (optional)
B311_STATE_READ_TOKEN    a token that can read that repository and nothing else (secret, optional)
B311_NOINDEX             "1" asks search engines not to list this host. Set on the API's own host, whose pages duplicate the
                         separately hosted front end, and on any staging copy
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import ipaddress
import logging
import os
import json
import secrets
import tempfile
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import pandas as pd
from fastapi import FastAPI, Header, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from b311 import __version__
from b311.bundle import BundleError, load_bundle
from b311.clock import BOSTON_TZ
from b311.serving import public
from b311.serving.fetch import Refresher, folder_reader, http_reader, private_release_reader
from b311.serving.predictor import (
    EXPIRED_AFTER_HOURS, OFFICIAL_311_URL, STALE_AFTER_HOURS, TIME_STEP_MINUTES, Predictor, UnknownOption, boston_now, load_floor, release_check,
)

STATIC = Path(__file__).resolve().parent / "static"
API = "/api/v1"
MAX_TIME_SHIFT_HOURS = 36.0
WARM_AHEAD_SECONDS = 90.0         # the next step's answers are started this long before the step begins
LATENCY_BUCKETS_MS = (5, 10, 25, 50, 100, 250, 500, 1000, 2500)

log = logging.getLogger("b311.serving")


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, field: Optional[str] = None, headers: Optional[Dict[str, str]] = None):
        self.status, self.code, self.message, self.field, self.headers = status, code, message, field, headers or {}


ERRORS = {
    "unknown_service": (422, "The issue type is not in the list returned by /api/v1/options."),
    "unknown_neighborhood": (422, "The neighborhood is not in the list returned by /api/v1/options."),
    "invalid_time": (422, f"'at' must be a Boston local time within {int(MAX_TIME_SHIFT_HOURS)} hours of now, such as 2026-12-22T09:30:00."),
    "time_needs_token": (403, "A time other than now can be asked about only with the administrator token. Leave 'at' out to ask about now."),
    "missing_service": (422, "The 'service' parameter is required."),
    "input_too_long": (422, "A parameter is longer than allowed."),
    "rate_limited": (429, "Too many requests. Try again shortly."),
    "not_ready": (503, "No verified model bundle is loaded."),
    "forbidden": (403, "This operation needs a valid administrator token."),
    "reload_failed": (409, "The new bundle failed its checks. The previous bundle is still serving."),
    "not_found": (404, "No such resource."),
}


class RateLimiter:
    """Sliding-window limit per client. Keys are salted hashes kept in memory only."""

    def __init__(self, limit: int, window_seconds: float = 60.0, clock=time.monotonic):
        self.limit, self.window, self.clock = limit, window_seconds, clock
        self.salt = secrets.token_bytes(16)
        self.hits: Dict[str, Deque[float]] = defaultdict(deque)
        self.lock = threading.Lock()

    def key(self, client: str) -> str:
        return hashlib.sha256(self.salt + client.encode("utf-8", "replace")).hexdigest()[:24]

    def allow(self, client: str) -> Optional[float]:
        """Return None when allowed, or the number of seconds to wait."""
        now = self.clock(); key = self.key(client)
        with self.lock:
            window = self.hits[key]
            while window and now - window[0] >= self.window:
                window.popleft()
            if len(window) >= self.limit:
                return max(0.0, self.window - (now - window[0]))
            window.append(now)
            if len(self.hits) > 50_000:      # bound memory under a flood of distinct clients
                for stale in [k for k, v in self.hits.items() if not v or now - v[-1] >= self.window][:10_000]:
                    self.hits.pop(stale, None)
            return None


class Metrics:
    """Counts only. Nothing identifying a visitor or a request's content is kept."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.started = time.time()
        self.requests: Dict[str, int] = defaultdict(int)
        self.latency: Dict[str, list] = defaultdict(lambda: [0] * (len(LATENCY_BUCKETS_MS) + 1))
        self.counters: Dict[str, int] = defaultdict(int)

    def observe(self, route: str, status: int, millis: float) -> None:
        with self.lock:
            self.requests[f"{route} {status}"] += 1
            bucket = next((i for i, edge in enumerate(LATENCY_BUCKETS_MS) if millis <= edge), len(LATENCY_BUCKETS_MS))
            self.latency[route][bucket] += 1

    def count(self, name: str) -> None:
        with self.lock:
            self.counters[name] += 1

    def quantile_ms(self, route: str, q: float) -> Optional[float]:
        counts = self.latency.get(route)
        if not counts or sum(counts) == 0:
            return None
        target, running = q * sum(counts), 0
        for i, c in enumerate(counts):
            running += c
            if running >= target:
                return float(LATENCY_BUCKETS_MS[i]) if i < len(LATENCY_BUCKETS_MS) else float("inf")
        return None

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            route = f"{API}/predictions"
            return {
                "uptime_seconds": round(time.time() - self.started, 1),
                "requests": dict(self.requests),
                "counters": dict(self.counters),
                "latency_buckets_ms": list(LATENCY_BUCKETS_MS) + ["more"],
                "latency_counts": {k: list(v) for k, v in self.latency.items()},
                "prediction_latency_ms_upper_bound": {"p50": self.quantile_ms(route, 0.5), "p95": self.quantile_ms(route, 0.95)},
            }


class Service:
    """Holds the current predictor and swaps it only for a bundle that passes its checks."""

    def __init__(self, bundle_dir: Optional[Path], pinned_manifest_sha256: Optional[str] = None):
        self.bundle_dir = Path(bundle_dir) if bundle_dir else None
        self.pinned = pinned_manifest_sha256
        self.predictor: Optional[Predictor] = None
        self.previous: Optional[Predictor] = None
        self.loaded_at: Optional[float] = None
        self.last_error: Optional[str] = None
        self.warmed_in_seconds: Optional[float] = None     # how long the latest table computed ahead of a visitor took
        self.steps_computed_ahead = 0
        self.rolled_back_from: Optional[str] = None        # the bundle an operator left through /admin/rollback, until another one is loaded
        self.lock = threading.Lock()

    def load(self) -> Dict[str, Any]:
        """Load, verify and check the bundle on disk, then swap. On any failure keep serving the old one."""
        if self.bundle_dir is None:
            raise BundleError("no bundle folder configured")
        try:
            candidate = Predictor(load_bundle(self.bundle_dir, self.pinned))
            release_check(candidate)
        except BundleError:
            raise
        except Exception as exc:  # noqa: BLE001 - whatever is wrong with a bundle, it is a bad bundle
            raise BundleError(f"the bundle failed its release check: {type(exc).__name__}: {exc}") from exc
        with self.lock:
            if self.predictor is not None and self.predictor.bundle.manifest_sha256 == candidate.bundle.manifest_sha256:
                return {"model_version": candidate.bundle.model_version, "bundle_id": candidate.bundle.bundle_id, "unchanged": True}
            self.previous, self.predictor = self.predictor, candidate
            self.loaded_at, self.last_error, self.rolled_back_from = time.time(), None, None
        return {"model_version": candidate.bundle.model_version, "bundle_id": candidate.bundle.bundle_id,
                "data_cutoff": str(candidate.bundle.data_cutoff), "manifest_sha256": candidate.bundle.manifest_sha256, "unchanged": False}

    def load_from(self, folder: Path) -> Dict[str, Any]:
        """Load a bundle that the fetcher has already verified against its signed pointer."""
        previous_dir, previous_pin = self.bundle_dir, self.pinned
        self.bundle_dir, self.pinned = Path(folder), None
        try:
            return self.load()
        except Exception:
            self.bundle_dir, self.pinned = previous_dir, previous_pin
            raise

    def warm(self, moment, in_background: bool = True, lead_seconds: float = WARM_AHEAD_SECONDS) -> None:
        """Compute the answers a visitor could need at this moment before one asks: the current time step, and the next
        one once it is near.

        The first answer of every five-minute step is the slow one, not
        only the first after a start: each step has its own table of
        answers, and a table took 11.5 seconds on the free host (staging,
        24 December 2026) against a tenth of a second for a lookup. It is
        computed in its own thread, so the service is ready, and answers
        its health checks, while it runs. A visitor who asks before it is
        done waits for the same computation, not for a second one.
        """
        predictor = self.predictor
        if predictor is None:
            return
        moment = pd.Timestamp(moment)
        step = moment.floor(f"{TIME_STEP_MINUTES}min")
        following = step + pd.Timedelta(minutes=TIME_STEP_MINUTES)
        wanted = [step] + ([following] if (following - moment).total_seconds() <= lead_seconds else [])

        def work() -> None:
            for one in wanted:
                if one in predictor._tables:
                    continue
                started = time.perf_counter()
                try:
                    predictor.table_at(one)
                    self.warmed_in_seconds = round(time.perf_counter() - started, 2)
                    self.steps_computed_ahead += 1
                except Exception as exc:  # noqa: BLE001 - warming is a courtesy. A request computes the table itself if this failed
                    log.error("computing answers ahead failed: %s", type(exc).__name__)
                    return
        if in_background:
            threading.Thread(target=work, name="warm-first-answers", daemon=True).start()
        else:
            work()

    def keep_warm(self, now, stop: threading.Event, lead_seconds: float = WARM_AHEAD_SECONDS) -> None:
        """Until told to stop: have each step's answers ready before the step begins.

        Without this a quiet site makes nearly every visitor the first of
        their step, and that visitor waits for the whole table. The loop
        wakes twice per step: shortly before the next step, to compute its
        table, and when the step begins. It costs one table every five
        minutes while the service is awake, and nothing while a free host
        has it asleep.
        """
        while not stop.is_set():
            moment = pd.Timestamp(now())
            self.warm(moment, in_background=False, lead_seconds=lead_seconds)
            boundary = moment.floor(f"{TIME_STEP_MINUTES}min") + pd.Timedelta(minutes=TIME_STEP_MINUTES)
            start_next = boundary - pd.Timedelta(seconds=lead_seconds)
            target = start_next if moment < start_next else boundary
            stop.wait(max(1.0, (target - pd.Timestamp(now())).total_seconds() + 0.5))

    def try_load(self) -> bool:
        try:
            self.load(); return True
        except Exception as exc:  # noqa: BLE001 - startup must not crash on a bad bundle
            self.last_error = f"{type(exc).__name__}: {exc}"
            log.error("bundle load failed (%s)", type(exc).__name__)
            return False

    def rollback(self) -> bool:
        """Return to the bundle held in memory, at once. The one that is left is not fetched again by itself.

        It holds until the job publishes another bundle or the process
        restarts. The lasting rollback is the job's own command, which
        changes what is published.
        """
        with self.lock:
            if self.previous is None:
                return False
            self.predictor, self.previous = self.previous, self.predictor
            self.loaded_at = time.time()
            self.rolled_back_from = self.previous.bundle.bundle_id
            return True


def elapsed_hours(start: pd.Timestamp, end: pd.Timestamp) -> float:
    """Input clocks show Boston time. An hour across a clock change is still 60 minutes."""
    def instant(t):
        t = pd.Timestamp(t)
        return t if t.tzinfo is not None else t.tz_localize(BOSTON_TZ, ambiguous=True, nonexistent="shift_forward")
    return (instant(end) - instant(start)).total_seconds() / 3600


def rate_key(address: str) -> Optional[str]:
    """The form of an address that requests are counted under, or None if it is not one address.

    An IPv4 address is counted as it is. An IPv6 visitor usually holds a
    whole /64 network and can change the rest of the address at will, so
    IPv6 is counted per /64.
    """
    try:
        parsed = ipaddress.ip_address(address.strip())
    except ValueError:
        return None
    if parsed.version == 6:
        if parsed.ipv4_mapped is not None:
            return str(parsed.ipv4_mapped)
        return str(ipaddress.IPv6Network((int(parsed) >> 64 << 64, 64)))
    return str(parsed)


def describe_client(request: Request, trusted_proxy_hops: int = 0, address_header: Optional[str] = None) -> Tuple[str, List[str]]:
    """The address a request is counted under for rate limiting, and what was seen on the way, as counter names.

    Where the address comes from, in this order:

    1. ``address_header``, when the deployment names one. It must be a
       header that the host's own edge sets and that a visitor cannot
       supply. On Render that is ``cf-connecting-ip``: Cloudflare sets it,
       and refuses a request that arrives with its own copy (checked on
       staging on 24 December 2026: HTTP 403, error 1000). It is used only
       when it appears once and holds one valid address.
    2. ``X-Forwarded-For``, when the deployment says how many proxies it
       sits behind. Anyone can write that header, and every proxy appends
       to it, so with N trusted proxies the client is the N-th address
       from the right. A wrong N counts requests per proxy, which lumps
       unrelated visitors together.
    3. The address of whoever opened the connection.

    The second value is a list of counter names. They say which source was
    used, how many addresses the proxies reported, and where the edge's
    address sits among them. They are counts for the operator. No address
    is ever part of a counter name, stored or logged.
    """
    seen: List[str] = []
    peer = request.client.host if request.client else "unknown"
    forwarded = [part.strip() for part in request.headers.get("x-forwarded-for", "").split(",") if part.strip()]
    seen.append(f"forwarded_addresses_{min(len(forwarded), 5)}")
    if address_header:
        values = request.headers.getlist(address_header)
        key = rate_key(values[0]) if len(values) == 1 else None
        if not values:
            seen.append("edge_address_absent")
        elif key is None:
            seen.append("edge_address_unusable")
        else:
            keys = [rate_key(value) for value in forwarded]
            places = [len(keys) - index for index, value in enumerate(keys) if value == key]      # 1 = the last one, added by the nearest proxy
            seen.append(f"edge_address_is_forwarded_number_{min(places[-1], 5)}_from_the_right" if places else "edge_address_not_among_forwarded")
            seen.append("counted_by_edge_address")
            return key, seen
    if trusted_proxy_hops > 0 and len(forwarded) >= trusted_proxy_hops:
        seen.append("counted_by_forwarded_address")
        return (rate_key(forwarded[-trusted_proxy_hops]) or forwarded[-trusted_proxy_hops][:64]), seen
    seen.append("counted_by_connection_address")
    return (rate_key(peer) or peer), seen


def client_of(request: Request, trusted_proxy_hops: int = 0, address_header: Optional[str] = None) -> str:
    """The address used for rate limiting. See ``describe_client``."""
    return describe_client(request, trusted_proxy_hops, address_header)[0]


def create_app(bundle_dir: Optional[Path] = None, admin_token: Optional[str] = None, rate_limit_per_minute: int = 60,
               pinned_manifest_sha256: Optional[str] = None, now=boston_now, trusted_proxy_hops: Optional[int] = None,
               bundle_source=None, bundle_key: Optional[bytes] = None, start_refresher: bool = True, monitoring_file: Optional[Path] = None,
               client_address_header: Optional[str] = None, warm_in_background: bool = True, keep_warm: bool = False) -> FastAPI:
    bundle_dir = bundle_dir or (Path(os.environ["B311_BUNDLE_DIR"]) if os.environ.get("B311_BUNDLE_DIR") else None)
    admin_token = admin_token if admin_token is not None else os.environ.get("B311_ADMIN_TOKEN")
    pinned = pinned_manifest_sha256 or os.environ.get("B311_BUNDLE_SHA256") or None
    hops = trusted_proxy_hops if trusted_proxy_hops is not None else int(os.environ.get("B311_TRUSTED_PROXY_HOPS", "0") or 0)
    address_header = (client_address_header if client_address_header is not None else os.environ.get("B311_CLIENT_ADDRESS_HEADER", "")).strip().lower() or None

    app = FastAPI(
        title="Boston 311 closure estimate",
        version=__version__,
        description="An independent estimate of when the City of Boston is likely to close a new 311 case. "
                    "Not affiliated with the City of Boston. Using this API never files a 311 request.",
        docs_url=f"{API}/docs", openapi_url=f"{API}/openapi.json", redoc_url=None,
    )
    service = Service(bundle_dir, pinned)
    metrics = Metrics()
    limiter = RateLimiter(int(os.environ.get("B311_RATE_LIMIT", rate_limit_per_minute)))
    app.state.service, app.state.metrics, app.state.limiter = service, metrics, limiter
    if bundle_dir is not None and service.try_load():
        service.warm(now(), warm_in_background)

    # Optional: follow the bundles the scheduled job publishes.
    refresher = None
    source = bundle_source
    if source is None and os.environ.get("B311_BUNDLE_RELEASE"):
        # A staging copy: the bundle is on a release of the private repository, so nothing is public before the owner says so.
        if not (os.environ.get("B311_STATE_REPO") and os.environ.get("B311_STATE_READ_TOKEN")):
            raise RuntimeError("B311_BUNDLE_RELEASE needs B311_STATE_REPO and B311_STATE_READ_TOKEN")
        source = private_release_reader(os.environ["B311_STATE_REPO"], os.environ["B311_BUNDLE_RELEASE"], os.environ["B311_STATE_READ_TOKEN"])
    elif source is None and os.environ.get("B311_BUNDLE_URL"):
        source = http_reader(os.environ["B311_BUNDLE_URL"])
    elif source is None and os.environ.get("B311_BUNDLE_FOLDER"):
        source = folder_reader(Path(os.environ["B311_BUNDLE_FOLDER"]))
    key = bundle_key if bundle_key is not None else os.environ.get("B311_BUNDLE_KEY", "").encode("utf-8")
    monitoring_cache: Dict[str, Any] = {"summary": None, "read_at": 0.0, "error": None}
    # The monitoring summary is kept out of public storage. The operator page reads it from a private release, if a
    # read-only token is configured. Without one the page still shows what the service knows about itself.
    private_monitoring = None
    if os.environ.get("B311_STATE_REPO") and os.environ.get("B311_STATE_READ_TOKEN"):
        private_monitoring = private_release_reader(os.environ["B311_STATE_REPO"], os.environ.get("B311_STATE_RELEASE", "service-state"),
                                                    os.environ["B311_STATE_READ_TOKEN"])
    allowed_origins = {o.strip().rstrip("/") for o in os.environ.get("B311_ALLOWED_ORIGINS", "*").split(",") if o.strip()}
    fresh_within_hours = float(os.environ.get("B311_FRESHNESS_HOURS", "36"))
    noindex = os.environ.get("B311_NOINDEX", "") == "1"
    if source is not None and key:
        cache = Path(os.environ.get("B311_BUNDLE_CACHE") or tempfile.mkdtemp(prefix="b311-bundles-"))

        def after_load(folder: Path) -> Dict[str, Any]:
            loaded = service.load_from(folder)
            if not loaded.get("unchanged"):
                service.warm(now(), warm_in_background)
            if private_monitoring is None:
                try:                                              # a local folder or a private mirror may carry the summary next to the bundle
                    monitoring_cache["summary"] = json.loads(source("monitoring.json", 5 * 1024 * 1024).decode("utf-8"))
                except Exception:  # noqa: BLE001 - the operator summary is optional
                    pass
            return loaded

        def note_error(message: str) -> None:
            service.last_error = message
            metrics.count("bundle_refresh_failed")
            log.error("bundle refresh failed")

        def note_verified(bundle_id: str, manifest: str, earlier_error: Optional[str]) -> None:
            # A repaired ACTIVE can contain the same model already held in
            # memory. No swap occurs, so load() cannot clear the error here.
            with service.lock:
                current = service.predictor.bundle if service.predictor is not None else None
                if current is None or current.bundle_id != bundle_id or current.manifest_sha256 != manifest:
                    raise BundleError("the serving bundle changed during verification")
                if service.last_error == earlier_error:
                    service.last_error = None
                service.rolled_back_from = None  # a verified publication now matches the operator's choice

        refresher = Refresher(source, key, cache, after_load, lambda: service.predictor.bundle.bundle_id if service.predictor else None,
                              interval_seconds=float(os.environ.get("B311_REFRESH_SECONDS", "600")), on_error=note_error,
                              left_by_the_operator=lambda: service.rolled_back_from, on_verified=note_verified)
        refresher.check()
        if start_refresher:
            refresher.start()
    app.state.refresher = refresher
    app.state.stop_warming = threading.Event()
    if keep_warm:
        threading.Thread(target=service.keep_warm, args=(now, app.state.stop_warming), name="warm-ahead", daemon=True).start()

    def error(code: str, field: Optional[str] = None, headers: Optional[Dict[str, str]] = None) -> ApiError:
        status, message = ERRORS[code]
        return ApiError(status, code, message, field, headers)

    @app.exception_handler(ApiError)
    async def api_error(_: Request, exc: ApiError) -> JSONResponse:
        body = {"error": {"code": exc.code, "message": exc.message}}
        if exc.field:
            body["error"]["field"] = exc.field
        return JSONResponse(body, status_code=exc.status, headers=exc.headers)

    @app.middleware("http")
    async def observe(request: Request, call_next):
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:  # noqa: BLE001
            metrics.observe("unhandled", 500, (time.perf_counter() - started) * 1000)
            log.error("request failed before response validation")
            return JSONResponse({"error": {"code": "internal_error", "message": "Something went wrong on our side."}},
                                status_code=500, headers={"Cache-Control": "no-store"})
        route = request.scope.get("route")
        template = getattr(route, "path", "static" if request.url.path.startswith("/static") else "other")
        millis = (time.perf_counter() - started) * 1000
        metrics.observe(template, response.status_code, millis)
        log.info("route=%s status=%s ms=%.1f", template, response.status_code, millis)   # no query string, no address
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; frame-ancestors 'none'")
        response.headers.setdefault("X-Frame-Options", "DENY")
        if noindex:
            response.headers.setdefault("X-Robots-Tag", "noindex, nofollow")
        # A front end hosted elsewhere may read the public API from a browser. Only the public, read-only API is opened this
        # way: it uses no cookies and no credentials, so another page reading it learns nothing it could not fetch itself.
        origin = (request.headers.get("origin") or "").rstrip("/")
        if origin and request.url.path.startswith(API) and request.method in ("GET", "HEAD"):
            if "*" in allowed_origins:
                response.headers["Access-Control-Allow-Origin"] = "*"
            elif origin in allowed_origins:
                response.headers["Access-Control-Allow-Origin"] = origin
                response.headers["Vary"] = "Origin"
        if request.url.path.startswith(API) or request.url.path.startswith("/admin"):
            response.headers.setdefault("Cache-Control", "no-store")
        else:
            # Pages and scripts are not versioned by name. "no-cache" lets a browser keep a copy but makes it ask
            # whether the copy is current, so a new release never runs an old script against a new API.
            response.headers.setdefault("Cache-Control", "no-cache")
        return response

    def require_ready() -> Predictor:
        if service.predictor is None:
            raise error("not_ready")
        return service.predictor

    def is_admin(token: Optional[str]) -> bool:
        return bool(admin_token and token and hmac.compare_digest(token.encode(), admin_token.encode()))

    def require_admin(token: Optional[str]) -> None:
        if not is_admin(token):
            raise error("forbidden")

    # -- health ---------------------------------------------------------------
    # Uptime checkers commonly send HEAD, so the health routes and the home page answer it.
    @app.head("/healthz", include_in_schema=False)
    @app.get("/healthz", tags=["health"], summary="Is the process alive?")
    async def healthz() -> Dict[str, str]:
        return {"status": "alive"}

    @app.head("/readyz", include_in_schema=False)
    @app.get("/readyz", tags=["health"], summary="Is a verified bundle loaded, and how old is its data?")
    async def readyz() -> JSONResponse:
        predictor = service.predictor
        if predictor is None:
            return JSONResponse({"status": "not_ready", "reason": "no verified bundle is loaded"}, status_code=503)
        age_hours = elapsed_hours(predictor.bundle.data_cutoff, now())
        return JSONResponse({
            "status": "ready", "model_version": predictor.bundle.model_version,
            "data_cutoff_boston_time": predictor.bundle.data_cutoff.strftime("%Y-%m-%dT%H:%M:%S"),
            "bundle_id": predictor.bundle.bundle_id, "data_age_hours": round(age_hours, 1),
            "data_is_stale": not 0 <= age_hours <= STALE_AFTER_HOURS, "forecasts_withheld": not 0 <= age_hours <= EXPIRED_AFTER_HOURS,
            # True while the service could not use the newest publication when it started and answers from the fallback instead.
            "answering_from_fallback": bool(refresher is not None and refresher.last_result.get("on_fallback")),
            "refresh_failed": bool(refresher is not None and refresher.last_result.get("last_error")),
            "rolled_back": bool(service.rolled_back_from),
        })

    @app.head(f"{API}/freshness", include_in_schema=False)
    @app.get(f"{API}/freshness", tags=["health"], summary="Is the City data behind the estimates recent? For a monitor outside this project.")
    async def freshness() -> JSONResponse:
        """200 while the data is recent, 503 when it is not.

        The scheduled job refreshes the data every day. If the job stops
        running, for example because its schedule was switched off, nothing
        inside the job can say so. This answer can: any outside monitor that
        fetches it will see 503 once a day has been missed.
        """
        predictor = service.predictor
        if predictor is None:
            return JSONResponse({"fresh": False, "reason": "no verified bundle is loaded", "limit_hours": fresh_within_hours}, status_code=503)
        age_hours = elapsed_hours(predictor.bundle.data_cutoff, now())
        fresh = 0 <= age_hours <= fresh_within_hours
        return JSONResponse({"fresh": bool(fresh), "data_age_hours": round(age_hours, 1), "limit_hours": fresh_within_hours,
                             "data_cutoff_boston_time": predictor.bundle.data_cutoff.strftime("%Y-%m-%dT%H:%M:%S")}, status_code=200 if fresh else 503)

    # -- public API -------------------------------------------------------------
    @app.get(f"{API}/options", tags=["estimates"], summary="Issue types and neighborhoods that can be asked about")
    async def options() -> Dict[str, Any]:
        predictor = require_ready()
        return {"model_version": predictor.bundle.model_version,
                "data_cutoff_boston_time": predictor.bundle.data_cutoff.strftime("%Y-%m-%dT%H:%M:%S"),
                **public.options(predictor.options())}

    @app.get(f"{API}/predictions", tags=["estimates"], summary="Estimate when a new case is likely to be closed",
             responses={422: {"description": "Invalid input"}, 429: {"description": "Rate limit reached"}, 503: {"description": "Not ready"}})
    async def predictions(
        request: Request,
        service_name: Optional[str] = Query(None, alias="service", description="Issue type, exactly as listed by /options"),
        neighborhood: Optional[str] = Query(None, description="Neighborhood, exactly as listed by /options. Leave out for a citywide estimate."),
        at: Optional[str] = Query(None, description="For the operator only, with the administrator token: a Boston local time to ask about instead of now."),
        x_admin_token: Optional[str] = Header(None),
    ) -> Dict[str, Any]:
        # Whose request this is counted as, and counts of what the proxies in front reported. Counts only, never an address.
        # They show whether the address settings match the host the service actually runs on.
        client, seen = describe_client(request, hops, address_header)
        for name in seen:
            metrics.count(name)
        wait = limiter.allow(client)
        if wait is not None:
            metrics.count("rate_limited")
            raise error("rate_limited", headers={"Retry-After": str(int(wait) + 1)})
        predictor = require_ready()
        if not service_name:
            raise error("missing_service", "service")
        if len(service_name) > 120 or (neighborhood and len(neighborhood) > 80) or (at and len(at) > 40):
            metrics.count("input_too_long")
            raise error("input_too_long")
        current = now()
        moment = current
        if at:
            try:
                moment = pd.Timestamp(at)
                if moment.tzinfo is not None:
                    raise ValueError("offset not allowed")
            except Exception:  # noqa: BLE001
                metrics.count("invalid_time")
                raise error("invalid_time", "at")
            if abs((moment - current).total_seconds()) > MAX_TIME_SHIFT_HOURS * 3600:
                metrics.count("invalid_time")
                raise error("invalid_time", "at")
            # Only the operator may ask about another time than now. Every five-minute step that is asked about needs a whole
            # table of answers, computed one at a time. A visitor free to choose the time could ask for a different step with
            # each request and, from inside the rate limit, keep the service busy for everyone else. A question put to the
            # past would also get round the rule that no forecast is shown once the data is 96 hours old, because the data
            # was younger then. The page never sends this parameter.
            if not is_admin(x_admin_token):
                metrics.count("time_refused")
                raise error("time_needs_token", "at")
        try:
            # In a worker thread: the first answer of a time step computes a whole table, and the service must keep
            # answering its health checks and other visitors while it does.
            result = await run_in_threadpool(predictor.predict, service_name, neighborhood or None, moment)
        except UnknownOption as exc:
            metrics.count(f"unknown_{exc.field}")            # counted, never recorded
            raise error(f"unknown_{exc.field}", exc.field)
        age = elapsed_hours(predictor.bundle.data_cutoff, moment)
        result.update(data_age_hours=round(max(age, 0), 1), data_is_stale=not 0 <= age <= STALE_AFTER_HOURS)
        if not 0 <= age <= EXPIRED_AFTER_HOURS:
            result.update(status="unavailable", estimate=None)
        result = public.prediction(result)
        if result.get("held_back_after_accuracy_check"):
            result["notes"].append("This service did not pass its accuracy check. No forecast is available.")
        metrics.count(f"answer_{result['status']}")
        result["answered_at_boston_time"] = current.strftime("%Y-%m-%dT%H:%M:%S")
        result["disclaimer"] = ("Independent project, not affiliated with the City of Boston. This is an estimate of when the "
                                "City records a case as closed. It is not a promise that a problem will be fixed by any date.")
        return result

    @app.get(f"{API}/model", tags=["estimates"], summary="Model version, data dates and measured quality")
    async def model() -> Dict[str, Any]:
        predictor = require_ready()
        manifest = predictor.bundle.manifest
        response = public.model({
            "model_version": manifest["model_version"], "recipe": manifest["recipe"], "description": predictor.description,
            "bundle_id": predictor.bundle.bundle_id,
            "created_at_utc": manifest["created_at_utc"], "data_cutoff_boston_time": manifest["data_cutoff"],
            "provenance": manifest.get("provenance", {}), "evaluation": predictor.bundle.evaluation,
            "horizons_days": manifest["horizons_days"], "support_rule": predictor.bundle.options.get("support_rule"),
            # What the final evaluation allows to be shown: as the bundle carries it, and as this service enforces it on every bundle.
            "release_policy": predictor.bundle.options.get("release_policy"), "enforced_floor": load_floor(),
            "official_311_url": OFFICIAL_311_URL,
        })
        # Fixed, reviewed aggregate copy only. No scores or operator text from the bundle.
        if (response["recipe"] == "blend_slot_curve_joint_gbm"
                and (response.get("enforced_floor") or {}).get("released_recipe") == response["recipe"]):
            response["evaluation"] = {
                "summary": "Accuracy was measured once on 11,905 initially supported requests in November and December 2026. "
                           "The average squared probability error at 1, 3 and 7 days was 0.1105, compared with 0.1145 "
                           "for a daily average by service. Lower scores are better.",
                "known_limits": ["The check covered the original policy. It cannot establish current performance.",
                                 "The 30-day estimate was too early to check in that evaluation."],
            }
        return response

    # -- administration ---------------------------------------------------------
    @app.post("/admin/reload", tags=["administration"], summary="Load the bundle on disk if it passes its checks")
    async def reload(x_admin_token: Optional[str] = Header(None)) -> Dict[str, Any]:
        require_admin(x_admin_token)
        try:
            loaded = service.load()
        except Exception as exc:  # noqa: BLE001
            service.last_error = f"{type(exc).__name__}: {exc}"
            metrics.count("reload_failed")
            status, message = ERRORS["reload_failed"]
            raise ApiError(status, "reload_failed", f"{message} Reason: {service.last_error}")
        if not loaded.get("unchanged"):
            service.warm(now(), warm_in_background)
        metrics.count("reload_ok")
        return {"status": "loaded", **loaded}

    @app.post("/admin/rollback", tags=["administration"], summary="Return to the bundle that was serving before the last reload")
    async def rollback(x_admin_token: Optional[str] = Header(None)) -> Dict[str, Any]:
        require_admin(x_admin_token)
        if not service.rollback():
            raise ApiError(409, "nothing_to_roll_back", "No earlier bundle is held in memory.")
        metrics.count("rollback")
        return {"status": "rolled_back", "model_version": service.predictor.bundle.model_version, "bundle_id": service.predictor.bundle.bundle_id}

    @app.get("/admin/metrics", tags=["administration"], summary="Operational counters")
    async def admin_metrics(x_admin_token: Optional[str] = Header(None)) -> Dict[str, Any]:
        require_admin(x_admin_token)
        out = metrics.snapshot()
        out["bundle"] = None if service.predictor is None else {
            "model_version": service.predictor.bundle.model_version, "bundle_id": service.predictor.bundle.bundle_id,
            "data_cutoff": str(service.predictor.bundle.data_cutoff),
            "manifest_sha256": service.predictor.bundle.manifest_sha256, "loaded_at_unix": service.loaded_at}
        out["last_bundle_error"] = service.last_error
        out["bundle_refresh"] = refresher.last_result if refresher is not None else None
        return out

    @app.get("/admin/dashboard", tags=["administration"], summary="Everything the operator page shows")
    async def dashboard(x_admin_token: Optional[str] = Header(None)) -> Dict[str, Any]:
        require_admin(x_admin_token)
        from b311.ops.quality import RULES
        from b311.ops.disclosure import safe_monitoring
        if private_monitoring is not None and time.time() >= monitoring_cache["read_at"]:
            try:
                monitoring_cache["summary"] = json.loads(private_monitoring("monitoring.json", 5 * 1024 * 1024).decode("utf-8"))
                monitoring_cache["error"] = None
                monitoring_cache["read_at"] = time.time() + 300     # read at most once in five minutes
            except Exception as exc:  # noqa: BLE001 - the page still shows what the service knows about itself
                monitoring_cache["error"] = f"{type(exc).__name__}: the private monitoring summary could not be read"
                monitoring_cache["read_at"] = time.time() + 30      # after a failure, try again sooner
        summary = monitoring_cache["summary"]
        path = monitoring_file or (Path(os.environ["B311_MONITORING_FILE"]) if os.environ.get("B311_MONITORING_FILE") else None)
        if summary is None and path is not None and Path(path).exists():
            summary = json.loads(Path(path).read_text(encoding="utf-8"))
        predictor = service.predictor
        age = None if predictor is None else round(elapsed_hours(predictor.bundle.data_cutoff, now()), 1)
        return {
            "service": {**metrics.snapshot(), "ready": predictor is not None, "last_bundle_error": service.last_error,
                        "bundle_refresh": refresher.last_result if refresher is not None else None,
                        "first_answers_computed_in_seconds": service.warmed_in_seconds,
                        "steps_computed_ahead": service.steps_computed_ahead,
                        "rolled_back_from": service.rolled_back_from,
                        "requests_counted_by": {"edge_header": address_header, "trusted_proxies": hops}},
            "bundle": None if predictor is None else {"bundle_id": predictor.bundle.bundle_id, "model_version": predictor.bundle.model_version,
                                                      "recipe": predictor.bundle.recipe, "data_cutoff_boston_time": str(predictor.bundle.data_cutoff),
                                                      "data_age_hours": age, "loaded_at_unix": service.loaded_at},
            "monitoring": safe_monitoring(summary) if summary is not None else None,
            "monitoring_error": monitoring_cache["error"], "alert_rules": RULES,
        }

    # -- pages --------------------------------------------------------------------
    if STATIC.exists():
        app.mount("/static", StaticFiles(directory=STATIC), name="static")

        @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
        async def index() -> FileResponse:
            return FileResponse(STATIC / "index.html")

        @app.get("/methodology", include_in_schema=False)
        async def methodology() -> FileResponse:
            return FileResponse(STATIC / "methodology.html")

        @app.get("/ops", include_in_schema=False)
        async def ops() -> FileResponse:
            return FileResponse(STATIC / "ops.html")

    return app


def main() -> int:
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the Boston 311 closure estimate service.")
    parser.add_argument("--bundle", type=Path, default=os.environ.get("B311_BUNDLE_DIR", "bundles/current"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    uvicorn.run(create_app(args.bundle, keep_warm=True), host=args.host, port=args.port, access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
