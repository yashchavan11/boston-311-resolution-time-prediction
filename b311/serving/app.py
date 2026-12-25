"""Local FastAPI filing estimates with a separately gated demonstration.

An ordinary process loads a signed, local model and never mounts the sample
endpoints. The in-memory preview accepts only the marked invented fixture.
The app does not read deployment settings or dispatch administrative actions.
"""
from __future__ import annotations

import argparse
import hashlib
import ipaddress
import logging
import math
import re
import secrets
import threading
import time
from collections import OrderedDict, defaultdict, deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Deque, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders

from b311 import __version__
from b311.bundle import BundleError, load_bundle
from b311.clock import BOSTON_TZ
from b311.open_method import OpenMethod
from b311.serving import display, filing, open_contract, public
from b311.serving.filing import DISPLAY_CHECKS_FILE, new_request_form
from b311.serving.identity import INTERFACE, data_origin, identity, serving_digest
from b311.serving.fetch import load_signed, read_verifier
from b311.serving.lookup import (
    EXAMPLE_INPUTS, InvalidReference, LookupUnavailable, SyntheticIndex, answer_described, answer_lookup, parse_reference,
)
from b311.serving.remaining import checked_method
from b311.ops.publish import strict_json
from b311.serving.predictor import (
    EXPIRED_AFTER_HOURS, OFFICIAL_311_URL, STALE_AFTER_HOURS, Predictor, UnknownOption,
    boston_now, is_invented_bundle, load_floor, release_check,
)

STATIC = Path(__file__).resolve().parent / "static"
ASSETS = frozenset({"styles.css", "app.js", "core.js", "config.js", "methodology.js"})
API = "/api/v1"
LATENCY_BUCKETS_MS = (5, 10, 25, 50, 100, 250, 500, 1000, 2500)
MAX_LOOKUP_BODY_BYTES = 512          # only a named example and an optional short id
MAX_DESCRIBED_AGE_DAYS = 730         # a request described by hand may be at most two years old
COMMON_SERVICES = 6                  # how many of the busiest issue types the page offers as shortcuts
REQUEST_ID = re.compile(r"[A-Za-z0-9_-]{8,40}")
DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
CLOCK_TIME = re.compile(r"([01]\d|2[0-3]):([0-5]\d)")
DISCLAIMER = ("Independent project, not affiliated with the City of Boston. This is an estimate of when the "
              "City records a case as closed. It is not a promise that a problem will be fixed by any date.")

log = logging.getLogger("b311.serving")


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, field: Optional[str] = None, headers: Optional[Dict[str, str]] = None):
        self.status, self.code, self.message, self.field, self.headers = status, code, message, field, headers or {}
        self.reason: Optional[str] = None      # a short word for why, from a fixed list, never from what was sent


ERRORS = {
    "unknown_service": (422, "The issue type is not in the list returned by /api/v1/options."),
    "unknown_neighborhood": (422, "The neighborhood is not in the list returned by /api/v1/options."),
    "clock_override": (403, "This service estimates requests filed now. Leave out the time override."),
    "missing_service": (422, "The 'service' parameter is required."),
    "input_too_long": (422, "A parameter is longer than allowed."),
    "rate_limited": (429, "Too many requests. Try again shortly."),
    "not_ready": (503, "No verified model bundle is loaded."),
    "not_found": (404, "No such resource."),
    "not_enabled": (404, "This service does not offer that yet."),
    "invalid_sample": (422, "Choose one of the examples shown."),
    "invalid_body": (422, "Send only a sample name and an optional request id."),
    "not_json": (415, "Send the lookup as JSON, with the header Content-Type: application/json."),
    "origin_not_allowed": (403, "Lookups are answered for this project's own pages only."),
    "invalid_request_id": (422, "'request_id' must be random text of 8 to 40 letters, digits, - or _. It must not be a request number."),
    "invalid_clock_time": (422, "Choose a past Boston time. If the clocks changed at that hour, leave the time blank."),
    "invalid_date": (422, "'reported_on' must be a day such as 2026-12-14, not in the future and at most two years back."),
    "lookup_unavailable": (503, "The lookup is not available right now. Nothing is known about the request either way."),
}


class RateLimiter:
    """Sliding-window limit per client. Keys are salted hashes kept in memory only."""

    def __init__(self, limit: int, window_seconds: float = 60.0, clock=time.monotonic, *, capacity=50_000):
        if (type(limit) is not int or limit <= 0 or not math.isfinite(window_seconds) or window_seconds <= 0
                or type(capacity) is not int or capacity <= 0):
            raise ValueError("Request limits and windows must be positive")
        self.limit, self.window, self.clock = limit, window_seconds, clock
        self.capacity = capacity
        self.salt = secrets.token_bytes(16)
        self.hits: OrderedDict[str, Deque[float]] = OrderedDict()
        self.lock = threading.Lock()

    def key(self, client: str) -> str:
        return hashlib.sha256(self.salt + client.encode("utf-8", "replace")).hexdigest()[:24]

    def allow(self, client: str) -> Optional[float]:
        """Return None when allowed, or the number of seconds to wait."""
        key = self.key(client)
        with self.lock:
            now = self.clock()
            # In last-success order. Expire even in a quiet process on its
            # next use, never displace an active limit to make room.
            while self.hits:
                oldest = next(iter(self.hits.values()))[-1]
                if now - oldest < self.window:
                    break
                self.hits.popitem(last=False)
            if key not in self.hits and len(self.hits) >= self.capacity:
                return max(0.0, self.window - (now - oldest))
            window = self.hits.setdefault(key, deque())
            while window and now - window[0] >= self.window:
                window.popleft()
            if len(window) >= self.limit:
                return max(0.0, self.window - (now - window[0]))
            window.append(now)
            self.hits.move_to_end(key)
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
                return float(LATENCY_BUCKETS_MS[i]) if i < len(LATENCY_BUCKETS_MS) else None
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


def load_display_checks() -> Dict[str, Any]:
    return filing.load_display_checks(DISPLAY_CHECKS_FILE)


def _positive_setting(value, *, whole: bool = False):
    try:
        number = int(value) if whole else float(value)
        if (type(value) is bool or not math.isfinite(number) or number <= 0
                or (whole and (type(value) not in (int, str) or not str(value).strip().isdecimal()))):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Rate limits must be positive and finite") from None
    return number


def create_app(bundle_dir: Optional[Path] = None, *, release_dir: Optional[Path] = None,
               bundle_key: Optional[bytes] = None, rate_limit_per_minute: int = 60,
               now=boston_now, open_requests: str = "off", lookup: str = "off",
               lookup_rate_limit_per_minute: int = 10, isolated_preview: bool = False,
               rehearsal: bool = False) -> FastAPI:
    """Start only after verifying the model. No fallback to an unsigned folder."""
    if type(isolated_preview) is not bool or type(rehearsal) is not bool or (isolated_preview and rehearsal):
        raise ValueError("Choose a single explicit fixture mode")
    if open_requests not in ("off", "counted") or lookup not in ("off", "synthetic"):
        raise ValueError("Only named, invented examples are supported")
    display_checks = load_display_checks()
    rate = _positive_setting(rate_limit_per_minute, whole=True)
    lookups_per_minute = _positive_setting(lookup_rate_limit_per_minute, whole=True)
    fresh_within_hours = 36
    on_fallback = False
    if isolated_preview:
        if bundle_dir is None or release_dir is not None or bundle_key is not None:
            raise ValueError("A preview requires an isolated invented bundle")
        try:
            bundle = load_bundle(Path(bundle_dir))
            if not is_invented_bundle(bundle):
                raise BundleError("A marked preview is required")
            predictor = Predictor(bundle)
            release_check(predictor, isolated_preview=True)
        except Exception:
            raise RuntimeError("The invented preview bundle could not be verified") from None
    else:
        if bundle_dir is not None or release_dir is None or bundle_key is None:
            raise ValueError("Ordinary filing requires an explicitly signed local release")
        if lookup != "off" or open_requests != "off":
            raise ValueError("Sample routes require an isolated preview")
        predictor, on_fallback = load_signed(Path(release_dir), bundle_key, rehearsal=rehearsal)

    app = FastAPI(
        title="Boston 311 closure estimate",
        # Do not redirect a mistyped route, which could echo a private
        # query in Location before the handler gets a chance to reject it.
        redirect_slashes=False,
        version=__version__,
        description="An independent estimate of when the City of Boston is likely to close a new 311 case. "
                    "Not affiliated with the City of Boston. Using this API never files a 311 request.",
        docs_url=None, openapi_url=f"{API}/openapi.json", redoc_url=None,
    )
    service = SimpleNamespace(predictor=predictor)
    serving_digest()  # Capture the loaded source identity before answering any requests.
    metrics = Metrics()
    limiter = RateLimiter(rate)
    lookup_limiters = (RateLimiter(lookups_per_minute, 60.0), RateLimiter(lookups_per_minute * 6, 3600.0))
    app.state.service, app.state.metrics, app.state.limiter, app.state.lookup_limiters = service, metrics, limiter, lookup_limiters

    def invented(predictor: Predictor) -> bool:
        return isolated_preview and is_invented_bundle(predictor.bundle)

    def error(code: str, field: Optional[str] = None, headers: Optional[Dict[str, str]] = None) -> ApiError:
        status, message = ERRORS[code]
        return ApiError(status, code, message, field, headers)

    @app.exception_handler(ApiError)
    async def api_error(_: Request, exc: ApiError) -> JSONResponse:
        body = {"error": {"code": exc.code, "message": exc.message}}
        if exc.field:
            body["error"]["field"] = exc.field
        if exc.reason:
            body["error"]["reason"] = exc.reason
        return JSONResponse(body, status_code=exc.status, headers=exc.headers)

    # Wrap only the response start. Passing receive and subsequent body
    # events through avoids a separate stream and task group on every hit.
    class ResponsePolicy:
        def __init__(self, app):
            self.inner = app

        async def __call__(self, scope, receive, send):
            if scope["type"] != "http":
                return await self.inner(scope, receive, send)
            request = Request(scope, receive=receive)
            started = time.perf_counter()
            origin = (request.headers.get("origin") or "").rstrip("/")
            lookups = f"{API}/lookups"
            # Do not parse a body, echo caller data or advertise a cross-origin
            # capability for an unavailable route. The process mode is immutable.
            path = request.url.path.rstrip("/")
            if ((path in (lookups, lookups + "/samples") and lookup != "synthetic")
                    or (path == f"{API}/open-requests" and open_requests != "counted")):
                unavailable = JSONResponse(
                    {"error": {"code": "not_enabled", "message": ERRORS["not_enabled"][1]}}, status_code=404,
                    headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                             "Referrer-Policy": "no-referrer", "X-Frame-Options": "DENY"},
                )
                return await unavailable(scope, receive, send)
            sent_headers = False

            async def controlled(message):
                nonlocal sent_headers
                if message["type"] != "http.response.start":
                    return await send(message)
                sent_headers = True
                headers = MutableHeaders(scope=message)
                route = request.scope.get("route")
                template = getattr(route, "path", "static" if request.url.path.startswith("/static") else "other")
                millis = (time.perf_counter() - started) * 1000
                metrics.observe(template, message["status"], millis)
                log.info("route=%s status=%s ms=%.1f", template, message["status"], millis)   # no query string, no address
                headers.setdefault("X-Content-Type-Options", "nosniff")
                headers.setdefault("Referrer-Policy", "no-referrer")
                headers.setdefault("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; frame-ancestors 'none'")
                headers.setdefault("X-Frame-Options", "DENY")
                headers.setdefault("X-Robots-Tag", "noindex, nofollow")
                if request.url.path.startswith(API) or path in {"/healthz", "/readyz"}:
                    headers.setdefault("Cache-Control", "no-store")
                else:
                    # Pages and scripts are not versioned by name. "no-cache" lets a browser keep a copy but makes it ask
                    # whether the copy is current, so a new release never runs an old script against a new API.
                    headers.setdefault("Cache-Control", "no-cache")
                await send(message)

            try:
                await self.inner(scope, receive, controlled)
            except Exception:
                if sent_headers:
                    # Do not send a second set of headers or log an upstream message.
                    raise RuntimeError("An HTTP stream was interrupted") from None
                log.error("request failed before response validation")
                failure = JSONResponse({"error": {"code": "internal_error", "message": "Something went wrong on our side."}},
                                       status_code=500)
                await failure(scope, receive, controlled)

    app.add_middleware(ResponsePolicy)

    def require_ready() -> Predictor:
        if service.predictor is None:
            raise error("not_ready")
        return service.predictor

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
            "status": "ready", "model_version": predictor.bundle.model_version, **identity(predictor.bundle),
            "data_cutoff_boston_time": predictor.bundle.data_cutoff.strftime("%Y-%m-%dT%H:%M:%S"),
            "bundle_id": predictor.bundle.bundle_id, "data_age_hours": round(age_hours, 1),
            "data_is_stale": not 0 <= age_hours <= STALE_AFTER_HOURS, "forecasts_withheld": not 0 <= age_hours <= EXPIRED_AFTER_HOURS,
            # True while the service could not use the newest publication when it started and answers from the fallback instead.
            "answering_from_fallback": on_fallback,
            "refresh_failed": on_fallback,
            "rolled_back": False,
        })

    @app.head(f"{API}/freshness", include_in_schema=False)
    @app.get(f"{API}/freshness", tags=["health"], summary="Is the City data behind the estimates recent? For a monitor outside this project.")
    async def freshness() -> JSONResponse:
        """The readiness clock and the source freshness clock answer different questions."""
        predictor = service.predictor
        if predictor is None:
            return JSONResponse({"fresh": False, "reason": "no verified bundle is loaded", "limit_hours": fresh_within_hours}, status_code=503)
        age_hours = elapsed_hours(predictor.bundle.data_cutoff, now())
        fresh = 0 <= age_hours <= fresh_within_hours
        return JSONResponse({"fresh": bool(fresh), "data_age_hours": round(age_hours, 1), "limit_hours": fresh_within_hours,
                             "data_cutoff_boston_time": predictor.bundle.data_cutoff.strftime("%Y-%m-%dT%H:%M:%S")}, status_code=200 if fresh else 503)

    # -- public API -------------------------------------------------------------
    def limited(request: Request, limiters) -> None:
        """Count this request against the limiters in turn, shortest window first, and refuse it at the first that is full.

        A try that is refused stops there, so it is not counted toward the
        longer limits. Otherwise sixty hurried presses in one minute, of
        which ten were answered, would use up the whole hour.
        """
        # Use only the connection itself. Forwarded headers are not trusted.
        client = rate_key(request.client.host) if request.client else None
        client = client or "unavailable"
        for one in limiters:
            wait = one.allow(client)
            if wait is not None:
                metrics.count("rate_limited")
                raise error("rate_limited", headers={"Retry-After": str(int(wait) + 1)})

    def reads_as_reference(text_sent: Optional[str]) -> bool:
        """Whether something sent as a request_id would be read as a request number. Such an id is refused, never repeated."""
        try:
            parse_reference(text_sent)
            return True
        except InvalidReference:
            return False

    async def body_up_to(request: Request, limit: int) -> Optional[bytes]:
        """The request's body, or ``None`` as soon as it is longer than ``limit``. Nothing beyond the limit is kept."""
        kept = bytearray()
        async for piece in request.stream():
            kept.extend(piece[:limit + 1 - len(kept)])
            if len(kept) > limit:
                return None
        return bytes(kept)

    methods: Dict[str, Optional[OpenMethod]] = {}
    method_lock = threading.Lock()

    def method_in_use(predictor: Predictor) -> Optional[OpenMethod]:
        """What answers for requests already open, or ``None``: this part is off, or the bundle in service has no numbers this code can use.

        A bundle built before this part existed, or for another version of
        the contract, still answers for new requests. Only this part of the
        page is then not offered, until the next daily bundle.
        """
        if open_requests == "off" or not invented(predictor):
            return None
        bundle = predictor.bundle
        with method_lock:
            if bundle.bundle_id not in methods:
                methods.clear()
                try:
                    methods[bundle.bundle_id] = checked_method(bundle)
                except (ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError):
                    log.error("the optional open-request data failed validation")
                    methods[bundle.bundle_id] = None
                if methods[bundle.bundle_id] is None:
                    metrics.count("open_requests_unavailable")
            return methods[bundle.bundle_id]

    def new_answer_for(predictor: Predictor, moment: pd.Timestamp):
        """A request less than an hour old is a new request, and the contract gives it that answer, with no neighborhood selected. This builds it."""
        def build(name: str) -> Optional[Dict[str, Any]]:
            if name not in predictor.services:
                return None
            raw = predictor.predict(name, None, moment, for_display=True)
            return filing.resident_projection(predictor, raw, moment, display_checks)["answer"]
        return build

    def common_services(predictor: Predictor) -> List[str]:
        """Use a fixed public order in ordinary service. Never rank a small local count."""
        if not invented(predictor):
            common = ("Illegal Parking", "Pothole", "Missed Waste Pick-up", "Litter & Debris",
                      "Street Light Outage", "Needle Pickup")
            return [name for name in common if predictor.services.get(name, {}).get("status") == "supported"
                    and new_request_form(display_checks, name) != display.NO_NUMBER]
        counted = [(int((predictor.bundle.evidence.get(name) or {}).get("opened_last_28_days") or 0), name)
                   for name, info in predictor.services.items() if info.get("status") == "supported"
                   and new_request_form(display_checks, name) != display.NO_NUMBER]
        return [name for count, name in sorted(counted, key=lambda pair: (-pair[0], pair[1]))[:COMMON_SERVICES] if count > 0]

    templates = filing.FilingTemplates(display_checks)

    def stamped(body: Dict[str, Any], predictor: Predictor, current: pd.Timestamp, request_id: Optional[str]) -> Dict[str, Any]:
        """What every answer about a request carries, whichever route gave it."""
        body.update({"data_origin": data_origin(predictor.bundle),
                     "request_id": request_id if request_id and REQUEST_ID.fullmatch(request_id) and not reads_as_reference(request_id) else None,
                     "model_version": predictor.bundle.model_version, "bundle_id": predictor.bundle.bundle_id,
                     "answered_at_boston_time": current.strftime("%Y-%m-%dT%H:%M:%S"), "disclaimer": DISCLAIMER})
        return body

    @app.get(f"{API}/options", tags=["estimates"], summary="Issue types and neighborhoods that can be asked about")
    async def options() -> Dict[str, Any]:
        predictor = require_ready()
        method = method_in_use(predictor)
        catalog = public.options(predictor.options())
        for entry in catalog["services"]:
            if entry["status"] == "supported" and new_request_form(display_checks, entry["name"]) == display.NO_NUMBER:
                entry.update(status="unsupported", horizons=[])
        return {"model_version": predictor.bundle.model_version, "synthetic": invented(predictor),
                "resident_interface": INTERFACE, "data_origin": data_origin(predictor.bundle),
                "today_boston": now().strftime("%Y-%m-%d"),
                "data_cutoff_boston_time": predictor.bundle.data_cutoff.strftime("%Y-%m-%dT%H:%M:%S"), **catalog,
                "common_services": common_services(predictor),
                # What this deployment offers beyond the estimate for a new request, so the page can show only what works.
                "features": {"open_requests": open_requests if method is not None else "off", "lookup": lookup if invented(predictor) else "off",
                             "open_requests_validated": method.validated if method is not None else None}}

    @app.get(f"{API}/predictions", tags=["estimates"], summary="Estimate when a new case is likely to be closed",
             responses={422: {"description": "Invalid input"}, 429: {"description": "Rate limit reached"}, 503: {"description": "Not ready"}})
    async def predictions(
        request: Request,
        service_name: Optional[str] = Query(None, alias="service", description="Issue type, exactly as listed by /options"),
        neighborhood: Optional[str] = Query(None, description="Neighborhood, exactly as listed by /options. Leave out to get the default estimate without selecting a neighborhood."),
    ) -> Dict[str, Any]:
        limited(request, (limiter,))
        predictor = require_ready()
        if not service_name:
            raise error("missing_service", "service")
        if "at" in request.query_params:
            raise error("clock_override", "at")
        if len(service_name) > 120 or (neighborhood and len(neighborhood) > 80):
            metrics.count("input_too_long")
            raise error("input_too_long")
        moment = now()
        try:
            result = await templates.answer(predictor, service_name, neighborhood or None, moment, clock=now)
        except filing.UnstableClock:
            raise error("not_ready") from None
        except UnknownOption as exc:
            metrics.count(f"unknown_{exc.field}")            # counted, never recorded
            raise error(f"unknown_{exc.field}", exc.field)
        result["synthetic"] = invented(predictor)
        metrics.count(f"answer_{result['status']}")
        result["next"] = {"label": "Report it to Boston 311", "url": OFFICIAL_311_URL}       # the one next action. This site never files a request
        result["disclaimer"] = DISCLAIMER
        return result

    # These handlers are absent from both the ordinary router and its schema.
    def disabled(*args, **kwargs):
        return lambda handler: handler

    describe = app.get if open_requests == "counted" else disabled
    sample_list = app.get if lookup == "synthetic" else disabled
    sample_answer = app.post if lookup == "synthetic" else disabled

    @describe(f"{API}/open-requests", include_in_schema=isolated_preview and open_requests == "counted", tags=["estimates"], summary="For a request that is still open: how it compares, and how much longer",
             responses={404: {"description": "Not offered by this deployment"}, 422: {"description": "Invalid input"}, 429: {"description": "Rate limit reached"}})
    async def open_requests_route(
        request: Request,
        service_name: Optional[str] = Query(None, alias="service", description="Issue type, exactly as listed by /options"),
        reported_on: Optional[str] = Query(None, description="The day the request was reported, such as 2026-12-14 (Boston date)"),
        reported_at: Optional[str] = Query(None, description="About what time of that day, such as 14:30. Optional. Leave blank if the time is uncertain."),
        request_id: Optional[str] = Query(None, description="Any short random text. It is returned unchanged, so a page can match answers to questions."),
    ) -> Dict[str, Any]:
        """The fallback for a resident who does not have the reference number at hand: issue type and day of reporting.

        The answer is for a request that is still open now. It is not the
        forecast for a new request, which would be wrong for a request that
        has already waited.
        """
        if open_requests == "off":
            raise error("not_enabled")
        predictor = require_ready()                 # before anything is counted: a page waiting for the service to start must not use up its tries
        if method_in_use(predictor) is None:
            raise error("not_enabled")
        limited(request, (limiter,))
        if not service_name:
            raise error("missing_service", "service")
        if len(service_name) > 120 or (request_id and len(request_id) > 40):
            metrics.count("input_too_long")
            raise error("input_too_long")
        if request_id and (not REQUEST_ID.fullmatch(request_id) or reads_as_reference(request_id)):
            metrics.count("invalid_request_id")     # an id is random text. A request number in its place would end up in an address
            raise error("invalid_request_id", "request_id")
        if service_name not in predictor.services:
            metrics.count("unknown_service")
            raise error("unknown_service", "service")
        current = now()
        try:
            if not reported_on or not DAY.fullmatch(reported_on):
                raise ValueError("not a day")
            day = pd.Timestamp(reported_on)
            if day > current.normalize() or (current.normalize() - day).days > MAX_DESCRIBED_AGE_DAYS:
                raise ValueError("out of range")
        except (ValueError, OverflowError):
            metrics.count("invalid_date")
            raise error("invalid_date", "reported_on")
        at_time = None
        if reported_at:
            told = CLOCK_TIME.fullmatch(reported_at)
            at_time = (int(told.group(1)), int(told.group(2))) if told else None
            entered = day + pd.Timedelta(hours=at_time[0], minutes=at_time[1]) if at_time else None
            if entered is None or entered > current or pd.isna(entered.tz_localize(BOSTON_TZ, ambiguous="NaT", nonexistent="NaT")):
                metrics.count("invalid_clock_time")
                raise error("invalid_clock_time", "reported_at")
        body = await run_in_threadpool(answer_described, service_name, day, current, services=predictor.services, method=method_in_use(predictor),
                                       data_cutoff=predictor.bundle.data_cutoff, at_time=at_time, new_answer_for=new_answer_for(predictor, current))
        metrics.count(f"open_request_{body['answer']['kind']}")
        for name in open_contract.counter_names(body["answer"]):          # which rule decided and which screen was shown: counts only
            metrics.count(name)
        return stamped({"kind": "open_request", "synthetic": invented(predictor), **body}, predictor, current, request_id)

    @sample_answer(f"{API}/lookups", include_in_schema=isolated_preview and lookup == "synthetic", tags=["estimates"], summary="Try a named scenario from the invented preview",
              responses={404: {"description": "Not offered by this deployment"}, 422: {"description": "Unknown example"},
                         429: {"description": "Rate limit reached"}, 503: {"description": "The lookup cannot be read right now"}})
    async def lookups_route(request: Request) -> Dict[str, Any]:
        """Send the name of an invented example. Never send a City reference."""
        if lookup == "off":
            raise error("not_enabled")
        # An invented sample POST must come from the same page origin.
        origin = (request.headers.get("origin") or "").rstrip("/")
        if (len(request.headers.getlist("origin")) > 1
                or (origin and origin != f"{request.url.scheme}://{request.headers.get('host', '')}")):
            metrics.count("lookup_other_origin")
            raise error("origin_not_allowed")
        # And only as JSON. A page elsewhere can send plain text without asking first. It cannot send JSON without the
        # browser asking this service, and the answer to that question is the rule above.
        if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
            metrics.count("lookup_not_json")
            raise error("not_json")
        predictor = require_ready()                 # before anything is counted: a page waiting for the service to start must not use up its tries
        if not invented(predictor):
            raise error("not_enabled")
        limited(request, lookup_limiters)
        declared = request.headers.get("content-length", "")
        if declared and (not re.fullmatch(r"[0-9]{1,6}", declared) or int(declared) > MAX_LOOKUP_BODY_BYTES):
            metrics.count("input_too_long")
            raise error("input_too_long")
        # The body is read piece by piece and given up at the limit. Reading it whole first would let anyone fill the
        # service's memory with one request that never states its length.
        raw = await body_up_to(request, MAX_LOOKUP_BODY_BYTES)
        if raw is None:
            metrics.count("input_too_long")
            raise error("input_too_long")
        try:
            sent = strict_json(raw)
            if (not isinstance(sent, dict) or not isinstance(sent.get("sample"), str)
                    or not set(sent) <= {"sample", "request_id"}):
                raise ValueError("invalid example selection")
        except (ValueError, UnicodeDecodeError, RecursionError):
            metrics.count("invalid_body")
            raise error("invalid_body")
        sent_id = sent.get("request_id")
        if sent_id is not None and (not isinstance(sent_id, str) or not REQUEST_ID.fullmatch(sent_id) or reads_as_reference(sent_id)):
            metrics.count("invalid_request_id")     # an id is random text. A request number in its place would be repeated in the answer
            raise error("invalid_request_id", "request_id")
        current = now()
        index = SyntheticIndex(predictor.bundle.options["services"], lambda: current, lambda: predictor.bundle.data_cutoff)
        choice = sent["sample"]
        if choice not in {sample["id"] for sample in index.examples()}:
            metrics.count("lookup_invalid")
            raise error("invalid_sample", "sample")
        try:
            # In a worker thread: a request less than an hour old gets the answer for a new one, which may need a whole table.
            body = await run_in_threadpool(answer_lookup, EXAMPLE_INPUTS[choice], index=index, services=predictor.services, method=method_in_use(predictor),
                                           now=current, new_answer_for=new_answer_for(predictor, current))
        except InvalidReference:
            raise error("invalid_sample", "sample") from None
        except LookupUnavailable:
            metrics.count("lookup_unavailable")
            raise error("lookup_unavailable", headers={"Retry-After": "60"})
        metrics.count(f"lookup_{body['result']}")
        for name in open_contract.counter_names(body["answer"]):
            metrics.count(name)
        return stamped({"kind": "lookup", "synthetic": True, **body}, predictor, current, sent_id)

    @sample_list(f"{API}/lookups/samples", include_in_schema=isolated_preview and lookup == "synthetic", tags=["estimates"], summary="Named examples for the invented preview")
    async def lookup_samples() -> Dict[str, Any]:
        if lookup != "synthetic":
            raise error("not_enabled")
        predictor = require_ready()
        if not invented(predictor):
            raise error("not_enabled")
        current = now()
        index = SyntheticIndex(predictor.bundle.options["services"], lambda: current, lambda: predictor.bundle.data_cutoff)
        return {"synthetic": True, "data_origin": "example", "samples": index.examples()}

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
            "release_policy": predictor.bundle.options.get("release_policy"), "enforced_floor": None if isolated_preview else load_floor(),
            "official_311_url": OFFICIAL_311_URL,
        })
        response.update(identity(predictor.bundle))
        return response

    # -- pages --------------------------------------------------------------------
    if STATIC.exists():
        def page(filename):
            path = STATIC / filename
            if (STATIC.is_symlink() or STATIC.resolve() != STATIC or path.is_symlink() or
                    not path.is_file() or path.stat().st_nlink != 1 or path.resolve().parent != STATIC):
                raise HTTPException(status_code=404)
            return FileResponse(path)

        @app.api_route("/static/{asset}", methods=["GET", "HEAD"], include_in_schema=False)
        async def asset_file(asset: str) -> FileResponse:
            if asset not in ASSETS:
                raise HTTPException(status_code=404)
            return page(asset)

        @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
        async def index() -> FileResponse:
            return page("index.html")

        @app.get("/methodology", include_in_schema=False)
        async def methodology() -> FileResponse:
            return page("methodology.html")

    return app


def main(argv=None) -> int:
    """Use explicit local inputs. Never search for a previous release or verifier."""
    import uvicorn

    parser = argparse.ArgumentParser(description="Serve a signed local filing bundle.")
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--key-file", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    try:
        ipaddress.ip_address(args.host)
        if not 1024 <= args.port <= 65535:
            raise ValueError
        if args.key_file.absolute().is_relative_to(args.release_dir.absolute()):
            raise ValueError
        app = create_app(release_dir=args.release_dir, bundle_key=read_verifier(args.key_file))
    except Exception:
        raise SystemExit("Check the local release, separate verifier file and listening address.") from None
    uvicorn.run(app, host=args.host, port=args.port, access_log=False, proxy_headers=False, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
