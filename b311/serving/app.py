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
B311_BUNDLE_FOLDER       a local folder for offline signature and integrity checks
B311_BUNDLE_RELEASE      release of the private state repository, read with its read-only credential
B311_REQUIRE_PRIVATE_RELEASE  mandatory on Render, requires an approved revision and verified source receipt
B311_APPROVED_PRODUCT_SHA    exact reviewed commit, compared with Render's own revision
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
import math
import re
import os
import secrets
import tempfile
import threading
import time
from collections import OrderedDict, defaultdict, deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Mapping, Optional, Tuple

import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders

from b311 import __version__
from b311.bundle import BundleError, load_bundle
from b311.clock import BOSTON_TZ
from b311.open_method import OpenMethod
from b311.serving import deployment, display, filing, open_contract, public
from b311.serving.filing import DISPLAY_CHECKS_FILE, new_request_form
from b311.serving.identity import INTERFACE, data_origin, identity, serving_digest
from b311.serving.fetch import Refresher, folder_reader, http_reader, private_release_reader
from b311.serving.lookup import (
    EXAMPLE_INPUTS, InvalidReference, LookupUnavailable, SyntheticIndex, answer_described, answer_lookup, parse_reference,
    source_block,
)
from b311.serving.remaining import checked_method
from b311.ops.publish import strict_json
from b311.serving.predictor import (
    EXPIRED_AFTER_HOURS, OFFICIAL_311_URL, STALE_AFTER_HOURS, TIME_STEP_MINUTES, Predictor, UnknownOption,
    boston_now, check_floor, check_return_scope, is_invented_bundle, load_floor, release_check,
)

STATIC = Path(__file__).resolve().parent / "static"
ASSETS = frozenset({"styles.css", "app.js", "core.js", "config.js", "methodology.js", "ops.js"})
API = "/api/v1"
MAX_TIME_SHIFT_HOURS = 36.0
WARM_AHEAD_SECONDS = 90.0         # the next step's answers are started this long before the step begins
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
    "invalid_time": (422, f"'at' must be a Boston local time within {int(MAX_TIME_SHIFT_HOURS)} hours of now, such as 2026-12-22T09:30:00."),
    "time_needs_token": (403, "A time other than now can be asked about only with the administrator token. Leave 'at' out to ask about now."),
    "missing_service": (422, "The 'service' parameter is required."),
    "input_too_long": (422, "A parameter is longer than allowed."),
    "rate_limited": (429, "Too many requests. Try again shortly."),
    "not_ready": (503, "No verified model bundle is loaded."),
    "forbidden": (403, "This operation needs a valid administrator token."),
    "reload_failed": (409, "The new bundle failed its checks. The previous bundle is still serving."),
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


    def operator_summary(self) -> dict:
        """Export only broad, eligible transport signals. No visit counts or histogram partitions."""
        from b311.ops.disclosure import ERROR_RATE, LATENCY

        data = self.snapshot()
        jobs = {"bundle_refresh_failed", "reload_failed", "reload_ok", "rollback", "rollback_refused"}
        result = {"uptime_seconds": data["uptime_seconds"], "counters": {
            k: v for k, v in data["counters"].items() if k in jobs}}
        counts = data["latency_counts"].get(f"{API}/predictions", [])
        if sum(counts) >= 220:
            # A null upper bound on a populated histogram is the open
            # overflow bucket, not a missing observation. Its lower bound
            # already exceeds the alert threshold. Never report infinity.
            upper = data["prediction_latency_ms_upper_bound"]["p95"]
            result["latency_band"] = LATENCY[int(upper is None or upper > 250)]
        traffic = [(k.rsplit(" ", 1)[-1], value) for k, value in data["requests"].items() if k.startswith("/api/")]
        total = sum(value for _, value in traffic)
        failed = sum(value for code, value in traffic if code.startswith("5"))
        if total >= 200 and all(n == 0 or n >= 11 for n in (failed, total - failed)):
            result["error_band"] = ERROR_RATE[int(failed * 100 > total * 2)]
        return result


class Service:
    """Holds the current predictor and swaps it only for a bundle that passes its checks."""

    def __init__(self, bundle_dir: Optional[Path], pinned_manifest_sha256: Optional[str] = None, *, isolated_preview=False, managed=False):
        self.isolated_preview = isolated_preview
        self.managed = managed
        self.confirmed_manifest = None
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
            if self.isolated_preview:
                release_check(candidate, isolated_preview=True)
            else:
                release_check(candidate)
                if self.managed and not deployment.verify_source(candidate.bundle):
                    raise BundleError("A verified private source receipt is required")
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
            if not self.isolated_preview:
                check_floor(self.previous.bundle, load_floor())
            check_return_scope(self.predictor.bundle, self.previous.bundle)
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
    chains = (request.headers.getlist("x-forwarded-for") if hasattr(request.headers, "getlist")
              else [request.headers.get("x-forwarded-for", "")])
    # An empty hop or duplicate chain must not shift the trusted position.
    forwarded = [part.strip() for part in chains[0].split(",")] if len(chains) == 1 and chains[0] else []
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
        chain = [rate_key(value) for value in forwarded[-trusted_proxy_hops:]]
        if all(chain):
            seen.append("counted_by_forwarded_address")
            return chain[0], seen
    seen.append("counted_by_connection_address")
    return (rate_key(peer) or peer), seen


def client_of(request: Request, trusted_proxy_hops: int = 0, address_header: Optional[str] = None) -> str:
    """The address used for rate limiting. See ``describe_client``."""
    return describe_client(request, trusted_proxy_hops, address_header)[0]


def load_display_checks() -> Dict[str, Any]:
    return filing.load_display_checks(DISPLAY_CHECKS_FILE)


def _positive_setting(value, *, whole: bool = False):
    try:
        number = int(value) if whole else float(value)
        if (type(value) is bool or not math.isfinite(number) or number <= 0
                or (whole and (type(value) not in (int, str) or not str(value).strip().isdecimal()))):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Rate, freshness and refresh settings must be positive and finite") from None
    return number


def _error_category(message):
    """Operators need an actionable reason. Paths and raw upstream errors stay private."""
    if not message:
        return None
    for token, category in (("signature", "Publication signature check failed"),
                            ("does not match the hash", "The archive does not match the hash"),
                            ("later horizon", "Invalid probability at a later horizon"),
                            ("ACTIVE.json", "Cannot read ACTIVE.json"),
                            ("FALLBACK.json", "Cannot read FALLBACK.json"),
                            ("bundle-", "Cannot read the bundle-archive file"),
                            ("manifest", "The bundle manifest could not be verified"),
                            ("release check", "The release check failed")):
        if token in str(message):
            return category
    return "Bundle verification failed"


def _refresh_status(refresher):
    if refresher is None:
        return None
    status = refresher.last_result.copy()
    result = {k: status.get(k) for k in ("checked", "loaded")}
    result.update({k: _error_category(status.get(k)) for k in ("last_error", "fallback_error")})
    fallback = status.get("on_fallback")
    result["on_fallback"] = ({"since_utc": fallback.get("since_utc"),
                              "the_newest_publication_failed_with": _error_category(fallback.get("the_newest_publication_failed_with"))}
                             if fallback else None)
    return result


def create_app(bundle_dir: Optional[Path] = None, admin_token: Optional[str] = None, rate_limit_per_minute: int = 60,
               pinned_manifest_sha256: Optional[str] = None, now=boston_now, trusted_proxy_hops: Optional[int] = None,
               bundle_source=None, bundle_key: Optional[bytes] = None, start_refresher: bool = True, monitoring_file: Optional[Path] = None,
               client_address_header: Optional[str] = None, warm_in_background: bool = True, keep_warm: bool = False,
               open_requests: Optional[str] = None, lookup: Optional[str] = None, lookup_rate_limit_per_minute: int = 10,
               display_checks: Optional[Dict[str, Any]] = None, isolated_preview: bool = False,
               preview_origins: Optional[List[str]] = None, settings: Optional[Mapping[str, str]] = None) -> FastAPI:
    """Ordinary deployments offer filing estimates only. Named samples need a local, explicitly isolated fixture."""
    if type(isolated_preview) is not bool or (preview_origins is not None and not isolated_preview):
        raise ValueError("Only an isolated preview accepts preview origins")
    if isolated_preview:
        if bundle_dir is None or bundle_source is not None or monitoring_file is not None or bundle_key is not None:
            raise ValueError("An isolated preview needs only a local invented bundle")
        start_refresher, keep_warm, warm_in_background = False, False, False
    # A local signed fixture injects a complete, credential-free mapping.
    # Never clear or mutate the process environment, even temporarily.
    config = {} if isolated_preview else (os.environ if settings is None else dict(settings))
    managed = deployment.hosted(config)
    if settings is not None and (deployment.hosted(os.environ) or (isolated_preview and deployment.hosted(settings))):
        raise RuntimeError("Local overrides are disabled on the managed service")
    if managed:
        deployment.require_configuration(config)
        if any(x is not None for x in (bundle_dir, bundle_source, bundle_key, pinned_manifest_sha256,
                                       admin_token, monitoring_file, trusted_proxy_hops, client_address_header,
                                       open_requests, lookup)) or not start_refresher:
            raise RuntimeError("The managed service requires its approved source and automatic reader")
    if config.get("B311_BUNDLE_URL"):
        raise RuntimeError("Public model distribution is not supported")
    bundle_dir = bundle_dir or (Path(config["B311_BUNDLE_DIR"]) if config.get("B311_BUNDLE_DIR") else None)
    admin_token = admin_token if admin_token is not None else config.get("B311_ADMIN_TOKEN")
    pinned = pinned_manifest_sha256 or config.get("B311_BUNDLE_SHA256") or None
    hops = trusted_proxy_hops if trusted_proxy_hops is not None else int(config.get("B311_TRUSTED_PROXY_HOPS", "0") or 0)
    address_header = (client_address_header if client_address_header is not None else config.get("B311_CLIENT_ADDRESS_HEADER", "")).strip().lower() or None
    open_requests = (open_requests if open_requests is not None else config.get("B311_OPEN_REQUESTS", "off")).strip().lower() or "off"
    lookup = (lookup if lookup is not None else config.get("B311_LOOKUP", "off")).strip().lower() or "off"
    if open_requests not in ("off", "counted"):
        raise RuntimeError("B311_OPEN_REQUESTS must be 'off' or 'counted'")
    if lookup not in ("off", "synthetic"):
        raise RuntimeError("B311_LOOKUP must be 'off' or 'synthetic'. Looking up real requests is not built.")
    if not isolated_preview:
        # Even simultaneously misconfigured flags and a lookalike model name
        # must never expose the demo on a deployed API.
        open_requests = lookup = "off"
    if display_checks is not None and not isolated_preview:
        raise ValueError("Ordinary serving requires the checked filing list")
    display_checks = display_checks if display_checks is not None else load_display_checks()
    if type(hops) is not int or hops < 0:
        raise ValueError("The trusted proxy count must be a nonnegative integer")
    rate = _positive_setting(config.get("B311_RATE_LIMIT", rate_limit_per_minute), whole=True)
    lookups_per_minute = _positive_setting(config.get("B311_LOOKUP_RATE_LIMIT", lookup_rate_limit_per_minute), whole=True)
    refresh_seconds = _positive_setting(config.get("B311_REFRESH_SECONDS", "600"))
    fresh_within_hours = _positive_setting(config.get("B311_FRESHNESS_HOURS", "36"))

    app = FastAPI(
        title="Boston 311 closure estimate",
        # Do not redirect a mistyped route, which could echo a private
        # query in Location before the handler gets a chance to reject it.
        redirect_slashes=False,
        version=__version__,
        description="An independent estimate of when the City of Boston is likely to close a new 311 case. "
                    "Not affiliated with the City of Boston. Using this API never files a 311 request.",
        docs_url=f"{API}/docs", openapi_url=f"{API}/openapi.json", redoc_url=None,
    )
    service = Service(bundle_dir, pinned, isolated_preview=isolated_preview, managed=managed)
    serving_digest()  # Capture the loaded source identity before answering any requests.
    metrics = Metrics()
    limiter = RateLimiter(rate)
    lookup_limiters = (RateLimiter(lookups_per_minute, 60.0), RateLimiter(lookups_per_minute * 6, 3600.0))
    app.state.service, app.state.metrics, app.state.limiter, app.state.lookup_limiters = service, metrics, limiter, lookup_limiters

    def invented(predictor: Predictor) -> bool:
        return isolated_preview and is_invented_bundle(predictor.bundle)

    if bundle_dir is not None and service.try_load():
        if not isolated_preview:
            service.warm(now(), warm_in_background)
    if isolated_preview and (service.predictor is None or not invented(service.predictor)):
        raise RuntimeError("The invented preview bundle could not be verified")

    # Optional: follow the bundles the scheduled job publishes.
    refresher = None
    source = bundle_source
    if source is None and config.get("B311_BUNDLE_RELEASE"):
        # A staging copy: the bundle is on a release of the private repository, so nothing is public before the owner says so.
        if not (config.get("B311_STATE_REPO") and config.get("B311_STATE_READ_TOKEN")):
            raise RuntimeError("B311_BUNDLE_RELEASE needs B311_STATE_REPO and B311_STATE_READ_TOKEN")
        source = private_release_reader(config["B311_STATE_REPO"], config["B311_BUNDLE_RELEASE"], config["B311_STATE_READ_TOKEN"],
                                        require_private=True)
    elif source is None and config.get("B311_BUNDLE_FOLDER"):
        source = folder_reader(Path(config["B311_BUNDLE_FOLDER"]))
    key = bundle_key if bundle_key is not None else config.get("B311_BUNDLE_KEY", "").encode("utf-8")
    if source is not None and (not isinstance(key, bytes) or not key.strip()):
        raise RuntimeError("A configured publication source requires a verification key")
    monitoring_cache: Dict[str, Any] = {"summary": None, "read_at": 0.0, "error": None}
    monitoring_reader = threading.Lock()
    local_change = threading.Lock()
    # The monitoring summary is kept out of public storage. The operator page reads it from a private release, if a
    # read-only token is configured. Without one the page still shows what the service knows about itself.
    private_monitoring = None
    if config.get("B311_STATE_REPO") and config.get("B311_STATE_READ_TOKEN"):
        private_monitoring = private_release_reader(config["B311_STATE_REPO"], config.get("B311_STATE_RELEASE", "service-state"),
                                                    config["B311_STATE_READ_TOKEN"], require_private=True)
    origins = (preview_origins or []) if isolated_preview else config.get("B311_ALLOWED_ORIGINS", "*").split(",")
    allowed_origins = {o.strip().rstrip("/") for o in origins if o.strip()}
    noindex = isolated_preview or config.get("B311_NOINDEX", "") == "1"
    if source is not None and key:
        cache = Path(config.get("B311_BUNDLE_CACHE") or tempfile.mkdtemp(prefix="b311-bundles-"))

        def after_load(folder: Path) -> Dict[str, Any]:
            loaded = service.load_from(folder)
            if not loaded.get("unchanged"):
                service.warm(now(), warm_in_background)
            if private_monitoring is None:
                try:                                              # a local folder or a private mirror may carry the summary next to the bundle
                    monitoring_cache["summary"] = strict_json(source("monitoring.json", 5 * 1024 * 1024))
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
                service.confirmed_manifest = manifest
                if service.last_error == earlier_error:
                    service.last_error = None
                service.rolled_back_from = None  # a verified publication now matches the operator's choice

        def protected_folders():
            with service.lock:
                paths = [service.bundle_dir]
                paths.extend(p.bundle.folder for p in (service.predictor, service.previous) if p is not None)
                return tuple(Path(folder) for folder in paths if folder is not None)

        refresher = Refresher(source, key, cache, after_load, lambda: service.predictor.bundle.bundle_id if service.predictor else None,
                              interval_seconds=refresh_seconds, on_error=note_error,
                              left_by_the_operator=lambda: service.rolled_back_from, on_verified=note_verified,
                              protected_folders=protected_folders)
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
        if exc.reason:
            body["error"]["reason"] = exc.reason
        return JSONResponse(body, status_code=exc.status, headers=exc.headers)

    def allowed_origin(origin: str) -> Optional[str]:
        """What to answer a page on another address that asks to read the public API: "*", its own address, or nothing."""
        if "*" in allowed_origins:
            return "*"
        return origin if origin in allowed_origins else None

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
            if request.method == "OPTIONS" and request.url.path == lookups and origin and request.headers.get("access-control-request-method"):
                # A cross-origin JSON request for an invented example is
                # permitted only for an explicitly named demo origin.
                headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Vary": "Origin"}
                allow = lookup_origin(origin)
                requested = {name.strip().lower() for name in request.headers.get("access-control-request-headers", "").split(",") if name.strip()}
                if (allow and len(request.headers.getlist("origin")) == 1
                        and request.headers.get("access-control-request-method") == "POST" and requested <= {"content-type"}):
                    headers.update({"Access-Control-Allow-Origin": allow, "Access-Control-Allow-Methods": "POST",
                                    "Access-Control-Allow-Headers": "Content-Type", "Access-Control-Max-Age": "600"})
                metrics.observe(f"{lookups} (preflight)", 204, (time.perf_counter() - started) * 1000)
                return await Response(status_code=204, headers=headers)(scope, receive, send)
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
                if noindex:
                    headers.setdefault("X-Robots-Tag", "noindex, nofollow")
                # Only read-only filing endpoints are eligible for wildcard CORS.
                # Neither the preview POST nor the operator endpoints allow it.
                operator_query = path == f"{API}/predictions" and "at" in request.query_params
                if origin and not operator_query and request.url.path.startswith(API) and (
                        request.method in ("GET", "HEAD") or (request.method == "POST" and request.url.path == lookups)):
                    allow = lookup_origin(origin) if request.url.path.startswith((lookups, f"{API}/open-requests")) else allowed_origin(origin)
                    if allow:
                        headers["Access-Control-Allow-Origin"] = allow
                        if allow != "*":
                            headers["Vary"] = "Origin"
                if request.url.path.startswith(API) or request.url.path.startswith("/admin"):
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

    def usable():
        with service.lock:
            active = service.predictor
            if managed and not deployment.active(active, service.confirmed_manifest, refresher, service.rolled_back_from):
                return None
            return active

    def require_ready() -> Predictor:
        active = usable()
        if active is None:
            raise error("not_ready")
        return active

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
        predictor = usable()
        if predictor is None:
            return JSONResponse({"status": "not_ready", "reason": "no verified bundle is loaded"}, status_code=503)
        age_hours = elapsed_hours(predictor.bundle.data_cutoff, now())
        return JSONResponse({
            "status": "ready", "model_version": predictor.bundle.model_version, **identity(predictor.bundle),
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
        predictor = usable()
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
        client, seen = describe_client(request, hops, address_header)
        for name in seen:
            metrics.count(name)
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

    def lookup_origin(origin: str) -> Optional[str]:
        """Only an explicitly named demo origin can read a cross-origin sample response."""
        return origin if origin in allowed_origins and origin != "*" else None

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
        at: Optional[str] = Query(None, description="For the operator only, with the administrator token: a Boston local time to ask about instead of now."),
        x_admin_token: Optional[str] = Header(None),
    ) -> Dict[str, Any]:
        limited(request, (limiter,))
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
                if pd.isna(moment) or moment.tzinfo is not None:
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
            if at:
                raw = await run_in_threadpool(predictor.predict, service_name, neighborhood or None, moment)
                result = filing.project(predictor, raw, moment)
            else:
                result = await templates.answer(predictor, service_name, neighborhood or None, moment, clock=now)
        except filing.UnstableClock:
            raise error("not_ready") from None
        except UnknownOption as exc:
            metrics.count(f"unknown_{exc.field}")            # counted, never recorded
            raise error(f"unknown_{exc.field}", exc.field)
        # A publication can change while the first answer is still being
        # prepared. A fresh request must observe any restriction it added.
        if usable() is not predictor:
            raise error("not_ready")
        result["synthetic"] = invented(predictor)
        if at:
            current = now()
            # This authenticated diagnostic asks the current bundle about
            # a chosen moment. It is neither a logged forecast nor a new
            # resident answer. Always keep group histories out of this view.
            result.update(diagnostic=True, answered_at_boston_time=current.strftime("%Y-%m-%dT%H:%M:%S"),
                          current_forecasts_withheld=source_block(predictor.bundle.data_cutoff, current)["is_expired"],
                          disclaimer="Operator diagnostic using the loaded bundle at the requested time.")
            metrics.count("operator_diagnostic")
            return result
        metrics.count(f"answer_{result['status']}")
        result["next"] = {"label": "Report it to Boston 311", "url": OFFICIAL_311_URL}       # the one next action. This site never files a request
        result["disclaimer"] = DISCLAIMER
        return result

    @app.get(f"{API}/open-requests", include_in_schema=isolated_preview and open_requests == "counted", tags=["estimates"], summary="For a request that is still open: how it compares, and how much longer",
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

    @app.post(f"{API}/lookups", include_in_schema=isolated_preview and lookup == "synthetic", tags=["estimates"], summary="Try a named scenario from the invented preview",
              responses={404: {"description": "Not offered by this deployment"}, 422: {"description": "Unknown example"},
                         429: {"description": "Rate limit reached"}, 503: {"description": "The lookup cannot be read right now"}})
    async def lookups_route(request: Request) -> Dict[str, Any]:
        """Send the name of an invented example. Never send a City reference."""
        if lookup == "off":
            raise error("not_enabled")
        # Only this project's own pages may send a lookup. A browser names the page that sent the request, and a page that
        # is neither this service's own nor named in B311_ALLOWED_ORIGINS is refused before anything is read or counted.
        origin = (request.headers.get("origin") or "").rstrip("/")
        if (len(request.headers.getlist("origin")) > 1
                or (origin and lookup_origin(origin) is None and origin != f"{request.url.scheme}://{request.headers.get('host', '')}")):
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

    @app.get(f"{API}/lookups/samples", include_in_schema=isolated_preview and lookup == "synthetic", tags=["estimates"], summary="Named examples for the invented preview")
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
        # The historical trial describes the original policy, never the loaded model.
        if (response["data_origin"] == "city" and response["recipe"] == "blend_slot_curve_joint_gbm"
                and (response.get("enforced_floor") or {}).get("released_recipe") == response["recipe"]):
            response["historical_reference"] = {
                "summary": "The original filing policy was checked once on 11,905 initially supported requests in November and December 2026. "
                           "The average squared probability error at 1, 3 and 7 days was 0.1105, compared with 0.1145 "
                           "for a daily average by service. Lower scores are better.",
                "known_limits": ["This is a historical comparison. It does not establish accuracy of the loaded model.",
                                 "The 30-day estimate was too early to check in that evaluation."],
            }
        return response

    # -- administration ---------------------------------------------------------
    @app.post("/admin/reload", tags=["administration"], summary="Load the bundle on disk if it passes its checks")
    async def reload(x_admin_token: Optional[str] = Header(None)) -> Dict[str, Any]:
        require_admin(x_admin_token)
        # A reader follows signed publications only. A cache folder by
        # itself cannot prove a new activation or override a rollback.
        if refresher is not None:
            raise ApiError(409, "signed_publication", "This service updates through its signed publication.")
        if not local_change.acquire(blocking=False):
            raise ApiError(409, "change_in_progress", "A local model change is already in progress.")
        try:
            loaded = await run_in_threadpool(service.load)
        except Exception as exc:  # noqa: BLE001
            service.last_error = f"{type(exc).__name__}: {exc}"
            metrics.count("reload_failed")
            status, message = ERRORS["reload_failed"]
            raise ApiError(status, "reload_failed", f"{message} {_error_category(service.last_error)}") from None
        finally:
            local_change.release()
        if not loaded.get("unchanged"):
            service.warm(now(), warm_in_background)
        metrics.count("reload_ok")
        return {"status": "loaded", **loaded}

    @app.post("/admin/rollback", tags=["administration"], summary="Return to the bundle that was serving before the last reload")
    async def rollback(x_admin_token: Optional[str] = Header(None)) -> Dict[str, Any]:
        require_admin(x_admin_token)
        if not local_change.acquire(blocking=False):
            raise ApiError(409, "change_in_progress", "A local model change is already in progress.")
        try:
            if not service.rollback():
                raise ApiError(409, "nothing_to_roll_back", "No earlier bundle is held in memory.")
            metrics.count("rollback")
            return {"status": "rolled_back", "model_version": service.predictor.bundle.model_version, "bundle_id": service.predictor.bundle.bundle_id}
        except BundleError:
            metrics.count("rollback_refused")
            raise ApiError(409, "rollback_restricted", "An earlier model does not preserve the current restrictions.") from None
        finally:
            local_change.release()

    @app.get("/admin/metrics", tags=["administration"], summary="Operational counters")
    async def admin_metrics(x_admin_token: Optional[str] = Header(None)) -> Dict[str, Any]:
        require_admin(x_admin_token)
        out = metrics.operator_summary()
        out["bundle"] = None if service.predictor is None else {
            "model_version": service.predictor.bundle.model_version, "bundle_id": service.predictor.bundle.bundle_id,
            "data_cutoff": str(service.predictor.bundle.data_cutoff),
            "manifest_sha256": service.predictor.bundle.manifest_sha256, "loaded_at_unix": service.loaded_at}
        out["last_bundle_error"] = _error_category(service.last_error)
        out["bundle_refresh"] = _refresh_status(refresher)
        return out

    @app.get("/admin/dashboard", tags=["administration"], summary="Everything the operator page shows")
    async def dashboard(x_admin_token: Optional[str] = Header(None)) -> Dict[str, Any]:
        require_admin(x_admin_token)
        from b311.ops.quality import RULES
        from b311.ops.disclosure import safe_monitoring
        if private_monitoring is not None and time.time() >= monitoring_cache["read_at"] and monitoring_reader.acquire(blocking=False):
            # Serve the last safe projection to other visitors even when
            # the single private read outlasts the failure retry interval.
            try:
                body = await run_in_threadpool(private_monitoring, "monitoring.json", 5 * 1024 * 1024)
                monitoring_cache["summary"] = strict_json(body)
                monitoring_cache["error"] = None
                monitoring_cache["read_at"] = time.time() + 300     # read at most once in five minutes
            except Exception:  # noqa: BLE001 - the page still shows what the service knows about itself
                monitoring_cache["error"] = "The private monitoring summary could not be read"
                monitoring_cache["read_at"] = time.time() + 30      # after a failure, try again sooner
            finally:
                monitoring_reader.release()
        summary = monitoring_cache["summary"]
        path = monitoring_file or (Path(config["B311_MONITORING_FILE"]) if config.get("B311_MONITORING_FILE") else None)
        if summary is None and path is not None and Path(path).exists():
            try:
                raw_summary = await run_in_threadpool(Path(path).read_bytes)
                summary = strict_json(raw_summary)
            except (OSError, ValueError, RecursionError):
                monitoring_cache["error"] = "The local monitoring summary could not be read"
        predictor = service.predictor
        age = None if predictor is None else round(elapsed_hours(predictor.bundle.data_cutoff, now()), 1)
        return {
            "service": {**metrics.operator_summary(), "ready": predictor is not None, "last_bundle_error": _error_category(service.last_error),
                        "bundle_refresh": _refresh_status(refresher),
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

        @app.get("/ops", include_in_schema=False)
        async def ops() -> FileResponse:
            return page("ops.html")

    return app


def main() -> int:
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the Boston 311 closure estimate service.")
    parser.add_argument("--bundle", type=Path, default=None if deployment.hosted(os.environ) else os.environ.get("B311_BUNDLE_DIR", "bundles/current"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    uvicorn.run(create_app(args.bundle, keep_warm=True), host=args.host, port=args.port, access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
