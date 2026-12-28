"""Fail-closed ASGI endpoint for the IAM-only generated-scenario trial.

The runtime has no City client, account state, ticket entry or free-text API.
It accepts only a fixed example label. Provider ingress must require IAM.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
import re
import sys
import time

from .answers import validate
from .domain import Refused
from .ensemble import check
from .examples import EXAMPLES, example
from .gallery import POLICY, assets


MAX_REQUEST = 72
MAX_RESPONSE = 2048
READY = {"state": "ready"}
BUSY = {"state": "busy"}
UNAVAILABLE = {"state": "unavailable"}
REJECTED = {"state": "invalid"}
COMMON = (
    (b"cache-control", b"no-store, max-age=0"),
    (b"pragma", b"no-cache"),
    (b"referrer-policy", b"no-referrer"),
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"permissions-policy", b"camera=(),microphone=(),geolocation=()"),
)
# Exact outcomes for a fixed set of invented situations are a regression
# contract for this release. Do not use them as evaluation or training data.
CHECKS = {
    "road": ("ready", "intake", 5, True),
    "street": ("ready", "remaining", 2, False),
    "rubbish": ("ready", "remaining", 9, False),
    "bin": ("high", None, None, False),
    "overflow": ("first", None, None, False),
    "prune": ("age", None, None, False),
    "sidewalk": ("reopened", None, None, False),
    "tree": ("transferred", None, None, False),
    "park": ("closed", None, None, False),
    "sign": ("unknown", None, None, False),
}


def compute(model, label):
    result = validate(example(model, label), model.roster)
    check(result["source"] == "example")
    actual = tuple(result[k] for k in ("reason", "moment", "tenth", "usedText"))
    check(actual == CHECKS[label])
    return result


def ready_model(model):
    """Require real encoding, an explicit opt-out, and the separate waiting clock."""
    from datetime import timedelta
    from .answers import answer
    from .domain import Observation
    from .examples import EXAMPLE_CLOCK

    check(set(EXAMPLES) == set(CHECKS))
    encode = model.encoder
    count = 0

    def measured(items):
        nonlocal count
        count += 1
        return encode(items)

    try:
        model.encoder = measured
        for name in CHECKS:
            before = count
            result = compute(model, name)
            if name == "road":
                check(count == before + 1 and result["method"] == "adaptive")
            elif name != "bin":
                check(count == before)
        start = EXAMPLE_CLOCK - timedelta(minutes=30)
        before = count
        for permission, expected in ((False, "incumbent"), (True, "adaptive")):
            case = Observation("Pothole", start, EXAMPLE_CLOCK, "open", source="example")
            outcome = answer(case, True, model, now=EXAMPLE_CLOCK, allow_words=permission)
            check(outcome["reason"] == "ready" and outcome["method"] == expected and not outcome["usedText"])
        held = Observation("Illegal Graffiti", start, EXAMPLE_CLOCK, "open", source="example")
        check(answer(held, True, model, now=EXAMPLE_CLOCK)["reason"] == "held")
        check(count == before)
    finally:
        model.encoder = encode
    return model


def engine():
    """Only a release image may select the engine. Never switch on failure."""
    mode = os.environ.get("GUIDE_ENCODER", "reference")
    check(mode in ("reference", "array-fp32"))
    if mode == "array-fp32":
        from .array_bert import Encoder
    else:
        from .encoder import Encoder
    return Encoder


def load_deployed():
    """Local files and an operator-pinned, read-only secret version."""
    Encoder = engine()
    from .portable import from_mounts

    check(__debug__ and sys.flags.isolated and sys.dont_write_bytecode)
    check(os.environ.get("GUIDE_PURPOSE") == "private-generated-trial")
    check(os.environ.get("HF_HUB_OFFLINE") == "1" and os.environ.get("TRANSFORMERS_OFFLINE") == "1")
    check(not any(os.environ.get(key) for key in ("B311_LOOKUP", "B311_BUNDLE_DIR", "B311_OPEN_REQUESTS")))
    model = from_mounts(Path("/opt/guide/model.sealed"), Path("/run/guide/key"),
                        os.environ["GUIDE_DIGEST"], os.environ["GUIDE_VERIFIER"],
                        Encoder(Path("/opt/guide/bert")))
    ready = ready_model(model)
    check(type(ready.encoder) is Encoder)
    if Encoder.__module__ == "b311.resident_lab.array_bert":
        measurement("array_ready")
    else:
        check(Encoder.__module__ == "b311.resident_lab.encoder")
        measurement("reference_ready")
    return ready


def block_external_readers(event, args):
    """Defense in depth for Python libraries, separate from infrastructure policy."""
    if event in ("socket.connect", "socket.sendto", "urllib.Request", "http.client.connect"):
        raise PermissionError("No network clients in the example runtime.")


def _header(scope, key):
    values = [v for k, v in scope.get("headers", ()) if k.lower() == key]
    if len(values) > 1:
        raise Refused()
    return values[0] if values else None


async def read_label(scope, receive):
    """Only the literal client contract. Reject extra fields and repeated keys."""
    if (_header(scope, b"content-type") != b"application/json" or
            _header(scope, b"content-encoding") is not None or
            _header(scope, b"transfer-encoding") is not None):
        raise Refused()
    length = _header(scope, b"content-length")
    if not length or not re.fullmatch(rb"[1-9][0-9]?", length) or int(length) > MAX_REQUEST:
        raise Refused()
    body = bytearray()
    for _ in range(8):
        event = await receive()
        if event["type"] != "http.request":
            raise Refused()
        chunk = event.get("body", b"")
        if len(body) + len(chunk) > int(length):
            raise Refused()
        body.extend(chunk)
        if not event.get("more_body", False):
            break
    else:
        raise Refused()
    if len(body) != int(length):
        raise Refused()
    match = re.fullmatch(rb'\s*\{\s*"example"\s*:\s*"([a-z]{1,12})"\s*\}\s*', body)
    if match is None:
        raise Refused()
    label = match[1].decode("ascii")
    if label not in EXAMPLES:
        raise Refused()
    return label


async def send_bytes(send, code, body, kind, *, csp=b"default-src 'none'; frame-ancestors 'none'; base-uri 'none'"):
    await send({"type": "http.response.start", "status": code,
                "headers": list(COMMON) + [(b"content-type", kind), (b"content-length", str(len(body)).encode()),
                                           (b"content-security-policy", csp)]})
    await send({"type": "http.response.body", "body": body})


async def reply(send, code, value):
    raw = json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("ascii")
    check(len(raw) <= MAX_RESPONSE)
    await send_bytes(send, code, raw, b"application/json; charset=utf-8")


def measurement(event, seconds=0.):
    """Bounded operational signal. Never add request data, IDs or exception details."""
    check(event in {"startup_ok", "startup_failure", "answered", "unavailable", "busy", "invalid",
                    "array_ready", "reference_ready"})
    print(json.dumps({"event": event, "elapsed_ms": int(min(300., max(0., seconds)) * 1000.)}), flush=True)


class Trial:
    def __init__(self, initialize=load_deployed, metric=measurement, *, reader=None):
        self.initialize = initialize
        self.metric = metric
        self.pages = {} if reader is None else assets(reader)
        self.model = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.running = None
        self.draining = False

    def _finish(self, work):
        if not work.cancelled() and work.exception() is not None:
            self.model = None
        if self.running is work:
            self.running = None

    async def lifespan(self, receive, send):
        while True:
            event = await receive()
            if event["type"] == "lifespan.startup":
                started = time.monotonic()
                try:
                    check(not self.draining and self.model is None)
                    self.model = await asyncio.get_running_loop().run_in_executor(self.executor, self.initialize)
                    check(self.model is not None)
                except Exception:
                    self.model = None
                    self.metric("startup_failure")
                    self.executor.shutdown(wait=False, cancel_futures=True)
                    return await send({"type": "lifespan.startup.failed", "message": "Guide not ready"})
                self.metric("startup_ok", time.monotonic() - started)
                await send({"type": "lifespan.startup.complete"})
            elif event["type"] == "lifespan.shutdown":
                self.draining = True
                self.model = None
                self.executor.shutdown(wait=True, cancel_futures=True)
                return await send({"type": "lifespan.shutdown.complete"})

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            return await self.lifespan(receive, send)
        if scope["type"] != "http":
            return
        path = scope.get("path", "")
        method = scope.get("method")
        if scope.get("query_string") or scope.get("raw_path") != path.encode() or scope.get("root_path"):
            return await reply(send, 404, REJECTED)
        ok = self.model is not None and not self.draining
        if method == "GET" and path in ("/readyz", "/healthz"):
            return await reply(send, 200 if ok else 503, READY if ok else UNAVAILABLE)
        if method == "GET" and path in self.pages:
            kind, content = self.pages[path]
            return await send_bytes(send, 200, content, kind, csp=POLICY)
        if method != "POST" or path != "/v1/example":
            return await reply(send, 404, REJECTED)
        if not ok:
            return await reply(send, 503, UNAVAILABLE)
        try:
            label = await asyncio.wait_for(read_label(scope, receive), timeout=2.)
        except (Refused, asyncio.TimeoutError, KeyError, TypeError, ValueError):
            self.metric("invalid")
            return await reply(send, 400, REJECTED)
        if self.running is not None:
            self.metric("busy")
            return await reply(send, 429, BUSY)
        if self.model is None or self.draining:
            return await reply(send, 503, UNAVAILABLE)
        start = time.monotonic()
        self.running = asyncio.get_running_loop().run_in_executor(self.executor, partial(compute, self.model, label))
        self.running.add_done_callback(self._finish)
        try:
            value = await asyncio.wait_for(asyncio.shield(self.running), timeout=8.)
        except Exception:
            self.model = None
            self.metric("unavailable")
            return await reply(send, 503, UNAVAILABLE)
        self.metric("answered", time.monotonic() - start)
        return await reply(send, 200, value)


def main():
    import uvicorn

    check(os.environ.get("GUIDE_PURPOSE") == "private-generated-trial")
    local = os.environ.get("GUIDE_LOCAL_REHEARSAL") == "1"
    if local:
        check(not os.environ.get("K_SERVICE") and not os.environ.get("K_REVISION"))
    else:
        check(os.environ.get("K_SERVICE") == "b311-guide-trial" and os.environ.get("K_REVISION"))
    port = int(os.environ.get("PORT", "8080"))
    check(1024 <= port <= 65535)
    sys.addaudithook(block_external_readers)
    uvicorn.run(Trial(reader=Path("/opt/guide/web")), host="127.0.0.1" if local else "0.0.0.0",
                port=port, workers=1, lifespan="on", http="h11", ws="none",
                access_log=False, proxy_headers=False, server_header=False, log_level="critical",
                timeout_keep_alive=3, timeout_graceful_shutdown=8, h11_max_incomplete_event_size=8192)


if __name__ == "__main__":
    main()
