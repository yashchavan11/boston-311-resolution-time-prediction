"""A public example reader for ten invented reports. It cannot query any City service.

Only the small reader image is exposed. The fixed worker address and Google
identity token come from the platform. No browser headers cross that boundary.
The model and its decryption key never enter this container.
"""
from __future__ import annotations

import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import time
from urllib.parse import quote, urlsplit


# Regression fingerprints of minimized responses on invented scenarios only.
# A digest can reject a changed response. It cannot stand in for a prediction.
PINS = {
    "bin": "a92d11938721cf5c7076aae19bceab7796d8ea7b29478fde5084378ab5ad0d51",
    "overflow": "f8fe6d411d6cd380ecabadcafe8c3d34817be97d7551ac54f115986f633fdc49",
    "park": "a01eafc34d0b4d56ed3877eb4d386e97bfe0fff2e871ebb23c28d2dd0b119839",
    "prune": "87279d170681ca4e665ff9d88bcf37d5a798ae8fb8c576f659fb791fefd31e59",
    "road": "ff3bfc4551e2c24d8cd80f0bd7a3d0a835a663d9aa17800eef4583c0766fc0cf",
    "rubbish": "db2bdc2d608fdb1216856681ce39b24e2f305c3a11cab18bb2889aa31880dbae",
    "sidewalk": "4562f53264618516855a13291b203855054a53a46f19647620560aefa7fbf68b",
    "sign": "dc8440cc6b8190196437a999f292ac409a3365f7511f86d9c277a183fb1fc551",
    "street": "e650d94f34833a0939e1354646ef8eb345d62b8b1cff1cd22d55c85306dd40fc",
    "tree": "55f334f5939158040d339038387976afb733b3e1376df16db72a6104f4fec0a4",
}
FIELDS = frozenset(("source", "status", "reason", "opened", "checked", "elapsedMinutes",
                    "tenth", "moment", "method", "usedText", "start", "until"))
MEDIA = {"index.html": b"text/html; charset=utf-8", "guide.css": b"text/css; charset=utf-8",
         "guide.js": b"text/javascript; charset=utf-8",
         **{"art/" + key + ".png": b"image/png" for key in sorted(set(PINS) | {"graffiti"})}}
HEADERS = (
    (b"cache-control", b"no-store, max-age=0"), (b"referrer-policy", b"no-referrer"),
    (b"x-content-type-options", b"nosniff"), (b"x-frame-options", b"DENY"),
    (b"cross-origin-resource-policy", b"same-origin"),
    (b"permissions-policy", b"camera=(), microphone=(), geolocation=(), payment=()"),
    (b"content-security-policy", b"default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
     b"connect-src 'self'; base-uri 'none'; form-action 'none'; object-src 'none'; frame-ancestors 'none'"),
)
JSON = b"application/json; charset=utf-8"
UNAVAILABLE = b'{"state":"unavailable"}'
REFUSED = b'{"state":"invalid"}'
BUSY = b'{"state":"busy"}'
CLOUD_HOST = rb"b311-demo-web-[a-z0-9-]+(?:\.[a-z0-9-]+){0,2}\.run\.app"
MODEL = r"https://b311-guide-trial-[a-z0-9-]+(?:\.[a-z0-9-]+){0,2}\.run\.app"


def require(ok):
    if not ok:
        raise ValueError("Request unavailable")


def serialize(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode()


def distinct(pairs):
    result = dict(pairs)
    require(len(pairs) == len(result))
    return result


def minimize(label: str, raw: bytes) -> bytes:
    require(label in PINS and type(raw) is bytes and 0 < len(raw) <= 2048)
    value = json.loads(raw.decode("ascii"), object_pairs_hook=distinct)
    require(type(value) is dict and set(value) == FIELDS | {"updated", "service"})
    require(value["source"] == "example" and value["updated"] is None)
    content = serialize({field: value[field] for field in FIELDS})
    require(hashlib.sha256(content).hexdigest() == PINS[label])
    return content


def invoke(audience: str, label: str) -> bytes:
    """Use Google's per-service identity endpoint. Do not follow redirects or use proxies."""
    require(label in PINS and re.fullmatch(MODEL, audience))
    return forward(audience, "/v1/example", serialize({"example": label}))


def forward(audience: str, path: str, body: bytes) -> bytes:
    """The caller must have validated and reconstructed the small JSON payload."""
    require(path in ("/v1/example", "/v1/forecast") and re.fullmatch(MODEL, audience))
    require(type(body) is bytes and 0 < len(body) <= 1400)
    dest = urlsplit(audience).hostname
    meta = http.client.HTTPConnection("metadata.google.internal", timeout=2.)
    try:
        meta.request("GET", "/computeMetadata/v1/instance/service-accounts/default/identity?audience=" +
                     quote(audience, safe=""), headers={"Metadata-Flavor": "Google"})
        response = meta.getresponse()
        require(response.status == 200 and response.getheader("Metadata-Flavor") == "Google")
        token = response.read(8193)
        require(100 < len(token) <= 8192 and re.fullmatch(rb"[\w-]+\.[\w-]+\.[\w-]+", token))
    finally:
        meta.close()

    # This host only comes from the operator's pinned service configuration.
    client = http.client.HTTPSConnection(dest, timeout=44.)
    try:
        client.request("POST", path, body,
                       {"Content-Type": "application/json", "Authorization": "Bearer " + token.decode("ascii")})
        response = client.getresponse()
        require(response.status == 200 and response.getheader("Content-Type") == JSON.decode("ascii"))
        require(not response.getheader("Content-Encoding") and not response.getheader("Set-Cookie"))
        return response.read(2049)
    finally:
        client.close()


def pages(folder: Path, pins: dict):
    require(folder.resolve() == folder and not folder.is_symlink() and folder.is_dir())
    require(set(pins) == set(MEDIA) and
            {p.relative_to(folder).as_posix() for p in folder.rglob("*")} == set(MEDIA) | {"art"})
    result = {}
    for filename, kind in MEDIA.items():
        path = folder / filename
        require(path.resolve() == path and path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)
        require(0 < path.stat().st_size <= 150000)
        data = path.read_bytes()
        require(hashlib.sha256(data).hexdigest() == pins[filename])
        result["/" if filename == "index.html" else "/" + filename] = (kind, data)
    return result


def single(scope, name):
    values = [v for k, v in scope["headers"] if k.lower() == name]
    require(len(values) <= 1)
    return values[0] if values else None


async def read_choice(scope, receive, local=False):
    host = single(scope, b"host")
    if local:
        require(re.fullmatch(rb"127\.0\.0\.1:[0-9]{4,5}", host))
    else:
        require(re.fullmatch(CLOUD_HOST, host))
    require(single(scope, b"origin") == (b"http://" if local else b"https://") + host)
    require(single(scope, b"sec-fetch-site") in (None, b"same-origin"))
    require(single(scope, b"content-type") == b"application/json")
    require(all(single(scope, h) is None for h in (b"transfer-encoding", b"content-encoding", b"expect")))
    raw = single(scope, b"content-length")
    require(raw and re.fullmatch(rb"[1-9][0-9]?", raw) and int(raw) <= 36)
    data = bytearray()
    for _ in range(8):
        event = await receive()
        require(event["type"] == "http.request")
        block = event.get("body", b"")
        require(len(data) + len(block) <= int(raw))
        data.extend(block)
        if not event.get("more_body", False):
            break
    else:
        raise ValueError("Invalid request")
    require(len(data) == int(raw))
    # Accept only one of ten literal byte strings. Never parse submitted text.
    for name in PINS:
        if data == serialize({"example": name}):
            return name
    raise ValueError("Invalid request")


class Admission:
    """Per-process backpressure. Never treat a process counter as a project billing cap."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.times = deque()
        self.last = None

    def allow(self):
        now = self.clock()
        if self.last is not None and now < self.last:
            return False
        self.last = now
        while self.times and now - self.times[0] >= 3600:
            self.times.popleft()
        if len(self.times) >= 360 or (len(self.times) >= 36 and now - self.times[-36] < 60):
            return False
        self.times.append(now)
        return True


async def send_reply(send, code, raw, kind=JSON):
    await send({"type": "http.response.start", "status": code,
                "headers": [*HEADERS, (b"content-type", kind), (b"content-length", str(len(raw)).encode())]})
    await send({"type": "http.response.body", "body": raw})


def signal(event, elapsed):
    require(event in ("answered", "unavailable"))
    print(json.dumps({"event": event, "elapsed_ms": int(max(0., min(60., elapsed)) * 1000)}), flush=True)


class Gateway:
    """One bounded worker. Invalid requests, page views and probes never wake the model."""

    def __init__(self, assets, worker, *, local=False, metric=signal):
        self.assets, self.worker = assets, worker
        self.local, self.metric = local, metric
        self.limit = Admission()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.queued = 0
        self.draining = False

    async def dispatch(self, label, worker, finish, receive, send, *, report=True):
        """Share admission and a single bounded executor across inference paths."""
        if self.queued >= 4 or not self.limit.allow():
            return await send_reply(send, 429, BUSY)
        start = time.monotonic()
        future = self.pool.submit(worker, label)
        self.queued += 1
        work = asyncio.wrap_future(future)
        work.add_done_callback(self.finished)
        # Stop work that is still queued after a visitor changes their choice.
        # A running thread retains its admission slot until its actual completion.
        disconnect = asyncio.create_task(receive())
        try:
            done, _ = await asyncio.wait((work, disconnect), timeout=48., return_when=asyncio.FIRST_COMPLETED)
            if disconnect in done:
                future.cancel()
                return
            require(work in done)
            result = finish(label, work.result())
        except asyncio.CancelledError:
            future.cancel()
            raise
        except Exception:
            future.cancel()
            if report:
                self.metric("unavailable", time.monotonic() - start)
            return await send_reply(send, 503, UNAVAILABLE)
        finally:
            disconnect.cancel()
            await asyncio.gather(disconnect, return_exceptions=True)
        if report:
            self.metric("answered", time.monotonic() - start)
        return await send_reply(send, 200, result)

    async def lifespan(self, receive, send):
        while True:
            event = await receive()
            if event["type"] == "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            elif event["type"] == "lifespan.shutdown":
                self.draining = True
                self.pool.shutdown(wait=False, cancel_futures=True)
                await send({"type": "lifespan.shutdown.complete"})
                return

    def finished(self, future):
        self.queued -= 1
        if not future.cancelled():
            future.exception()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            return await self.lifespan(receive, send)
        if scope["type"] != "http":
            return
        path, method = scope.get("path", ""), scope.get("method")
        if scope.get("query_string") or scope.get("root_path") or scope.get("raw_path") != path.encode():
            return await send_reply(send, 404, REFUSED)
        if self.draining:
            return await send_reply(send, 503, UNAVAILABLE)
        if method == "GET" and path in ("/readyz", "/healthz"):
            return await send_reply(send, 200, b'{"state":"ready"}')
        if method in ("GET", "HEAD") and path in self.assets:
            kind, raw = self.assets[path]
            return await send_reply(send, 200, raw, kind)
        if method != "POST" or path != "/v1/example":
            return await send_reply(send, 404, REFUSED)
        try:
            label = await asyncio.wait_for(read_choice(scope, receive, self.local), 2.)
        except (asyncio.TimeoutError, KeyError, ValueError, TypeError):
            return await send_reply(send, 400, REFUSED)
        return await self.dispatch(label, self.worker, minimize, receive, send)


def cloud_reader(directory: Path, pins: dict):
    require(os.environ.get("K_SERVICE") == "b311-demo-web" and os.environ.get("K_REVISION", "").startswith("b311-demo-web-"))
    audience = os.environ["PRIVATE_MODEL_ORIGIN"]
    require(re.fullmatch(MODEL, audience) and not (directory / "model.sealed").exists())
    return Gateway(pages(directory / "web", pins), lambda label: invoke(audience, label))
