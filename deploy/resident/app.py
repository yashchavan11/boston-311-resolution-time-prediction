"""Single public origin. Boston lookups run only in the resident's browser."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import time

from deploy.reader import gateway
from deploy.reader.filing import BoardReader
from . import protocol


MEDIA = {
    "index.html": b"text/html; charset=utf-8",
    "resident.css": b"text/css; charset=utf-8",
    "beta.js": b"text/javascript; charset=utf-8",
    "lookup.js": b"text/javascript; charset=utf-8",
    "app.js": b"text/javascript; charset=utf-8",
    "catalog.js": b"text/javascript; charset=utf-8",
    "scenes.js": b"text/javascript; charset=utf-8",
}
CANONICAL = b"boston311waits.web.app"
ALIAS = b"boston311waits.firebaseapp.com"
CSP = (b"default-src 'none'; script-src 'self'; style-src 'self'; img-src data: 'self'; "
       b"connect-src 'self' https://311.boston.gov/open311/v2/requests/; base-uri 'none'; "
       b"form-action 'none'; object-src 'none'; frame-ancestors 'none'")
HEADERS = [(key, CSP if key == b"content-security-policy" else value) for key, value in gateway.HEADERS]


def verified(directory: Path):
    """Check the final serving files, including the fixed artwork and vocabulary."""
    root = directory / "web"
    pins = json.loads((directory / "web-pins.json").read_bytes(), object_pairs_hook=gateway.distinct)
    protocol.accept(set(pins) == set(MEDIA))
    protocol.accept(root.resolve() == root and set(MEDIA) == {p.name for p in root.iterdir()})
    files = {}
    for name, mime in MEDIA.items():
        path = root / name
        cap = 2100000 if name == "scenes.js" else 150000
        protocol.accept(path.is_file() and path.resolve() == path and path.stat().st_nlink == 1
                        and 0 < path.stat().st_size < cap)
        raw = path.read_bytes()
        protocol.accept(hashlib.sha256(raw).hexdigest() == pins[name])
        files["/" if name == "index.html" else "/" + name] = (mime, raw)
    size, _, _ = capabilities(files["/catalog.js"][1])
    return files, size


def capabilities(catalog):
    """Validate the reader's own capabilities independently of a stale tab."""
    if catalog is None:
        return None, False, frozenset()
    prefix = b"const residentConfig="
    protocol.accept(catalog.startswith(prefix) and catalog.endswith(b";\n"))
    config = json.loads(catalog[len(prefix):-2], object_pairs_hook=gateway.distinct)
    protocol.accept(tuple(config["services"]) == protocol.SERVICES)
    vocabulary = config["vocabulary"]
    protocol.accept(0 < len(vocabulary) < 1000 and sorted(set(vocabulary)) == vocabulary)
    protocol.accept(config["version"] == protocol.VERSION)
    enabled = "v2" in config
    services = []
    if enabled:
        choice = config["v2"]
        protocol.accept(type(choice) is dict and set(choice) == {"version", "areas", "services"})
        protocol.accept(type(choice["version"]) is int and choice["version"] == protocol.RESIDENT_VERSION)
        protocol.accept(choice["areas"] in ([], list(protocol.NEIGHBORHOODS)))
        services = choice["services"]
        protocol.accept(type(services) is list and bool(services) == bool(choice["areas"]))
        protocol.accept(all(type(k) is int and 0 <= k < len(protocol.SERVICES) for k in services))
        protocol.accept(services == sorted(set(services)))
    protocol.checked_vocabulary(vocabulary)
    return len(vocabulary), enabled, frozenset(services)


def origin_ok(scope, local):
    """Accept only first-party browser origins. Forwarded headers never control the destination."""
    host = gateway.single(scope, b"host")
    origin = gateway.single(scope, b"origin")
    protocol.accept(host and origin and gateway.single(scope, b"sec-fetch-site") in (None, b"same-origin"))
    if local:
        protocol.accept(re.fullmatch(rb"127\.0\.0\.1:[0-9]{4,5}", host) and origin == b"http://" + host)
        return
    known = (CANONICAL, ALIAS)
    protocol.accept(host in known or re.fullmatch(gateway.CLOUD_HOST, host))
    protocol.accept(origin == b"https://" + host or origin in [b"https://" + key for key in known])


class Reader(gateway.Gateway):
    def __init__(self, assets, worker, predictor, vocabulary_size, *, local=False, board=None):
        super().__init__(assets, worker, local=local)
        body = assets["/catalog.js"][1] if "/catalog.js" in assets else None
        size, self.v2, self.area_services = capabilities(body)
        protocol.accept(size is None or vocabulary_size == size)
        self.board = BoardReader() if board is None else board
        self.predictor = predictor
        self.size = vocabulary_size

    async def lifespan(self, receive, send):
        try:
            await super().lifespan(receive, send)
        finally:
            self.board.close()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await super().__call__(scope, receive, send)
        path, verb = scope.get("path", ""), scope.get("method")
        if scope.get("raw_path") != path.encode() or scope.get("query_string") or scope.get("root_path"):
            return await gateway.send_reply(send, 404, gateway.REFUSED)
        if self.draining:
            return await gateway.send_reply(send, 503, gateway.UNAVAILABLE)
        if verb in ("GET", "HEAD") and path in self.assets:
            kind, raw = self.assets[path]
            await send({"type": "http.response.start", "status": 200,
                        "headers": [*HEADERS, (b"content-type", kind), (b"content-length", str(len(raw)).encode())]})
            return await send({"type": "http.response.body", "body": raw if verb == "GET" else b""})
        if path == "/decisions.json" and verb == "GET":
            try:
                data = await self.board.read()
            except ValueError:
                return await gateway.send_reply(send, 503, gateway.UNAVAILABLE)
            return await gateway.send_reply(send, 200, data)
        if path not in ("/v1/example", "/v1/forecast") or verb != "POST":
            return await super().__call__(scope, receive, send)
        try:
            origin_ok(scope, self.local)
            raw = await asyncio.wait_for(protocol.read_body(scope, receive), 2.)
            if path == "/v1/example":
                label, = [name for name in gateway.PINS if raw == protocol.compact({"example": name})]
                return await self.dispatch(label, self.worker, gateway.minimize, receive, send)
            features = protocol.validate(raw, int(time.time()), self.size)
            if features.area is not None:
                protocol.accept(self.v2)
                protocol.accept(not features.area or features.service in self.area_services)
        except (ValueError, KeyError, TypeError, TimeoutError):
            return await gateway.send_reply(send, 400, gateway.REFUSED)
        return await self.dispatch(features, self.predictor, lambda current, reply: protocol.checked_answer(reply, current),
                                   receive, send, report=False)


def cloud_reader(directory):
    protocol.accept(os.environ.get("K_SERVICE") == "b311-demo-web" and
                    os.environ.get("K_REVISION", "").startswith("b311-demo-web-"))
    audience = os.environ["PRIVATE_MODEL_ORIGIN"]
    protocol.accept(re.fullmatch(gateway.MODEL, audience) and not (directory / "model.sealed").exists())
    files, size = verified(directory)
    return Reader(files, lambda label: gateway.invoke(audience, label),
                  lambda f: gateway.forward(audience, "/v1/forecast", f.data()), size)


def main():
    import uvicorn

    protocol.accept(os.environ.get("PORT") == "8080")
    app = cloud_reader(Path("/opt/guide"))
    uvicorn.run(app, host="0.0.0.0", port=8080, workers=1, lifespan="on", http="h11", ws="none",
                access_log=False, proxy_headers=False, server_header=False, log_level="critical",
                timeout_keep_alive=3, timeout_graceful_shutdown=8, h11_max_incomplete_event_size=8192)
