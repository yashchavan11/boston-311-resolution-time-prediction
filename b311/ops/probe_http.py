"""Read a small JSON monitoring response from the configured origin only."""
from __future__ import annotations

import urllib.request
from urllib.parse import urlsplit


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ValueError("A monitoring request must not be redirected")


def read(base, route, *, token=None, origin=None, timeout=45):
    from b311.ops.publish import strict_json

    parts = urlsplit(base)
    if (not parts.hostname or parts.username is not None or parts.password is not None
            or parts.path not in ("", "/") or parts.query or parts.fragment or "\\" in base
            or not base.isascii() or not base.isprintable() or any(c.isspace() for c in base)):
        raise ValueError("Invalid service address")
    if not (parts.scheme == "https" and parts.port in (443, None)):
        if parts.scheme != "http" or parts.hostname not in ("127.0.0.1", "::1") or not parts.port:
            raise ValueError("Expected an HTTPS origin or an explicit loopback test port")
    target = urlsplit(route)
    if (target.scheme or target.netloc or target.fragment or target.path not in (
            "/readyz", "/admin/metrics", "/admin/dashboard", "/api/v1/options", "/api/v1/predictions",
            "/api/v1/freshness", "/api/v1/model") or (target.query and target.path != "/api/v1/predictions")):
        raise ValueError("Unknown monitoring route")
    request = urllib.request.Request(base.rstrip("/") + route, headers={"User-Agent": "b311-ops", "Cache-Control": "no-store"})
    if token:
        if route not in ("/admin/metrics", "/admin/dashboard"):
            raise ValueError("Operator authentication is restricted to the operator endpoint")
        request.add_unredirected_header("X-Admin-Token", token)
    if origin:
        request.add_unredirected_header("Origin", origin)
    opener = urllib.request.build_opener(NoRedirect())
    with opener.open(request, timeout=timeout) as response:
        data = response.read(512 * 1024 + 1)
        if response.status != 200 or len(data) > 512 * 1024:
            raise ValueError("Invalid service response")
        body = strict_json(data)
        if not isinstance(body, dict):
            raise ValueError("Missing service object")
        return body, {k.lower(): v for k, v in response.headers.items()}
