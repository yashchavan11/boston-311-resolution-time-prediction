"""Run the static 311 reader on invented decisions, only on loopback.

    python -I -B benchmarks/service/invented_beta.py --port 8768

No training, data files, model, remote service, credentials, or export mode.
The original reader still validates its own response and chooses its own slot.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
import hashlib
from http.server import BaseHTTPRequestHandler
import json
from pathlib import Path
import re
from socketserver import ThreadingTCPServer
from types import MappingProxyType


STATIC = Path(__file__).resolve().parents[2] / "b311" / "serving" / "static"
HOST = "127.0.0.1"
UTC = timezone.utc
# Review these three sources together when a reader change is intentional.
# The digest uses Git line endings. Serve the script and stylesheet as read.
PINS = MappingProxyType({
    "beta.html": "7732fb8a2032f3d6b397ddc8f6df1bf91f2037f421ebe5089eb1287de6c76b30",
    "beta.js": "5e9eba9e0b5eb40d78a28f2352f3ad8e948fd4bf4ad1730daa82b8024f9ff74e",
    "beta.css": "67baf13ba9e615304742e0e822de21b4d0d0fb0fbc420e61e8716cab4ba4b069",
})
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
       "connect-src 'self'; base-uri 'none'; form-action 'none'; object-src 'none'; frame-ancestors 'none'")

# These presentations exercise the vocabulary. None comes from observed cases.
DURATIONS = {"Improper Trash Storage": "h5", "Missed Waste Pick-up": "d1",
             "Needle Pickup": "h0", "Sticker Request": "w2", "Trash Placed Out Early": "d3"}
SHARES = {
    "Construction Debris": "f7-3", "Dead Animal General": "f3-8", "Domestic Animal Issue": "f7-5",
    "Fallen Tree or Branches": "f3-7", "Illegal Dumping or Disposal": "f7-6", "Illegal Parking": "f1-8",
    "Illegally Blocked Sidewalk": "f1-7", "Litter & Debris": "f7-4", "Overflowing Trash": "f1-9",
    "Park Groundskeeping": "f7-5", "Pothole": "f7-4", "Pruning Request": "f7-2", "Sidewalk Repair": "f7-0",
    "Street Light Outage": "f3-8", "Utility Contractor Complaints": "f7-4", "Wild Animal Issue": "f3-7",
}
EXAMPLES = MappingProxyType({**DURATIONS, **SHARES, "Other": "x", "Illegal Graffiti": "x"})
SLOTS = 4


def decisions(now: datetime) -> bytes:
    """A short UTC window. Same invented choices for everyone at the same step."""
    if now.tzinfo is None or now.utcoffset() != timedelta(0):
        raise ValueError("Use an explicit UTC clock")
    start = now.replace(minute=now.minute // 5 * 5, second=0, microsecond=0)
    end = start + timedelta(minutes=5 * SLOTS)
    stamp = "%Y-%m-%dT%H:%M:%SZ"
    payload = {
        "schema": 1,
        "source_utc": start.strftime(stamp),
        "start_utc": start.strftime(stamp),
        "end_utc": end.strftime(stamp),
        "services": {label: [code] * SLOTS for label, code in EXAMPLES.items()},
    }
    return json.dumps(payload, allow_nan=False, separators=(",", ":"), sort_keys=True).encode("ascii")


# Only the local HTML loads this adapter. The pinned reader builds an article
# off-screen, inserts it, then either focuses it or builds an announcement
# using the inserted heading and context. Relabel the detached article before
# insertion. A MutationObserver would run too late for that first announcement.
NOTICE = r"""(function () {
  "use strict";
  if (location.protocol !== "http:" || location.hostname !== "127.0.0.1") { return; }
  const result = document.getElementById("planning-result");
  const insert = result.replaceChildren.bind(result);
  Object.defineProperty(result, "replaceChildren", {value: function (...nodes) {
    if (nodes.length === 0) { return insert(); }
    const article = nodes[0];
    const subject = article.querySelector("#answer-subject");
    const title = article.querySelector("#answer-title");
    const context = article.querySelector("#answer-context");
    const stamp = context.querySelector(".stamp");
    const clock = stamp.querySelector("time");
    const pending = context.querySelector(".caution");
    if (nodes.length !== 1 || !subject || !title || !clock) { throw new Error("Unsupported example screen"); }
    if (pending) {
      pending.remove();
    } else {
      title.textContent = subject.textContent === "Illegal Graffiti"
        ? "Past forecasts missed the mark. No estimate is shown."
        : "No estimate in this example.";
    }
    const label = document.createElement("span");
    label.className = "independent";
    label.textContent = "Invented example. ";
    title.prepend(label);
    stamp.replaceChildren("No live forecast. Example clock · ", clock, " · Boston time");
    return insert(article);
  }});
  // If the label cannot be installed, never start the decision reader.
  const reader = document.createElement("script");
  reader.src = "./beta.js";
  document.head.append(reader);
})();
""".encode("utf-8")


def _page(html: bytes) -> bytes:
    text = html.decode("utf-8")
    replacements = (
        ("Boston 311 Wait Times · Independent beta", "Boston 311 Wait Times · Invented examples"),
        ("Find the City’s tracker, understand a Boston 311 status or see a likely wait before you file a new request.",
         "Try the resident reader with invented waiting times. No live forecast is provided."),
        ('<script src="./beta.js" defer></script>', '<script src="./example-notice.js" defer></script>'),
        ('<p class="independent">Independent beta</p>',
         '<p class="independent">Local demo · No live forecast</p>'),
        ('<p class="lede" id="intro-text">Check the City’s latest update on your report. For a new issue, you can check the likely wait before you file.</p>',
         '<span id="intro-text" hidden></span>'
         '<p class="lede">Try a made-up wait or explore the status guide. The Boston 311 links open the City’s real website.</p>'),
        ("Check your status", "How to check a real report"),
        ("Have your confirmation number handy. Enter it only on the City’s site.",
         "This demo can’t look up a report. Enter a confirmation number only on the City’s site."),
        ("What do you want to report?", "Try an invented wait"),
        ("Choose an issue type. Your search stays on this page.",
         "Choose an issue. These examples use no City data. Your search stays on this page."),
        ("How these estimates work", "How the local demo works"),
        ("A model uses patterns in Boston’s public 311 records, including issue type and filing time.",
         "This demo uses made-up answers to illustrate the different displays."),
        ("These estimates are approximate. We’re still checking their accuracy on new filings. You may see no estimate if we can’t give a reliable answer or the records need updating.",
         "The example clock starts at a five-minute boundary. The display uses no live model or City records. You can also try an issue with no estimate."),
        ("The page downloads the same set of estimates for every visitor.",
         "This local server sends the same invented choices to everyone."),
        ("Independent of the City of Boston.", "Invented examples only. No live forecast."),
    )
    for existing, replacement in replacements:
        if text.count(existing) != 1:
            raise ValueError("Review the local example labels")
        text = text.replace(existing, replacement)
    return text.encode("utf-8")


def _assets():
    """No request ever supplies a filename, directory or alternate source."""
    files = {}
    for name, digest in PINS.items():
        source = STATIC / name
        if source.is_symlink() or source.resolve() != source or not source.is_file():
            raise ValueError("The reviewed reader is unavailable")
        data = source.read_bytes()
        if hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() != digest:
            raise ValueError("Review changes to the static reader before using the demo")
        files[name] = data
    return MappingProxyType({
        "/": ("text/html; charset=utf-8", _page(files["beta.html"])),
        "/beta.css": ("text/css; charset=utf-8", files["beta.css"]),
        "/beta.js": ("text/javascript; charset=utf-8", files["beta.js"]),
        "/example-notice.js": ("text/javascript; charset=utf-8", NOTICE),
    })


class _Request(BaseHTTPRequestHandler):
    """Fixed GET and HEAD routes only. Never echo, log or dispatch request details."""
    timeout = 5

    def log_message(self, *args):
        pass

    def send_error(self, code, message=None, explain=None):
        self._reply(400 if code != 501 else 405)

    def _reply(self, status, content_type="text/plain", data=b"", now=None):
        self.close_connection = True
        self.send_response_only(status)
        self.send_header("Date", format_datetime(now or datetime.now(UTC), usegmt=True))
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Robots-Tag", "noindex, nofollow")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Connection", "close")
        self.end_headers()
        if data and self.command == "GET":
            self.wfile.write(data)

    def do_GET(self):
        host = self.server.authority
        # A README link is an ordinary top-level navigation from another
        # origin. Only the exact home document may enter by this route.
        source = self.headers.get_all("Sec-Fetch-Site", [])
        navigation = (self.path == "/" and self.command == "GET" and "Origin" not in self.headers
                      and source in (["cross-site"], ["same-site"])
                      and self.headers.get_all("Sec-Fetch-Mode") == ["navigate"]
                      and self.headers.get_all("Sec-Fetch-Dest") == ["document"])
        if (self.client_address[0] != HOST or self.headers.get_all("Host") != [host]
                or self.headers.get_all("Origin", []) not in ([], ["http://" + host])
                or not (navigation or source in ([], ["same-origin"], ["none"]))):
            return self._reply(403)
        if (any(k in self.headers for k in ("Authorization", "Proxy-Authorization", "Transfer-Encoding", "Expect"))
                or self.headers.get_all("Content-Length", []) not in ([], ["0"])):
            return self._reply(400)
        # Check the original bytes, since the base parser normalizes leading slashes.
        if (self.request_version not in ("HTTP/1.0", "HTTP/1.1")
                or self.raw_requestline != f"{self.command} {self.path} {self.request_version}\r\n".encode("latin-1")):
            return self._reply(400)
        if self.path == "/decisions.json":
            now = datetime.now(UTC)
            return self._reply(200, "application/json", decisions(now), now)
        item = self.server.assets.get(self.path)
        if item is None:
            return self._reply(404)
        self._reply(200, *item)

    do_HEAD = do_GET


class _Preview(ThreadingTCPServer):
    daemon_threads = True

    def __init__(self, port):
        if type(port) is not int or not 1024 <= port <= 65535:
            raise ValueError("Choose an unprivileged loopback port")
        self.authority = f"{HOST}:{port}"
        self.assets = _assets()
        super().__init__((HOST, port), _Request)

    def handle_error(self, request, client_address):
        # The default exception handler prints a request address and traceback.
        pass


class _Arguments(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "Use only --port with a number from 1024 through 65535.\n")


def main(argv=None):
    parser = _Arguments(description=__doc__, allow_abbrev=False)
    parser.add_argument("--port", type=int, default=8768)
    args = parser.parse_args(argv)
    if not 1024 <= args.port <= 65535:
        parser.error("")
    try:
        with _Preview(args.port) as preview:
            print(f"Open http://{preview.authority}/#planning for invented examples only. No live forecast.", flush=True)
            print("Try Missed Waste Pick-up, Pothole and Illegal Graffiti. City links leave this demo. Ctrl+C stops it.", flush=True)
            preview.serve_forever()
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError):
        raise SystemExit("Check the reviewed assets and choose an available loopback port.") from None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
