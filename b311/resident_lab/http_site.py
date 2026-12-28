"""A manual, loopback-only companion. No reverse proxy or public server mode."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
from pathlib import Path
import secrets
import threading

from .service import Fictional, Guide
from .sources import Refused, rejected_constant, unique

HERE = Path(__file__).resolve().parent
BETA = HERE.parent / "serving" / "static"
MAX_FORM = 8192
POLICY = ("default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
          "img-src 'self' data:; form-action 'none'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'")


def static_page(token: str, preview: bool) -> bytes:
    base = (BETA / "beta.html").read_text(encoding="utf8")
    before, after = base.split('<section id="reported"', 1)
    _, ending = after.split('<section id="planning"', 1)
    before = before.replace("Independent beta", "Invented preview" if preview else "Private local edition")
    before = before.replace("Check the City’s latest update on your report. For a new issue, you can check the likely wait before you file.",
                            "Check a Boston 311 status, see how long you’ve waited and find out what to do next.")
    before = before.replace("</head>", '<link rel="stylesheet" href="./resident.css">\n'
                            f'  <meta name="request-check" content="{token}">\n'
                            '  <script src="./resident.js" defer></script>\n</head>')
    ending = ending.replace("The page downloads the same set of estimates for every visitor. Your search and choice stay in your browser. We don’t ask for a case number, address or contact details.",
                            "Before filing, everyone uses the same public estimates. For an existing case, only an explicit check sends the reference to Boston. Your reference and report wording are not saved by this tool. No ticket information goes to a hosted AI service.")
    ending = ending.replace("This site can’t file or look up requests.", "This independent tool cannot file or change a request.")
    ending = ending.replace("Only Boston 311 can confirm what happened to an existing report.",
                            "A status check cannot confirm that physical work is complete.")
    ending = ending.replace("<h2>How to read the estimate</h2>",
                            "<h2>Already reported?</h2><p>In the first hour, an estimate looks back at the chance of closure "
                            "by the end of the first week, using information from around five minutes after filing. "
                            "Wording available now can differ from the original.</p>"
                            "<p>After one hour, we compare requests still open as long as yours and estimate the chance "
                            "of closure over the next week. Both comparisons use historical records through November 22, 2026. "
                            "We skip estimates when the evidence is too limited.</p>"
                            "<h2>Before you file</h2>")
    if preview:
        ending = ending.replace("For an existing case, only an explicit check sends the reference to Boston.",
                                "This demonstration only uses invented examples and cannot contact Boston.")
    source = before + (HERE / "panel.html").read_text(encoding="utf8") + '\n<section id="planning"' + ending
    if source.count('id="reported"') != 1 or source.count('id="planning"') != 1:
        raise RuntimeError("Reader template did not match")
    return source.encode("utf8")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    server_version = "LocalGuide"
    sys_version = ""

    def log_message(self, *_):
        return

    def log_error(self, *_):
        return

    def send_error(self, code, message=None, explain=None):
        self.close_connection = True
        self.data(code, {"error": "unavailable"})

    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def send(self, status: int, kind: str, content: bytes):
        self.close_connection = True
        self.send_response_only(status)
        self.send_header("Date", self.date_time_string())
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Connection", "close")
        self.send_header("Cache-Control", "no-store, max-age=0")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Pragma", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", POLICY)
        self.send_header("Permissions-Policy", "geolocation=(),camera=(),microphone=(),payment=()")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.end_headers()
        self.wfile.write(content)

    def data(self, status, value):
        self.send(status, "application/json; charset=utf-8",
                  json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("ascii"))

    def expected(self):
        host = self.server.local_host
        return (ipaddress.ip_address(self.client_address[0]).is_loopback and
                self.headers.get_all("Host") == [host] and
                self.headers.get("Sec-Fetch-Site") in (None, "same-origin", "none") and
                not any(name in self.headers for name in ("Forwarded", "X-Forwarded-Host", "X-Forwarded-For",
                                                          "Transfer-Encoding", "Proxy-Authorization")))

    def do_GET(self):
        if not self.expected():
            return self.data(403, {"error": "unavailable"})
        if self.path in self.server.assets:
            kind, body = self.server.assets[self.path]
            return self.send(200, kind, body)
        if self.path == "/options":
            return self.data(200, self.server.guide.options())
        if self.path == "/decisions.json":
            try:
                raw = self.server.guide.board.get()
            except Exception:
                return self.data(503, {"error": "unavailable"})
            return self.send(200, "application/json", raw)
        return self.data(404, {"error": "unavailable"})

    def reject_post(self):
        # A close with a small POST body still in the receive buffer can cause
        # Windows to reset the connection before the client receives its 403.
        # Discard only an unambiguous, bounded frame. Never decode or route it.
        lengths = self.headers.get_all("Content-Length", [])
        if (len(lengths) == 1 and "Transfer-Encoding" not in self.headers and
                "Expect" not in self.headers and lengths[0].isascii() and
                len(lengths[0]) <= 5 and lengths[0].isdecimal() and 0 < int(lengths[0]) <= MAX_FORM):
            try:
                self.connection.settimeout(.5)
                self.rfile.read(int(lengths[0]))
            except OSError:
                pass
        self.data(403, {"error": "unavailable"})

    def do_POST(self):
        # No user information in paths, query strings, caches or logs.
        if self.path not in ("/case", "/manual", "/example") or not self.expected():
            return self.reject_post()
        if (self.headers.get_all("Origin") != ["http://" + self.server.local_host] or
                self.headers.get_all("Content-Type") != ["application/json"] or
                len(self.headers.get_all("Content-Length", [])) != 1 or
                len(self.headers.get_all("X-Request-Check", [])) != 1 or
                "Content-Encoding" in self.headers):
            return self.reject_post()
        try:
            if not secrets.compare_digest(self.headers["X-Request-Check"], self.server.token):
                return self.reject_post()
            raw_length = self.headers["Content-Length"]
            if not raw_length.isdecimal() or len(raw_length) > 5 or not 1 <= int(raw_length) <= MAX_FORM:
                return self.data(413, {"error": "invalid"})
            packet = self.rfile.read(int(raw_length))
            if len(packet) != int(raw_length):
                raise Refused("invalid")
            form = json.loads(packet.decode("utf8"), object_pairs_hook=unique, parse_constant=rejected_constant)
            del packet
            if type(form) is not dict:
                raise Refused("invalid")
            result = self.server.guide.analyze(self.path, form)
            form.clear()
        except Refused as exc:
            return self.data(429 if exc.reason == "cooldown" else 400, {"error": exc.reason})
        except Exception:
            return self.data(400, {"error": "unavailable"})
        self.data(200, result)


class PrivateServer(ThreadingHTTPServer):
    allow_reuse_address = False
    daemon_threads = True
    request_queue_size = 8

    def __init__(self, guide, port=0, *, preview=False):
        if type(port) is not int or not (port == 0 or 1024 <= port <= 65535):
            raise ValueError("Choose a local port above 1023 or zero.")
        if type(preview) is not bool or preview != isinstance(guide.model, Fictional):
            raise ValueError("The preview label must agree with the model.")
        if preview and (guide.direct or guide.board.enabled or guide.public.enabled):
            raise ValueError("The invented preview cannot access the City.")
        self.token = secrets.token_urlsafe(32)
        self.guide = guide
        self.capacity = threading.BoundedSemaphore(8)
        self.assets = {"/": ("text/html; charset=utf-8", static_page(self.token, preview))}
        for prefix, directory in (("beta", BETA), ("resident", HERE)):
            for ext, media in (("css", "text/css"), ("js", "text/javascript")):
                key = f"{prefix}.{ext}"
                source = directory / key
                if not source.is_file() or source.resolve() != source:
                    raise ValueError("Unexpected local asset")
                self.assets["/" + key] = (media + "; charset=utf-8", source.read_bytes())
        super().__init__(("127.0.0.1", port), Handler)
        self.local_host = f"127.0.0.1:{self.server_port}"

    def process_request(self, request, address):
        if not self.capacity.acquire(blocking=False):
            return self.shutdown_request(request)
        try:
            super().process_request(request, address)
        except BaseException:
            self.capacity.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.capacity.release()

    def handle_error(self, request, client_address):
        # An upstream exception can contain an identifier. Never serialize it.
        return


def run(guide, port, *, preview=False, launch=False):
    with PrivateServer(guide, port, preview=preview) as server:
        home = "http://" + server.local_host + "/"
        print("Local guide ready at " + home, flush=True)
        if launch:
            import webbrowser
            webbrowser.open(home, new=2)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    parser = argparse.ArgumentParser(description="Run the invented-data demo. No external calls.")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    run(Guide(Fictional()), args.port, preview=True)


if __name__ == "__main__":
    main()
