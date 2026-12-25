"""The beta demo is entirely local. Exercise its HTTP handler without a listener."""
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from benchmarks.service import invented_beta as demo


UTC = timezone.utc
AUTHORITY = "127.0.0.1:8768"
FIXED = datetime(2026, 12, 25, 16, 31, 30, tzinfo=UTC)


def test_actual_reader_and_styles_are_unchanged_and_only_the_demo_is_labelled():
    assets = demo._assets()
    assert set(assets) == {"/", "/beta.js", "/beta.css", "/example-notice.js"}
    for name in ("beta.js", "beta.css"):
        assert assets["/" + name][1] == (demo.STATIC / name).read_bytes()
    page = assets["/"][1].decode("utf-8")
    original = (demo.STATIC / "beta.html").read_text(encoding="utf-8")
    assert 'Local demo · No live forecast' in page and 'Try an invented wait' in page
    assert "This demo can’t look up a report" in page and "no live model" in page
    assert "City’s real website" in page
    assert re.findall(r'<script src="([^"]+)" defer></script>', page) == ["./example-notice.js"]
    assert re.findall(r'href="([^"]+)"', page) == re.findall(r'href="([^"]+)"', original)
    assert "unsafe-inline" not in page and "<style" not in page and "style=" not in page
    assert "role=\"status\"" in page and "aria-labelledby=\"planning-title\"" in page
    assert 'aria-controls="service-list"' in page and 'role="combobox"' in page
    with pytest.raises(TypeError):
        assets["/extra"] = ("text/plain", b"")


@pytest.mark.parametrize("file", ["beta.css", "beta.js", "beta.html"])
def test_source_drift_refuses_startup_before_binding(monkeypatch, file):
    read = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda path: read(path) + (b" " if path.name == file else b""))
    monkeypatch.setattr(demo.ThreadingTCPServer, "__init__", lambda *_: pytest.fail("unverified reader bound"))
    with pytest.raises(ValueError, match="Review changes"):
        demo._Preview(8768)


@pytest.mark.parametrize("date", [FIXED, datetime(2026, 3, 8, 6, 59, 59, tzinfo=UTC),
                                  datetime(2026, 11, 1, 5, 59, 59, tzinfo=UTC)])
def test_decisions_are_short_repeatable_utc_slots_with_no_private_fields(date):
    raw = demo.decisions(date)
    assert demo.decisions(date) == raw
    data = json.loads(raw)
    assert set(data) == {"schema", "start_utc", "end_utc", "source_utc", "services"}
    assert data["schema"] == 1 and data["source_utc"] == data["start_utc"]
    first = datetime.fromisoformat(data["start_utc"])
    end = datetime.fromisoformat(data["end_utc"])
    assert first <= date < end and end - first == timedelta(minutes=20)
    assert first.minute % 5 == first.second == 0
    assert demo.decisions(first + timedelta(minutes=4, seconds=59)) == raw
    assert demo.decisions(first + timedelta(minutes=5)) != raw
    assert all(len(row) == 4 for row in data["services"].values())
    assert all(code == "x" for code in data["services"]["Illegal Graffiti"])
    assert data["services"]["Pothole"][0] == "f7-4"
    assert data["services"]["Missed Waste Pick-up"][0] == "d1"
    with pytest.raises(ValueError):
        demo.decisions(date.replace(tzinfo=None))


class _Wire:
    def __init__(self, request):
        self.data = io.BytesIO(request)
        self.sent = io.BytesIO()

    def makefile(self, *_):
        return self.data

    def settimeout(self, timeout):
        assert 0 < timeout <= 10

    def sendall(self, data):
        self.sent.write(data)


def request(target, *, method="GET", authority=AUTHORITY, headers="", peer="127.0.0.1"):
    raw = f"{method} {target} HTTP/1.1\r\nHost: {authority}\r\n{headers}\r\n"
    wire = _Wire(raw.encode("ascii"))
    server = SimpleNamespace(authority=AUTHORITY, assets=demo._assets())
    demo._Request(wire, (peer, 8768), server)
    head, body = wire.sent.getvalue().split(b"\r\n\r\n", 1)
    status, *lines = head.decode("ascii").split("\r\n")
    return int(status.split()[1]), dict(row.split(": ", 1) for row in lines), body


@pytest.mark.parametrize("target", ["/", "/beta.css", "/beta.js", "/example-notice.js", "/decisions.json"])
def test_replies_use_the_same_fresh_clock_and_no_cache(target):
    status, headers, body = request(target)
    assert status == 200 and body
    assert int(headers["Content-Length"]) == len(body)
    assert headers["Cache-Control"] == "no-store" and headers["Referrer-Policy"] == "no-referrer"
    assert headers["X-Content-Type-Options"] == "nosniff" and headers["X-Frame-Options"] == "DENY"
    assert headers["Cross-Origin-Resource-Policy"] == "same-origin"
    assert "Set-Cookie" not in headers and "Access-Control-Allow-Origin" not in headers
    assert "script-src 'self'" in headers["Content-Security-Policy"]
    assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
    if target == "/decisions.json":
        assert headers["Content-Type"] == "application/json"
        assert body == demo.decisions(parsedate_to_datetime(headers["Date"]))
    else:
        assert body == demo._assets()[target][1]
    status, headers, body = request(target, method="HEAD")
    assert status == 200 and int(headers["Content-Length"]) > 0 and body == b""


@pytest.mark.parametrize("target,options", [
    ("/index.html", {}), ("/beta.html", {}), ("//beta.css", {}), ("/%62eta.css", {}),
    ("/decisions.json?input=untrusted", {}), ("/../other", {}), ("/beta.css/", {}),
    ("/", {"method": "POST"}), ("/", {"method": "UNKNOWN"}),
    ("/", {"authority": "untrusted.invalid"}), ("/", {"headers": "Host: untrusted.invalid\r\n"}),
    ("/", {"peer": "127.0.0.2"}), ("/", {"headers": "Origin: null\r\n"}),
    ("/", {"headers": "Sec-Fetch-Site: cross-site\r\n"}), ("/", {"headers": "Content-Length: 1\r\n"}),
])
def test_refusals_neither_reflect_nor_log_request_state(target, options, capsys):
    status, headers, body = request(target, **options)
    assert status in (400, 403, 404, 405)
    assert body == b"" and "untrusted" not in str(headers) and "Location" not in headers
    assert capsys.readouterr() == ("", "")


def test_a_document_link_can_open_the_example_but_cannot_read_any_other_asset():
    headers = "Sec-Fetch-Site: cross-site\r\nSec-Fetch-Mode: navigate\r\nSec-Fetch-Dest: document\r\n"
    assert request("/", headers=headers)[0] == 200
    assert request("/", headers=headers.replace("cross-site", "same-site"))[0] == 200
    for target in ("/decisions.json", "/example-notice.js", "/beta.js", "/beta.css"):
        assert request(target, headers=headers)[0] == 403
    for changed in (headers.replace("navigate", "cors"), headers.replace("document", "iframe"),
                    headers + "Origin: https://unrelated.invalid\r\n", headers + "Sec-Fetch-Mode: navigate\r\n"):
        assert request("/", headers=changed)[0] == 403


def test_only_an_unprivileged_port_is_configurable_and_the_message_is_explicit(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(demo.ThreadingTCPServer, "__init__", lambda _, addr, handler: calls.append((addr, handler)))
    monkeypatch.setattr(demo._Preview, "serve_forever", lambda _: None)
    monkeypatch.setattr(demo._Preview, "server_close", lambda _: None)
    for args in (["--host", "untrusted"], ["--output", "untrusted"], ["untrusted"], ["--port", "0"],
                 ["--port", "65536"], ["--p", "8768"], ["--port", "untrusted"]):
        with pytest.raises(SystemExit):
            demo.main(args)
        assert "untrusted" not in capsys.readouterr().err
    assert not calls
    assert demo.main(["--port", "8768"]) == 0
    assert calls == [(("127.0.0.1", 8768), demo._Request)]
    message = capsys.readouterr().out
    assert "http://127.0.0.1:8768/#planning" in message
    assert "invented examples" in message and "No live forecast" in message


# The script below executes the real downloaded reader in a small DOM. Inspect
# the heading and status synchronously, before any observer or timer could fix it.
_READER = r"""
"use strict";
const {strict: assert} = require("node:assert");
const vm = require("node:vm");
const data = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
const clock = Date.parse(data.now);
const entry = {exports: {}};
vm.runInNewContext(data.reader, {module: entry});
const reader = entry.exports;
const board = reader.parse(data.payload);
assert.ok(board);
assert.equal(reader.validate(board), true);
const choices = reader.issueChoices("", "");
assert.equal(choices.length, 23);
for (const name of choices) {
  assert.equal(reader.decision(board, name, clock), board.services[name][0]);
  assert.equal(reader.decision(board, name, Date.parse(board.end_utc)), "x");
}

const labels = [], announcements = [];
function observe(text) {
  assert.ok(text.includes("Invented example."));
  assert.ok(text.includes("No live forecast."));
  assert.ok(!text.includes("City records through"));
  assert.ok(!text.includes("Accuracy for new filings"));
}
class Element {
  constructor(tag) {
    Object.assign(this, {tag, children: [], events: {}, value: "", hidden: false, className: ""});
    this.classList = {toggle() {}, add() {}, remove() {}};
  }
  append(...nodes) {
    for (const node of nodes) { if (typeof node !== "string") node.parent = this; }
    this.children.push(...nodes);
  }
  prepend(node) { this.children.unshift(node); }
  remove() { this.parent.children = this.parent.children.filter(item => item !== this); }
  querySelector(selector) {
    for (const node of this.children) {
      if (typeof node === "string") continue;
      if (selector === "#" + node.id || selector === node.tag || selector === "." + node.className) return node;
      const nested = node.querySelector(selector);
      if (nested) return nested;
    }
    return null;
  }
  replaceChildren(...nodes) {
    if (this.id === "planning-result" && nodes.length) observe(nodes[0].textContent);
    this.children = [];
    this.append(...nodes);
  }
  set textContent(text) {
    if (this.id === "result-update" && text) { observe(text); announcements.push(text); }
    this.children = text ? [text] : [];
  }
  get textContent() { return this.children.map(n => typeof n === "string" ? n : n.textContent).join(""); }
  get firstElementChild() { return this.children[0]; }
  focus() {
    if (this.tag === "article") { observe(this.textContent); labels.push(this.textContent); }
    document.activeElement = this;
  }
  addEventListener(event, handler) { this.events[event] = handler; }
  contains(node) { return this.children.includes(node); }
  setAttribute() {}
  removeAttribute() {}
  select() {}
  scrollIntoView() {}
}
const elements = new Map();
for (const [, tag, id, rest] of data.html.matchAll(/<([\w-]+)[^>]*?\sid="([^"]+)"([^>]*)>/g)) {
  const el = new Element(tag);
  el.id = id;
  el.hidden = rest.includes("hidden");
  elements.set(id, el);
}
const get = id => elements.get(id);
get("issue-toggle").append(new Element("span"));
const document = Object.assign(new Element("document"), {
  head: new Element("head"), getElementById: get,
  createElement: tag => new Element(tag), createElementNS: (_, tag) => new Element(tag)
});
const location = {protocol:"http:", hostname:"127.0.0.1", hash:"#planning"};
const window = Object.assign(new Element("window"), {location, setTimeout() {}, clearTimeout() {}});
let deliver;
const server = new Promise(resolve => { deliver = resolve; });
const ctx = vm.createContext({document, window, location, performance:{now: () => 0}, AbortController,
  Date: class extends Date { static now() { return clock; } },
  fetch(path) { assert.equal(path, "./decisions.json"); return server; }
});
let started = false;
document.head.append = script => {
  assert.equal(script.src, "./beta.js");
  assert.ok(Object.hasOwn(get("planning-result"), "replaceChildren"));
  started = true;
  vm.runInContext(data.reader, ctx);
};
function choose(name) {
  const input = get("service-input");
  input.value = name;
  input.events.input();
  input.events.keydown({key:"Enter", preventDefault() {}});
}
vm.runInNewContext(data.notice, {location:{protocol:"https:", hostname:"elsewhere.invalid"}});
vm.runInContext(data.notice, ctx);
assert.ok(started);
choose("Pothole");
document.activeElement = null;
deliver({status:200, headers:{get: name => name === "Date" ? new Date(clock).toUTCString() : null},
         text: async () => data.payload});
setImmediate(() => {
  assert.equal(announcements.length, 1);
  for (const name of choices) {
    choose(name);
    const token = board.services[name][0];
    const expected = name === "Illegal Graffiti" ? "Past forecasts missed the mark." :
      token === "x" ? "No estimate in this example" : reader.words(token);
    assert.ok(labels.at(-1).includes(expected));
  }
  assert.equal(labels.length, choices.length);
});
"""


@pytest.mark.skipif(not shutil.which("node"), reason="Requires Node for the actual reader")
def test_reader_accepts_the_generated_grid_and_never_announces_an_invented_city_source():
    assets = demo._assets()
    data = {
        "now": FIXED.isoformat(), "payload": demo.decisions(FIXED).decode("ascii"),
        "reader": assets["/beta.js"][1].decode("utf-8"),
        "notice": assets["/example-notice.js"][1].decode("utf-8"),
        "html": assets["/"][1].decode("utf-8"),
    }
    result = subprocess.run([shutil.which("node"), "-e", _READER], input=json.dumps(data),
                            capture_output=True, text=True, timeout=20)
    if result.returncode:
        pytest.fail("The offline example did not pass the actual reader’s labeling and clock checks")
