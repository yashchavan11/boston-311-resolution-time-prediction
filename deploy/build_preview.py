"""Build a preview of the resident pages that needs no service: the real pages, replaying recorded answers.

    python benchmarks/service/invented_city.py record preview-work/answers.json
    python deploy/build_preview.py preview-work/answers.json preview

The result is a folder of plain files that works from any static host, or
opened through ``python -m http.server``. It is for review: a person can try
both halves of the product, every state of the lookup and the wording of
every kind of answer, without the City's data, the released model or a
running service.

What is real and what is not
----------------------------
The pages, their styles and their logic are the product's own files, copied
unchanged (b311/serving/static). The answers were written by the product's
own service code, run on an invented city (tests/resident_world.py) with
its clock held still, and saved to one file. A small script stands in for
the network and replays them. So the preview shows exactly what the service
would say, and nothing in it is about a real request or a real wait.

Three things differ from the deployed pages, all in copies and none in the
product's files: addresses are relative (a preview has no root of its own),
a notice at the top says what the preview is, and the stand-in script is
loaded before the page's logic.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "b311" / "serving" / "static"
COPIED = ("styles.css", "core.js", "app.js", "methodology.js")

STAND_IN_SCRIPT = r'''/* Preview only: stands in for the estimate service by replaying answers that the service's own code
   recorded on an invented city (static/answers.json). Nothing here leaves the page. */
(function () {
  "use strict";
  var config = window.B311_CONFIG;
  var recorded = null;
  var loading = fetch("static/answers.json", { cache: "no-store" }).then(function (response) { return response.json(); }).then(function (data) { recorded = data; return data; });

  function later(value, ms) { return new Promise(function (resolve) { setTimeout(function () { resolve(value); }, ms); }); }
  function reply(status, body, retryAfter) { return { status: status, body: body, retryAfter: retryAfter || null }; }
  function copy(value) { return JSON.parse(JSON.stringify(value)); }
  function query(path) {
    var out = {}, text = path.indexOf("?") === -1 ? "" : path.slice(path.indexOf("?") + 1);
    text.split("&").forEach(function (pair) { if (pair) { var cut = pair.indexOf("="); out[decodeURIComponent(pair.slice(0, cut))] = decodeURIComponent(pair.slice(cut + 1)); } });
    return out;
  }
  function refused(code, message, field, reason) {
    var error = { code: code, message: message };
    if (field) { error.field = field; }
    if (reason) { error.reason = reason; }
    return reply(422, { error: error });
  }

  function lookup(sent) {
    if (!Object.prototype.hasOwnProperty.call(recorded.lookups, sent.sample)) {
      return refused("invalid_sample", "Choose one of the examples shown.", "sample");
    }
    var known = recorded.lookups[sent.sample];
    var body = copy(known.body);
    if (known.status === 200) { body.request_id = sent.request_id || null; }
    return reply(known.status, body, known.retry_after);
  }

  function answer(request) {
    var path = request.path, asked = query(path), body;
    if (path === "/options") { return reply(200, copy(recorded.options)); }
    if (path === "/lookups/samples") { return reply(200, copy(recorded.samples)); }
    if (path === "/model") { return reply(200, copy(recorded.model)); }
    if (path === "/lookups" && request.method === "POST") { return lookup(request.body || {}); }
    if (path.indexOf("/predictions") === 0) {
      body = recorded.predictions[asked.service + "|" + (asked.neighborhood || "")];
      return body ? reply(200, copy(body)) : refused("unknown_service", "The issue type is not in the list.", "service");
    }
    if (path.indexOf("/open-requests") === 0) {
      if (asked.reported_at && !/^[0-9]{2}:00$/.test(asked.reported_at)) {
        return refused("invalid_clock_time", "Use a whole hour in the saved preview.", "reported_at");
      }
      if (asked.reported_at && asked.reported_on === recorded.today && asked.reported_at > recorded.recorded_at_boston_time.slice(11, 16)) {
        return refused("invalid_clock_time", "'reported_at' must be a time of day such as 14:30, and not in the future.", "reported_at");
      }
      body = recorded.open_requests[asked.service + "|" + asked.reported_on + (asked.reported_at ? "|" + asked.reported_at.slice(0, 2) : "")];     // recorded by the hour
      if (!body) { return refused("outside_preview", "This preview holds answers for requests reported in the two months before " + recorded.today + "."); }
      body = copy(body);
      if (!body.error) { body.request_id = asked.request_id || null; }
      return reply(body.error ? 422 : 200, body);
    }
    return reply(404, { error: { code: "not_found", message: "No such resource." } });
  }

  // The same shape as the page's own way of asking: a request in, a promise of {status, body, retryAfter} out.
  config.transport = function (request, signal) {
    return loading.then(function () { return later(null, 250 + Math.random() * 350); }).then(function () {
      if (signal && signal.aborted) { throw { kind: "network" }; }
      return answer(request);
    }, function () { throw { kind: "network" }; });
  };
  loading.then(function (data) { config.today = data.today; config.earliestDay = data.earliest_day; config.recorded = true; });

})();
'''

def page(name: str, title: str, home: str, methodology: str, notice_scripts: str) -> str:
    text = (STATIC / name).read_text(encoding="utf-8")
    text = text.replace('href="/static/', 'href="static/').replace('src="/static/', 'src="static/')
    text = text.replace('href="/methodology"', f'href="{methodology}"').replace('href="/"', f'href="{home}"')
    start, end = text.index("<title>"), text.index("</title>") + len("</title>")
    text = text[:start] + f"<title>{title}</title>" + text[end:]
    if notice_scripts:
        text = text.replace('  <script src="static/core.js"></script>\n', '  <script src="static/core.js"></script>\n' + notice_scripts)
    for leftover in ('"/static/', 'href="/', 'src="/'):
        if leftover in text:
            raise SystemExit(f"{name}: an address still starts at the root ({leftover}). A preview has no root of its own.")
    return text


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("answers", type=Path, help="the file written by benchmarks/service/invented_city.py record")
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    recorded = json.loads(args.answers.read_text(encoding="utf-8"))
    for key in ("options", "samples", "model", "predictions", "lookups", "open_requests", "today", "earliest_day"):
        if key not in recorded:
            raise SystemExit(f"{args.answers} holds no '{key}': record it again with benchmarks/service/invented_city.py")
    if (recorded["options"].get("model_version") != "invented-city" or recorded["options"].get("synthetic") is not True
            or recorded["samples"].get("synthetic") is not True or recorded["model"].get("model_version") != "invented-city"
            or any(sample.keys() != {"id", "issue", "shows"} for sample in recorded["samples"]["samples"])
            or set(recorded["lookups"]) != {sample["id"] for sample in recorded["samples"]["samples"]}
            or any(row.get("synthetic") is not True or row.get("model_version") != "invented-city"
                   for row in [*recorded["predictions"].values(), *recorded["open_requests"].values(),
                               *(item["body"] for item in recorded["lookups"].values() if item["status"] == 200)]
                   if "error" not in row)):
        raise SystemExit("the answers were not recorded on the invented city. A preview must never replay answers about real requests.")

    out = args.out
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise SystemExit("Choose a new or empty folder for the preview. Existing files are preserved.")
    (out / "static").mkdir(parents=True)
    for name in COPIED:
        shutil.copyfile(STATIC / name, out / "static" / name)
    day = recorded["today"]
    notice = f"Preview on an invented city, recorded {day}. No request here is real, and no figure says anything about Boston."
    (out / "static" / "config.js").write_text(
        "/* Written by deploy/build_preview.py: no service behind this copy, and a notice that says so. */\n"
        f"window.B311_CONFIG = {{ apiBase: \"\", notice: {json.dumps(notice)} }};\n", encoding="utf-8", newline="\n")
    (out / "static" / "preview.js").write_text(STAND_IN_SCRIPT, encoding="utf-8", newline="\n")
    (out / "static" / "answers.json").write_text(json.dumps(recorded, separators=(",", ":"), sort_keys=True), encoding="utf-8", newline="\n")
    stand_in = '  <script src="static/preview.js"></script>\n'
    (out / "index.html").write_text(page("index.html", "Boston 311 Wait Times preview", "index.html", "methodology.html", stand_in), encoding="utf-8", newline="\n")
    methodology = page("methodology.html", "Boston 311 Wait Times preview, how these estimates are made", "index.html", "methodology.html", "")
    methodology = methodology.replace('  <script src="static/config.js"></script>\n', '  <script src="static/config.js"></script>\n  <script src="static/core.js"></script>\n' + stand_in)
    (out / "methodology.html").write_text(methodology, encoding="utf-8", newline="\n")
    sizes = {str(path.relative_to(out)).replace("\\", "/"): path.stat().st_size for path in sorted(out.rglob("*")) if path.is_file()}
    print(json.dumps({"preview": str(out), "recorded": recorded["recorded_at_boston_time"], "files": sizes}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
