"""Build a preview of the resident pages that needs no service: the real pages, replaying recorded answers.

    python benchmarks/service/invented_city.py portable local-preview --now 2026-12-24T17:00
    python benchmarks/service/invented_city.py record preview-work/answers.json
    python deploy/build_preview.py preview-work/answers.json preview

For a private review without a server, the first command builds a folder
that opens directly from index.html. That command only generates its own
invented answers and never takes an input file. The second and third
commands are for a static server. The result works from a static host, or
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
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
STATIC = ROOT / "b311" / "serving" / "static"
COPIED = ("styles.css", "core.js", "app.js", "methodology.js")

STAND_IN_SCRIPT = r'''/* Preview only: stands in for the estimate service by replaying answers that the service's own code
   recorded on an invented city. The answers stay on this page. */
(function () {
  "use strict";
  var config = window.B311_CONFIG;
  var recorded = null;
  var loading = __INVENTED_ANSWERS__.then(function (data) { recorded = data; return data; });

  function recordedDay(service, reportedOn) {
    if (!recorded || typeof service !== "string" || service.includes("|") ||
        typeof reportedOn !== "string" || !/^[0-9]{4}-[0-9]{2}-[0-9]{2}$/.test(reportedOn)) { return false; }
    return Object.prototype.hasOwnProperty.call(recorded.open_requests, service + "|" + reportedOn);
  }

  // The recorder always includes midnight when it records a date's hours.
  config.hasRecordedHours = function (service, reportedOn) {
    return recordedDay(service, reportedOn) &&
      Object.prototype.hasOwnProperty.call(recorded.open_requests, service + "|" + reportedOn + "|00");
  };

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
      if (!recordedDay(asked.service, asked.reported_on)) {
        return refused("outside_preview", "Choose a saved issue and a date from " + recorded.earliest_day + " through " + recorded.today + ".");
      }
      if (asked.reported_at && !/^(?:[01][0-9]|2[0-3]):00$/.test(asked.reported_at)) {
        return refused("invalid_clock_time", "Use a whole hour in the saved preview.", "reported_at");
      }
      if (asked.reported_at && !config.hasRecordedHours(asked.service, asked.reported_on)) {
        return refused("outside_preview", "The saved example for this issue and date uses the date alone.");
      }
      if (asked.reported_at && asked.reported_on === recorded.today && asked.reported_at > recorded.recorded_at_boston_time.slice(11, 16)) {
        return refused("invalid_clock_time", "'reported_at' must be a time of day such as 14:30, and not in the future.", "reported_at");
      }
      body = recorded.open_requests[asked.service + "|" + asked.reported_on + (asked.reported_at ? "|" + asked.reported_at.slice(0, 2) : "")];     // recorded by the hour
      if (!body) { return refused("outside_preview", "This hour was not recorded. Try the date alone.", "reported_at"); }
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
  loading.then(function (data) {
    config.today = data.today;
    config.earliestDay = data.earliest_day;
    config.recordedAtBostonTime = data.recorded_at_boston_time;
    config.recorded = true;
  });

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
    from b311.ops.publish import strict_json
    if args.answers.is_symlink() or not args.answers.is_file() or args.answers.stat().st_size > 16 * 1024 * 1024:
        raise SystemExit("Choose the local invented recording.")
    try:
        recorded = strict_json(args.answers.read_bytes())
    except (ValueError, RecursionError):
        raise SystemExit("Recording could not be verified.") from None
    return build(recorded, args.out)


def build(recorded, out: Path, *, portable: bool = False) -> int:
    """Verify all fields against a fresh recording. Never export caller-provided text or errors."""
    if out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise SystemExit("Choose a new or empty folder for the preview. Existing files are preserved.")
    required = {"options", "samples", "model", "predictions", "lookups", "open_requests", "today", "earliest_day", "recorded_at_boston_time"}
    if not isinstance(recorded, dict) or set(recorded) != required:
        raise SystemExit("This is not the expected set of demo fields. Make a new recording.")
    for key in ("options", "samples", "model", "predictions", "lookups", "open_requests"):
        if not isinstance(recorded[key], dict) or not recorded[key]:
            raise SystemExit("An example is missing or malformed. Make a new recording.")
    samples = recorded["samples"].get("samples")
    if (not isinstance(samples, list)
            or any(not isinstance(sample, dict) or sample.keys() != {"id", "issue", "shows"}
                   or not isinstance(sample["id"], str) for sample in samples)
            or any(not isinstance(item, dict) or set(item) != {"body", "status", "retry_after"}
                   or item["status"] not in (200, 503) or not isinstance(item["body"], dict)
                   for item in recorded["lookups"].values())
            or any(not isinstance(key, str) or not isinstance(row, dict)
                   for name in ("predictions", "open_requests") for key, row in recorded[name].items())):
        raise SystemExit("An example is missing or malformed. Make a new recording.")
    if (recorded["options"].get("model_version") != "invented-city" or recorded["options"].get("synthetic") is not True
            or any(recorded[k].get("data_origin") != "example" for k in ("options", "model", "samples"))
            or recorded["samples"].get("synthetic") is not True or recorded["model"].get("model_version") != "invented-city"
            or set(recorded["lookups"]) != {sample["id"] for sample in samples}
            or any(row.get("synthetic") is not True or row.get("model_version") != "invented-city" or row.get("data_origin") != "example"
                   for row in [*recorded["predictions"].values(), *recorded["open_requests"].values(),
                               *(item["body"] for item in recorded["lookups"].values() if item["status"] == 200)]
                   if "error" not in row)):
        raise SystemExit("the answers were not recorded on the invented city. A preview must never replay answers about real requests.")

    if (recorded["options"].get("features") != {"open_requests": "counted", "lookup": "synthetic", "open_requests_validated": False}
            or len(samples) != len(recorded["lookups"])):
        raise SystemExit("The demo requires the invented examples and an experimental counting model.")
    # An allowlist of field names cannot detect a private value hidden in
    # an otherwise valid sentence or error. Generate every answer ourselves,
    # compare the canonical payloads, and export only the fresh object.
    stamp = recorded["recorded_at_boston_time"]
    if not isinstance(stamp, str) or not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", stamp):
        raise SystemExit("Invalid recording clock")
    from benchmarks.service.invented_city import generate
    try:
        areas = any(not key.endswith("|") for key in recorded["predictions"])
        checked = generate(SimpleNamespace(now=stamp, neighborhoods=areas))
        def canonical(obj):
            return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":"))
        if canonical(checked) != canonical(recorded):
            raise ValueError
    except (ValueError, OverflowError, TypeError, KeyError, RecursionError):
        raise SystemExit("The recording differs from the current invented fixture. Make a new recording.") from None
    recorded = checked
    recorded["model"] = {key: recorded["model"][key] for key in ("model_version", "data_cutoff_boston_time", "data_origin")}
    names = [item["name"] for item in recorded["options"]["services"]]
    base = {name + "|" for name in names}
    with_places = base | {name + "|" + place for name in names for place in recorded["options"]["neighborhoods"]}
    if set(recorded["predictions"]) not in (base, with_places) or (portable and set(recorded["predictions"]) != with_places):
        raise SystemExit("The recorded neighborhood choices are incomplete.")
    if set(recorded["predictions"]) == base:
        recorded["options"] = {**recorded["options"], "neighborhoods": []}
    payload = json.dumps(recorded, separators=(",", ":"), sort_keys=True, ensure_ascii=True, allow_nan=False)
    # JSON.parse treats every key as data. A script loaded from a sibling file
    # also avoids a browser request for local JSON, which fails on file URLs.
    loading = ("Promise.resolve(JSON.parse(" + json.dumps(payload) + "))" if portable else
               'fetch("static/answers.json", { cache: "no-store" }).then(function (response) { return response.json(); })')
    script = STAND_IN_SCRIPT.replace("__INVENTED_ANSWERS__", loading)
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
    (out / "static" / "preview.js").write_text(script, encoding="utf-8", newline="\n")
    if not portable:
        (out / "static" / "answers.json").write_text(payload, encoding="utf-8", newline="\n")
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
