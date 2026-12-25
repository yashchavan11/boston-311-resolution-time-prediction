"""Run the isolated counting preview or generate a portable site of invented answers.

Use "portable" with a new output folder and open index.html directly. No server
is needed. The optional "serve" command listens only on a loopback address.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd

from b311.clock import BOSTON_TZ
from b311.serving.app import ERRORS, create_app
from b311.serving.predictor import boston_now
from tests.resident_world import resident_bundle, resident_cases

# The described requests the preview can answer: these many days back from the day of recording.
DESCRIBED_DAYS_BACK = list(range(0, 61))


def build(work: Path, now: pd.Timestamp) -> Path:
    bundle = work / "bundle"
    # Exercise the real restriction paths on invented history. This preview
    # is a counting fixture and never acquires the real production floor.
    policy = {"forecasts_released": True, "released_recipe": "curve_daily_time_slot",
              "limited_services": {"Illegal Graffiti": None}, "longest_horizon_days": 30,
              "horizon_notes": {"30": "Development data only"}, "basis": "invented demonstration"}
    cases = resident_cases(work / "invented", now, established_graffiti=True, demo_catalog=True)
    resident_bundle(bundle, cases, now, policy=policy)
    return bundle


def local_app(bundle: Path, **settings):
    """A synthetic service never follows a remote bundle or changes deployment settings."""
    return create_app(bundle, isolated_preview=True, open_requests="counted", lookup="synthetic", **settings)


def serve(args) -> int:
    import uvicorn

    if args.host not in ("127.0.0.1", "::1"):
        raise SystemExit("The invented preview is available on loopback only.")
    if not 1024 <= args.port <= 65535:
        raise SystemExit("Choose an unprivileged local port")
    with tempfile.TemporaryDirectory(prefix="b311-invented-city-") as scratch:
        bundle = build(Path(scratch), boston_now())
        app = local_app(bundle, rate_limit_per_minute=600, lookup_rate_limit_per_minute=args.lookups_per_minute)
        uvicorn.run(app, host=args.host, port=args.port, proxy_headers=False, access_log=False, log_level="warning")
    return 0


def generate(args) -> dict:
    with tempfile.TemporaryDirectory(prefix="b311-invented-recording-") as scratch:
        return _generate(args, Path(scratch))


def _manual_answer(client, service: str, day: str, hour: int | None = None) -> dict:
    """Preserve the real service's answer, including refusal of non-unique DST hours."""
    params = {"service": service, "reported_on": day}
    if hour is not None:
        params["reported_at"] = f"{hour:02d}:00"
    reply = client.get("/api/v1/open-requests", params=params)
    body = reply.json()
    if hour is not None:
        local = pd.Timestamp(day) + pd.Timedelta(hours=hour)
        if pd.isna(local.tz_localize(BOSTON_TZ, ambiguous="NaT", nonexistent="NaT")):
            code = "invalid_clock_time"
            status, message = ERRORS[code]
            if reply.status_code == status and body == {"error": {"code": code, "message": message, "field": "reported_at"}}:
                return body
            raise SystemExit("The demo's clock-change refusal was not verified.")
    if (reply.status_code != 200 or not isinstance(body, dict) or "error" in body
            or body.get("synthetic") is not True or body.get("data_origin") != "example"
            or body.get("model_version") != "invented-city" or body.get("result") != "described" or "alternative" not in body
            or not isinstance(body.get("request"), dict) or body["request"].get("issue") != service
            or body["request"].get("reported_on") != day or not isinstance(body.get("answer"), dict)):
        raise SystemExit("A manual answer could not be verified as an invented example.")
    alternative = body.get("alternative")
    if alternative is not None and (hour is not None or not isinstance(alternative, dict) or alternative.get("action") != "time"):
        raise SystemExit("Unexpected follow-up in the invented recording.")
    return body


def _generate(args, work: Path) -> dict:
    from fastapi.testclient import TestClient

    now = pd.Timestamp(args.now) if args.now else boston_now().floor("min")
    if pd.isna(now) or now.tz is not None or now != now.floor("s"):
        raise SystemExit("Use Boston local time with whole seconds and no time zone suffix.")
    bundle = build(work, now)

    app = local_app(bundle, now=lambda: now, rate_limit_per_minute=10**9, lookup_rate_limit_per_minute=10**9)
    # Reuse the in-memory event loop for the many questions in a recording.
    with TestClient(app) as client:
        return _record_answers(client, now, args.neighborhoods)


def _record_answers(client, now: pd.Timestamp, neighborhoods: bool) -> dict:
    options = client.get("/api/v1/options").json()
    samples = client.get("/api/v1/lookups/samples").json()
    recorded = {"recorded_at_boston_time": now.strftime("%Y-%m-%dT%H:%M:%S"), "today": now.strftime("%Y-%m-%d"),
                "earliest_day": (now.normalize() - pd.Timedelta(days=max(DESCRIBED_DAYS_BACK))).strftime("%Y-%m-%d"), "options": options,
                "samples": samples, "model": client.get("/api/v1/model").json(), "predictions": {}, "lookups": {}, "open_requests": {}}
    for entry in options["services"]:
        for place in [""] + (options["neighborhoods"] if neighborhoods else []):
            params = {"service": entry["name"], **({"neighborhood": place} if place else {})}
            recorded["predictions"][f"{entry['name']}|{place}"] = client.get("/api/v1/predictions", params=params).json()
    for sample in samples["samples"]:
        reply = client.post("/api/v1/lookups", json={"sample": sample["id"]})
        recorded["lookups"][sample["id"]] = {"status": reply.status_code, "body": reply.json(), "retry_after": reply.headers.get("retry-after")}
    days = [(now.normalize() - pd.Timedelta(days=back)).strftime("%Y-%m-%d") for back in DESCRIBED_DAYS_BACK]
    for entry in options["services"]:
        service = entry["name"]
        for back, day in enumerate(days):
            item = f"{service}|{day}"
            daily = _manual_answer(client, service, day)
            recorded["open_requests"][item] = daily
            # Keep the last two dates available by the hour. For older
            # dates record hours only if the actual answer asks for them.
            if back > 1 and (daily.get("alternative") or {}).get("action") != "time":
                continue
            for hour in range(now.hour + 1 if back == 0 else 24):
                recorded["open_requests"][f"{item}|{hour:02d}"] = _manual_answer(client, service, day, hour)
    return recorded


def portable(args) -> int:
    from deploy import build_preview

    out = Path(args.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise SystemExit("Choose a new or empty folder for the preview. Existing files are preserved.")
    # No input recording or service URL is accepted. Always include all
    # neighborhood variants so the optional question works without a network.
    return build_preview.build(generate(args), out, portable=True)


def record(args) -> int:
    out = Path(args.out)
    if out.exists():
        raise SystemExit("Choose a new path for the recording. Existing files are preserved.")
    recorded = generate(args)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(recorded, handle, indent=1, sort_keys=True, allow_nan=False)
    print(json.dumps({"written": str(out), "bytes": out.stat().st_size, "recorded_at": recorded["recorded_at_boston_time"],
                      "predictions": len(recorded["predictions"]), "lookups": len(recorded["lookups"]), "open_requests": len(recorded["open_requests"])}))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("serve", help="run the service on the invented city")
    run.add_argument("--host", default="127.0.0.1")
    run.add_argument("--port", type=int, default=8765)
    run.add_argument("--lookups-per-minute", type=int, default=120)
    run.set_defaults(action=serve)
    rec = commands.add_parser("record", help="write the service's answers on the invented city to one file")
    rec.add_argument("out")
    rec.add_argument("--now", help="the Boston time to hold the clock at, such as 2026-12-24T10:00 (default: now)")
    rec.add_argument("--neighborhoods", action="store_true", help="also record every issue type with every neighborhood")
    rec.set_defaults(action=record)
    local = commands.add_parser("portable", help="make a private, offline demo that opens with index.html")
    local.add_argument("out", help="new or empty folder for the demo")
    local.add_argument("--now", help="Boston local time to show in the demo, such as 2026-12-24T17:00")
    local.set_defaults(action=portable, neighborhoods=True)
    args = parser.parse_args(argv)
    return args.action(args)


if __name__ == "__main__":
    raise SystemExit(main())
