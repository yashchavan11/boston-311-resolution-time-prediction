"""Run the resident pages on an invented city, or record its answers for a preview.

Everything here is made up (tests/resident_world.py): the requests, how
long each issue type takes, and the reference numbers that can be looked
up. It exists so that the pages can be tried, tested in a browser and
shown for review without the City's data, the released model or any real
request.

    python benchmarks/service/invented_city.py serve --port 8765
        The whole service on the invented city, at http://127.0.0.1:8765, with both
        parts that are off by default switched on: answers for open requests (from the
        stand-in method) and lookup (of invented requests).

    python benchmarks/service/invented_city.py serve --slow "Pothole=3"
        The same, with every answer about one issue type arriving three seconds late: for
        checking by hand that a late answer is never drawn against a newer question.

    python benchmarks/service/invented_city.py record preview/answers.json
        Ask the same service every question the preview offers, with the clock held
        still, and write the answers to one file. The preview page replays them
        (deploy/build_preview.py), so what a reviewer sees is what the service said.

The release floor is switched off for this process: the floor is about what
the real service may show from real data, and this bundle is neither.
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

from b311.serving import predictor as predictor_module
from b311.serving.app import create_app
from b311.serving.predictor import boston_now
from tests.resident_world import resident_bundle, resident_cases

# The described requests the preview can answer: these many days back from the day of recording.
DESCRIBED_DAYS_BACK = list(range(0, 61))


def build(work: Path, now: pd.Timestamp) -> Path:
    bundle = work / "bundle"
    resident_bundle(bundle, resident_cases(work / "raw", now), now)
    return bundle


def serve(args) -> int:
    import uvicorn

    predictor_module.FLOOR_FILE = None
    work = Path(tempfile.mkdtemp(prefix="b311-invented-city-"))
    bundle = build(work, boston_now())
    app = create_app(bundle, admin_token="", open_requests="standin", lookup="synthetic", open_main_line=args.open_main_line, rate_limit_per_minute=600,
                     lookup_rate_limit_per_minute=args.lookups_per_minute)
    if args.slow:
        # For trying the pages on a slow connection: answers about one issue type arrive late. A page that draws a late
        # answer against a newer question shows it here. The delay is in this tool only, never in the service.
        import asyncio
        from urllib.parse import unquote_plus

        name, seconds = args.slow.rsplit("=", 1)
        inner = app

        async def app(scope, receive, send):                      # noqa: F811 - wraps the service
            if scope["type"] == "http" and name in unquote_plus(scope.get("query_string", b"").decode("latin-1")):
                await asyncio.sleep(float(seconds))
            await inner(scope, receive, send)
    print(f"invented city: bundle in {work}, pages at http://{args.host}:{args.port}/", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, access_log=False, log_level="warning")
    return 0


def record(args) -> int:
    from fastapi.testclient import TestClient

    predictor_module.FLOOR_FILE = None
    now = pd.Timestamp(args.now) if args.now else boston_now().floor("min")
    work = Path(tempfile.mkdtemp(prefix="b311-invented-city-"))
    bundle = build(work, now)

    def service(main_line: str) -> "TestClient":
        return TestClient(create_app(bundle, admin_token="", open_requests="standin", lookup="synthetic", open_main_line=main_line, now=lambda: now,
                                     rate_limit_per_minute=10**9, lookup_rate_limit_per_minute=10**9))

    client = service("comparison")
    options = client.get("/api/v1/options").json()
    samples = client.get("/api/v1/lookups/samples").json()
    recorded = {"recorded_at_boston_time": now.strftime("%Y-%m-%dT%H:%M:%S"), "today": now.strftime("%Y-%m-%d"),
                "earliest_day": (now.normalize() - pd.Timedelta(days=max(DESCRIBED_DAYS_BACK))).strftime("%Y-%m-%d"), "options": options,
                "samples": samples, "model": client.get("/api/v1/model").json(), "predictions": {}, "lookups": {}, "open_requests": {}}
    for entry in options["services"]:
        for place in [""] + (options["neighborhoods"] if args.neighborhoods else []):
            params = {"service": entry["name"], **({"neighborhood": place} if place else {})}
            recorded["predictions"][f"{entry['name']}|{place}"] = client.get("/api/v1/predictions", params=params).json()
    extra = ["BCS-00123456", "BCS-90000777"]             # a real-looking number, and one more that is not in the invented file
    references = [sample["reference"] for sample in samples["samples"]] + extra
    days = [(now.normalize() - pd.Timedelta(days=back)).strftime("%Y-%m-%d") for back in DESCRIBED_DAYS_BACK]

    def ask_all(asked: "TestClient") -> tuple:
        lookups, described = {}, {}
        for reference in references:
            reply = asked.post("/api/v1/lookups", json={"reference": reference})
            lookups[reference] = {"status": reply.status_code, "body": reply.json(), "retry_after": reply.headers.get("retry-after")}
        for entry in options["services"]:
            for day in days:
                described[f"{entry['name']}|{day}"] = asked.get("/api/v1/open-requests", params={"service": entry["name"], "reported_on": day}).json()
        return lookups, described

    recorded["lookups"], recorded["open_requests"] = ask_all(client)
    # The other version of an open request's answer, the one that leads with a number of days. It is the owner's choice
    # whether that version is ever shown, so the preview holds both. Only the answers that differ are kept.
    lookups, described = ask_all(service("days"))
    recorded["with_a_number_of_days"] = {
        "lookups": {key: value for key, value in lookups.items() if value != recorded["lookups"][key]},
        "open_requests": {key: value for key, value in described.items() if value != recorded["open_requests"][key]}}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(recorded, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
    print(json.dumps({"written": str(out), "bytes": out.stat().st_size, "recorded_at": recorded["recorded_at_boston_time"],
                      "predictions": len(recorded["predictions"]), "lookups": len(recorded["lookups"]), "open_requests": len(recorded["open_requests"]),
                      "answers_that_differ_with_a_number_of_days": len(lookups and recorded["with_a_number_of_days"]["lookups"]) + len(recorded["with_a_number_of_days"]["open_requests"])}))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("serve", help="run the service on the invented city")
    run.add_argument("--host", default="127.0.0.1")
    run.add_argument("--port", type=int, default=8765)
    run.add_argument("--lookups-per-minute", type=int, default=120)
    run.add_argument("--open-main-line", choices=["comparison", "days"], default="comparison",
                     help="what an open request's answer leads with: the two recommended lines, or a number of days (the owner's choice)")
    run.add_argument("--slow", help='answer late for one issue type, to try the pages on a slow connection: "Pothole=3" waits three seconds')
    run.set_defaults(action=serve)
    rec = commands.add_parser("record", help="write the service's answers on the invented city to one file")
    rec.add_argument("out")
    rec.add_argument("--now", help="the Boston time to hold the clock at, such as 2026-12-24T10:00 (default: now)")
    rec.add_argument("--neighborhoods", action="store_true", help="also record every issue type with every neighborhood")
    rec.set_defaults(action=record)
    args = parser.parse_args(argv)
    return args.action(args)


if __name__ == "__main__":
    raise SystemExit(main())
