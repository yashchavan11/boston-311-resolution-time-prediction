"""Measure warm endpoint latency including queueing in a synchronized batch.

    python -I -B benchmarks/service/check_warm_filing.py

This offline ASGI exercise calls the verified ordinary filing service on
invented data only. It excludes the network, operating system proxy, cold
starts, rate limiting by a real edge and any claim of resident performance.
"""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
from time import perf_counter
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from b311.serving.app import create_app
from b311.serving.filing import load_display_checks, resident_projection
from b311.serving.identity import data_origin
from benchmarks.service.invented_release import build_example, OBSERVED

ROUTE = "/api/v1/predictions"
ISSUES = ("Pothole", "Needle Pickup", "Street Light Outage", "Missed Waste Pick-up",
          "Illegal Graffiti", "Example with no display evidence")
PLACES = (None, "Dorchester", "Roxbury")
INVENTED = len(ISSUES) * len(PLACES)
PLAN = tuple((ISSUES[i % len(ISSUES)], PLACES[(i // len(ISSUES)) % len(PLACES)]) for i in range(INVENTED))


def require(ok):
    if not ok:
        raise ValueError("Invalid invented response")


async def single(application, choice):
    issue, area = choice
    params = {"service": issue}
    if area:
        params["neighborhood"] = area
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
             "method": "GET", "path": ROUTE, "raw_path": ROUTE.encode(),
             "client": ("127.0.0.1", 54321), "server": ("example.invalid", 80),
             "http_version": "1.1", "scheme": "http", "root_path": "",
             "headers": [(b"host", b"example.invalid"), (b"accept", b"application/json")],
             "query_string": urlencode(params).encode("ascii")}
    received = False
    parked, messages = asyncio.Event(), []

    async def receive():
        nonlocal received
        if received:
            await parked.wait()
            return {"type": "http.disconnect"}
        received = True
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        messages.append(message)
        if message["type"] == "http.response.body" and not message.get("more_body"):
            parked.set()

    await application(scope, receive, send)
    finished = perf_counter()
    require(parked.is_set() and messages[0]["type"] == "http.response.start" and messages[0]["status"] == 200)
    require(dict(messages[0]["headers"])[b"cache-control"] == b"no-store")
    return finished, b"".join(m["body"] for m in messages[1:] if m["type"] == "http.response.body")


def validate(payload, choice):
    issue, area = choice
    body = json.loads(payload)
    require(body["data_origin"] == "example" and body["synthetic"] is False)
    require(body["request"]["service"] == issue and body["request"]["neighborhood"] == area)
    require(body["answer"]["headline"] and body["next"]["label"]
            and body["next"]["url"] == "https://www.boston.gov/departments/boston-311")
    require(all(body.get(k) is None for k in ("what_happened_so_far", "closure_kinds", "evidence")))
    if issue in ("Illegal Graffiti", "Example with no display evidence"):
        require(body["estimate"] is None and body["answer"]["kind"] == "no_estimate")
        require(body["answer"]["reason"] == ("held_back" if issue == "Illegal Graffiti" else "not_checked"))
    else:
        require(body["status"] == "supported" and body["estimate"] and body["answer"]["kind"] == "new_request")
        points = body["estimate"]["closed_within"]
        require([item["days"] for item in points if item.get("validation")] == [30]
                and "development data only" in points[-1]["validation"])
    return body


async def measure(application, *, concurrency=20, batches=30):
    require(type(concurrency) is int and 1 <= concurrency <= 20 and type(batches) is int
            and batches >= 1 and concurrency*batches >= 220)
    # Pin the generated model before asking for any projection. Warm-up
    # answers are verified against the uncached computation, so a fast
    # refusal or a stale release can never pass this benchmark.
    predictor = application.state.service.predictor
    require(predictor is not None and data_origin(predictor.bundle) == "example"
            and predictor.bundle.model_version == "local-example")
    policy = load_display_checks()
    samples = {}
    for choice in PLAN:
        issue, area = choice
        raw = predictor.predict(issue, area, OBSERVED, for_display=True)
        expected = resident_projection(predictor, raw, OBSERVED, policy)
        body = validate((await single(application, choice))[1], choice)
        require(body["bundle_id"] == predictor.bundle.bundle_id and {k: body[k] for k in expected} == expected)
        samples[choice] = body
    for choice, body in samples.items():
        changes = len({value["answer"]["headline"] for (name, _), value in samples.items() if name == choice[0]}) > 1
        require(body["refine"]["neighborhood"] == {"offered": changes, "chosen": choice[1]})
    times, total = [], 0.
    for batch in range(batches):
        questions = [PLAN[(batch*concurrency + i) % INVENTED] for i in range(concurrency)]
        start = perf_counter()
        replies = await asyncio.gather(*(single(application, choice) for choice in questions))
        total += max(t for t, _ in replies) - start
        for choice, (finish, payload) in zip(questions, replies):
            # All requests in the burst share the same start, even if an
            # event loop completes a hit without a single context switch.
            times.append((finish - start) * 1000)
            require(validate(payload, choice) == samples[choice])
    times.sort()
    require(application.state.service.predictor is predictor)
    return {"simultaneous": concurrency, "requests": len(times),
            "median_ms": round(times[math.ceil(.5*len(times))-1], 2),
            "p95_ms": round(times[math.ceil(.95*len(times))-1], 2),
            "requests_per_second": round(len(times)/total, 1)}


def application_for(work, factory=create_app):
    return factory(Path(work) / "bundle", now=lambda: OBSERVED, settings={},
                   rate_limit_per_minute=10000, start_refresher=False, warm_in_background=False)


def rehearse():
    with tempfile.TemporaryDirectory(prefix="b311-warm-") as work:
        fixture = build_example(work)
        app = application_for(work)
        require(app.state.service.predictor.bundle.manifest_sha256 == fixture.state.service.predictor.bundle.manifest_sha256)
        return [asyncio.run(measure(app)) for _ in range(3)]


if __name__ == "__main__":
    if sys.argv[1:]:
        raise SystemExit("No external inputs are accepted")
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            results = rehearse()
    except (Exception, SystemExit):
        raise SystemExit("No timing result. The invented service could not be verified.") from None
    print(json.dumps({"scope": "warm invented responses in process only", "measurements": results}))
