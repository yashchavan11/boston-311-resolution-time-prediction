"""Exercise the generated filing container on loopback. No external URL is accepted."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
import math
import time
from urllib.parse import urlencode


def require(ok, message):
    if not ok:
        raise ValueError(message)


def get(port, path):
    connection = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        body = response.read(512_001)
        require(len(body) <= 512_000, "Oversized response")
        return response.status, json.loads(body)
    finally:
        connection.close()


def active(response):
    status, body = response
    require(status == 200 and body["status"] == "ready" and body["data_origin"] == "example"
            and body["model_version"] == "local-example", "Expected a verified synthetic release")
    require(all(body[k] is False for k in ("answering_from_fallback", "refresh_failed", "rolled_back",
                                          "data_is_stale", "forecasts_withheld")), "Degraded release")
    return body["bundle_id"], body["manifest_sha256"], body["serving_sha256"]


def contract(fetch):
    anchor = active(fetch("/readyz"))
    status, catalog = fetch("/api/v1/options")
    require(status == 200 and catalog["data_origin"] == "example" and catalog["synthetic"] is False
            and catalog["features"]["open_requests"] == catalog["features"]["lookup"] == "off",
            "Wrong public interface")
    require(fetch("/api/v1/lookups/samples")[0] == 404, "Unexpected sample route")
    require(fetch("/api/v1/open-requests")[0] == 404, "Unexpected manual route")
    require(fetch("/api/v1/freshness")[0] == 200, "Clock check failed")
    status, held = fetch("/api/v1/predictions?" + urlencode({"service": "Illegal Graffiti"}))
    require(status == 200 and held["estimate"] is None and held["answer"]["kind"] == "no_estimate"
            and held["answer"]["reason"] == "held_back", "Expected the accuracy hold")
    return anchor


def time_answer(fetch, anchor, service):
    start = time.perf_counter()
    status, body = fetch("/api/v1/predictions?" + urlencode({"service": service}))
    elapsed = 1000 * (time.perf_counter() - start)
    require(status == 200 and body["request"]["service"] == service and body["bundle_id"] == anchor[0]
            and body["data_origin"] == "example" and body["synthetic"] is False
            and body["answer"]["kind"] == "new_request" and bool(body["answer"]["headline"])
            and body["next"]["url"] == "https://www.boston.gov/departments/boston-311"
            and all(body.get(k) is None for k in ("evidence", "what_happened_so_far", "closure_kinds")),
            "Filing answer failed verification")
    curve = body["estimate"]["closed_within"]
    probabilities = [v["probability"] for v in curve]
    require([p["days"] for p in curve if p.get("validation")] == [30]
            and probabilities == sorted(probabilities) and all(0 <= p <= 1 for p in probabilities),
            "Invalid probability or pending-horizon label")
    return elapsed


def exercise(fetch):
    key = contract(fetch)
    names = ("Pothole", "Missed Waste Pick-up", "Needle Pickup", "Street Light Outage")
    for name in names:
        time_answer(fetch, key, name)
    with ThreadPoolExecutor(max_workers=20) as workers:
        times = sorted(workers.map(lambda service: time_answer(fetch, key, service), names * 60))
    require(active(fetch("/readyz")) == key, "Publication changed")
    rank = math.ceil(.95 * len(times))
    require(len(times) == 240 and len(times) - rank >= 11, "Incomplete measurement")
    return {"scope": "Local generated filing fixture", "answers": len(times), "workers": 20,
            "p95_ms": round(times[rank - 1], 1), "same_release": True, "case_features_disabled": True,
            "within_250ms": times[rank - 1] <= 250}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    require(1024 <= args.port <= 65535, "Use an unprivileged loopback port")
    start = time.monotonic()
    while time.monotonic() - start < 120:
        try:
            if get(args.port, "/healthz") == (200, {"status": "alive"}):
                break
        except (OSError, ValueError):
            pass
        time.sleep(.25)
    else:
        raise SystemExit("The local filing example did not start")
    result = exercise(lambda path: get(args.port, path))
    print(json.dumps(result, sort_keys=True))
    return 0 if result["within_250ms"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
