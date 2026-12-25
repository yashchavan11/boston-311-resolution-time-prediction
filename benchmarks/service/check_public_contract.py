"""Exercise the generated filing container on loopback. No external URL is accepted."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
import math
import re
import time
from urllib.parse import urlencode


# Independent expectations for the deliberately fixed, generated example.
CUTOFF = "2026-10-21T15:00:00"
ANSWERED = "2026-10-21T15:30:00"
AGE = .5
PENDING = "The 30-day figure is validated on development data only. Its independent check is pending."
HORIZONS = (1, 3, 7, 14, 30)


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
    require(body.get("data_cutoff_boston_time") == CUTOFF and body.get("data_age_hours") == AGE
            and isinstance(body.get("bundle_id"), str) and body["bundle_id"]
            and all(re.fullmatch("[0-9a-f]{64}", body.get(k, "")) for k in ("manifest_sha256", "serving_sha256")),
            "Unverified example clock or identity")
    return body["bundle_id"], body["manifest_sha256"], body["serving_sha256"], body["data_cutoff_boston_time"]


def check_answer(body, anchor, service):
    """A ready process can still return a stale, mixed or cached answer."""
    source = body.get("source")
    require(type(source) is dict and body.get("request", {}).get("service") == service
            and body.get("bundle_id") == anchor[0] and body.get("model_version") == "local-example"
            and body.get("data_origin") == "example" and body.get("synthetic") is False
            and body.get("answered_at_boston_time") == ANSWERED
            and body.get("data_cutoff_boston_time") == source.get("updated_boston_time") == anchor[3]
            and body.get("data_age_hours") == source.get("age_hours") == AGE
            and body.get("data_is_stale") is False and source.get("is_from_today") is True
            and all(source.get(k) is False for k in ("is_future", "is_stale", "is_expired")),
            "Unverified answer identity or source time")


def contract(fetch):
    anchor = active(fetch("/readyz"))
    status, catalog = fetch("/api/v1/options")
    require(status == 200 and catalog["data_origin"] == "example" and catalog["synthetic"] is False
            and catalog.get("model_version") == "local-example" and catalog.get("data_cutoff_boston_time") == anchor[3]
            and catalog["features"]["open_requests"] == catalog["features"]["lookup"] == "off",
            "Wrong public interface")
    require(fetch("/api/v1/lookups/samples")[0] == 404, "Unexpected sample route")
    require(fetch("/api/v1/open-requests")[0] == 404, "Unexpected manual route")
    for suffix in ("js", "json"):
        require(fetch("/static/context-sentinel." + suffix)[0] == 404, "Unapproved static route")
    status, fresh = fetch("/api/v1/freshness")
    require(status == 200 and fresh.get("fresh") is True and fresh.get("data_age_hours") == AGE
            and fresh.get("data_cutoff_boston_time") == anchor[3], "Clock check failed")
    status, held = fetch("/api/v1/predictions?" + urlencode({"service": "Illegal Graffiti"}))
    check_answer(held, anchor, "Illegal Graffiti")
    require(status == 200 and held.get("held_back_after_accuracy_check") is True
            and held["estimate"] is None and held["answer"]["kind"] == "no_estimate"
            and held["answer"]["reason"] == "held_back", "Expected the accuracy hold")
    return anchor


def time_answer(fetch, anchor, service):
    start = time.perf_counter()
    status, body = fetch("/api/v1/predictions?" + urlencode({"service": service}))
    elapsed = 1000 * (time.perf_counter() - start)
    check_answer(body, anchor, service)
    require(status == 200 and body.get("status") == "supported" and type(body.get("estimate")) is dict
            and body["answer"]["kind"] == "new_request" and bool(body["answer"]["headline"])
            and body["next"]["url"] == "https://www.boston.gov/departments/boston-311"
            and all(body.get(k) is None for k in ("evidence", "what_happened_so_far", "closure_kinds")),
            "Filing answer failed verification")
    curve = body["estimate"]["closed_within"]
    require(type(curve) is list and len(curve) == len(HORIZONS)
            and all(type(point) is dict and type(point.get("days")) is int and point["days"] == day
                    and (point.get("validation") == PENDING if day == 30 else "validation" not in point)
                    for day, point in zip(HORIZONS, curve)), "Missing horizon or review label")
    probabilities = [v.get("probability") for v in curve]
    require(all(type(p) in (int, float) and 0 <= p <= 1 for p in probabilities)
            and probabilities == sorted(probabilities), "Invalid probability")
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
