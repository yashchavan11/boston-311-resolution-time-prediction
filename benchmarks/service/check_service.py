"""Check a running copy of the service from the outside: does it answer correctly, and fast enough?

It needs nothing but the Python standard library, so it runs anywhere: against a container in CI,
against a staging address, or against the public site after a release.

    python benchmarks/service/check_service.py --base http://127.0.0.1:7860
    python benchmarks/service/check_service.py --base https://example.org --requests 200 --concurrency 5

What it checks
- /healthz and /readyz answer, and the data behind the service is not older than --max-data-age-hours;
- /api/v1/options lists issue types and neighborhoods;
- a supported issue type gets chances that never decrease from 1 to 30 days and lie between 0 and 1;
- an issue type with too little history gets no forecast;
- an unknown issue type is refused with a documented error, not answered and not a server error;
- with --concurrency requests at once, 95 in 100 answers arrive within --p95-ms (the budget in
  docs/product/evaluation_plan.md is 250 ms at 20 at once).

Exit code 0 when everything holds, 1 otherwise. The summary is printed as JSON.
"""
import argparse
import json
import random
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request


def _say(text: str) -> None:
    """Also show a failure on the run's summary page, which can be read without signing in (see _annotate.py)."""
    import _annotate
    _annotate.say("Service check", text)


def fetch(base: str, path: str, timeout: float = 30.0):
    request = urllib.request.Request(base.rstrip("/") + path, headers={"Accept": "application/json", "User-Agent": "b311-check"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - the address is given by the operator
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", "replace")
        try:
            return error.code, json.loads(body)
        except ValueError:
            return error.code, {"raw": body[:200]}


def prediction_path(service: str, neighborhood=None) -> str:
    path = "/api/v1/predictions?service=" + urllib.parse.quote(service)
    return path + ("&neighborhood=" + urllib.parse.quote(neighborhood) if neighborhood else "")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True, help="address of the service, for example http://127.0.0.1:7860")
    parser.add_argument("--wait-ready-seconds", type=float, default=0.0, help="keep asking /readyz for this long before giving up (for a service that is starting)")
    parser.add_argument("--max-ready-seconds", type=float, default=None, help="fail if the service took longer than this to become ready (measured from the start of this script)")
    parser.add_argument("--max-data-age-hours", type=float, default=None)
    parser.add_argument("--expect-bundle-from", default=None,
                        help="path of a published ACTIVE.json: wait (within --wait-ready-seconds) until the service has loaded the bundle it names, and fail if it has not")
    parser.add_argument("--requests", type=int, default=1000, help="number of estimates to ask for in the timing test; 0 skips it")
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--p95-ms", type=float, default=250.0)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    problems, report = [], {"base": args.base}
    started = time.perf_counter()

    # -- up and ready -------------------------------------------------------------
    expected = None
    if args.expect_bundle_from:
        with open(args.expect_bundle_from, encoding="utf-8") as handle:
            expected = json.load(handle)["bundle_id"]
    ready, deadline = None, started + args.wait_ready_seconds
    while True:
        try:
            status, ready = fetch(args.base, "/readyz", timeout=60 if expected else 10)   # a sleeping host may hold the first call while it wakes
            if status == 200 and ready.get("status") == "ready" and (
                expected is None or (ready.get("bundle_id") == expected and ready.get("answering_from_fallback") is False
                                     and ready.get("refresh_failed") is False and ready.get("rolled_back") is False)
            ):
                break
        except Exception as error:  # noqa: BLE001 - a refused connection while starting is expected
            ready = {"error": type(error).__name__}
        if time.perf_counter() >= deadline:
            break
        time.sleep(0.25)
    report["ready_after_seconds"] = round(time.perf_counter() - started, 2)
    report["ready"] = ready
    if not ready or ready.get("status") != "ready":
        print(json.dumps({**report, "problems": ["the service did not become ready"]}, indent=1))
        said = ready.get("error") or ready.get("status") if isinstance(ready, dict) else ready
        _say(f"The service at {args.base} did not become ready within {args.wait_ready_seconds:.0f} seconds. Last answer: {said}")
        return 1
    if expected is not None and ready.get("bundle_id") != expected:
        print(json.dumps({**report, "problems": [f"the service is serving {ready.get('bundle_id')}, not the published bundle {expected}"]}, indent=1))
        _say(f"The service is serving {ready.get('bundle_id')}, not the published bundle {expected}")
        return 1
    if expected is not None and any(ready.get(field) is not False for field in
                                    ("answering_from_fallback", "refresh_failed", "rolled_back")):
        _say("The expected bundle was not verified as the active publication. Check refresh, rollback and fallback status.")
        return 1
    if args.max_ready_seconds is not None and report["ready_after_seconds"] > args.max_ready_seconds:
        problems.append(f"ready after {report['ready_after_seconds']} s, over the limit of {args.max_ready_seconds} s")
    if args.max_data_age_hours is not None and ready.get("data_age_hours", 0) > args.max_data_age_hours:
        problems.append(f"the data is {ready.get('data_age_hours')} hours old, over the limit of {args.max_data_age_hours}")
    status, alive = fetch(args.base, "/healthz")
    if status != 200 or alive.get("status") != "alive":
        problems.append(f"/healthz answered {status} {alive}")

    # -- options ----------------------------------------------------------------------
    status, options = fetch(args.base, "/api/v1/options")
    services = options.get("services", []) if status == 200 else []
    neighborhoods = options.get("neighborhoods", []) if status == 200 else []
    by_status = {}
    for service in services:
        by_status.setdefault(service["status"], []).append(service["name"])
    report["issue_types"] = {k: len(v) for k, v in sorted(by_status.items())}
    report["neighborhoods"] = len(neighborhoods)
    if status != 200 or not services or not neighborhoods:
        problems.append(f"/api/v1/options answered {status} with {len(services)} issue types and {len(neighborhoods)} neighborhoods")
    withheld = bool(ready.get("forecasts_withheld"))

    # -- one answer of each kind ---------------------------------------------------------
    if by_status.get("supported") and not withheld:
        name = by_status["supported"][0]
        status, body = fetch(args.base, prediction_path(name, neighborhoods[0] if neighborhoods else None))
        points = (body.get("estimate") or {}).get("closed_within", []) if status == 200 else []
        chances = [p["probability"] for p in points]
        report["example"] = {"issue_type_status": "supported", "http": status, "model_version": body.get("model_version"),
                             "data_cutoff_boston_time": body.get("data_cutoff_boston_time")}
        if status != 200 or body.get("status") != "supported" or not chances:
            problems.append(f"a supported issue type did not get a forecast (HTTP {status}, status {body.get('status')})")
        elif any(not 0.0 <= c <= 1.0 for c in chances) or any(b < a - 1e-9 for a, b in zip(chances, chances[1:])):
            problems.append("the forecast curve was invalid")
        for field in ("model_version", "data_cutoff_boston_time", "answered_at_boston_time"):
            if status == 200 and not body.get(field):
                problems.append(f"the answer does not state {field}")
    elif not withheld:
        problems.append("no issue type is supported, so no forecast could be checked")
    for kind in ("limited", "unsupported"):
        if by_status.get(kind):
            status, body = fetch(args.base, prediction_path(by_status[kind][0]))
            if status != 200 or body.get("estimate") is not None:
                problems.append(f"withholding failed for status {kind} (HTTP {status})")
    status, body = fetch(args.base, prediction_path("no such issue type, typed by a test"))
    report["unknown_issue_type"] = {"http": status, "code": (body.get("error") or {}).get("code")}
    if status != 422 or not (body.get("error") or {}).get("code"):
        problems.append(f"an unknown issue type was answered with HTTP {status}")
    status, body = fetch(args.base, prediction_path(services[0]["name"], "no such neighborhood")) if services else (None, {})
    if services and status != 422:
        problems.append(f"an unknown neighborhood was answered with HTTP {status}")

    # -- answer time with several requests at once -----------------------------------------
    if args.requests > 0 and services:
        rng = random.Random(args.seed)
        names = [s["name"] for s in services]
        choices = neighborhoods + [None]
        per_worker = max(args.requests // args.concurrency, 1)
        plans = [[(rng.choice(names), rng.choice(choices)) for _ in range(per_worker)] for _ in range(args.concurrency)]
        latencies, failures = [], []
        lock = threading.Lock()

        def worker(plan):
            for name, neighborhood in plan:
                begun = time.perf_counter()
                try:
                    status, _ = fetch(args.base, prediction_path(name, neighborhood))
                except Exception as error:  # noqa: BLE001
                    status = f"{type(error).__name__}"
                elapsed = (time.perf_counter() - begun) * 1000.0
                with lock:
                    (latencies if status == 200 else failures).append(elapsed if status == 200 else status)

        threads = [threading.Thread(target=worker, args=(plan,)) for plan in plans]
        wall = time.perf_counter()
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        wall = time.perf_counter() - wall
        latencies.sort()

        def at(q):
            return round(latencies[min(len(latencies) - 1, int(q * len(latencies)))], 1) if latencies else None

        report["timing"] = {"requests_at_once": args.concurrency, "answered": len(latencies), "not_answered": len(failures),
                            "kinds_of_failure": sorted({str(f) for f in failures})[:5], "seconds": round(wall, 1),
                            "ms": {"p50": at(0.50), "p95": at(0.95), "p99": at(0.99), "max": at(1.0)}, "limit_p95_ms": args.p95_ms}
        if failures:
            problems.append(f"{len(failures)} of {len(latencies) + len(failures)} timed requests were not answered: {report['timing']['kinds_of_failure']}")
        if latencies and at(0.95) > args.p95_ms:
            problems.append(f"95 in 100 answers took up to {at(0.95)} ms, over the limit of {args.p95_ms} ms")

    report["problems"] = problems
    report["passed"] = not problems
    print(json.dumps(report, indent=1))
    if problems:
        _say("The service check failed: " + "; ".join(problems))
    return 0 if not problems else 1


if __name__ == "__main__":
    import _annotate
    _annotate.run("Service check", main)
