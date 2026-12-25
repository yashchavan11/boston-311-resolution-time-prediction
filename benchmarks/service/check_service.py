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
import math
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


def _say(text: str) -> None:
    """Also show a failure on the run's summary page, which can be read without signing in (see _annotate.py)."""
    if __package__:
        from . import _annotate
    else:
        import _annotate
    _annotate.say("Service check", text)


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Ambiguous JSON response")
    return obj


def _reject_constant(_):
    raise ValueError("Invalid JSON number")


def fetch(base: str, path: str, timeout: float = 30.0):
    request = urllib.request.Request(base.rstrip("/") + path, headers={"Accept": "application/json", "User-Agent": "b311-check"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - the address is given by the operator
            return response.status, json.loads(response.read().decode("utf-8"), object_pairs_hook=_unique, parse_constant=_reject_constant)
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", "replace")
        try:
            return error.code, json.loads(body, object_pairs_hook=_unique, parse_constant=_reject_constant)
        except ValueError:
            return error.code, {}


def prediction_path(service: str, neighborhood=None) -> str:
    path = "/api/v1/predictions?service=" + urllib.parse.quote(service)
    return path + ("&neighborhood=" + urllib.parse.quote(neighborhood) if neighborhood else "")


def _valid_id(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.+-]{1,150}", value) is not None


def _expected_id(filename):
    """Extract the identity from the caller's verified local pointer."""
    path = Path(filename)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 64 * 1024:
        raise ValueError
    with path.open(encoding="utf-8") as handle:
        pointer = json.load(handle, object_pairs_hook=_unique, parse_constant=_reject_constant)
    if not isinstance(pointer, dict) or not _valid_id(pointer.get("bundle_id")):
        raise ValueError
    return pointer["bundle_id"]


def _valid_age(value):
    return type(value) in (float, int) and 0 <= value < math.inf


def _filing_catalog(data):
    """An earlier API can serve the correct bundle and still lack the safe resident interface."""
    if (not isinstance(data, dict) or data.get("resident_interface") != "filing-1" or data.get("synthetic") is not False
            or data.get("features") != {"open_requests": "off", "lookup": "off", "open_requests_validated": None}):
        return False
    services, areas = data.get("services"), data.get("neighborhoods")
    if (not isinstance(services, list) or not services or not isinstance(areas, list) or not areas
            or not all(isinstance(n, str) and 0 < len(n) <= 80 and n.isprintable() for n in areas)):
        return False
    names, supported = set(), set()
    for item in services:
        if not isinstance(item, dict) or set(item) != {"name", "status", "horizons"}:
            return False
        name, status = item["name"], item["status"]
        if (not isinstance(name, str) or not 0 < len(name) <= 120 or not name.isprintable() or name in names
                or status not in ("supported", "limited", "unsupported", "unavailable")):
            return False
        names.add(name)
        if status == "supported":
            supported.add(name)
        elif item["horizons"] != []:
            return False
    common = data.get("common_services")
    return ("Illegal Graffiti" not in supported and isinstance(common, list)
            and all(isinstance(s, str) and s in supported for s in common))


def _resident_answer(body, requested, *, offered):
    if (not isinstance(body, dict) or body.get("synthetic") is not False or body.get("diagnostic")
            or any(body.get(field) is not None for field in ("what_happened_so_far", "evidence", "closure_kinds"))):
        return False
    request, answer, action = body.get("request"), body.get("answer"), body.get("next")
    if (not isinstance(request, dict) or request.get("service") != requested or not isinstance(answer, dict)
            or not isinstance(answer.get("headline"), str) or not answer["headline"].strip()
            or not isinstance(action, dict) or action.get("url") != "https://www.boston.gov/departments/boston-311"
            or not isinstance(action.get("label"), str) or not action["label"].strip()):
        return False
    if not offered:
        return (answer.get("kind") == "no_estimate" and answer.get("shown") is answer.get("stated") is None
                and body.get("status") != "supported" and body.get("estimate") is None
                and isinstance(answer.get("details"), list)
                and all(isinstance(block, dict) and block.get("type") in {"text", "link"} for block in answer["details"]))
    return (answer.get("kind") == "new_request" and isinstance(body.get("estimate"), dict)
            and (isinstance(answer.get("stated"), dict) != isinstance(answer.get("shown"), dict)))


def _ready_problem(status, ready, expected, age_limit):
    if status != 200 or not isinstance(ready, dict) or ready.get("status") != "ready":
        return "The service did not return a successful readiness response."
    if not _valid_id(ready.get("bundle_id")) or (expected is not None and ready["bundle_id"] != expected):
        return "The service did not confirm the expected bundle ID."
    if expected is not None and any(ready.get(field) is not False for field in
                                    ("answering_from_fallback", "refresh_failed", "rolled_back")):
        return "The expected bundle was not verified as the active publication. Check refresh, rollback and fallback status."
    age = ready.get("data_age_hours")
    if not _valid_age(age):
        return "The service did not return a valid data age."
    if age_limit is not None and age > age_limit:
        return "The data age exceeds the configured limit."
    if expected is not None and any(ready.get(field) is not False for field in ("data_is_stale", "forecasts_withheld")):
        return "The expected publication did not confirm fresh data and available forecasts."
    return None


def _timings(latencies):
    """Release a quantile only when at least eleven observations sit on both sides.

    The internal pass/fail gate can still evaluate smaller benchmark exercises.
    Never expose a maximum or a single sparse tail.
    """
    ordered = sorted(latencies)
    result = {}
    for percentile in (50, 95, 99):
        rank = (percentile * len(ordered) + 99) // 100
        result[f"p{percentile}"] = round(ordered[rank - 1], 1) if 11 <= rank <= len(ordered) - 11 else None
    return result


def _timed(args, services, neighborhoods, expected):
    """Time complete predictions, keep only the joint distribution across batches."""
    from concurrent.futures import ThreadPoolExecutor

    rng = random.Random(args.seed)
    choices = neighborhoods + [None]
    offered = {entry["name"]: entry["status"] == "supported" for entry in services}
    names = list(offered)
    samples = []
    batch_size = 50 if args.paced else args.requests

    def one(plan):
        name, area = plan
        begun = time.perf_counter()
        try:
            status, answer = fetch(args.base, prediction_path(name, area))
            took = (time.perf_counter() - begun) * 1000.0
            if (status == 200 and _valid_age(took) and _resident_answer(answer, name, offered=offered[name])
                    and (expected is None or answer.get("bundle_id") == expected)
                    and (answer["request"].get("neighborhood") or None) == area):
                return took
        except Exception:
            pass
        return None

    measured = 0.
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for offset in range(0, args.requests, batch_size):
            if offset:
                time.sleep(63)
            if args.paced:
                # Repeat readiness before each burst. Do not mix models or
                # report a partial timing result if the observed state changes.
                status, ready = fetch(args.base, "/readyz")
                if _ready_problem(status, ready, expected, args.max_data_age_hours):
                    return None
            plan = [(rng.choice(names), rng.choice(choices)) for _ in range(min(batch_size, args.requests - offset))]
            start = time.perf_counter()
            batch = list(pool.map(one, plan))
            measured += time.perf_counter() - start
            if any(value is None for value in batch):
                return None
            samples.extend(batch)
    if len(samples) != args.requests:
        return None
    if args.paced:
        status, ready = fetch(args.base, "/readyz")
        if _ready_problem(status, ready, expected, args.max_data_age_hours):
            return None

    p95 = sorted(samples)[(len(samples) * 95 + 99) // 100 - 1]
    return {"requests_at_once": args.concurrency, "answered": len(samples) if len(samples) >= 11 else None,
            "not_answered": 0, "seconds": round(measured, 1) if len(samples) >= 11 else None,
            "ms": _timings(samples), "limit_p95_ms": args.p95_ms, "paced": args.paced}, p95 <= args.p95_ms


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
    parser.add_argument("--paced", action="store_true", help="300 calls at five concurrent workers, in batches of 50, separated by 63 seconds")
    parser.add_argument("--p95-ms", type=float, default=250.0)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    problems, report = [], {}
    started = time.perf_counter()

    def refuse(message):
        print(json.dumps({"passed": False, "problems": [message]}))
        _say(message)
        return 1

    # -- up and ready -------------------------------------------------------------
    if any(value is not None and not _valid_age(value) for value in
           (args.wait_ready_seconds, args.max_ready_seconds, args.max_data_age_hours)):
        return refuse("Readiness and age limits must be finite nonnegative numbers.")
    if args.requests < 0 or not 1 <= args.concurrency <= 100 or not _valid_age(args.p95_ms):
        return refuse("Invalid timing limits.")
    if args.paced and (args.requests != 300 or args.concurrency != 5 or not args.expect_bundle_from
                       or args.max_data_age_hours is None or args.max_data_age_hours > 36):
        return refuse("Paced checks require the verified pointer, a fresh service and the reviewed request plan.")
    expected = None
    if args.expect_bundle_from is not None:
        try:
            expected = _expected_id(args.expect_bundle_from)
        except (OSError, ValueError, RecursionError):
            return refuse("The expected publication pointer has no valid bundle ID.")
    ready, deadline = None, started + args.wait_ready_seconds
    while True:
        try:
            status, ready = fetch(args.base, "/readyz", timeout=60 if expected else 10)   # a sleeping host may hold the first call while it wakes
            problem = _ready_problem(status, ready, expected, args.max_data_age_hours)
        except Exception:  # noqa: BLE001 - a refused connection while starting is expected
            problem = "The service did not return a successful readiness response."
        if problem is None:
            break
        if time.perf_counter() >= deadline:
            return refuse(problem)
        time.sleep(0.25)
    report["ready_after_seconds"] = round(time.perf_counter() - started, 2)
    report["ready"] = {field: ready[field] for field in ("status", "bundle_id", "data_age_hours", "answering_from_fallback",
                       "refresh_failed", "rolled_back", "data_is_stale", "forecasts_withheld") if field in ready}
    if args.max_ready_seconds is not None and report["ready_after_seconds"] > args.max_ready_seconds:
        problems.append(f"ready after {report['ready_after_seconds']} s, over the limit of {args.max_ready_seconds} s")
    status, alive = fetch(args.base, "/healthz")
    if status != 200 or not isinstance(alive, dict) or alive.get("status") != "alive":
        problems.append("The liveness check failed.")

    # -- options ----------------------------------------------------------------------
    status, options = fetch(args.base, "/api/v1/options")
    if status != 200 or not _filing_catalog(options):
        return refuse("The service did not confirm the compatible filing interface with private features off.")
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
        if expected is not None and body.get("bundle_id") != expected:
            return refuse("The sample forecast did not come from the expected publication.")
        if status != 200 or not _resident_answer(body, name, offered=True):
            return refuse("The supported filing did not provide one resident answer and a safe next action.")
        points = (body.get("estimate") or {}).get("closed_within", []) if status == 200 else []
        if not isinstance(points, list) or any(not isinstance(p, dict) or not _valid_age(p.get("probability")) for p in points):
            return refuse("The filing curve was not a numeric probability sequence.")
        chances = [p["probability"] for p in points]
        report["example"] = {"issue_type_status": "supported", "http": status, "resident_answer": True}
        if status != 200 or body.get("status") != "supported" or not chances:
            problems.append("A supported issue type did not get a forecast.")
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
            if expected is not None and body.get("bundle_id") != expected:
                return refuse("The withheld response did not come from the expected publication.")
            if status != 200 or not _resident_answer(body, by_status[kind][0], offered=False):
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
        if problems:
            return refuse("The filing checks failed before timing.")
        try:
            timed = _timed(args, services, neighborhoods, expected or ready["bundle_id"])
        except Exception:
            timed = None
        if timed is None:
            return refuse("Not every timed request confirmed a safe answer on the expected publication.")
        report["timing"], on_time = timed
        if not on_time:
            problems.append("The 95th percentile exceeded the configured latency budget.")

    report["problems"] = problems
    report["passed"] = not problems
    print(json.dumps(report, indent=1))
    if problems:
        _say("The service check failed: " + "; ".join(problems))
    return 0 if not problems else 1


if __name__ == "__main__":
    import _annotate
    _annotate.run("Service check", main)
