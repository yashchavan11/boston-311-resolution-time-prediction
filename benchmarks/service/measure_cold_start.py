"""Measure a cold start from outside, and record what the host answers while it wakes.

A free host puts the API to sleep after fifteen minutes without a visitor.
Run this when nobody has used the service for at least that long:

    python benchmarks/service/measure_cold_start.py --api https://<api address> --site https://<site address>

It asks the way the page asks: one request at a time, each with a time
limit of 15 seconds, until the API says it is ready. It writes down every
answer on the way (status, kind of content, how long it took), because the
page's waiting logic depends on what a sleeping host actually sends. Then
it asks for one estimate and times that, and times the static page for
comparison.

If the first answer already says "ready", the service was not asleep and
the measurement says so instead of reporting a cold start.

Standard library only.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request


def ask(url: str, timeout: float) -> dict:
    started = time.perf_counter()
    try:
        request = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "b311-cold-start"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read(200_000)
            status, kind = response.status, response.headers.get("Content-Type", "")
    except urllib.error.HTTPError as answer:
        body, status, kind = answer.read(200_000), answer.code, answer.headers.get("Content-Type", "")
    except Exception as problem:  # noqa: BLE001 - a timeout or a refused connection is an observation here
        return {"seconds": round(time.perf_counter() - started, 2), "status": None, "kind": type(problem).__name__}
    seen = {"seconds": round(time.perf_counter() - started, 2), "status": status, "kind": kind.split(";")[0]}
    if "json" in kind:
        try:
            seen["json"] = json.loads(body.decode("utf-8"))
        except ValueError:
            pass
    return seen


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--api", required=True)
    parser.add_argument("--site", default=None)
    parser.add_argument("--patience-seconds", type=float, default=240.0)
    parser.add_argument("--issue-type", default="Street Light Outage")
    parser.add_argument("--neighborhood", default="Dorchester")
    args = parser.parse_args(argv)
    api = args.api.rstrip("/")

    started, timeline, ready_after = time.perf_counter(), [], None
    while time.perf_counter() - started < args.patience_seconds:
        at = round(time.perf_counter() - started, 2)
        seen = ask(api + "/readyz", timeout=15)
        timeline.append({"asked_at_second": at, **{k: v for k, v in seen.items() if k != "json"}})
        if seen.get("status") == 200 and (seen.get("json") or {}).get("status") == "ready":
            ready_after = round(time.perf_counter() - started, 2)
            ready = seen["json"]
            break
        time.sleep(2.5)
    report = {"api": api, "answers_while_waiting": timeline, "seconds_until_ready": ready_after,
              "was_asleep": len(timeline) > 1 or (timeline and timeline[0]["seconds"] > 5)}
    if ready_after is None:
        report["problem"] = f"the API did not become ready within {args.patience_seconds:.0f} seconds"
        print(json.dumps(report, indent=1))
        return 1
    report["bundle_id"], report["data_age_hours"] = ready.get("bundle_id"), ready.get("data_age_hours")
    query = "service=" + urllib.parse.quote(args.issue_type) + "&neighborhood=" + urllib.parse.quote(args.neighborhood)
    first = ask(f"{api}/api/v1/predictions?{query}", timeout=30)
    again = [ask(f"{api}/api/v1/predictions?{query}", timeout=30)["seconds"] for _ in range(5)]
    report["first_estimate_seconds"], report["first_estimate_status"] = first["seconds"], first.get("status")
    report["next_five_estimates_seconds"] = again
    if args.site:
        page = ask(args.site.rstrip("/") + "/", timeout=30)
        script = ask(args.site.rstrip("/") + "/static/app.js", timeout=30)
        report["static_page_seconds"], report["static_page_status"], report["static_script_seconds"] = page["seconds"], page.get("status"), script["seconds"]
    print(json.dumps(report, indent=1))
    if not report["was_asleep"]:
        print("The service answered at once, so it was not asleep. This is not a cold-start measurement.")
    else:
        kinds = sorted({f"{a['status']} {a['kind']}" for a in timeline[:-1]})
        print(f"Cold start: ready after {ready_after} s. While waking the host answered: {kinds}. First estimate {first['seconds']} s, then {min(again)} to {max(again)} s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
