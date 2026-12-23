"""What the prototype costs to run: time to load, time per answer, memory, and the size of its file.

    python benchmarks/request_signals/prototype/measure.py [--url http://127.0.0.1:8311]

In-process figures are for one CPU core of the machine it runs on. With ``--url`` it also times real
HTTP requests against a running local copy, one at a time. The result goes to
reports/request_signals/prototype/measurements.json.
"""
import argparse
import json
import statistics
import sys
import time
import tracemalloc
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from benchmarks.request_signals import common
from benchmarks.request_signals.prototype.app import DEFAULT_ARTIFACT
from benchmarks.request_signals.prototype.engine import BOSTON, Prototype


def quantiles(seconds):
    ordered = sorted(seconds)
    return {"median_ms": round(1000 * statistics.median(ordered), 4), "p95_ms": round(1000 * ordered[int(0.95 * (len(ordered) - 1))], 4),
            "worst_ms": round(1000 * ordered[-1], 4)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url")
    args = parser.parse_args(argv)
    tracemalloc.start()
    started = time.perf_counter()
    prototype = Prototype.load(DEFAULT_ARTIFACT)
    load_seconds = time.perf_counter() - started
    asks = []
    for option in prototype.options():
        if option["status"] != "supported":
            continue
        asks.append((option["service"], None))
        for key in (option["question"] or {}).get("choices", {}):
            asks.append((option["service"], key))
    timings = []
    for _ in range(40):
        for service, answer in asks:
            t = time.perf_counter()
            prototype.estimate(service, answer=answer)
            timings.append(time.perf_counter() - t)
    # A request that is already open: every issue type with a forecast, at three waits, without a neighborhood and with two of them.
    now = datetime.now(tz=BOSTON)
    hoods = prototype.neighborhoods()
    open_asks = [(option["service"], days, hood) for option in prototype.options() if option["status"] == "supported"
                 for days in (1, 5, 14) for hood in [None] + hoods[:2]]
    open_timings, open_answered = [], 0
    for _ in range(10):
        for service, days, hood in open_asks:
            t = time.perf_counter()
            result = prototype.open_estimate(service, now - timedelta(days=days), now=now, neighborhood=hood)
            open_timings.append(time.perf_counter() - t)
            open_answered += result["status"] == "supported"
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    sizes = sorted({len(o["question"]["choices"]) for o in prototype.options() if o.get("question")})
    choices = "no question is asked" if not sizes else f"one tap on one of {sizes[0]} choices" if len(sizes) == 1 else f"one tap on one of {sizes[0]} to {sizes[-1]} choices"
    out = {"artifact_kb": round(DEFAULT_ARTIFACT.stat().st_size / 1024, 1), "load_ms": round(1000 * load_seconds, 2), "answers_timed": len(timings),
           "answer_in_process": quantiles(timings), "python_memory_peak_mb": round(peak / 1e6, 2),
           "questions": {o["service"]: o["question"]["id"] for o in prototype.options() if o.get("question")},
           "extra_effort_for_a_resident": choices + (", or none: the question has a skip" if sizes else ""),
           "already_open": {"answers_timed": len(open_timings), "of_which_gave_an_estimate": int(open_answered), "answer_in_process": quantiles(open_timings) if open_timings else None,
                            "neighborhoods_offered": len(hoods),
                            "what_a_resident_enters": "the issue type, the day and time of filing, and a neighborhood from a list or a skip"}}
    if args.url:
        import requests
        session = requests.Session()
        http = []
        for service, answer in (asks * 8)[:300]:
            t = time.perf_counter()
            response = session.get(f"{args.url}/api/estimate", params={"service": service, **({"answer": answer} if answer else {})}, timeout=10)
            response.raise_for_status()
            http.append(time.perf_counter() - t)
        out["answer_over_local_http"] = quantiles(http)
        out["http_requests_timed"] = len(http)
        http_open = []
        for service, days, hood in (open_asks * 2)[:300]:
            filed = (now - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M")
            t = time.perf_counter()
            response = session.get(f"{args.url}/api/open", params={"service": service, "filed": filed, **({"neighborhood": hood} if hood else {})}, timeout=10)
            response.raise_for_status()
            http_open.append(time.perf_counter() - t)
        out["already_open"]["answer_over_local_http"] = quantiles(http_open)
        out["already_open"]["http_requests_timed"] = len(http_open)
    folder = common.REPORTS / "prototype"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "measurements.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
