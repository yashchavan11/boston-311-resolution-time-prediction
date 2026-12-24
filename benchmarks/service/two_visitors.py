"""Do two visitors share one rate limit?

The service allows each visitor a number of estimates a minute. Whether
"each visitor" is true depends on the service knowing who is asking, and
behind a host's proxies that is easy to get wrong: counted per proxy
address, unrelated visitors share a limit, and one of them can use it up
for the others. That happened on the staging copy on 23 December 2026.

This check needs two machines with different public addresses. They run
at the same time against the same service:

    bystander   asks at a slow, steady pace, far below the limit
    burst       asks several times more often than the limit allows

and a third step reads both reports:

    verdict     the bystander must never have been refused, and the
                burst must have been held to the limit

Each machine asks the host itself which address it sees for it (the
host's own /cdn-cgi/trace page) and reports two characters of a hash of
that, so the verdict can tell that the two were different visitors. No
address is printed or stored, and none can be worked out: a whole hash of
an IPv4 address can be turned back by trying all of them, while sixteen
million addresses share any two characters. The price is that two
different visitors look like one in 1 case out of 256. The verdict is
then "inconclusive", and the check is run again.

This is a check of one's own service. A burst is capped in the code at 10
requests a second and 600 in all, which is far too little to trouble a
service and enough to cross a limit of 60 a minute several times over.

    python benchmarks/service/two_visitors.py bystander --base URL --start EPOCH > bystander.json
    python benchmarks/service/two_visitors.py burst     --base URL --start EPOCH > burst.json
    python benchmarks/service/two_visitors.py verdict --bystander bystander.json --burst burst.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _annotate import _body, _title  # noqa: E402

MOST_PER_SECOND = 10.0
MOST_IN_ALL = 600
AGENT = "b311-two-visitors-check"


def say(level: str, title: str, text: str) -> None:
    """A line for the run's summary page on GitHub, or for the terminal. On the error stream, so that a report on the output stays one JSON document."""
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print(f"::{level} title={_title(title)}::{_body(text)}", file=sys.stderr, flush=True)
    else:
        print(f"[{level}] {title}: {text}", file=sys.stderr, flush=True)


def fetch(url: str, timeout: float = 20.0) -> "tuple[int, bytes]":
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": AGENT}), timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as refused:
        return refused.code, b""
    except Exception:  # noqa: BLE001 - a request that got no answer is recorded as such
        return 0, b""


def address_key(base: str) -> Optional[str]:
    """Two characters of a hash of the address the host sees for this machine, or None where the host has no such page.

    Enough to tell two machines apart, and too little to find the address by trying every one.
    """
    status, body = fetch(base.rstrip("/") + "/cdn-cgi/trace")
    for line in body.decode("utf-8", "replace").splitlines() if status == 200 else []:
        if line.startswith("ip=") and len(line) > 3:
            return hashlib.sha256(line[3:].strip().encode("utf-8")).hexdigest()[:2]
    return None


def a_question(base: str) -> str:
    """The address of one estimate the service can answer."""
    status, body = fetch(base.rstrip("/") + "/api/v1/options")
    if status != 200:
        raise SystemExit(f"the service did not list its issue types (status {status})")
    options = json.loads(body.decode("utf-8"))
    services = options.get("services") or []
    name = next((s.get("name") for s in services if s.get("status") == "supported"), None) or (services[0].get("name") if services else None)
    if not name:
        raise SystemExit("the service lists no issue type to ask about")
    return base.rstrip("/") + "/api/v1/predictions?" + urllib.parse.urlencode({"service": name})


def paced(ask: Callable[[], int], start: float, count: int, every: float, workers: int = 1,
          clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep) -> List[List[float]]:
    """Ask ``count`` times, one every ``every`` seconds from ``start``. Returns [seconds since start, status] per request.

    Requests are never sent closer together than ``every``, also after a
    slow answer or a late start: time lost is not made up by sending faster.
    """
    answers: List[List[float]] = []
    lock, position, slot = threading.Lock(), [0], [start - every]

    def work() -> None:
        while True:
            with lock:
                number = position[0]
                position[0] += 1
                if number < count:
                    slot[0] = max(slot[0] + every, clock())
                due = slot[0]
            if number >= count:
                return
            wait = due - clock()
            if wait > 0:
                sleep(wait)
            status = ask()
            with lock:
                answers.append([round(clock() - start, 2), status])
    threads = [threading.Thread(target=work, daemon=True) for _ in range(max(1, workers))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return sorted(answers)


def most_allowed_in_a_minute(answers: List[List[float]], window: float = 60.0) -> int:
    """The largest number of answered requests (status 200) in any stretch of ``window`` seconds."""
    times = [moment for moment, status in answers if status == 200]
    most, first = 0, 0
    for last, moment in enumerate(times):
        while moment - times[first] >= window:
            first += 1
        most = max(most, last - first + 1)
    return most


def summary(role: str, key: Optional[str], start: float, answers: List[List[float]], late_by: float) -> Dict[str, Any]:
    counts: Dict[str, int] = {}
    for _, status in answers:
        counts[str(int(status))] = counts.get(str(int(status)), 0) + 1
    return {"role": role, "address_key": key, "started_at": round(start, 1), "ended_at": round(start + (answers[-1][0] if answers else 0), 1),
            "began_late_by_seconds": round(max(0.0, late_by), 1), "sent": len(answers), "answers": counts,
            "refused_at_seconds": [moment for moment, status in answers if status == 429][:400],
            "most_allowed_in_a_minute": most_allowed_in_a_minute(answers)}


def run(role: str, base: str, start: float, count: int, every: float, workers: int) -> Dict[str, Any]:
    if count > MOST_IN_ALL or every < 1.0 / MOST_PER_SECOND:
        raise SystemExit(f"this check sends at most {MOST_IN_ALL} requests, and at most {MOST_PER_SECOND:.0f} a second")
    key, url = address_key(base), a_question(base)
    begin = max(start, time.time())           # a machine that was ready too late begins now, and says so
    answers = paced(lambda: fetch(url)[0], begin, count, every, workers)
    return summary(role, key, begin, answers, begin - start)


def verdict(bystander: Dict[str, Any], burst: Dict[str, Any], limit: int = 60, slack: int = 6) -> Dict[str, Any]:
    """What the two reports show. ``result`` is isolated, grouped, or inconclusive, with the reasons in words."""
    notes: List[str] = []
    overlap_from, overlap_to = burst["started_at"], burst["ended_at"]
    refused_burst = int(burst["answers"].get("429", 0))
    during = [moment for moment in bystander.get("refused_at_seconds", [])
              if overlap_from - 1 <= bystander["started_at"] + moment <= overlap_to + 61]
    refused_bystander = int(bystander["answers"].get("429", 0))
    unanswered = int(bystander["answers"].get("0", 0)) + int(burst["answers"].get("0", 0))
    inconclusive: List[str] = []
    if bystander.get("address_key") and burst.get("address_key"):
        if bystander["address_key"] == burst["address_key"]:
            inconclusive.append("both machines seem to have reached the service from the same address, so they may have been one visitor. "
                                "Two different addresses look the same in 1 case out of 256: run the check again")
    else:
        notes.append("the host did not say which address it saw, so that the two machines were different visitors is assumed, not checked")
    if not (bystander["started_at"] <= overlap_from and bystander["ended_at"] >= overlap_to):
        inconclusive.append("the bystander was not asking for the whole time of the burst")
    if refused_burst == 0:
        inconclusive.append("the burst was never refused, so no limit was reached")
    if unanswered > (bystander["sent"] + burst["sent"]) * 0.05:
        inconclusive.append(f"{unanswered} requests got no answer at all")
    facts = {"limit_a_minute": limit, "bystander_sent": bystander["sent"], "bystander_refused": refused_bystander, "bystander_refused_during_the_burst": len(during),
             "burst_sent": burst["sent"], "burst_refused": refused_burst, "burst_most_allowed_in_a_minute": burst["most_allowed_in_a_minute"]}
    if inconclusive:
        return {"result": "inconclusive", "why": inconclusive, "notes": notes, **facts}
    why: List[str] = []
    if refused_bystander:
        why.append(f"the bystander, far below the limit, was refused {refused_bystander} times, {len(during)} of them while the other visitor was over the limit")
    if burst["most_allowed_in_a_minute"] > limit + slack:
        why.append(f"one visitor got {burst['most_allowed_in_a_minute']} answers in a minute where the limit is {limit}, so its requests were counted under more than one name")
    return {"result": "grouped" if why else "isolated", "why": why or ["the bystander was never refused, and the burst was held to the limit"], "notes": notes, **facts}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    roles = parser.add_subparsers(dest="role", required=True)
    for name, count, every, workers in (("bystander", 85, 2.0, 1), ("burst", 300, 0.2, 6)):
        role = roles.add_parser(name)
        role.add_argument("--base", required=True)
        role.add_argument("--start", type=float, default=None, help="when to begin, as seconds since 1970. Default: now")
        role.add_argument("--requests", type=int, default=count)
        role.add_argument("--every", type=float, default=every, help="seconds between requests")
        role.set_defaults(workers=workers)
    judge = roles.add_parser("verdict")
    judge.add_argument("--bystander", default=None, help="file with the bystander's report. Default: the environment variable BYSTANDER")
    judge.add_argument("--burst", default=None, help="file with the burst's report. Default: the environment variable BURST")
    judge.add_argument("--limit", type=int, default=60)
    judge.add_argument("--report-only", action="store_true", help="say what was found and end well, whatever it is")
    args = parser.parse_args(argv)

    if args.role in ("bystander", "burst"):
        report = run(args.role, args.base, args.start if args.start is not None else time.time() + 1, args.requests, args.every, args.workers)
        print(json.dumps(report, separators=(",", ":")))
        say("notice", f"The {args.role}", f"{report['sent']} requests over {round(report['ended_at'] - report['started_at'])} seconds from {time.strftime('%H.%M.%S', time.gmtime(report['started_at']))} UTC. "
            f"Answers by status {json.dumps(report['answers'])}. Most answered in one minute {report['most_allowed_in_a_minute']}. Began late by {report['began_late_by_seconds']} s. "
            f"Report {json.dumps({k: v for k, v in report.items() if k != 'refused_at_seconds'}, separators=(',', ':'))}")
        return 0

    def read(given: Optional[str], variable: str) -> Dict[str, Any]:
        text = Path(given).read_text(encoding="utf-8") if given else os.environ.get(variable, "")
        if not text.strip():
            raise SystemExit(f"no report for the {variable.lower()}")
        return json.loads(text)
    found = verdict(read(args.bystander, "BYSTANDER"), read(args.burst, "BURST"), args.limit)
    print(json.dumps(found, indent=1))
    words = "; ".join(found["why"])
    if found["result"] == "isolated":
        say("notice", "Each visitor has their own limit", words)
        return 0
    if found["result"] == "grouped":
        say("warning" if args.report_only else "error", "Visitors share a limit", words)
        return 0 if args.report_only else 1
    say("warning", "The check could not tell", words)
    return 0 if args.report_only else 3


if __name__ == "__main__":
    sys.exit(main())
