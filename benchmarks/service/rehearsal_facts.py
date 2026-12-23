"""What a resident and the operator would see on the rehearsed service, checked and written down.

    python benchmarks/service/rehearsal_facts.py --base http://127.0.0.1:7860 --check check.json --memory memory.txt

``check.json`` is what check_service.py printed. ``memory.txt`` is one line
of ``docker stats`` (for example "102MiB / 512MiB"). Every check raises if
it does not hold. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="http://127.0.0.1:7860")
    parser.add_argument("--check", default="check.json")
    parser.add_argument("--memory", default=None, help="one line of docker stats. Left out when the service runs on a host whose memory cannot be read from here")
    parser.add_argument("--memory-limit-mb", type=float, default=400.0)
    parser.add_argument("--title", default="What the service shows", help="title of the notice this prints")
    parser.add_argument("--private-summary", action="store_true", help="the operator page must show a summary read from private storage")
    parser.add_argument("--accuracy-section", action="store_true", help="the methodology page must have its accuracy section, from the final evaluation")
    args = parser.parse_args(argv)
    token = os.environ.get("B311_ADMIN_TOKEN", "")

    def get(path, admin=False, origin=None):
        headers = {"X-Admin-Token": token} if admin else {}
        if origin:
            headers["Origin"] = origin
        with urllib.request.urlopen(urllib.request.Request(args.base + path, headers=headers), timeout=30) as response:
            return json.loads(response.read().decode("utf-8")), dict(response.headers)

    options, _ = get("/api/v1/options")
    by_status = {}
    for service in options["services"]:
        by_status.setdefault(service["status"], []).append(service["name"])
    held = [s["name"] for s in options["services"] if s.get("held_back_by_policy")]
    example = next(s["name"] for s in options["services"] if s["status"] == "supported" and 30 in s["horizons"])
    answer, answer_headers = get("/api/v1/predictions?service=" + urllib.parse.quote(example) + "&neighborhood=" + urllib.parse.quote(options["neighborhoods"][0]),
                                 origin="https://a-front-end-hosted-elsewhere.example")
    graffiti, _ = get("/api/v1/predictions?service=" + urllib.parse.quote("Illegal Graffiti"))
    model, _ = get("/api/v1/model")
    fresh, _ = get("/api/v1/freshness")
    board, board_headers = get("/admin/dashboard", admin=True, origin="https://a-front-end-hosted-elsewhere.example")
    waited = 0
    while args.private_summary and board.get("monitoring_error") and waited < 80:
        # The service reads the summary from private storage and tries again half a minute after a failure. The storage's own
        # listing can be a few seconds behind the upload, so one failed read right after it is not a finding.
        time.sleep(20); waited += 20
        board, board_headers = get("/admin/dashboard", admin=True, origin="https://a-front-end-hosted-elsewhere.example")
    try:
        get("/admin/dashboard")
        raise AssertionError("the operator page answered without the operator's token")
    except urllib.error.HTTPError as refused:
        assert refused.code in (401, 403)
    check = json.load(open(args.check, encoding="utf-8"))
    megabytes = None
    if args.memory:
        used, unit = re.match(r"([\d.]+)\s*([KMG]i?B)", open(args.memory, encoding="utf-8").read().strip()).groups()
        megabytes = float(used) * {"KiB": 1 / 1024, "MiB": 1.0, "GiB": 1024.0, "KB": 1 / 1000, "MB": 1.0, "GB": 1000.0}[unit]
    floor = model.get("enforced_floor") or {}
    labelled = [p for p in answer["estimate"]["closed_within"] if p.get("validation")]
    facts = {
        "issue types": {k: len(v) for k, v in sorted(by_status.items())},
        "held back by the release policy": held,
        "Illegal Graffiti": {"status": graffiti["status"], "forecast shown": graffiti["estimate"] is not None, "counts shown": bool(graffiti["what_happened_so_far"])},
        "example": {"issue type": example, "neighborhood": options["neighborhoods"][0], "chances": [p["probability"] for p in answer["estimate"]["closed_within"]]},
        "horizons carrying the development-data label": [p["days"] for p in labelled],
        "model": {"recipe": model["recipe"], "version": model["model_version"], "data cutoff": model["data_cutoff_boston_time"],
                  "accuracy section": (model.get("evaluation") or {}).get("summary", "")[:160]},
        "floor enforced by the service": {"recipe": floor.get("released_recipe"), "limited": floor.get("limited_services"), "labelled": floor.get("labelled_horizons")},
        "freshness": fresh,
        "a page hosted elsewhere may read the public API": answer_headers.get("access-control-allow-origin"),
        "a page hosted elsewhere may read the operator's data": board_headers.get("access-control-allow-origin"),
        "operator page has the monitoring summary": board.get("monitoring") is not None, "monitoring read error": board.get("monitoring_error"),
        "open alerts": [a["id"] for a in ((board.get("monitoring") or {}).get("alerts") or {}).get("open", [])],
        "ready after seconds": check["ready_after_seconds"], "p95 ms": (check.get("timing") or {}).get("ms", {}).get("p95"), "memory MB": None if megabytes is None else round(megabytes),
        "forwarded addresses seen by the service": {k: v for k, v in ((board.get("service") or {}).get("counters") or {}).items() if k.startswith("forwarded_addresses_")},
        "data age hours": check["ready"]["data_age_hours"],
    }
    print(json.dumps(facts, indent=1))
    assert graffiti["estimate"] is None and graffiti["status"] != "supported", "Illegal Graffiti must not show a forecast"
    assert "Illegal Graffiti" in held and floor.get("limited_services") == ["Illegal Graffiti"], "the hold must come from the release policy and the service's own floor"
    assert [p["days"] for p in labelled] == [30] and "20 January 2027" in labelled[0]["validation"], "the 30-day figure, and only it, must carry the development-data label"
    assert model["recipe"] == "blend_slot_curve_joint_gbm" == floor.get("released_recipe")
    assert fresh["fresh"] is True and fresh["limit_hours"] == 36.0
    assert facts["a page hosted elsewhere may read the public API"] == "*" and facts["a page hosted elsewhere may read the operator's data"] is None
    assert megabytes is None or megabytes <= args.memory_limit_mb, f"{megabytes:.0f} MB in use, over the limit of {args.memory_limit_mb:.0f} MB"
    if args.accuracy_section:
        assert str((model.get("evaluation") or {}).get("summary", "")).startswith("Accuracy was measured once"), "the methodology page has no accuracy section"
    if args.private_summary:
        assert board.get("monitoring") is not None and board.get("monitoring_error") is None, "the operator page must show the summary read from private storage"
    line = (f"ready after {facts['ready after seconds']} s, 95 in 100 answers within {facts['p95 ms']} ms, memory {facts['memory MB']} MB; "
            f"issue types {facts['issue types']}; held back {held}; data {fresh['data_age_hours']} hours old; open alerts {facts['open alerts']}; "
            f"operator page has the summary from private storage: {facts['operator page has the monitoring summary']}; "
            f"addresses reported by the proxies in front: {facts['forwarded addresses seen by the service']}")
    import _annotate
    _annotate.note(args.title, line)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as handle:
            handle.write(f"### {args.title}\n\n```json\n" + json.dumps(facts, indent=1) + "\n```\n")
    return 0


if __name__ == "__main__":
    import _annotate
    _annotate.run("What the service shows", main)
