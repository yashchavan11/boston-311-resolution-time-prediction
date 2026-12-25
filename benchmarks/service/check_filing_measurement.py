"""Exercise the displayed-answer measurement entirely in memory.

    python -I -B benchmarks/service/check_filing_measurement.py

One fixed invented world, one observed filing moment and one outcome vintage.
Invented outcomes are chosen to exercise the reporting paths. This cannot
establish accuracy, visit rates, activation history or suitability for release.
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile

import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from b311.ops.filing_measurement import COLUMNS, POLICY_ID, measure_filing
from b311.serving.filing import load_display_checks, resident_projection
from benchmarks.service.invented_release import OBSERVED, build_example


def require(condition):
    if not condition:
        raise ValueError("The invented filing rehearsal did not meet its checks")


def decisions(app):
    """Use the actual API and require the same wording from the shared projection."""
    predictor = app.state.service.predictor
    policy = load_display_checks()
    with TestClient(app) as client:
        ready = client.get("/readyz").json()
        require(ready["bundle_id"] == app.state.expected_publication and ready["data_origin"] == "example")
        require(not any(ready[key] for key in ("answering_from_fallback", "refresh_failed", "rolled_back")))
        catalog = client.get("/api/v1/options").json()
        require(catalog["synthetic"] is False and catalog["data_origin"] == "example"
                and catalog["features"]["lookup"] == catalog["features"]["open_requests"] == "off")
        for name in ("Pothole", "Needle Pickup", "Missed Waste Pick-up", "Illegal Graffiti",
                     "Example with no display evidence"):
            def one(place=None):
                params = {"service": name}
                if place:
                    params["neighborhood"] = place
                reply = client.get("/api/v1/predictions", params=params)
                require(reply.status_code == 200)
                body = reply.json()
                require(body["data_origin"] == "example" and body["bundle_id"] == ready["bundle_id"])
                raw = predictor.predict(name, place, OBSERVED, for_display=True)
                same = resident_projection(predictor, raw, OBSERVED, policy)
                require(same["answer"] == body["answer"] and same["status"] == body["status"])
                return body

            default = one()
            headline = default["answer"]["headline"]
            offered = default["refine"]["neighborhood"]["offered"]
            alternatives = [one(area) for area in catalog["neighborhoods"]]
            changes = any(response["answer"]["headline"] != headline for response in alternatives)
            require(offered == (default["estimate"] is not None and changes))
            kind = default["answer"]["kind"]
            if name in {"Illegal Graffiti", "Example with no display evidence"}:
                require(kind == "no_estimate" and default["estimate"] is None and not offered)
            yield predictor.services[name]["status"] == "supported", default["answer"]


def cohort(app):
    """Keep unanswered opportunities in the denominator and silence missing labels."""
    opened = OBSERVED.tz_localize("America/New_York").tz_convert("UTC")
    cutoff = opened + pd.Timedelta(days=8)
    # Independently fixed, invented follow-up. No forecast informs a label.
    outcomes = [("closed", 0.02), ("closed", .5), ("closed", 1.), ("closed", 2.),
                ("closed", 3.), ("closed", 6.), ("closed", 7.), ("open", None),
                ("handoff", None), ("unknown", None)]
    rows = []
    for supported, answer in decisions(app):
        shown, stated = answer.get("shown") or {}, answer.get("stated") or {}
        mode = "duration" if shown else "frequency" if stated else "no_number"
        for index in range(600):
            event, days = outcomes[index % len(outcomes)]
            row = dict.fromkeys(COLUMNS)
            row.update(match_key=f"invented-{len(rows)}", opened_at=opened, outcome_as_of=cutoff, policy_id=POLICY_ID,
                       initially_supported=supported, mode=mode, duration_unit=shown.get("unit"), duration_count=shown.get("count"),
                       words=stated.get("text"), within_days=stated.get("within_days"), outcome=event, closed_days=days)
            if event != "unknown":
                for h in (1, 3, 7):
                    row[f"y{h}"] = int(days is not None and days <= h)
            rows.append(row)
    # Some opportunities never reach the API. A verified absence of a
    # number is different from a missing observation of the decision.
    for index in range(120):
        row = dict.fromkeys(COLUMNS)
        row.update(match_key=f"invented-{len(rows)}", opened_at=opened, outcome_as_of=cutoff, policy_id=POLICY_ID,
                   initially_supported=index < 60, mode="unknown", outcome="unknown")
        rows.append(row)
    return pd.DataFrame.from_records(rows, columns=COLUMNS), cutoff


def rehearse():
    with tempfile.TemporaryDirectory(prefix="invented-measure-") as directory:
        frame, cutoff = cohort(build_example(directory))
        require(set(frame["mode"]) == {"duration", "frequency", "no_number", "unknown"})
        score = measure_filing(frame, policy_id=POLICY_ID, outcome_as_of=cutoff, invented=True)
        require(score["scope"] == "invented_only" and score["coverage_all"] != "withheld")
        require(set(measure_filing(frame, policy_id=POLICY_ID, outcome_as_of=cutoff).values()) == {"withheld"})
        return {"mode": "invented only", "same_release_and_words": True, "optional_area_rule_checked": True,
                "retained_abstentions_and_unknowns": True, "real_measurements": False, "exercise": score}


def main(args=None):
    if list(sys.argv[1:] if args is None else args):
        print("This rehearsal accepts no external inputs.")
        return 2
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            result = rehearse()
    except (Exception, SystemExit):
        print("No result. The invented rehearsal failed a check.")
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
