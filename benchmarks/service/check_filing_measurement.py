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

from b311.config import HEADLINE_HORIZONS
from b311.ops.filing_measurement import COLUMNS, POLICY_ID, measure_filing
from b311.release import SUPPORTED, service_options
from b311.serving.filing import load_display_checks, resident_projection
from b311.serving.identity import data_origin
from benchmarks.service.invented_release import OBSERVED, build_example

SERVICES = ("Pothole", "Needle Pickup", "Missed Waste Pick-up", "Illegal Graffiti",
            "Example with no display evidence")


def require(condition):
    if not condition:
        raise ValueError("The invented filing rehearsal did not meet its checks")


def coverage_expectations(predictor, checks):
    """Derive initial support before the release policy and display checks.

    For a fresh, complete forecast the checked week is always a fallback.
    This predicts the presence of a number, never its type or its value.
    """
    bundle = predictor.bundle
    require(data_origin(bundle) == "example" and bundle.state.latest_valid_cutoff() == bundle.data_cutoff)
    before = service_options(bundle.state, bundle.data_cutoff)
    release = bundle.options["release_policy"]
    listed = set(checks["typical_duration"]) | set(checks["share_sentence"])
    require(HEADLINE_HORIZONS == (1, 3, 7) and release["forecasts_released"] is True)
    result = {}
    for entry in before:
        name = entry["name"]
        initial = entry["status"] == SUPPORTED
        permitted = initial and name not in release["limited_services"]
        active = predictor.services[name]
        require((active["status"] == SUPPORTED) == permitted)
        if permitted:
            require(set(HEADLINE_HORIZONS) <= set(active["horizons"])
                    and not any(release["horizon_notes"].get(str(h)) for h in HEADLINE_HORIZONS))
        result[name] = (initial, permitted and name in listed)
    require(set(result) == set(predictor.services))
    return result


def decisions(app):
    """Use the actual API and require the same wording from the shared projection."""
    predictor = app.state.service.predictor
    policy = load_display_checks()
    expected = coverage_expectations(predictor, policy)
    with TestClient(app) as client:
        ready = client.get("/readyz").json()
        require(ready["bundle_id"] == app.state.expected_publication and ready["data_origin"] == "example")
        require(not any(ready[key] for key in ("answering_from_fallback", "refresh_failed", "rolled_back")))
        catalog = client.get("/api/v1/options").json()
        require(catalog["synthetic"] is False and catalog["data_origin"] == "example"
                and catalog["features"]["lookup"] == catalog["features"]["open_requests"] == "off")
        public_status = {s["name"]: s["status"] for s in catalog["services"]}
        for name in SERVICES:
            initially_supported, should_answer = expected[name]
            require((public_status[name] == SUPPORTED) == should_answer)

            def one(place=None):
                params = {"service": name}
                if place:
                    params["neighborhood"] = place
                reply = client.get("/api/v1/predictions", params=params)
                require(reply.status_code == 200)
                body = reply.json()
                require(body["data_origin"] == "example" and body["bundle_id"] == ready["bundle_id"])
                require(not body["source"]["is_stale"] and not body["source"]["is_expired"])
                raw = predictor.predict(name, place, OBSERVED, for_display=True)
                same = resident_projection(predictor, raw, OBSERVED, policy)
                require(same["answer"] == body["answer"] and same["estimate"] == body["estimate"]
                        and same["status"] == body["status"] == public_status[name])
                answer = body["answer"]
                require((body["estimate"] is not None) == should_answer
                        and (answer["kind"] == "new_request") == should_answer
                        and sum(answer[k] is not None for k in ("shown", "stated")) == int(should_answer))
                return body

            default = one()
            headline = default["answer"]["headline"]
            offered = default["refine"]["neighborhood"]["offered"]
            alternatives = [one(area) for area in catalog["neighborhoods"]]
            changes = any(response["answer"]["headline"] != headline for response in alternatives)
            require(offered == (should_answer and changes))
            kind = default["answer"]["kind"]
            if name in {"Illegal Graffiti", "Example with no display evidence"}:
                # Both start supported. One loses permission, the other has
                # no approved wording despite retaining model support.
                require(initially_supported and kind == "no_estimate" and not offered)
                require((predictor.services[name]["status"] == SUPPORTED) == (name != "Illegal Graffiti"))
            yield initially_supported, default["answer"]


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
        require(score["scope"] == "invented_only" and score["coverage_all"] != "withheld"
                and score["coverage_initial"] != "withheld")
        require(set(measure_filing(frame, policy_id=POLICY_ID, outcome_as_of=cutoff).values()) == {"withheld"})
        return {"mode": "invented only", "same_release_and_words": True, "optional_area_rule_checked": True,
                "retained_abstentions_and_unknowns": True, "fresh_numeric_coverage_checked": True,
                "real_measurements": False, "exercise": score}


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
