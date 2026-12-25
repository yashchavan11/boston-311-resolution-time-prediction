"""The same response checks as the local container probe. All requests stay in memory."""
from copy import deepcopy
from fastapi.testclient import TestClient
import pytest

from benchmarks.service import check_public_contract as probe
from benchmarks.service.invented_release import build_example


@pytest.fixture(scope="module")
def calls(tmp_path_factory):
    app = build_example(tmp_path_factory.mktemp("signed_fixture"))
    with TestClient(app) as api:
        def fetch(path):
            response = api.get(path)
            return response.status_code, response.json()
        yield fetch


def test_probe_needs_the_release_floor_and_an_actual_forecast(calls):
    observed = probe.contract(calls)
    for service in ("Missed Waste Pick-up", "Street Light Outage", "Pothole", "Needle Pickup"):
        assert probe.time_answer(calls, observed, service) > 0


@pytest.mark.parametrize("bad", ["wrong_identity", "case_feature", "label", "fallback", "missing", "source",
                                 "stale", "expired", "future", "missing_cutoff", "clock", "changed_model",
                                 "stale_ready", "missing_source", "missing_day", "other_label", "early_label",
                                 "invalid_rate", "future_option", "changed_age", "heartbeat", "stale_hold",
                                 "invented_cutoff", "extra_points", "missing_freshness_flag", "status"])
def test_probe_fails_closed_instead_of_reporting_invalid_latency(calls, bad):
    def altered(path):
        code, body = calls(path)
        body = deepcopy(body)
        if path == "/readyz" and bad == "fallback":
            body["answering_from_fallback"] = True
        if path == "/readyz" and bad == "stale_ready":
            body["data_age_hours"] = 50
        if path == "/api/v1/options" and bad == "case_feature":
            body["features"]["lookup"] = "synthetic"
        if path == "/api/v1/options" and bad == "future_option":
            body["data_cutoff_boston_time"] = "2027-06-03T09:00:00"
        if path == "/api/v1/freshness" and bad == "heartbeat":
            body["fresh"] = False
        if path.startswith("/api/v1/predictions?") and not body["estimate"] and bad == "stale_hold":
            body["source"]["is_stale"] = True
        if path.startswith("/api/v1/predictions?") and body["estimate"]:
            curve = body["estimate"]["closed_within"]
            if bad == "wrong_identity":
                body["bundle_id"] = "different"
            if bad == "changed_model":
                body["model_version"] = "local-backup"
            if bad == "label":
                curve[-1].pop("validation", None)
            if bad == "other_label":
                curve[-1]["validation"] = "approved"
            if bad == "early_label":
                curve[0]["validation"] = probe.PENDING
            if bad == "missing_day":
                curve[:] = curve[-1:]
            if bad == "extra_points":
                curve.insert(0, deepcopy(curve[0]))
            if bad == "invalid_rate":
                curve[0]["probability"] = False
            if bad in {"stale", "future", "expired"}:
                body["source"]["is_" + bad] = True
            if bad == "missing_freshness_flag":
                body["source"].pop("is_stale")
            if bad == "changed_age":
                body["data_age_hours"] = -1
            if bad == "missing_source":
                body.pop("source")
            if bad == "missing_cutoff":
                body["source"].pop("updated_boston_time")
            if bad == "invented_cutoff":
                body["data_cutoff_boston_time"] = body["source"]["updated_boston_time"] = "2026-10-20T15:00:00"
            if bad == "clock":
                body["answered_at_boston_time"] = "2026-10-21T15:00:00"
            if bad == "status":
                body["status"] = "unavailable"
            if bad == "missing":
                body["answer"]["kind"] = "no_estimate"
            if bad == "source":
                body["data_origin"] = "city"
        return code, body

    with pytest.raises(ValueError):
        key = probe.contract(altered)
        probe.time_answer(altered, key, "Pothole")
