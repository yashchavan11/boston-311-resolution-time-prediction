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


@pytest.mark.parametrize("bad", ["wrong_identity", "case_feature", "time", "fallback", "missing", "source"])
def test_probe_fails_closed_instead_of_reporting_invalid_latency(calls, bad):
    def altered(path):
        code, body = calls(path)
        body = deepcopy(body)
        if path == "/readyz" and bad == "fallback":
            body["answering_from_fallback"] = True
        if path == "/api/v1/options" and bad == "case_feature":
            body["features"]["lookup"] = "synthetic"
        if path.startswith("/api/v1/predictions?") and body["estimate"]:
            if bad == "wrong_identity":
                body["bundle_id"] = "different"
            if bad == "time":
                body["estimate"]["closed_within"][-1].pop("validation", None)
            if bad == "missing":
                body["answer"]["kind"] = "no_estimate"
            if bad == "source":
                body["data_origin"] = "city"
        return code, body

    with pytest.raises(ValueError):
        key = probe.contract(altered)
        probe.time_answer(altered, key, "Pothole")
