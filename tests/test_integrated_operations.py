"""Coordinated safety checks. Generated histories and in-memory transports only."""
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from b311.bundle import BundleError
from b311.ops import cli, job_checks, pipeline, probe_http, quality
from b311.ops.disclosure import safe_monitoring
from b311.ops.store import OpsStore
from b311.serving import app as web
from b311.serving.identity import FILES, source_digest
from b311.serving.predictor import check_return_scope
from tests.test_job_checks import NOW, published
from tests.test_ops_pipeline import SALT, noon_utc, snapshot_on, started, world  # noqa: F401


def test_current_operator_hold_survives_every_emergency_return(world, started):
    old = pipeline.load_active(started)
    assert any(s["name"] == "Pothole" and s["status"] == "supported" for s in old.options["services"])
    pipeline.limit_service(started, "Pothole", reason="Invented restriction", by="Fixture", now_utc=noon_utc(0))
    policy = pipeline.merged_policy(started, None)
    pipeline.daily(started, snapshot_on(world, 1), salt=SALT, now_utc=noon_utc(1), policy=policy, webhook_url="")
    current = pipeline.load_active(started)
    pointer = pipeline.active_pointer(started)
    assert current.bundle_id != old.bundle_id
    for action in (lambda: pipeline.rollback(started, noon_utc(2), "return"),
                   lambda: pipeline.activate_by_id(started, old.bundle_id, noon_utc(2), "return by name")):
        with pytest.raises(BundleError, match="restrictions"):
            action()
        assert pipeline.active_pointer(started) == pointer
    app = web.create_app(old.folder, admin_token="example", start_refresher=False, warm_in_background=False,
                         now=lambda: current.data_cutoff + pd.Timedelta(minutes=5))
    app.state.service.load_from(current.folder)
    with TestClient(app) as api:
        refused = api.post("/admin/rollback", headers={"X-Admin-Token": "example"})
        assert refused.status_code == 409 and refused.json()["error"]["code"] == "rollback_restricted"
        assert api.get("/readyz").json()["bundle_id"] == current.bundle_id
        assert api.get("/api/v1/predictions", params={"service": "Pothole"}).json()["estimate"] is None


def test_a_pending_hold_matters_even_before_the_next_refresh(world, started):
    pipeline.daily(started, snapshot_on(world, 1), salt=SALT, now_utc=noon_utc(1), webhook_url="")
    pipeline.limit_service(started, "Pothole", reason="Temporary", by="Fixture", now_utc=noon_utc(1))
    before = pipeline.active_pointer(started)
    with pytest.raises(BundleError):
        pipeline.rollback(started, noon_utc(1).tz_localize("UTC"), "return")
    assert pipeline.active_pointer(started) == before


def test_an_unverified_record_cannot_lift_even_an_operator_hold(monkeypatch):
    def unavailable():
        raise cli.holdout.HoldoutLocked("private fixture diagnostic")
    monkeypatch.setattr(cli.holdout, "release_policy", unavailable)
    monkeypatch.setattr(cli, "ops_store", lambda: pytest.fail("The store must not be opened"))
    with pytest.raises(SystemExit, match="Keep the restriction"):
        cli.cmd_restore(SimpleNamespace(service="Pothole"))


@pytest.mark.parametrize("rule", [{"longest_horizon_days": 7}, {"forecasts_released": False},
                                  {"horizon_notes": {"30": "independent check pending"}}])
def test_returns_cannot_remove_shorter_deadlines_a_pause_or_a_warning(rule):
    def bundle(policy):
        return SimpleNamespace(options={"release_policy": policy, "services": [
            {"name": "Example", "status": "supported", "horizons": [1, 3, 7, 14, 30]}]})
    with pytest.raises(BundleError):
        check_return_scope(bundle(rule), bundle({}))


def test_release_identity_is_sensitive_to_logic_and_insensitive_to_checkout_line_endings(tmp_path):
    for file in FILES:
        path = tmp_path / file
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(b"example\n")
    first = source_digest(tmp_path)
    one = tmp_path / "features.py"
    one.write_bytes(b"example\r\n")
    assert source_digest(tmp_path) == first
    one.write_bytes(b"same columns, changed definition\n")
    assert source_digest(tmp_path) != first
    one.unlink()
    with pytest.raises(ValueError):
        source_digest(tmp_path)


@pytest.mark.parametrize("change", ["suffix", "source", "example", "old_api", "bad_digest"])
def test_a_correct_friendly_name_cannot_certify_a_wrong_or_demo_release(change):
    expected, ready, model = published()
    if change == "suffix":
        model["manifest_sha256"] = ready["manifest_sha256"] = "deadbeef" + "0" * 56
    if change == "source":
        model["serving_sha256"] = ready["serving_sha256"] = "a" * 64
    if change == "example":
        model["data_origin"] = ready["data_origin"] = "example"
    if change == "old_api":
        for row in (ready, model):
            del row["resident_interface"]
    if change == "bad_digest":
        model["manifest_sha256"] = ready["manifest_sha256"] = expected["manifest_sha256"] = "a" * 64
    with pytest.raises(job_checks.Refused):
        job_checks.assess(expected, ready, model, NOW)


def test_visit_bands_are_suppressed_and_never_turn_overflow_into_a_good_percentile(tmp_path):
    data = web.Metrics()
    for _ in range(219):
        data.observe("/api/v1/predictions", 200, 6500)
    assert "latency_band" not in data.operator_summary()
    data.observe("/api/v1/predictions", 500, 5500)
    assert data.snapshot()["prediction_latency_ms_upper_bound"]["p95"] is None
    result = data.operator_summary()
    assert result["latency_band"] == "over 250 ms" and "error_band" not in result
    for _ in range(10):
        data.observe("/api/v1/predictions", 500, 5100)
    def fetch(path, headers=None):
        return published()[1] if path == "/readyz" else {**data.operator_summary(), "unexpected": "do not return"}
    probe = cli.probe("https://example.invalid", "fixture", fetch=fetch)
    assert probe["latency_band"] == "over 250 ms" and probe["error_band"] == "over 2 percent"
    assert not {"requests", "latency_counts", "api_requests", "unexpected", "prediction_requests", "error_share"} & probe.keys()
    projected = safe_monitoring({"service_probe": probe})
    assert projected["service_probe"]["latency_band"] == "over 250 ms"
    assert safe_monitoring(projected) == projected
    store = OpsStore(tmp_path / "test-ops")
    def assess(latency):
        readings = {"service_slow": {"band": latency}}
        return quality.update_alerts(store, quality.evaluate_rules(readings), "example",
                                     assessed=quality.assessable_rules(readings))
    assert assess(probe["latency_band"])["raised"]
    assert assess("unavailable")["open"]
    assert assess(None)["open"]
    assert assess("at or below 250 ms")["cleared"]


@pytest.mark.parametrize("base", ["http://city.example", "https://a:b@city.example", "https://city.example/unrelated",
                                  "https://city.example?unexpected", "https://city.example#fragment", "http://localhost"])
def test_probe_refuses_unapproved_destinations_before_a_request(base, monkeypatch):
    monkeypatch.setattr(probe_http.urllib.request, "build_opener", lambda *_: pytest.fail("unexpected transport"))
    with pytest.raises(ValueError):
        probe_http.read(base, "/admin/metrics", token="fixture")


def test_probe_has_no_redirect_path_and_rejects_duplicate_or_excess_data(monkeypatch):
    answer = Mock()
    answer.status, answer.headers = 200, {}
    captured = []
    class Opener:
        def open(self, request, timeout):
            from contextlib import nullcontext
            captured.append(request)
            return nullcontext(answer)
    def builder(handler):
        with pytest.raises(ValueError):
            handler.redirect_request()
        return Opener()
    monkeypatch.setattr(probe_http.urllib.request, "build_opener", builder)
    with pytest.raises(ValueError):
        probe_http.read("https://example.invalid", "/readyz", token="fixture")
    assert not captured
    answer.read.return_value = b'{"reachable":true}'
    assert probe_http.read("https://example.invalid", "/admin/metrics", token="fixture")[0]["reachable"]
    assert captured[0].get_header("X-admin-token") == "fixture"
    assert "X-admin-token" not in captured[0].headers
    for raw in (b'{"duplicate":0,"duplicate":1}', b"{}" + b" " * 524288, b'{"bad":1e999}', b"[]"):
        answer.read.return_value = raw
        with pytest.raises(ValueError):
            probe_http.read("https://example.invalid", "/readyz")
