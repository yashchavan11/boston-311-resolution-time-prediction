"""Tests for the bundle, the predictor and the web API."""

import json
import logging
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from b311.bundle import BundleError, load_bundle
from b311.features import build_features, build_state, daily_cutoffs
from b311.recipes import RECIPES, check_curves, fit_counting
from b311.release import build_bundle, data_cutoff
from b311.serving.app import RateLimiter, client_of, create_app
from b311.serving.predictor import Predictor, UnknownOption, release_check
from b311.asof import as_of
from b311.target import outcome_frame
from b311.training import counting_inputs
from tests.test_adapters import new_row
from tests.test_target_and_features import cases_from, history_rows, stamp

T = pd.Timestamp
CUTOFF = T("2026-11-20 08:30")
NOW = T("2026-11-20 13:00")
TOKEN = "test-admin-token"


def more_rows():
    rows = []
    for d in range(140):                                   # quick service: every case closes after three hours
        for i in range(6):
            opened = T("2026-08-01 09:30:00") + pd.Timedelta(days=d, hours=i)
            rows.append(new_row(f"BCS-{80000 + d * 6 + i:08d}", stamp(opened), stamp(opened + pd.Timedelta(hours=3)),
                                service_name="Needle Pickup", case_topic="Needle Pickup", neighborhood="Roxbury"))
    for d in range(12):                                    # busy but only twelve days old: counts, no forecast
        for i in range(20):
            opened = T("2026-11-08 08:00:00") + pd.Timedelta(days=d, minutes=30 * i)
            rows.append(new_row(f"BCS-{90000 + d * 20 + i:08d}", stamp(opened), stamp(opened + pd.Timedelta(days=1)) if i % 2 else "",
                                service_name="Rat Activity", case_topic="Rat Activity", neighborhood="Roxbury"))
    for i in range(5):                                     # hardly any cases: no number at all
        rows.append(new_row(f"BCS-{99000 + i:08d}", stamp(T("2026-11-10 10:00:00") + pd.Timedelta(days=i)), service_name="Lost Pet", case_topic="Lost Pet"))
    return rows


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return cases_from(tmp_path_factory.mktemp("serving-world"), history_rows(days=140) + more_rows())


@pytest.fixture(scope="module")
def bundle_dir(world, tmp_path_factory):
    folder = tmp_path_factory.mktemp("bundles") / "current"
    build_bundle(world, folder, model_version="slots-test", recipe="curve_daily_time_slot", as_of_time=CUTOFF,
                 evaluation={"summary": "test evaluation"}, provenance={"snapshot_id": "test"})
    return folder


@pytest.fixture
def client(bundle_dir):
    app = create_app(bundle_dir, admin_token=TOKEN, rate_limit_per_minute=1000, now=lambda: NOW)
    return TestClient(app)


# ---------------------------------------------------------------------------
# Bundle
# ---------------------------------------------------------------------------

class TestBundle:
    def test_statuses_follow_the_support_rule(self, bundle_dir):
        services = {s["name"]: s for s in load_bundle(bundle_dir).options["services"]}
        assert services["Pothole"]["status"] == "supported" and services["Needle Pickup"]["status"] == "supported"
        assert services["Rat Activity"]["status"] == "limited" and "too new" in services["Rat Activity"]["reason"]
        assert services["Lost Pet"]["status"] == "unsupported"
        assert services["Pothole"]["horizons"] == [1, 3, 7, 14, 30]
        seen = services["Rat Activity"]["what_happened_so_far"]
        assert seen and all(0 <= s["closed"] <= s["of"] and s["of"] >= 30 for s in seen) and services["Pothole"]["what_happened_so_far"] == []

    def test_only_text_files_and_every_one_is_hashed(self, bundle_dir):
        names = sorted(p.name for p in bundle_dir.iterdir())
        assert names == ["curves.json", "evaluation.json", "evidence.json", "manifest.json", "options.json", "state.json"]
        manifest = json.loads((bundle_dir / "manifest.json").read_text())
        assert sorted(manifest["files"]) == [n for n in names if n != "manifest.json"] and manifest["recipe"] == "curve_daily_time_slot"
        assert not list(bundle_dir.glob("*.pkl")) and not list(bundle_dir.glob("*.joblib"))

    def test_data_cutoff_is_just_after_the_newest_event(self, world):
        seen = as_of(world, T("2026-11-20 08:30"))
        newest = max(seen["opened_at"].max(), seen["closed_at"].max())
        cutoff = data_cutoff(seen)
        assert newest < cutoff <= newest + pd.Timedelta(minutes=1) and cutoff.second == 0
        assert data_cutoff(seen, not_after=newest - pd.Timedelta(days=2)) < newest, "a retrieval time caps a mistyped future date"

    @pytest.mark.parametrize("damage", ["missing_file", "changed_file", "bad_manifest", "wrong_format", "wrong_pin", "bad_curve", "wrong_inputs", "path_escape"])
    def test_damaged_bundles_are_refused(self, bundle_dir, tmp_path, damage):
        copy = tmp_path / "copy"
        shutil.copytree(bundle_dir, copy)
        pin = None
        manifest = json.loads((copy / "manifest.json").read_text())
        if damage == "missing_file":
            (copy / "state.json").unlink()
        elif damage == "changed_file":
            (copy / "options.json").write_text((copy / "options.json").read_text().replace("supported", "unsupported", 1))
        elif damage == "bad_manifest":
            (copy / "manifest.json").write_text("{not json")
        elif damage == "wrong_format":
            manifest["bundle_format"] = 1; (copy / "manifest.json").write_text(json.dumps(manifest))
        elif damage == "wrong_pin":
            pin = "0" * 64
        elif damage == "wrong_inputs":
            manifest["feature_columns"] = manifest["feature_columns"][:-1]; (copy / "manifest.json").write_text(json.dumps(manifest))
        elif damage == "path_escape":
            manifest["files"]["../evil.json"] = {"sha256": "0" * 64, "bytes": 1}; (copy / "manifest.json").write_text(json.dumps(manifest))
        elif damage == "bad_curve":
            from b311.bundle import sha256_file
            curves = json.loads((copy / "curves.json").read_text())
            curves["services"]["Pothole"]["closed"][0] = 1.7                 # not a probability, with the hash made to match
            (copy / "curves.json").write_text(json.dumps(curves))
            manifest["files"]["curves.json"]["sha256"] = sha256_file(copy / "curves.json"); (copy / "manifest.json").write_text(json.dumps(manifest))
        with pytest.raises(BundleError):
            Predictor(load_bundle(copy, pin))

    def test_pinned_hash_accepts_the_right_bundle(self, bundle_dir):
        loaded = load_bundle(bundle_dir)
        assert load_bundle(bundle_dir, loaded.manifest_sha256).bundle_id == loaded.bundle_id
        assert loaded.bundle_id.startswith("slots-test+20261120T0830+")


# ---------------------------------------------------------------------------
# Predictor
# ---------------------------------------------------------------------------

class TestPredictor:
    @pytest.fixture(scope="class")
    def predictor(self, bundle_dir):
        return Predictor(load_bundle(bundle_dir))

    def test_supported_answer(self, predictor):
        r = predictor.predict("Needle Pickup", "Roxbury", NOW)
        assert r["status"] == "supported" and r["model_version"] == "slots-test" and r["data_cutoff_boston_time"] == "2026-11-20T08:30:00"
        p = [e["probability"] for e in r["estimate"]["closed_within"]]
        assert p == sorted(p) and p[0] > 0.95 and [e["days"] for e in r["estimate"]["closed_within"]] == [1, 3, 7, 14, 30]
        assert r["estimate"]["typical_days"] < 0.3 and r["data_age_hours"] == 4.5 and not r["data_is_stale"]
        assert r["official_311_url"].startswith("https://www.boston.gov/")

    def test_slow_service_shows_no_typical_time_when_fewer_than_half_close(self, predictor):
        r = predictor.predict("Pothole", None, NOW)
        probabilities = {e["days"]: e["probability"] for e in r["estimate"]["closed_within"]}
        assert probabilities[1] < 0.05 and 0.4 < probabilities[3] < 0.6 and 0.6 < probabilities[30] < 0.75
        assert any("without a selected neighborhood" in n for n in r["notes"]) and r["estimate"]["range_days"]["high"] is None

    def test_limited_and_unsupported_get_no_forecast(self, predictor):
        limited = predictor.predict("Rat Activity", "Roxbury", NOW)
        assert limited["status"] == "limited" and limited["estimate"] is None and limited["what_happened_so_far"]
        assert "not a forecast" in limited["notes"][0]
        nothing = predictor.predict("Lost Pet", None, NOW)
        assert nothing["status"] == "unsupported" and nothing["estimate"] is None and nothing["what_happened_so_far"] is None and nothing["notes"]

    def test_unknown_inputs(self, predictor):
        with pytest.raises(UnknownOption) as info:
            predictor.predict("Dragons", None, NOW)
        assert info.value.field == "service"
        with pytest.raises(UnknownOption) as info:
            predictor.predict("Pothole", "Atlantis", NOW)
        assert info.value.field == "neighborhood"

    def test_old_data_is_flagged_and_then_withheld(self, predictor):
        fresh = predictor.predict("Pothole", None, CUTOFF + pd.Timedelta(hours=47))
        stale = predictor.predict("Pothole", None, CUTOFF + pd.Timedelta(hours=49))
        gone = predictor.predict("Pothole", None, CUTOFF + pd.Timedelta(hours=97))
        assert not fresh["data_is_stale"] and stale["data_is_stale"] and stale["estimate"] is not None
        assert gone["status"] == "unavailable" and gone["estimate"] is None

    def test_table_and_single_request_agree(self, predictor):
        times = [NOW, NOW + pd.Timedelta(hours=9), NOW + pd.Timedelta(days=1, hours=2)]
        requests = pd.DataFrame({"service": ["Pothole", "Needle Pickup", "Pothole"], "neighborhood": ["Dorchester", None, None], "opened_at": times})
        table = predictor.forecast(requests)
        for i, row in requests.iterrows():
            single = predictor.predict(row["service"], None if pd.isna(row["neighborhood"]) else row["neighborhood"], row["opened_at"])
            for e in single["estimate"]["closed_within"]:
                assert e["probability"] == round(float(table.loc[i, f"closed_within_{e['days']}d"]), 3)

    def test_service_matches_the_offline_model_fitted_the_training_way(self, predictor, world):
        # Offline: the counting model fitted on the as-of table, as the experiments do it.
        view = as_of(world, CUTOFF).reset_index(drop=True)
        model = fit_counting("time_slot", counting_inputs(view), outcome_frame(view, CUTOFF).reset_index(drop=True))
        state = build_state(view, daily_cutoffs(view["opened_at"].min(), CUTOFF), valid_until=CUTOFF)
        requests = pd.DataFrame({"service": ["Pothole", "Needle Pickup"], "neighborhood": ["Dorchester", "Roxbury"], "opened_at": [NOW, NOW]})
        offline = model.predict_cif(build_features(requests, state))                      # replay path: noon rule picks the 08:30 cutoff
        check_curves(offline)
        online = predictor.forecast(requests)
        from b311.target import horizon_columns
        np.testing.assert_allclose(online[[f"closed_within_{h}d" for h in (1, 3, 7, 14, 30)]].to_numpy(), horizon_columns(offline).to_numpy(), rtol=0, atol=1e-12)

    def test_time_of_filing_matters_for_this_recipe(self, predictor):
        weekday = predictor.predict("Pothole", None, T("2026-11-20 10:00"))["estimate"]["closed_within"]
        weekend = predictor.predict("Pothole", None, T("2026-11-21 10:00"))["estimate"]["closed_within"]
        assert weekday != weekend

    def test_release_check(self, predictor):
        assert release_check(predictor) == {"services_checked": 2}


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

class TestApi:
    def test_health_and_readiness(self, client):
        assert client.get("/healthz").json() == {"status": "alive"}
        ready = client.get("/readyz")
        assert ready.status_code == 200 and ready.json()["status"] == "ready" and ready.json()["model_version"] == "slots-test"
        assert ready.json()["data_age_hours"] == 4.5 and not ready.json()["data_is_stale"]

    def test_options(self, client):
        body = client.get("/api/v1/options").json()
        assert {s["name"] for s in body["services"]} == {"Pothole", "Needle Pickup", "Rat Activity", "Lost Pet"}
        assert body["neighborhoods"] == ["Dorchester", "Roxbury"] and body["horizons_days"] == [1, 3, 7, 14, 30]
        assert body["model_version"] == "slots-test" and body["support_rule"]["cases_for_a_forecast"] == 100

    def test_prediction(self, client):
        response = client.get("/api/v1/predictions", params={"service": "Needle Pickup", "neighborhood": "Roxbury"})
        body = response.json()
        assert response.status_code == 200 and body["status"] == "supported"
        assert body["answered_at_boston_time"] == "2026-11-20T13:00:00" and body["request"]["asked_at_boston_time"] == "2026-11-20T13:00:00"
        assert body["model_version"] == "slots-test" and body["data_cutoff_boston_time"] == "2026-11-20T08:30:00" and body["bundle_id"]
        assert "not affiliated" in body["disclaimer"] and "not a promise" in body["disclaimer"]
        assert response.headers["cache-control"] == "no-store"

    def test_api_preserves_the_forecast_and_withholds_group_statistics(self, client, bundle_dir):
        direct = Predictor(load_bundle(bundle_dir)).predict("Pothole", "Dorchester", NOW)
        via_api = client.get("/api/v1/predictions", params={"service": "Pothole", "neighborhood": "Dorchester"}).json()
        assert via_api["estimate"]["closed_within"] == direct["estimate"]["closed_within"]
        assert via_api["estimate"]["typical_days"] is None, "A frequency-only service cannot show an unchecked duration"
        assert via_api["answer"]["stated"] is not None and via_api["answer"]["shown"] is None
        assert via_api["estimate"]["range_days"] == {"low": None, "high": None}
        assert via_api["closure_kinds"] is None and via_api["evidence"] is None
        assert direct["evidence"], "this older bundle must actually contain evidence"

    @pytest.mark.parametrize("params,code,field", [
        ({}, "missing_service", "service"),
        ({"service": "Dragons"}, "unknown_service", "service"),
        ({"service": "Pothole", "neighborhood": "Atlantis"}, "unknown_neighborhood", "neighborhood"),
        ({"service": "x" * 121}, "input_too_long", None),
        ({"service": "Pothole", "at": "yesterday-ish"}, "invalid_time", "at"),
        ({"service": "Pothole", "at": "2026-11-20T13:00:00+00:00"}, "invalid_time", "at"),
        ({"service": "Pothole", "at": "2026-12-25T13:00:00"}, "invalid_time", "at"),
    ])
    def test_invalid_input_gets_a_documented_error(self, client, params, code, field):
        response = client.get("/api/v1/predictions", params=params)
        assert response.status_code == 422
        error = response.json()["error"]
        assert error["code"] == code and error["message"] and error.get("field") == field
        assert "Dragons" not in response.text and "Atlantis" not in response.text, "what was typed is not echoed back"

    def test_limited_and_unsupported_answers_are_not_errors(self, client):
        limited = client.get("/api/v1/predictions", params={"service": "Rat Activity"})
        nothing = client.get("/api/v1/predictions", params={"service": "Lost Pet"})
        assert limited.status_code == nothing.status_code == 200
        assert limited.json()["status"] == "limited" and limited.json()["estimate"] is None and limited.json()["what_happened_so_far"] is None
        assert nothing.json()["status"] == "unsupported" and nothing.json()["official_311_url"]

    def test_rate_limit(self, bundle_dir):
        client = TestClient(create_app(bundle_dir, admin_token=TOKEN, rate_limit_per_minute=3, now=lambda: NOW))
        codes = [client.get("/api/v1/predictions", params={"service": "Pothole"}).status_code for _ in range(5)]
        assert codes == [200, 200, 200, 429, 429]
        blocked = client.get("/api/v1/predictions", params={"service": "Pothole"})
        assert blocked.json()["error"]["code"] == "rate_limited" and int(blocked.headers["retry-after"]) >= 1
        assert client.get("/api/v1/options").status_code == 200, "reading the list of options is not limited"

    def test_rate_limiter_window_and_hashed_keys(self):
        clock = {"t": 0.0}
        limiter = RateLimiter(2, window_seconds=60, clock=lambda: clock["t"])
        assert limiter.allow("1.2.3.4") is None and limiter.allow("1.2.3.4") is None
        assert limiter.allow("1.2.3.4") == pytest.approx(60.0) and limiter.allow("5.6.7.8") is None
        clock["t"] = 61.0
        assert limiter.allow("1.2.3.4") is None
        assert all("1.2.3.4" not in key for key in limiter.hits), "addresses are kept only as salted hashes"

    def test_forwarded_address_is_trusted_only_when_configured(self):
        class Fake:
            def __init__(self, forwarded):
                self.headers = {"x-forwarded-for": forwarded} if forwarded else {}
                self.client = type("C", (), {"host": "10.0.0.9"})()
        assert client_of(Fake("6.6.6.6, 7.7.7.7"), 0) == "10.0.0.9", "a header anyone can write is ignored by default"
        assert client_of(Fake("6.6.6.6, 7.7.7.7"), 1) == "7.7.7.7", "one trusted proxy: the address it appended"
        assert client_of(Fake("6.6.6.6, 7.7.7.7"), 2) == "6.6.6.6"
        assert client_of(Fake(""), 1) == "10.0.0.9"

    def test_model_page_data(self, client):
        body = client.get("/api/v1/model").json()
        assert body["model_version"] == "slots-test" and body["recipe"] == "curve_daily_time_slot" and body["description"]
        assert body["evaluation"] == {} and body["provenance"] == {}

    def test_no_service_counts_on_any_public_route_even_for_old_bundles(self, client):
        catalog = client.get("/api/v1/options").json()
        assert all(set(s) == {"name", "status", "horizons"} for s in catalog["services"])
        for s in catalog["services"]:
            answer = client.get("/api/v1/predictions", params={"service": s["name"]}).json()
            assert answer["evidence"] is answer["closure_kinds"] is answer["what_happened_so_far"] is None
            assert "recent_cases_closed" not in json.dumps(answer)

    def test_future_cutoff_is_not_fresh(self, bundle_dir):
        visit = TestClient(create_app(bundle_dir, admin_token=TOKEN, now=lambda: CUTOFF - pd.Timedelta(minutes=1)))
        assert visit.get("/api/v1/freshness").status_code == 503
        assert visit.get("/readyz").json()["forecasts_withheld"] is True
        answer = visit.get("/api/v1/predictions", params={"service": "Pothole"}).json()
        assert answer["status"] == "unavailable" and answer["estimate"] is None

    @pytest.mark.parametrize("day, expected", [("2026-03-07", 23), ("2026-10-31", 25)])
    def test_source_age_uses_elapsed_hours(self, day, expected):
        from b311.serving.app import elapsed_hours
        noon = pd.Timestamp(day) + pd.Timedelta(hours=12)
        assert elapsed_hours(noon, noon + pd.Timedelta(days=1)) == expected

    def test_admin_needs_the_token(self, client):
        for path in ("/admin/reload", "/admin/rollback"):
            assert client.post(path).status_code == 403
            assert client.post(path, headers={"X-Admin-Token": "wrong"}).status_code == 403
        assert client.get("/admin/metrics").status_code == 403
        assert client.get("/admin/metrics", headers={"X-Admin-Token": TOKEN}).status_code == 200

    def test_admin_is_closed_when_no_token_is_configured(self, bundle_dir):
        open_client = TestClient(create_app(bundle_dir, admin_token="", now=lambda: NOW))
        assert open_client.post("/admin/reload", headers={"X-Admin-Token": ""}).status_code == 403

    def test_security_headers_and_pages(self, client):
        page = client.get("/")
        assert page.status_code == 200 and "An independent project, not the City of Boston" in page.text
        assert "boston.gov/departments/boston-311" in page.text and "no-referrer" in page.text
        assert page.headers["x-content-type-options"] == "nosniff" and page.headers["x-frame-options"] == "DENY"
        assert "default-src 'self'" in page.headers["content-security-policy"] and page.headers["referrer-policy"] == "no-referrer"
        assert client.get("/methodology").status_code == 200 and client.get("/static/app.js").status_code == 200
        assert client.get("/api/v1/docs").status_code == 200 and client.get("/api/v1/openapi.json").json()["info"]["title"]

    def test_only_reviewed_assets_can_be_served(self, client, tmp_path, monkeypatch):
        from b311.serving import app as service
        from b311.serving.identity import FILES
        approved = {"index.html", "ops.html", "methodology.html"} | service.ASSETS
        assert {"serving/static/" + name for name in approved} <= set(FILES)
        folder = tmp_path / "assets"
        shutil.copytree(service.STATIC, folder)
        for name in ("unreviewed.js", "private.json", "case.txt", "beta.html"):
            (folder / name).write_text("invented unreviewed fixture", encoding="utf-8")
        monkeypatch.setattr(service, "STATIC", folder)
        for name in service.ASSETS:
            assert client.get("/static/" + name).content == (folder / name).read_bytes()
        for path in ("/", "/methodology", "/ops"):
            assert client.get(path).status_code == 200
        for name in ("unreviewed.js", "private.json", "case.txt", "beta.html", "index.html", "ops.html"):
            answer = client.get("/static/" + name)
            assert answer.status_code == 404 and "unreviewed" not in answer.text
            assert client.head("/static/" + name).status_code == 404

    def test_uptime_checkers_that_send_head_get_an_answer(self, client):
        for path in ("/", "/healthz", "/readyz"):
            reply = client.head(path)
            assert reply.status_code == 200 and reply.content == b"", path

    def test_pages_and_scripts_are_revalidated_and_answers_are_never_stored(self, client):
        # The scripts are not versioned by name. A browser that reused an old one without asking would run it against a new API.
        assert client.get("/").headers["cache-control"] == "no-cache"
        assert client.get("/static/app.js").headers["cache-control"] == "no-cache"
        assert client.get("/api/v1/options").headers["cache-control"] == "no-store"
        assert client.get("/admin/metrics", headers={"X-Admin-Token": TOKEN}).headers["cache-control"] == "no-store"

    def test_freshness_answers_503_once_the_data_is_older_than_a_day_and_a_half(self, bundle_dir):
        # For a monitor outside this project: the only thing that can notice a scheduled job that never ran.
        fresh = TestClient(create_app(bundle_dir, admin_token=TOKEN, now=lambda: NOW))
        answer = fresh.get("/api/v1/freshness")
        assert answer.status_code == 200 and answer.json()["fresh"] is True and answer.json()["data_age_hours"] == 4.5 and answer.json()["limit_hours"] == 36.0
        assert fresh.head("/api/v1/freshness").status_code == 200, "uptime checkers often send HEAD"
        stale = TestClient(create_app(bundle_dir, admin_token=TOKEN, now=lambda: CUTOFF + pd.Timedelta(hours=37)))
        answer = stale.get("/api/v1/freshness")
        assert answer.status_code == 503 and answer.json()["fresh"] is False and answer.json()["data_age_hours"] == 37.0
        assert stale.get("/healthz").status_code == 200, "the process is alive: only the data is old"

    def test_freshness_is_503_when_no_bundle_is_loaded(self, tmp_path):
        empty = TestClient(create_app(tmp_path / "nothing", admin_token=TOKEN))
        assert empty.get("/api/v1/freshness").status_code == 503 and empty.get("/api/v1/freshness").json()["fresh"] is False

    def test_a_front_end_hosted_elsewhere_can_read_the_public_api_and_nothing_else(self, client):
        origin = {"Origin": "https://boston-311.onrender.com"}
        assert client.get("/api/v1/options", headers=origin).headers["access-control-allow-origin"] == "*"
        assert client.get("/api/v1/predictions", params={"service": "Pothole"}, headers=origin).headers["access-control-allow-origin"] == "*"
        assert "access-control-allow-origin" not in client.get("/admin/metrics", headers={**origin, "X-Admin-Token": TOKEN}).headers
        assert "access-control-allow-origin" not in client.post("/admin/reload", headers={**origin, "X-Admin-Token": TOKEN}).headers
        assert "access-control-allow-origin" not in client.get("/api/v1/options").headers, "no Origin header, no need to answer one"

    def test_the_list_of_allowed_pages_can_be_narrowed(self, bundle_dir, monkeypatch):
        monkeypatch.setenv("B311_ALLOWED_ORIGINS", "https://boston-311.onrender.com")
        narrow = TestClient(create_app(bundle_dir, admin_token=TOKEN, now=lambda: NOW))
        allowed = narrow.get("/api/v1/options", headers={"Origin": "https://boston-311.onrender.com"})
        assert allowed.headers["access-control-allow-origin"] == "https://boston-311.onrender.com" and allowed.headers["vary"] == "Origin"
        assert "access-control-allow-origin" not in narrow.get("/api/v1/options", headers={"Origin": "https://elsewhere.example"}).headers

    def test_the_operator_page_reads_the_private_summary_and_says_when_it_cannot(self, bundle_dir, monkeypatch):
        import b311.serving.app as app_module
        from b311.ops.publish import UntrustedBundle
        made, state = [], {"fail": False, "reads": 0}

        def stand_in(repository, release, token, *, require_private):
            assert require_private is True
            made.append((repository, release, token))

            def read(name, limit):
                state["reads"] += 1
                if state["fail"]:
                    raise UntrustedBundle("listing the releases: GitHub answered 401 (Bad credentials).")
                return json.dumps({"alerts": {"open": []}, "source": {"snapshot_id": "20261223T132005Z", "private": "never expose"}}).encode()
            return read
        monkeypatch.setenv("B311_STATE_REPO", "someone/state"); monkeypatch.setenv("B311_STATE_READ_TOKEN", "a-read-only-token")
        monkeypatch.setattr(app_module, "private_release_reader", stand_in)
        clock = {"t": 1_000_000.0}
        monkeypatch.setattr(app_module.time, "time", lambda: clock["t"])
        page = TestClient(create_app(bundle_dir, admin_token=TOKEN, now=lambda: NOW))
        assert made == [("someone/state", "service-state", "a-read-only-token")]
        assert page.get("/admin/dashboard").status_code in (401, 403) and state["reads"] == 0, "nothing is read for a visitor without the operator's token"
        board = page.get("/admin/dashboard", headers={"X-Admin-Token": TOKEN}).json()
        assert board["monitoring"]["source"]["snapshot_id"] == "20261223T132005Z" and board["monitoring_error"] is None
        assert "never expose" not in json.dumps(board)
        page.get("/admin/dashboard", headers={"X-Admin-Token": TOKEN})
        assert state["reads"] == 1, "the summary is read at most once in five minutes"
        clock["t"] += 301; state["fail"] = True
        board = page.get("/admin/dashboard", headers={"X-Admin-Token": TOKEN}).json()
        assert board["monitoring"]["source"]["snapshot_id"] == "20261223T132005Z", "the last summary stays on the page"
        assert "could not be read" in board["monitoring_error"] and "a-read-only-token" not in json.dumps(board)
        reads = state["reads"]
        page.get("/admin/dashboard", headers={"X-Admin-Token": TOKEN})
        assert state["reads"] == reads, "after a failure it does not ask again at once"
        clock["t"] += 31; state["fail"] = False
        board = page.get("/admin/dashboard", headers={"X-Admin-Token": TOKEN}).json()
        assert state["reads"] == reads + 1 and board["monitoring_error"] is None, "but it tries again half a minute later, not five minutes"
        assert "source" not in json.dumps(page.get("/api/v1/model").json()) and page.get("/api/v1/options").status_code == 200

    def test_the_model_facts_say_what_the_service_enforces(self, client):
        facts = client.get("/api/v1/model").json()
        assert "release_policy" in facts and "enforced_floor" in facts

    def test_the_form_error_sits_above_the_field_where_the_suggestion_list_cannot_cover_it(self, client):
        page = client.get("/").text
        assert page.index('id="service-error"') < page.index('id="service-list"')

    def test_logs_and_metrics_hold_no_request_content(self, client, caplog):
        with caplog.at_level(logging.INFO, logger="b311.serving"):
            client.get("/api/v1/predictions", params={"service": "Pothole", "neighborhood": "Dorchester"})
            client.get("/api/v1/predictions", params={"service": "A very private thing I typed"})
        text = " ".join(record.getMessage() for record in caplog.records)
        assert "route=/api/v1/predictions" in text and "Dorchester" not in text and "private" not in text and "testclient" not in text
        metrics = client.get("/admin/metrics", headers={"X-Admin-Token": TOKEN}).json()
        raw = client.app.state.metrics.snapshot()
        assert raw["counters"]["answer_supported"] == 1 and raw["counters"]["unknown_service"] == 1
        assert "private" not in json.dumps(metrics) and raw["prediction_latency_ms_upper_bound"]["p95"] is not None
        assert "latency_band" not in metrics and "requests" not in metrics and not metrics["counters"]


class TestStartAndReload:
    def test_start_without_a_bundle_is_alive_but_not_ready(self, tmp_path):
        client = TestClient(create_app(tmp_path / "nothing-here", admin_token=TOKEN))
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 503
        response = client.get("/api/v1/predictions", params={"service": "Pothole"})
        assert response.status_code == 503 and response.json()["error"]["code"] == "not_ready"
        assert client.get("/").status_code == 200, "the page still loads and can explain"

    def test_cold_start_is_fast(self, bundle_dir):
        started = time.perf_counter()
        client = TestClient(create_app(bundle_dir, admin_token=TOKEN, now=lambda: NOW))
        assert client.get("/readyz").status_code == 200
        assert time.perf_counter() - started < 15.0

    def test_bad_reload_keeps_the_old_bundle_and_good_reload_swaps(self, world, bundle_dir, tmp_path):
        live = tmp_path / "live"
        shutil.copytree(bundle_dir, live)
        client = TestClient(create_app(live, admin_token=TOKEN, now=lambda: NOW + pd.Timedelta(days=1)))
        first = client.get("/readyz").json()["bundle_id"]
        (live / "state.json").write_text("{}")                                    # a damaged publication
        failed = client.post("/admin/reload", headers={"X-Admin-Token": TOKEN})
        assert failed.status_code == 409 and failed.json()["error"]["code"] == "reload_failed"
        assert client.get("/readyz").json()["bundle_id"] == first
        assert client.get("/api/v1/predictions", params={"service": "Pothole"}).status_code == 200
        # Preserve the failed publication for inspection. The builder must
        # never silently remove a nonempty destination, even a damaged one.
        damaged = tmp_path / "quarantined"
        live.rename(damaged)
        build_bundle(world, live, model_version="slots-test", recipe="curve_daily_time_slot", as_of_time=CUTOFF + pd.Timedelta(days=1))
        assert (damaged / "state.json").read_text() == "{}"
        swapped = client.post("/admin/reload", headers={"X-Admin-Token": TOKEN})
        assert swapped.status_code == 200 and swapped.json()["status"] == "loaded" and not swapped.json()["unchanged"]
        second = client.get("/readyz").json()["bundle_id"]
        assert second != first and client.get("/readyz").json()["data_cutoff_boston_time"] == "2026-11-21T08:30:00"
        again = client.post("/admin/reload", headers={"X-Admin-Token": TOKEN})
        assert again.json()["unchanged"] is True
        back = client.post("/admin/rollback", headers={"X-Admin-Token": TOKEN})
        assert back.status_code == 200 and back.json()["bundle_id"] == first

    def test_latency_under_modest_concurrency(self, bundle_dir):
        client = TestClient(create_app(bundle_dir, admin_token=TOKEN, rate_limit_per_minute=10_000, now=lambda: NOW))
        timings, errors = [], []

        def worker():
            for _ in range(10):
                started = time.perf_counter()
                response = client.get("/api/v1/predictions", params={"service": "Pothole", "neighborhood": "Dorchester"})
                timings.append((time.perf_counter() - started) * 1000)
                if response.status_code != 200:
                    errors.append(response.status_code)
        threads = [threading.Thread(target=worker) for _ in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors and len(timings) == 200
        p95 = float(np.percentile(timings, 95))
        print(f"latency over 200 requests, 20 at once: p50 {np.percentile(timings, 50):.0f} ms, p95 {p95:.0f} ms")
        assert p95 < 2000, "a loose bound for slow test machines; the budget of 250 ms is checked against the deployed service"
