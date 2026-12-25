"""What the final evaluation decided must hold in the bundle, the API and the page, whatever happens afterwards.

The evaluation held one issue type back (it shows counts, no forecast)
and left the 30-day figure unchecked. These tests follow an issue type
that is held back through everything that could quietly undo that: daily
refreshes, a restart of the service, retraining, promotion of a new model,
a rollback, an operator's edit, and a bundle built without the
restriction. The issue type has plenty of history throughout, so the
ordinary support rule would give it a forecast. Only the decision holds
it back.

Two lines of defence are tested. The job applies the policy when it
builds a bundle. The service checks every bundle against a floor that
ships with its own code, and refuses one that shows more.
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b311 import holdout
from b311.bundle import BundleError, load_bundle
from b311.ops import pipeline, predictions as prediction_log, scoring, training_guard
from b311.ops.pipeline import active_pointer, bootstrap, daily, load_active
from b311.ops.publish import publish
from b311.ops.store import OpsStore
from b311.release import build_bundle
from b311.serving import predictor as serving_predictor
from b311.serving.app import create_app
from b311.serving.fetch import folder_reader
from b311.serving.predictor import Predictor, check_floor, release_check
from tests.test_adapters import new_row
from tests.test_ops_pipeline import SALT, START, invented_budget, noon_utc, snapshot_on
from tests.test_target_and_features import cases_from, history_rows, stamp

T = pd.Timestamp
HELD = "Illegal Graffiti"
RECIPE = "service_curve_daily"
NOTE = "The 30-day figure is validated on development data only. It is checked on reserved cases on 20 January 2027."
POLICY = {"forecasts_released": True, "released_recipe": RECIPE, "limited_services": {HELD: None}, "longest_horizon_days": 30, "horizon_notes": {"30": NOTE}, "basis": "a test"}
FLOOR = {"basis": "a test", "forecasts_released": True, "released_recipe": RECIPE, "limited_services": [HELD], "longest_horizon_days": 30, "labelled_horizons": [30]}
KEY = b"a signing key for tests, long enough"


def status_of(bundle, name=HELD):
    return {s["name"]: s for s in bundle.options["services"]}[name]


@pytest.mark.parametrize("content", [None, "", "{}", "null", '{"basis": 1, "basis": 2}',
                                     json.dumps(dict(FLOOR, forecasts_released="false")),
                                     json.dumps(dict(FLOOR, limited_services=HELD)),
                                     json.dumps(dict(FLOOR, labelled_horizons=["30"])),
                                     json.dumps(dict(FLOOR, released_recipe=None)),
                                     json.dumps(dict(FLOOR, longest_horizon_days=90))])
def test_a_missing_or_partial_floor_cannot_disable_the_release_decision(tmp_path, monkeypatch, content):
    path = tmp_path / "floor.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    monkeypatch.setattr(serving_predictor, "FLOOR_FILE", path)
    with pytest.raises(BundleError, match="release floor"):
        serving_predictor.load_floor()


@pytest.fixture(scope="module", autouse=True)
def floor(tmp_path_factory):
    """Switch the service's floor on for this file, with a floor that names the recipe these tests use."""
    path = tmp_path_factory.mktemp("floor") / "release_floor.json"
    path.write_text(json.dumps(FLOOR), encoding="utf-8")
    before = serving_predictor.FLOOR_FILE
    serving_predictor.FLOOR_FILE = path
    yield FLOOR
    serving_predictor.FLOOR_FILE = before


@pytest.fixture(scope="module")
def run(tmp_path_factory, floor):
    """Monitoring started with the policy and run every day for 45 days. The held-back issue type gets twelve cases a day."""
    tmp = tmp_path_factory.mktemp("enforced")
    heartbeat = [new_row(f"BCS-{95000 + d:08d}", stamp(T("2026-08-01 08:29:30") + pd.Timedelta(days=d)), service_name="Other", case_topic="Other") for d in range(140)]
    world = cases_from(tmp, history_rows(days=140) + history_rows(days=140, per_day=12, service=HELD, neighborhood="Roxbury", id_base=50000) + heartbeat)
    store = training_guard.synthetic_store(tmp / "store", snapshots=[snapshot_on(world, d) for d in (45, 46)])
    bootstrap(store, snapshot_on(world, 0), salt=SALT, now_utc=noon_utc(0), model_version="counting-v1", recipe=RECIPE, policy=POLICY)
    first = load_active(store)
    for day in range(1, 46):
        daily(store, snapshot_on(world, day), salt=SALT, now_utc=noon_utc(day), trigger="simulation")      # no policy given: each bundle must carry the last one's
    return world, store, first, tmp


class TestTheJobHoldsItBack:
    def test_the_first_bundle_holds_it_back_although_the_support_rule_would_not(self, run):
        _, _, first, _ = run
        entry = status_of(first)
        assert entry["status"] == "limited" and entry["held_back_by_policy"] is True and entry["horizons"] == []
        enough = {int(h): n for h, n in entry["recent_cases_old_enough"].items()}
        assert all(enough[h] >= 100 for h in (1, 3, 7)) and enough[30] >= 30, "it has more than enough history for a forecast: only the decision holds it back"
        assert entry["what_happened_so_far"], "counts are shown instead"
        assert status_of(first, "Pothole")["status"] == "supported", "other issue types are untouched"

    def test_it_survives_every_daily_refresh(self, run):
        _, store, first, _ = run
        seen = set()
        for entry in store.read_lines(pipeline.HISTORY):
            bundle = load_bundle(store.path("bundles", entry["folder"]), entry["manifest_sha256"])
            seen.add(bundle.bundle_id)
            assert status_of(bundle)["status"] == "limited", f"{bundle.bundle_id} gave it a forecast"
            assert bundle.options["release_policy"]["limited_services"] == {HELD: None}
        assert len(seen) >= 45 and load_active(store).bundle_id != first.bundle_id

    def test_no_forecast_for_it_was_ever_stored(self, run):
        _, store, _, _ = run
        stored = prediction_log.read_all(store, verify=True)
        held = stored[stored["service"] == HELD]
        assert len(held) > 300 and (held["status"] == "limited").all()
        assert held[prediction_log.PROBABILITY_COLUMNS].isna().all().all(), "a held-back issue type has no forecast in the log either"
        assert (stored.loc[stored["service"] == "Pothole", "status"] == "supported").all()


class TestTheServiceHoldsItBack:
    def published(self, store, folder):
        current = active_pointer(store)["current"]
        publish(store.path("bundles", current["folder"]), folder, KEY)
        return current

    def test_it_survives_a_restart_and_suppresses_counts_on_the_api(self, run, tmp_path):
        _, store, _, _ = run
        current = self.published(store, tmp_path / "published")
        moment = T(current["data_cutoff"]) + pd.Timedelta(hours=5)
        for restart in range(2):
            app = create_app(None, admin_token="t", rate_limit_per_minute=1000, now=lambda: moment, bundle_source=folder_reader(tmp_path / "published"),
                             bundle_key=KEY, start_refresher=False)
            client = TestClient(app)
            assert client.get("/readyz").json()["bundle_id"] == current["bundle_id"]
            answer = client.get("/api/v1/predictions", params={"service": HELD}).json()
            assert answer["status"] == "limited" and answer["estimate"] is None and answer["what_happened_so_far"] is None, f"restart {restart}"
            assert answer["held_back_after_accuracy_check"] is True, "the page must not tell a resident this issue type is too new"
            assert answer["answer"]["reason"] == "held_back" and answer["answer"]["stated"] is None
            assert "accuracy check" in answer["answer"]["headline"]
            listed = {s["name"]: s["status"] for s in client.get("/api/v1/options").json()["services"]}
            assert listed[HELD] == "limited" and listed["Pothole"] == "supported"

    def test_the_thirty_day_figure_is_labelled_on_the_figure_itself(self, run, tmp_path):
        _, store, _, _ = run
        current = self.published(store, tmp_path / "published")
        app = create_app(None, admin_token="t", rate_limit_per_minute=1000, now=lambda: T(current["data_cutoff"]) + pd.Timedelta(hours=5),
                         bundle_source=folder_reader(tmp_path / "published"), bundle_key=KEY, start_refresher=False)
        answer = TestClient(app).get("/api/v1/predictions", params={"service": "Pothole", "neighborhood": "Dorchester"}).json()
        points = {p["days"]: p for p in answer["estimate"]["closed_within"]}
        assert "validated on development data only" in points[30]["validation"]
        assert all("validation" not in points[d] for d in (1, 3, 7, 14))
        assert points[30]["validation"] in answer["notes"]
        page = (Path(__file__).resolve().parents[1] / "b311" / "serving" / "static" / "app.js").read_text(encoding="utf-8")
        rows = {row["label"]: row for block in answer["answer"]["details"] if block["type"] == "chances"
                for row in block["rows"]}
        assert rows["Within 30 days"]["note"] == points[30]["validation"]
        assert all(row["note"] is None for name, row in rows.items() if name != "Within 30 days")
        assert 'if (row.note)' in page and 'el("span", row.note, "note")' in page

    def test_a_published_bundle_without_the_restriction_is_refused_and_the_old_one_keeps_serving(self, run, tmp_path):
        world, store, _, _ = run
        current = self.published(store, tmp_path / "published")
        moment = T(current["data_cutoff"]) + pd.Timedelta(hours=5)
        app = create_app(None, admin_token="t", rate_limit_per_minute=1000, now=lambda: moment, bundle_source=folder_reader(tmp_path / "published"),
                         bundle_key=KEY, start_refresher=False)
        client = TestClient(app)
        # A job with a defect builds, signs and publishes a bundle that forgot the policy.
        build_bundle(world, tmp_path / "forgot", model_version="counting-v1", recipe=RECIPE, as_of_time=T(current["data_cutoff"]) + pd.Timedelta(minutes=1))
        assert status_of(load_bundle(tmp_path / "forgot"))["status"] == "supported"
        publish(tmp_path / "forgot", tmp_path / "published", KEY)
        assert app.state.refresher.check() is False
        assert HELD in app.state.refresher.last_result["last_error"] and "counts only" in app.state.refresher.last_result["last_error"]
        assert client.get("/readyz").json()["bundle_id"] == current["bundle_id"]
        assert client.get("/api/v1/predictions", params={"service": HELD}).json()["estimate"] is None


class TestRetrainingAndPromotion:
    @pytest.fixture(autouse=True)
    def small_window(self, monkeypatch):
        monkeypatch.setattr(pipeline, "MIN_WINDOW_REQUESTS", 150)
        monkeypatch.setattr(scoring, "SERVICE_MIN_CASES", 50)

    def test_it_survives_retraining_promotion_the_next_refresh_and_a_rollback(self, run):
        world, store, _, _ = run
        report = pipeline.train_candidate(store, training_guard.synthetic_snapshot(store, "snap-45"), name="counting-v2", recipe=RECIPE, now_utc=noon_utc(45), trigger="simulation")
        assert report["status"] != "failed", report.get("reason")
        candidate = next(p for p in store.path("candidates", "counting-v2").iterdir() if p.is_dir() and (p / "manifest.json").exists())
        assert status_of(load_bundle(candidate))["status"] == "limited", "the retrained candidate holds it back too"

        pipeline.approve_promotion(store, "counting-v2", approved_by="Yash", now_utc=noon_utc(45) + pd.Timedelta(hours=1), post_check=lambda: True,
                                   budget=invented_budget(report))
        promoted = load_active(store)
        assert promoted.model_version == "counting-v2" and status_of(promoted)["status"] == "limited", "the promoted model holds it back"

        daily(store, snapshot_on(world, 46), salt=SALT, now_utc=noon_utc(46), trigger="simulation")
        refreshed = load_active(store)
        assert refreshed.model_version == "counting-v2" and refreshed.bundle_id != promoted.bundle_id and status_of(refreshed)["status"] == "limited"

        pipeline.rollback(store, noon_utc(46) + pd.Timedelta(hours=1), "test")
        assert status_of(load_active(store))["status"] == "limited", "the bundle a rollback returns to holds it back"

    def test_a_candidate_of_an_unevaluated_recipe_is_never_built_for_service(self, run):
        world, store, _, _ = run
        report = pipeline.train_candidate(store, training_guard.synthetic_snapshot(store, "snap-46"), name="slots-v1", recipe="curve_daily_time_slot", now_utc=noon_utc(46), trigger="simulation")
        assert report["gates"]["P6_bundle_passes_release_check"] is False and report["candidate_bundle_id"] is None and report["recommendation"] == "reject"
        assert "release policy" in report["bundle_error"], "it can be compared on paper, but no bundle of it is built for service"
        with pytest.raises(RuntimeError) as refusal:        # even an approval against the report cannot serve it: there is nothing to serve
            pipeline.approve_promotion(store, "slots-v1", approved_by="Yash", now_utc=noon_utc(46) + pd.Timedelta(hours=3), override_reason="I insist")
        assert "no bundle" in str(refusal.value)
        assert load_active(store).recipe == RECIPE


class TestNoRouteAroundIt:
    def unrestricted(self, world, folder, **changes):
        build_bundle(world, folder, model_version="x", recipe=changes.pop("recipe", RECIPE), as_of_time=START + pd.Timedelta(days=40), **changes)
        return load_bundle(folder)

    def test_the_floor_refuses_a_forecast_for_it_whatever_the_bundle_says_about_itself(self, run, tmp_path):
        world = run[0]
        bundle = self.unrestricted(world, tmp_path / "a")
        with pytest.raises(BundleError) as refusal:
            release_check(Predictor(bundle))
        assert HELD in str(refusal.value)
        lying = self.unrestricted(world, tmp_path / "b", policy=dict(POLICY, limited_services={}))       # a policy that claims nothing is held back
        with pytest.raises(BundleError):
            check_floor(lying, FLOOR)

    def test_the_floor_refuses_an_unevaluated_recipe(self, run, tmp_path):
        bundle = self.unrestricted(run[0], tmp_path / "a", recipe="curve_daily_time_slot")
        with pytest.raises(BundleError) as refusal:
            check_floor(bundle, FLOOR)
        assert "curve_daily_time_slot" in str(refusal.value) and RECIPE in str(refusal.value)

    def test_the_floor_refuses_an_unlabelled_thirty_day_figure(self, run, tmp_path):
        bundle = self.unrestricted(run[0], tmp_path / "a", policy=dict(POLICY, horizon_notes={}))
        with pytest.raises(BundleError) as refusal:
            check_floor(bundle, FLOOR)
        assert "30-day figure must carry its label" in str(refusal.value)
        check_floor(self.unrestricted(run[0], tmp_path / "b", policy=POLICY), FLOOR)                     # with the label it passes

    def test_the_floor_refuses_longer_horizons_than_were_released_and_any_forecast_when_none_was(self, run, tmp_path):
        bundle = self.unrestricted(run[0], tmp_path / "a", policy=POLICY)
        with pytest.raises(BundleError):
            check_floor(bundle, dict(FLOOR, longest_horizon_days=7))
        with pytest.raises(BundleError):
            check_floor(bundle, dict(FLOOR, forecasts_released=False))

    def test_an_earlier_bundle_without_the_restriction_cannot_be_put_back_in_service(self, run, tmp_path):
        world, store, _, _ = run
        before = active_pointer(store)["current"]
        folder = "x_old_unrestricted"
        bundle = self.unrestricted(world, store.path("bundles", folder))
        store.append_line(pipeline.HISTORY, {"folder": folder, "bundle_id": bundle.bundle_id, "model_version": "x", "recipe": RECIPE,
                                             "manifest_sha256": bundle.manifest_sha256, "data_cutoff": str(bundle.data_cutoff), "activated_at_utc": "2026-10-01T00:00:00Z", "reason": "planted"})
        with pytest.raises(BundleError):
            pipeline.activate_by_id(store, bundle.bundle_id, noon_utc(47), "test")
        assert active_pointer(store)["current"]["bundle_id"] == before["bundle_id"]
        shutil.rmtree(store.path("bundles", folder))

    def test_a_daily_job_that_loses_the_policy_does_not_put_its_bundle_in_service(self, run, monkeypatch):
        world, store, _, _ = run
        before = active_pointer(store)["current"]
        real = pipeline.build_bundle

        def forgetful(cases, out_dir, **kwargs):
            kwargs.pop("policy", None); kwargs["carry_from"] = None; kwargs["recipe"] = RECIPE
            return real(cases, out_dir, **kwargs)
        monkeypatch.setattr(pipeline, "build_bundle", forgetful)
        summary = daily(store, snapshot_on(world, 47), salt=SALT, now_utc=noon_utc(47), trigger="simulation")
        assert active_pointer(store)["current"]["bundle_id"] == before["bundle_id"], "the previous bundle keeps serving"
        assert "release_check_failed" in [a["id"] for a in summary["alerts"]["open"]]

    def test_an_operator_cannot_lift_it(self, tmp_path, monkeypatch):
        store = OpsStore(tmp_path / "ops")
        pipeline.restore_service(store, HELD, reason="I think it is fine now.", by="Someone", now_utc=T("2027-02-01 15:00"))
        assert HELD in pipeline.merged_policy(store, POLICY)["limited_services"]
        from b311.ops import cli
        monkeypatch.setenv("B311_OPS_STORE", str(tmp_path / "ops2"))
        monkeypatch.setattr(cli.holdout, "release_policy", lambda: POLICY)
        with pytest.raises(SystemExit) as refusal:
            cli.cmd_restore(type("Args", (), {"service": HELD, "reason": "fine now", "by": "Someone"})())
        assert "new evaluation" in str(refusal.value)


class TestTheShippedFloorIsTheEvaluationsDecision:
    def test_the_file_the_service_ships_with_matches_the_verified_evaluation_record(self):
        shipped = json.loads(holdout.FLOOR_FILE.read_text(encoding="utf-8"))
        assert shipped == holdout.release_floor(), "regenerate it with: python -m b311.holdout"
        assert shipped["limited_services"] == ["Illegal Graffiti"] and shipped["released_recipe"] == "blend_slot_curve_joint_gbm"
        assert shipped["labelled_horizons"] == [30] and shipped["longest_horizon_days"] == 30 and shipped["forecasts_released"] is True

    def test_the_service_reads_that_file_by_default(self):
        default = Path(serving_predictor.__file__).resolve().parents[1] / "release_floor.json"
        assert default == holdout.FLOOR_FILE and default.is_file()
        source = Path(serving_predictor.__file__).read_text(encoding="utf-8")
        assert 'FLOOR_FILE: Optional[Path] = Path(__file__).resolve().parents[1] / "release_floor.json"' in source
        assert "check_floor(predictor.bundle, load_floor())" in source, "every release check applies the floor"

    def test_the_container_image_includes_the_floor(self):
        root = Path(__file__).resolve().parents[1]
        assert "COPY b311 b311" in (root / "Dockerfile").read_text(encoding="utf-8") and "!b311/" in (root / ".dockerignore").read_text(encoding="utf-8")

    def test_after_the_thirty_day_check_the_label_goes_or_the_figure_goes(self, tmp_path, monkeypatch):
        from b311 import followup
        from tests.test_followup import invented, reviewed

        passing = invented(tmp_path / "pass", monkeypatch, mean=0.5)
        assert holdout.release_floor(passing.log, passing.root)["labelled_horizons"] == [30]
        followup.execute(passing.digest)
        passed = reviewed(passing, monkeypatch)
        assert passed["labelled_horizons"] == [] and passed["longest_horizon_days"] == 30 and passed["limited_services"] == [HELD]
        failing = invented(tmp_path / "fail", monkeypatch, mean=0.7)
        followup.execute(failing.digest)
        failed = reviewed(failing, monkeypatch)
        assert failed["longest_horizon_days"] == 14 and failed["labelled_horizons"] == [], "a failed check removes the 30-day figure"
        assert failed["limited_services"] == [HELD]
