"""The product may show only what the final evaluation released.

The support rule says which issue types have enough history for a
forecast. The release policy sits on top of it and can only take
forecasts away: an issue type that missed its accuracy check shows counts,
a failed long-horizon check hides the long horizons, and an evaluation
that released nothing leaves counts only. The operator can hold an issue
type back or restore it, each with a written reason.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b311 import holdout
from b311.adapters import adapt_new_system
from b311.bundle import BundleError, load_bundle
from b311.ops import pipeline
from b311.ops.store import OpsStore
from b311.raw_schema import NEW_SYSTEM_COLUMNS
from b311.release import LIMITED_BY_CHECK, NO_FORECAST_RELEASED, apply_policy, build_bundle, evaluation_summary
from b311.serving.app import create_app
from b311.serving.predictor import Predictor, release_check
from tests.test_adapters import write_csv
from tests.worlds import new_rows

T = pd.Timestamp
CUTOFF = T("2026-12-18 08:30")
NOW = CUTOFF + pd.Timedelta(hours=5)
RECIPE = "curve_daily_time_slot"
NOTE_30 = "The 30-day figure has not been checked yet."


def policy(**changes):
    base = {"forecasts_released": True, "released_recipe": RECIPE, "limited_services": {}, "longest_horizon_days": 30, "horizon_notes": {}, "basis": "a test"}
    base.update(changes)
    return base


def entry(name, status="supported", horizons=(1, 3, 7, 14, 30)):
    return {"name": name, "status": status, "horizons": list(horizons) if status == "supported" else [], "reason": None if status == "supported" else "too new",
            "what_happened_so_far": [], "recent_cases_old_enough": {"1": 400, "3": 380, "7": 300, "14": 200, "30": 20},
            "recent_cases_closed": {"1": 100, "3": 190, "7": 240, "14": 180, "30": 19}, "days_of_history": 90}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    folder = tmp_path_factory.mktemp("policy-world")
    cases, _ = adapt_new_system(write_csv(folder / "new.csv", NEW_SYSTEM_COLUMNS, new_rows(start="2026-08-01 10:00:00", days=140)))
    return cases


def bundle_with(world, folder, **changes):
    build_bundle(world, folder, model_version="policy-test", recipe=RECIPE, as_of_time=CUTOFF, policy=policy(**changes) if changes is not None else None)
    return load_bundle(folder)


class TestThePolicyOnlyTakesAway:
    def test_no_policy_changes_nothing(self):
        services = [entry("Pothole"), entry("Rat Activity", "limited")]
        assert apply_policy(services, None) == services

    def test_an_issue_type_that_missed_its_check_shows_counts_instead_of_a_forecast(self):
        out = {s["name"]: s for s in apply_policy([entry("Pothole"), entry("Illegal Graffiti")], policy(limited_services={"Illegal Graffiti": None}))}
        held = out["Illegal Graffiti"]
        assert held["status"] == "limited" and held["horizons"] == [] and held["reason"] == LIMITED_BY_CHECK and held["held_back_by_policy"] is True
        assert held["what_happened_so_far"] == [{"days": 1, "closed": 100, "of": 400}, {"days": 3, "closed": 190, "of": 380},
                                                {"days": 7, "closed": 240, "of": 300}, {"days": 14, "closed": 180, "of": 200}], "counts only where 30 or more cases are old enough"
        assert out["Pothole"]["status"] == "supported" and out["Pothole"]["horizons"] == [1, 3, 7, 14, 30]

    def test_the_operator_s_own_reason_is_the_one_shown(self):
        out = apply_policy([entry("Pothole")], policy(limited_services={"Pothole": "Crews were reassigned this month, so recent history does not apply."}))
        assert out[0]["reason"].startswith("Crews were reassigned")

    def test_a_failed_long_horizon_check_hides_the_long_horizons_only(self):
        out = apply_policy([entry("Pothole")], policy(longest_horizon_days=7))
        assert out[0]["status"] == "supported" and out[0]["horizons"] == [1, 3, 7]

    def test_an_evaluation_that_released_nothing_leaves_counts_only(self):
        out = apply_policy([entry("Pothole"), entry("Needle Pickup"), entry("Rat Activity", "limited"), entry("Lost Pet", "unsupported")], policy(forecasts_released=False))
        assert [s["status"] for s in out] == ["limited", "limited", "limited", "unsupported"]
        assert all(s["reason"] == NO_FORECAST_RELEASED for s in out if s.get("held_back_by_policy"))

    def test_it_never_gives_a_forecast_the_support_rule_withheld(self):
        out = apply_policy([entry("Rat Activity", "limited"), entry("Lost Pet", "unsupported")], policy())
        assert [s["status"] for s in out] == ["limited", "unsupported"] and all(not s["horizons"] for s in out)

    def test_a_name_the_policy_mentions_and_the_data_do_not_hold_is_ignored(self):
        assert [s["status"] for s in apply_policy([entry("Pothole")], policy(limited_services={"No Such Service": None}))] == ["supported"]


class TestInTheBundleAndTheService:
    def test_the_bundle_carries_the_policy_and_the_service_obeys_it(self, world, tmp_path):
        bundle = bundle_with(world, tmp_path / "b", limited_services={"Needle Pickup": None}, horizon_notes={"30": NOTE_30})
        services = {s["name"]: s for s in bundle.options["services"]}
        assert services["Needle Pickup"]["status"] == "limited" and services["Pothole"]["status"] == "supported"
        assert bundle.options["release_policy"]["limited_services"] == {"Needle Pickup": None}
        release_check(Predictor(bundle))
        client = TestClient(create_app(tmp_path / "b", admin_token="t", rate_limit_per_minute=1000, now=lambda: NOW))
        held = client.get("/api/v1/predictions", params={"service": "Needle Pickup"}).json()
        assert held["status"] == "limited" and held["estimate"] is None and held["what_happened_so_far"] is None
        assert any("accuracy check" in note for note in held["notes"])
        shown = client.get("/api/v1/predictions", params={"service": "Pothole", "neighborhood": "Dorchester"}).json()
        assert shown["status"] == "supported" and [p["days"] for p in shown["estimate"]["closed_within"]] == [1, 3, 7, 14, 30]
        assert any("30-day" in s and "validated on development data only" in s for s in shown["notes"])
        listed = {s["name"]: s["status"] for s in client.get("/api/v1/options").json()["services"]}
        assert listed["Needle Pickup"] == "limited"

    def test_hidden_long_horizons_do_not_reach_the_answer(self, world, tmp_path):
        bundle_with(world, tmp_path / "b", longest_horizon_days=7, horizon_notes={"30": NOTE_30})
        client = TestClient(create_app(tmp_path / "b", admin_token="t", rate_limit_per_minute=1000, now=lambda: NOW))
        shown = client.get("/api/v1/predictions", params={"service": "Pothole"}).json()
        assert [p["days"] for p in shown["estimate"]["closed_within"]] == [1, 3, 7] and NOTE_30 not in shown["notes"]

    def test_counts_only_when_nothing_was_released(self, world, tmp_path):
        bundle = bundle_with(world, tmp_path / "b", forecasts_released=False)
        assert not [s for s in bundle.options["services"] if s["status"] == "supported"]
        assert release_check(Predictor(bundle))["counts_only"] >= 2
        client = TestClient(create_app(tmp_path / "b", admin_token="t", rate_limit_per_minute=1000, now=lambda: NOW))
        answer = client.get("/api/v1/predictions", params={"service": "Pothole"}).json()
        assert answer["estimate"] is None and answer["what_happened_so_far"] is None and client.get("/readyz").status_code == 200

    def test_a_daily_rebuild_keeps_the_policy_unless_given_a_new_one(self, world, tmp_path):
        first = bundle_with(world, tmp_path / "first", limited_services={"Needle Pickup": None})
        build_bundle(world, tmp_path / "second", model_version="policy-test", carry_from=first, as_of_time=CUTOFF + pd.Timedelta(days=1))
        second = load_bundle(tmp_path / "second")
        assert second.options["release_policy"] == first.options["release_policy"]
        assert {s["name"]: s["status"] for s in second.options["services"]}["Needle Pickup"] == "limited"
        build_bundle(world, tmp_path / "third", model_version="policy-test", carry_from=second, as_of_time=CUTOFF + pd.Timedelta(days=1), policy=policy())
        assert {s["name"]: s["status"] for s in load_bundle(tmp_path / "third").options["services"]}["Needle Pickup"] == "supported"

    def test_a_recipe_the_evaluation_did_not_release_cannot_be_bundled_under_its_policy(self, world, tmp_path):
        with pytest.raises(ValueError):
            build_bundle(world, tmp_path / "b", model_version="x", recipe="service_curve_daily", as_of_time=CUTOFF, policy=policy(released_recipe=RECIPE))


class TestWhereThePolicyComesFrom:
    def test_it_is_read_from_the_verified_completion_record(self, tmp_path):
        folder = tmp_path / "reports" / "final_evaluation"
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text("{}\n", encoding="utf-8")
        log = folder / "unlock_log.jsonl"
        with pytest.raises(holdout.HoldoutLocked):
            holdout.release_policy(log, tmp_path)
        run = holdout.record_started({"candidate": "m"}, log_path=log)
        with pytest.raises(holdout.HoldoutLocked):
            holdout.release_policy(log, tmp_path)                      # started is not finished
        holdout.record_completed(run, ["reports/final_evaluation/summary.json"], log_path=log, root=tmp_path, checks=["x"],
                                 decision={"release": "m", "services_released_as_limited": ["Illegal Graffiti"], "show_14_and_30_day_figures": False})
        got = holdout.release_policy(log, tmp_path)
        assert got["released_recipe"] == "m" and got["forecasts_released"] is True and list(got["limited_services"]) == ["Illegal Graffiti"]
        assert got["longest_horizon_days"] == 7 and got["horizon_notes"] == {}, "a failed 14-day check hides the 14- and 30-day figures"

    def test_no_release_means_no_forecasts(self, tmp_path):
        folder = tmp_path / "reports" / "final_evaluation"
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text("{}\n", encoding="utf-8")
        log = folder / "unlock_log.jsonl"
        run = holdout.record_started({"candidate": "m"}, log_path=log)
        holdout.record_completed(run, ["reports/final_evaluation/summary.json"], log_path=log, root=tmp_path, checks=["x"], decision={"release": None, "why": "criteria not met"})
        got = holdout.release_policy(log, tmp_path)
        assert got["forecasts_released"] is False and got["released_recipe"] is None

    def test_this_repository_shows_what_its_own_final_evaluation_decided(self):
        """Tied to the committed evaluation: if the report is edited, the lock shuts and this fails."""
        got = holdout.release_policy()
        report = json.loads((holdout.UNLOCK_LOG.parent / "summary.json").read_text(encoding="utf-8"))
        assert got["released_recipe"] == report["decision"]["release"] == "blend_slot_curve_joint_gbm"
        assert sorted(got["limited_services"]) == sorted(report["decision"]["services_released_as_limited"]) == ["Illegal Graffiti"]
        assert got["longest_horizon_days"] == 30 and "20 January 2027" in got["horizon_notes"]["30"]
        assert "validated on development data only" in got["horizon_notes"]["30"]

    def test_the_accuracy_section_of_the_page_is_built_from_the_report(self):
        folder = holdout.UNLOCK_LOG.parent
        report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        page = evaluation_summary(report, pd.read_csv(folder / "by_horizon.csv"), holdout.release_policy())
        assert "11,905" in page["summary"] and "0.110" in page["summary"] and "0.114" in page["summary"] and "0.185" in page["summary"]
        rows = page["tables"][0]["rows"]
        assert [r["h"] for r in rows] == ["1 day", "3 days", "7 days", "14 days"] and rows[2]["closed"] == "79.5%" and rows[2]["said"] == "81.5%"
        assert any("Illegal Graffiti" in line for line in page["known_limits"]) and any("20 January 2027" in line for line in page["known_limits"])
        assert page["evaluated"]["released"] == "blend_slot_curve_joint_gbm" and page["evaluated"]["run_number"] == 1


class TestTheOperator:
    def test_holding_back_and_restoring_need_a_reason_and_are_kept_on_record(self, tmp_path):
        store = OpsStore(tmp_path / "ops")
        base = policy(limited_services={"Illegal Graffiti": None})
        assert pipeline.merged_policy(store, base)["limited_services"] == {"Illegal Graffiti": None}
        with pytest.raises(ValueError):
            pipeline.limit_service(store, "Illegal Parking", reason=" ", by="Yash", now_utc=T("2027-01-05 15:00"))
        pipeline.limit_service(store, "Illegal Parking", reason="Its 7-day forecast has been 12 points off for two weeks.", by="Yash", now_utc=T("2027-01-05 15:00"))
        merged = pipeline.merged_policy(store, base)
        assert sorted(merged["limited_services"]) == ["Illegal Graffiti", "Illegal Parking"] and merged["released_recipe"] == RECIPE
        assert merged["limited_services"]["Illegal Parking"].startswith("Its 7-day forecast")
        pipeline.restore_service(store, "Illegal Graffiti", reason="Back within 5 points over 400 requests.", by="Yash", now_utc=T("2027-02-01 15:00"))
        pipeline.restore_service(store, "Illegal Parking", reason="Back within 5 points.", by="Yash", now_utc=T("2027-02-02 15:00"))
        assert pipeline.merged_policy(store, base)["limited_services"] == {"Illegal Graffiti": None}, \
            "the operator's own hold is lifted; the evaluation's stays until a new evaluation says otherwise"
        history = store.read_lines(pipeline.POLICY_HISTORY)
        assert [(h["change"], h["service"], h["by"]) for h in history] == [("limited", "Illegal Parking", "Yash"), ("restored", "Illegal Graffiti", "Yash"),
                                                                           ("restored", "Illegal Parking", "Yash")]

    def test_an_edit_takes_effect_at_once_even_when_the_city_has_published_nothing_new(self, tmp_path):
        """Found in the rehearsal on GitHub: an edit waited for the next new City file, and there was nothing to roll back to."""
        from tests.test_ops_pipeline import SALT, noon_utc, snapshot_on
        from tests.test_target_and_features import cases_from, history_rows
        world = cases_from(tmp_path, history_rows(days=95) + history_rows(days=95, service="Street Light Outage", neighborhood="Roxbury", id_base=50000))
        store = OpsStore(tmp_path / "ops")
        base = policy(released_recipe="service_curve_daily")
        pipeline.bootstrap(store, snapshot_on(world, 0), salt=SALT, now_utc=noon_utc(0), model_version="v1", recipe="service_curve_daily", policy=base)
        first = pipeline.active_pointer(store)["current"]["bundle_id"]

        # The same file again, nothing changed: nothing is rebuilt.
        pipeline.daily(store, snapshot_on(world, 0), salt=SALT, now_utc=noon_utc(0) + pd.Timedelta(hours=1), trigger="simulation", policy=pipeline.merged_policy(store, base))
        assert pipeline.active_pointer(store)["current"]["bundle_id"] == first and pipeline.active_pointer(store)["previous"] is None

        # The operator holds an issue type back. The same file again: this time the bundle is rebuilt and put in service.
        pipeline.limit_service(store, "Pothole", reason="Off by 12 points for two weeks.", by="Yash", now_utc=noon_utc(0) + pd.Timedelta(hours=2))
        pipeline.daily(store, snapshot_on(world, 0), salt=SALT, now_utc=noon_utc(0) + pd.Timedelta(hours=2), trigger="simulation", policy=pipeline.merged_policy(store, base))
        pointer = pipeline.active_pointer(store)
        assert pointer["current"]["bundle_id"] != first and pointer["previous"]["bundle_id"] == first, "the bundle before the edit is kept for rollback"
        now = {s["name"]: s["status"] for s in pipeline.load_active(store).options["services"]}
        assert now["Pothole"] == "limited" and now["Street Light Outage"] == "supported"
        assert len(pipeline.read_registry(store)) > 0 and len(store.read_json(pipeline.APPLIED)["snapshots"]) == 1, "the file itself is still applied only once"

        # Running it yet again changes nothing more.
        again = pointer["current"]["bundle_id"]
        pipeline.daily(store, snapshot_on(world, 0), salt=SALT, now_utc=noon_utc(0) + pd.Timedelta(hours=3), trigger="simulation", policy=pipeline.merged_policy(store, base))
        assert pipeline.active_pointer(store)["current"]["bundle_id"] == again

        # Returning the model must never implicitly lift a current hold.
        with pytest.raises(BundleError, match="restrictions"):
            pipeline.rollback(store, noon_utc(0) + pd.Timedelta(hours=4), "test")
        assert pipeline.active_pointer(store) == pointer

        # Explicitly restoring the operator edit can issue a new eligible
        # bundle from the same snapshot without changing the evaluation.
        at = noon_utc(0) + pd.Timedelta(hours=5)
        pipeline.restore_service(store, "Pothole", reason="Reviewed fixture", by="Fixture", now_utc=at)
        pipeline.daily(store, snapshot_on(world, 0), salt=SALT, now_utc=at, trigger="simulation",
                       policy=pipeline.merged_policy(store, base), webhook_url="")
        versions = pipeline.active_pointer(store)
        assert versions["previous"]["bundle_id"] == again and versions["current"]["bundle_id"] != again
        assert Predictor(pipeline.load_active(store)).services["Pothole"]["status"] == "supported"
        assert len(store.read_json(pipeline.APPLIED)["snapshots"]) == 1

    def test_the_operator_cannot_release_forecasts_the_evaluation_withheld(self, tmp_path):
        store = OpsStore(tmp_path / "ops")
        pipeline.restore_service(store, "Pothole", reason="I would like forecasts.", by="Someone", now_utc=T("2027-01-05 15:00"))
        merged = pipeline.merged_policy(store, policy(forecasts_released=False))
        assert merged["forecasts_released"] is False
        assert apply_policy([entry("Pothole")], merged)[0]["status"] == "limited"

    def test_without_an_evaluation_and_without_edits_there_is_no_policy(self, tmp_path):
        assert pipeline.merged_policy(OpsStore(tmp_path / "ops"), None) is None

    def test_starting_the_service_with_an_unevaluated_recipe_is_refused(self, tmp_path, monkeypatch):
        from b311.ops import cli
        monkeypatch.setenv("B311_OPS_STORE", str(tmp_path / "ops"))
        monkeypatch.setattr(cli, "shown_policy", lambda store: policy(released_recipe="blend_slot_curve_joint_gbm"))
        monkeypatch.setattr(cli, "load_snapshot", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no data may be loaded before the refusal")))
        args = type("Args", (), {"recipe": "service_curve_daily", "snapshot": None, "model_version": None, "evaluation": None, "publish": None})()
        with pytest.raises(SystemExit) as refusal:
            cli.cmd_start(args)
        assert "never evaluated" in str(refusal.value) and "blend_slot_curve_joint_gbm" in str(refusal.value)
