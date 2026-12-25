"""Tests for the scheduled jobs: forecasts for real cases, reconciliation, scoring, alerts, release and rollback."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from b311.asof import as_of
from b311.bundle import BundleError
from b311.ops import pipeline, predictions as prediction_log, quality, scoring, training_guard
from b311.ops.pipeline import Snapshot, active_pointer, bootstrap, daily, load_active, read_registry, record_rejected_refresh, rollback
from b311.ops.store import OpsStore, Paused
from tests.test_adapters import new_row
from tests.test_target_and_features import cases_from, history_rows, stamp

T = pd.Timestamp
SALT = b"test-salt"
START = T("2026-10-10 08:30")


def noon_utc(day: int) -> pd.Timestamp:
    """The job runs at noon Boston time, after the City's morning export: 16:00 UTC in October, 17:00 once clocks go back."""
    local = START.normalize() + pd.Timedelta(days=day, hours=12)
    return local.tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("world")
    rows = history_rows(days=95) + history_rows(days=95, service="Street Light Outage", neighborhood="Roxbury", id_base=50000)
    return cases_from(tmp, rows)


def snapshot_on(world, day: int) -> Snapshot:
    view = as_of(world, START + pd.Timedelta(days=day))
    return Snapshot(f"snap-{day:02d}", f"hash-{day:02d}", noon_utc(day) - pd.Timedelta(minutes=30), view, checks_verified=True)


def invented_budget(report):
    """An invented boundary fixture. No real job may use this function as a measurement."""
    return {"manifest_sha256": report["candidate_manifest_sha256"], "bundle_id": report["candidate_bundle_id"],
            "recipe": report["recipe"], "serving_cpus": 1, "memory_limit_mb": 512, "ready_seconds": 15,
            "requests": 2000, "concurrency": 20, "p95_ms": 250, "memory_mb": 400, "failed_requests": 0,
            "training_seconds": 1800, "training_cores": 4, "refresh_seconds": 600}


@pytest.fixture
def started(world, tmp_path):
    store = OpsStore(tmp_path / "store")
    bootstrap(store, snapshot_on(world, 0), salt=SALT, now_utc=noon_utc(0), model_version="counting-v1", recipe="service_curve_daily")
    return store


class TestBootstrap:
    def test_existing_cases_are_registered_but_not_forecast(self, world, started):
        registry = read_registry(started)
        assert len(registry) == int((world["opened_at"] < START).sum())
        assert len(prediction_log.read_all(started)) == 0, "no bundle was in service when these cases were opened"
        pointer = active_pointer(started)
        assert pointer["current"]["model_version"] == "counting-v1" and pointer["previous"] is None
        assert load_active(started).recipe == "service_curve_daily"

    def test_cannot_be_started_twice(self, world, started):
        with pytest.raises(RuntimeError):
            bootstrap(started, snapshot_on(world, 0), salt=SALT, now_utc=noon_utc(0), model_version="counting-v1", recipe="service_curve_daily")


class TestDaily:
    def test_new_cases_get_one_stored_forecast_each(self, world, started):
        summary = daily(started, snapshot_on(world, 1), salt=SALT, now_utc=noon_utc(1), trigger="simulation")
        forecasts = prediction_log.read_all(started, verify=True)
        opened = pd.to_datetime(forecasts["opened_at"])
        # Cases opened after the first bundle went into service (noon on day 0) and before the day-1 data cutoff.
        expected = world[(world["opened_at"] >= START.normalize() + pd.Timedelta(hours=12)) & (world["opened_at"] < START + pd.Timedelta(days=1))]
        assert len(forecasts) == len(expected) > 0 and forecasts["match_key"].is_unique
        assert (forecasts["model_version"] == "counting-v1").all() and (forecasts["status"] == "supported").all()
        assert forecasts[prediction_log.PROBABILITY_COLUMNS].notna().all().all()
        assert set(forecasts["kind"]) <= {prediction_log.BEFORE_OUTCOME, prediction_log.AFTER_OUTCOME}
        assert summary["forecasts_stored"]["total"] == len(forecasts) and summary["trigger"] == "simulation"
        log = [s for s in started.runs("daily_refresh")[0]["steps"] if s["step"] == "forecasts"][0]
        assert log["skipped_before_start"] is bool(((world["opened_at"] >= START) & (world["opened_at"] < START.normalize() + pd.Timedelta(hours=12))).any())
        assert "opened_before_any_bundle_was_in_service" not in log and "by_kind" not in log
        assert not forecasts.astype(str).apply(lambda c: c.str.contains("BCS-")).any().any(), "no case number in the forecast log"

    def test_forecast_comes_from_the_bundle_in_service_when_the_case_was_opened(self, world, started):
        first = active_pointer(started)["current"]["bundle_id"]
        daily(started, snapshot_on(world, 1), salt=SALT, now_utc=noon_utc(1))
        second = active_pointer(started)["current"]["bundle_id"]
        daily(started, snapshot_on(world, 2), salt=SALT, now_utc=noon_utc(2))
        forecasts = prediction_log.read_all(started)
        opened = pd.to_datetime(forecasts["opened_at"])
        switch = START.normalize() + pd.Timedelta(days=1, hours=12)            # the day-1 bundle went into service at noon
        assert first != second
        assert (forecasts.loc[opened < switch, "bundle_id"] == first).all() and (forecasts.loc[opened >= switch, "bundle_id"] == second).all()
        assert (opened >= switch).any() and (opened < switch).any()
        assert active_pointer(started)["previous"]["bundle_id"] == second

    def test_same_snapshot_delivered_twice_changes_nothing(self, world, started):
        daily(started, snapshot_on(world, 1), salt=SALT, now_utc=noon_utc(1))
        before = prediction_log.read_all(started); registry = read_registry(started); pointer = active_pointer(started)
        summary = daily(started, snapshot_on(world, 1), salt=SALT, now_utc=noon_utc(1) + pd.Timedelta(hours=1))
        pd.testing.assert_frame_equal(before, prediction_log.read_all(started))
        pd.testing.assert_frame_equal(registry, read_registry(started))
        assert active_pointer(started) == pointer
        assert started.runs("daily_refresh")[0]["steps"][0]["note"].startswith("this snapshot was applied before")
        assert len(started.read_json("registry/applied.json")["snapshots"]) == 2

    def test_kind_depends_on_whether_the_case_was_open_when_first_seen(self, world, started):
        daily(started, snapshot_on(world, 1), salt=SALT, now_utc=noon_utc(1))
        forecasts = prediction_log.read_all(started).merge(read_registry(started)[["match_key", "open_at_first_seen"]], on="match_key")
        assert (forecasts.loc[forecasts["open_at_first_seen"], "kind"] == prediction_log.BEFORE_OUTCOME).all()
        assert (forecasts.loc[~forecasts["open_at_first_seen"], "kind"] == prediction_log.AFTER_OUTCOME).all()
        assert (~forecasts["open_at_first_seen"]).any(), "hand-offs within hours are already closed when first seen"

    def test_stored_forecasts_cannot_be_rewritten(self, world, started):
        daily(started, snapshot_on(world, 1), salt=SALT, now_utc=noon_utc(1))
        entry = started.read_lines(prediction_log.INDEX)[0]
        again = prediction_log.read_all(started).head(3).assign(closed_within_7d=0.123)
        assert prediction_log.append(started, again, "tamper")["stored"] == 0, "a case already forecast by this model is skipped"
        path = started.path(entry["file"])
        path.write_bytes(path.read_bytes() + b"x")
        with pytest.raises(ValueError):
            prediction_log.read_all(started, verify=True)

    def test_scores_use_only_mature_answers_and_the_first_closure(self, world, started):
        for day in range(1, 13):
            summary = daily(started, snapshot_on(world, day), salt=SALT, now_utc=noon_utc(day))
        data_end = snapshot_on(world, 12).data_end
        labelled = scoring.with_labels(prediction_log.read_all(started), read_registry(started), data_end,
                                       observed_at_utc=snapshot_on(world, 12).retrieved_at_utc)
        age = (data_end - pd.to_datetime(labelled["opened_at"])).dt.total_seconds() / 86400
        for h in (1, 3, 7, 14):
            known = labelled[f"label_{h}d"].notna()
            assert (known == (age >= h)).all(), "an answer is known exactly when the case is old enough, whatever happened to it"
        assert labelled["label_14d"].isna().all() and labelled["label_7d"].notna().any()
        # history_rows: 3 of 6 cases close after 2 days, 1 after 10 days, 1 is handed off, 1 never closes.
        mature = labelled[labelled["label_7d"].notna()]
        assert mature["label_3d"].mean() == pytest.approx(0.5, abs=0.06) and mature["label_1d"].mean() == 0.0
        card = scoring.scorecard(labelled, by=[])
        seven = card[card["horizon_days"] == 7].iloc[0]
        assert seven["scored"] + seven["pending"] == len(labelled) and seven["pending"] > 0
        assert abs(seven["gap"]) < 0.05, "the counting model is calibrated on a steady stream"
        cohorts = pd.DataFrame(summary["cohorts"])
        assert {"opened_week", "kind", "horizon_days", "scored", "pending"} <= set(cohorts.columns)
        assert summary["observation"]["share_already_closed_when_first_seen"] == pytest.approx(1 / 6, abs=0.05)

    def test_a_rewritten_closure_does_not_change_the_score(self, world, started, tmp_path):
        for day in range(1, 6):
            daily(started, snapshot_on(world, day), salt=SALT, now_utc=noon_utc(day))
        data_end = snapshot_on(world, 5).data_end
        before = scoring.with_labels(prediction_log.read_all(started), read_registry(started), data_end,
                                    observed_at_utc=snapshot_on(world, 5).retrieved_at_utc)
        # The City now reopens every case it had closed in the last days.
        view = snapshot_on(world, 6).cases.copy()
        recent = view["is_closed"].astype(bool) & (view["opened_at"] >= START)
        view.loc[recent, "is_closed"] = False; view.loc[recent, "closed_at"] = pd.NaT; view.loc[recent, "closed_at_utc"] = pd.NaT
        view["closure_class"] = view["closure_class"].astype(object); view.loc[recent, "closure_class"] = "not_closed"
        summary = daily(started, Snapshot("snap-06", "hash-06", noon_utc(6), view), salt=SALT, now_utc=noon_utc(6))
        after = scoring.with_labels(prediction_log.read_all(started), read_registry(started), data_end,
                                    observed_at_utc=snapshot_on(world, 5).retrieved_at_utc)
        common = before.merge(after, on="match_key", suffixes=("_before", "_after"))
        assert len(common) == len(before)
        for h in (1, 3):
            a, b = common[f"label_{h}d_before"], common[f"label_{h}d_after"]
            assert ((a == b) | (a.isna() & b.isna())).all()
        seen_closed = snapshot_on(world, 5).cases
        seen_closed = int((seen_closed["is_closed"].astype(bool) & (seen_closed["opened_at"] >= START)).sum())
        assert summary["source"]["cases_total"] == len(view)
        assert read_registry(started)["times_reopened"].sum() == seen_closed > 0, "only a case that had been seen closed can be seen reopening"


class TestReleaseAndRollback:
    def test_a_bundle_that_fails_its_check_is_never_put_in_service(self, world, started, monkeypatch):
        champion = active_pointer(started)["current"]["bundle_id"]

        def broken(_predictor):
            raise BundleError("a later horizon is less likely than an earlier one")
        monkeypatch.setattr(pipeline, "release_check", broken)
        summary = daily(started, snapshot_on(world, 1), salt=SALT, now_utc=noon_utc(1))
        assert active_pointer(started)["current"]["bundle_id"] == champion, "the previous bundle keeps serving"
        assert "release_check_failed" in [a["id"] for a in summary["alerts"]["open"]]
        assert len(prediction_log.read_all(started)) > 0, "forecasts for new cases were still stored"
        monkeypatch.undo()
        summary = daily(started, snapshot_on(world, 2), salt=SALT, now_utc=noon_utc(2))
        assert active_pointer(started)["current"]["bundle_id"] != champion
        assert "release_check_failed" in summary["alerts"]["cleared_this_run"] and not summary["alerts"]["open"]

    def test_rollback_returns_to_the_previous_bundle(self, world, started):
        first = active_pointer(started)["current"]["bundle_id"]
        with pytest.raises(BundleError):
            rollback(started, noon_utc(0), "nothing to go back to")
        daily(started, snapshot_on(world, 1), salt=SALT, now_utc=noon_utc(1))
        second = active_pointer(started)["current"]["bundle_id"]
        entry = rollback(started, noon_utc(1) + pd.Timedelta(hours=1), "operator test")
        assert entry["bundle_id"] == first and active_pointer(started)["current"]["bundle_id"] == first and entry["withdrawn"] == second
        assert active_pointer(started)["previous"] is None, "the bundle that was left is not kept as a rollback target"
        with pytest.raises(BundleError):
            rollback(started, noon_utc(1) + pd.Timedelta(hours=2), "a second rollback must not lead back to the withdrawn bundle")
        history = started.read_lines(pipeline.HISTORY)
        assert [h["bundle_id"] for h in history] == [first, second, first] and history[-1]["reason"].startswith("rollback")
        again = pipeline.activate_by_id(started, second, noon_utc(1) + pd.Timedelta(hours=3), "operator chose it by name")
        assert again["bundle_id"] == second and active_pointer(started)["previous"]["bundle_id"] == first
        with pytest.raises(BundleError):
            pipeline.activate_by_id(started, "no-such-bundle", noon_utc(1), "typo")

    def test_rejected_refresh_changes_nothing_and_raises_an_alert(self, world, started):
        pointer = active_pointer(started); registry = read_registry(started)
        out = record_rejected_refresh(started, "new_system: file lost 40% of its rows", noon_utc(1), trigger="simulation")
        assert out["still_serving"] == pointer["current"]["bundle_id"] and out["alerts_raised"] == ["refresh_rejected"] and out["sent"] == 1
        assert active_pointer(started) == pointer
        pd.testing.assert_frame_equal(registry, read_registry(started))
        run = started.runs("daily_refresh")[0]
        assert run["status"] == "failed" and run["error"] == "refresh rejected"
        summary = daily(started, snapshot_on(world, 1), salt=SALT, now_utc=noon_utc(1))
        assert "refresh_rejected" in summary["alerts"]["cleared_this_run"]
        assert "job_failed" in [a["id"] for a in summary["alerts"]["open"]], "the run after a failure says so once"

    def test_pause_switch_stops_the_job(self, world, started):
        started.pause("manual hold")
        with pytest.raises(Paused):
            daily(started, snapshot_on(world, 1), salt=SALT, now_utc=noon_utc(1))
        assert len(prediction_log.read_all(started)) == 0
        started.resume()
        daily(started, snapshot_on(world, 1), salt=SALT, now_utc=noon_utc(1))
        assert len(prediction_log.read_all(started)) > 0


class TestAlerts:
    def test_rules_need_enough_cases(self):
        assert quality.evaluate_rules({"calibration_off": {"value": 0.2, "count": 999}}) == []
        fired = quality.evaluate_rules({"calibration_off": {"value": 0.2, "count": 1000}, "calibration_drifting": {"value": 0.2, "count": 1000}})
        assert [a["id"] for a in fired] == ["calibration_off"] and fired[0]["severity"] == "critical"
        assert quality.evaluate_rules({"calibration_drifting": {"value": 0.06, "count": 5000}})[0]["severity"] == "warning"
        assert quality.evaluate_rules({"calibration_drifting": {"value": 0.05, "count": 5000}}) == []
        assert quality.evaluate_rules({"coverage_drop": {"value": 0.7, "count": 600}})[0]["id"] == "coverage_drop"
        assert quality.evaluate_rules({"coverage_drop": {"value": 0.9, "count": 600}}) == []
        assert quality.evaluate_rules({"source_stale": {"value": 49.0, "count": 0}})[0]["id"] == "source_stale"
        assert quality.evaluate_rules({"source_stale": {"value": 27.0, "count": 0}}) == []

    def test_alert_is_raised_once_and_cleared_once(self, tmp_path):
        store = OpsStore(tmp_path)
        alert = quality.evaluate_rules({"source_stale": {"value": 60.0, "count": 0}})
        first = quality.update_alerts(store, alert, "r1")
        second = quality.update_alerts(store, alert, "r2")
        third = quality.update_alerts(store, [], "r3")
        assert len(first["raised"]) == 1 and second["raised"] == [] and len(second["open"]) == 1
        assert second["open"][0]["first_raised_at_utc"] == first["open"][0]["first_raised_at_utc"]
        assert len(third["cleared"]) == 1 and third["open"] == [] and len(store.read_lines("alerts/history.jsonl")) == 1

    def test_test_alert_is_clearly_labelled(self, tmp_path):
        store = OpsStore(tmp_path)
        alert = quality.evaluate_rules({"source_stale": {"value": 60.0, "count": 0}})
        out = quality.deliver(store, alert, test=True, webhook_url="")
        assert out["sent"] == 1 and not out["webhook_configured"]
        assert store.read_lines("alerts/outbox.jsonl")[0]["text"].startswith("TEST ALERT, no action needed.")

    def test_stability_index(self):
        rng = np.random.default_rng(0)
        a = rng.beta(5, 2, 5000)
        assert quality.population_stability(a, rng.beta(5, 2, 5000)) < 0.02
        assert quality.population_stability(a, rng.beta(2, 5, 5000)) > 0.25

    def test_stale_source_raises_an_alert_in_the_daily_job(self, world, started):
        summary = daily(started, snapshot_on(world, 1), salt=SALT, now_utc=noon_utc(1) + pd.Timedelta(days=3))
        assert "source_stale" in [a["id"] for a in summary["alerts"]["open"]] and summary["source"]["age_hours"] > 48


# ---------------------------------------------------------------------------
# Candidates and promotion
# ---------------------------------------------------------------------------

def quick_rows(days, per_day=6, id_base=80000):
    """A second service whose cases all close after three hours."""
    rows = []
    start = T("2026-08-01 09:30:00")
    for d in range(days):
        for i in range(per_day):
            opened = start + pd.Timedelta(days=d, hours=i)
            rows.append(new_row(f"BCS-{id_base + d * per_day + i:08d}", stamp(opened), stamp(opened + pd.Timedelta(hours=3)),
                                service_name="Needle Pickup", case_topic="Needle Pickup", neighborhood="Roxbury"))
    return rows


@pytest.fixture(scope="module")
def long_run(tmp_path_factory):
    """Monitoring started on 10 October and run daily for 45 days, on two services that close at very different speeds."""
    tmp = tmp_path_factory.mktemp("long")
    # One case a day at 08:29:30, so that the newest event in every morning's file is the moment the file was cut.
    # The live bundle describes the data up to just after its newest event; with this, that is 08:30, as in a replay.
    heartbeat = [new_row(f"BCS-{95000 + d:08d}", stamp(T("2026-08-01 08:29:30") + pd.Timedelta(days=d)), service_name="Other", case_topic="Other")
                 for d in range(140)]
    world = cases_from(tmp, history_rows(days=140) + quick_rows(140) + heartbeat)
    store = training_guard.synthetic_store(tmp / "store", snapshots=[snapshot_on(world, d) for d in (45, 46)])
    bootstrap(store, snapshot_on(world, 0), salt=SALT, now_utc=noon_utc(0), model_version="counting-v1", recipe="service_curve_daily")
    for day in range(1, 46):
        daily(store, snapshot_on(world, day), salt=SALT, now_utc=noon_utc(day), trigger="simulation")
    return world, store


class TestCandidates:
    @pytest.fixture(autouse=True)
    def small_window(self, monkeypatch):
        monkeypatch.setattr(pipeline, "MIN_WINDOW_REQUESTS", 150)
        monkeypatch.setattr(scoring, "SERVICE_MIN_CASES", 50)

    def test_too_few_matured_requests_means_no_training(self, long_run, monkeypatch):
        world, store = long_run
        monkeypatch.setattr(pipeline, "MIN_WINDOW_REQUESTS", 10**6)
        report = pipeline.train_candidate(store, training_guard.synthetic_snapshot(store, "snap-45"), name="too-early", recipe="service_curve_daily", now_utc=noon_utc(45), trigger="simulation")
        assert report["status"] == "not_trained" and report["recommendation"] == "wait" and "are needed" in report["reason"]

    def test_a_worse_candidate_is_rejected_and_nothing_changes(self, long_run):
        world, store = long_run
        before = active_pointer(store)
        # One curve for everything, where the two services close at very different speeds.
        report = pipeline.train_candidate(store, training_guard.synthetic_snapshot(store, "snap-45"), name="one-curve", recipe="overall_curve", now_utc=noon_utc(45), trigger="simulation")
        assert report["recommendation"] == "reject" and report["status"] == "awaiting_approval"
        assert not report["gates"]["P3_not_worse_than_champion_by_more_than_1pct"] and not report["gates"]["P3_not_worse_than_simple_baseline"]
        m = report["metrics"]
        assert m["challenger_replayed"]["primary_brier"] > 2 * m["champion_as_logged"]["primary_brier"]
        assert m["champion_as_logged"]["cases"] == m["challenger_replayed"]["cases"] == m["simple_baseline_replayed"]["cases"] >= 150
        assert m["champion_as_logged"]["primary_brier"] == pytest.approx(m["simple_baseline_replayed"]["primary_brier"], abs=1e-9), \
            "the champion is the simple baseline here, and its logged forecasts equal an on-time replay"
        assert active_pointer(store) == before
        with pytest.raises(RuntimeError):
            pipeline.approve_promotion(store, "one-curve", approved_by="Yash", now_utc=noon_utc(45))
        assert active_pointer(store) == before
        decision = pipeline.decline_promotion(store, "one-curve", declined_by="Yash", reason="worse than the model in service", now_utc=noon_utc(45))
        assert decision["declined_by"] == "Yash" and store.read_json("candidates/one-curve/report.json")["status"] == "declined"

    def test_training_failure_leaves_the_service_untouched(self, long_run):
        world, store = long_run
        before = active_pointer(store)

        def broken(recipe, cases, cutoff):
            raise MemoryError("out of memory while fitting")
        with pytest.raises(MemoryError):
            pipeline.train_candidate(store, training_guard.synthetic_snapshot(store, "snap-45"), name="crashes", recipe="service_curve_daily", now_utc=noon_utc(45), fit=broken)
        assert active_pointer(store) == before
        assert store.runs("candidate_training")[0]["status"] == "failed"

    def test_a_good_candidate_waits_for_approval_then_is_promoted(self, long_run, monkeypatch):
        world, store = long_run
        before = active_pointer(store)["current"]
        report = pipeline.train_candidate(store, training_guard.synthetic_snapshot(store, "snap-45"), name="counting-v2", recipe="service_curve_daily", now_utc=noon_utc(45), trigger="simulation")
        assert report["recommendation"] == "verify_budget" and all(report["gates"].values()) and report["same_recipe_as_champion"]
        assert active_pointer(store)["current"] == before, "a recommendation does not promote anything"
        with pytest.raises(RuntimeError):
            pipeline.approve_promotion(store, "counting-v2", approved_by="  ", now_utc=noon_utc(45))
        receipt = invented_budget(report)
        store.pause("invented review pause")
        try:
            with pytest.raises(Paused):
                pipeline.approve_promotion(store, "counting-v2", approved_by="reviewer", now_utc=noon_utc(45),
                                           post_check=lambda: True, budget=receipt)
            assert active_pointer(store)["current"] == before
        finally:
            store.resume()
        # An operator may pause while the reviewed bundle is being installed.
        original = pipeline.promotion.require_budget

        def pause_after_budget(*args):
            original(*args)
            store.pause("invented late pause")

        try:
            with monkeypatch.context() as window:
                window.setattr(pipeline.promotion, "require_budget", pause_after_budget)
                with pytest.raises(Paused):
                    pipeline.approve_promotion(store, "counting-v2", approved_by="reviewer", now_utc=noon_utc(45),
                                               post_check=lambda: True, budget=receipt)
            assert active_pointer(store)["current"] == before
        finally:
            store.resume()
        original_merge = pipeline.merged_policy
        reads = []

        def changed_on_install(*args):
            allowed = original_merge(*args)
            reads.append(True)
            if len(reads) > 1:
                allowed = dict(allowed or {}, forecasts_released=False)
            return allowed

        with monkeypatch.context() as window:
            window.setattr(pipeline, "merged_policy", changed_on_install)
            with pytest.raises(RuntimeError, match="policy changed during installation"):
                pipeline.approve_promotion(store, "counting-v2", approved_by="reviewer", now_utc=noon_utc(45),
                                           post_check=lambda: True, budget=receipt)
        assert active_pointer(store)["current"] == before
        with pytest.raises(RuntimeError, match="stale"):
            pipeline.approve_promotion(store, "counting-v2", approved_by="Yash", now_utc=noon_utc(48), budget=receipt)
        assert active_pointer(store)["current"] == before
        for bad in (None, dict(receipt, manifest_sha256="wrong"), dict(receipt, memory_mb=401),
                    dict(receipt, p95_ms=251), dict(receipt, failed_requests=1), dict(receipt, training_seconds=1801)):
            with pytest.raises(RuntimeError, match="budgets"):
                pipeline.approve_promotion(store, "counting-v2", approved_by="Yash", now_utc=noon_utc(45),
                                           override_reason="cannot bypass gates", budget=bad)
            assert active_pointer(store)["current"] == before
        # A second directory must never become the chosen bundle.
        stray = store.path("candidates", "counting-v2", "000_wrong")
        stray.mkdir()
        (stray / "manifest.json").write_text("{}", encoding="utf-8")
        outcome = pipeline.approve_promotion(store, "counting-v2", approved_by="Yash", now_utc=noon_utc(45) + pd.Timedelta(hours=1),
                                             post_check=lambda: True, budget=receipt)
        assert outcome["activated"] == report["candidate_bundle_id"]
        now = active_pointer(store)
        assert not outcome["rolled_back"] and now["current"]["model_version"] == "counting-v2" and now["previous"]["bundle_id"] == before["bundle_id"]
        assert "approved by Yash" in now["current"]["reason"]
        assert store.read_json("candidates/counting-v2/report.json")["status"] == "promoted"
        # The next daily refresh keeps the promoted model and only updates the state.
        summary = daily(store, snapshot_on(world, 46), salt=SALT, now_utc=noon_utc(46), trigger="simulation")
        assert summary["in_service"]["model_version"] == "counting-v2"
        latest = prediction_log.read_all(store)
        assert (latest.loc[pd.to_datetime(latest["opened_at"]) >= START.normalize() + pd.Timedelta(days=45, hours=13), "model_version"] == "counting-v2").all()

    def test_failed_check_after_promotion_brings_the_old_bundle_back(self, long_run):
        world, store = long_run
        before = active_pointer(store)["current"]
        report = pipeline.train_candidate(store, training_guard.synthetic_snapshot(store, "snap-46"), name="counting-v3", recipe="service_curve_daily", now_utc=noon_utc(46), trigger="simulation")
        def broken_probe():
            raise TimeoutError("the smoke test raised")
        outcome = pipeline.approve_promotion(store, "counting-v3", approved_by="Yash", now_utc=noon_utc(46) + pd.Timedelta(hours=2),
                                             post_check=broken_probe, budget=invented_budget(report))
        assert outcome["rolled_back"] and outcome["serving"] == before["bundle_id"]
        assert active_pointer(store)["current"]["bundle_id"] == before["bundle_id"]
        assert store.read_json("candidates/counting-v3/report.json")["status"] == "rolled_back"

    def test_pause_during_confirmation_takes_the_policy_checked_return_path(self, long_run):
        _, store = long_run
        before = active_pointer(store)["current"]
        report = pipeline.train_candidate(store, training_guard.synthetic_snapshot(store, "snap-46"),
                                          name="counting-paused", recipe="service_curve_daily",
                                          now_utc=noon_utc(46), trigger="simulation")

        def stop_during_readback():
            store.pause("invented pause at confirmation")
            return True

        try:
            outcome = pipeline.approve_promotion(store, "counting-paused", approved_by="reviewer",
                                                 now_utc=noon_utc(46) + pd.Timedelta(hours=2),
                                                 post_check=stop_during_readback, budget=invented_budget(report))
            assert outcome["rolled_back"] and outcome["serving"] == before["bundle_id"]
            assert active_pointer(store)["current"]["bundle_id"] == before["bundle_id"]
            assert store.read_json("candidates/counting-paused/report.json")["status"] == "rolled_back"
            assert store.paused()
        finally:
            store.resume()

    def test_a_different_recipe_is_never_recommended_for_direct_promotion(self, long_run):
        world, store = long_run
        report = pipeline.train_candidate(store, training_guard.synthetic_snapshot(store, "snap-46"), name="slots-v1", recipe="curve_daily_time_slot", now_utc=noon_utc(46), trigger="simulation")
        assert report["recommendation"] in ("shadow_first", "reject") and not report["same_recipe_as_champion"]
