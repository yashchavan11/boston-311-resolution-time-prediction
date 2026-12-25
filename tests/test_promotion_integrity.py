"""Adversarial checks for daily retries and manual promotion. Synthetic only."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from b311.bundle import BundleError
from b311.ops import cli, pipeline, promotion
from b311.ops import predictions as logs
from b311.ops.store import OpsStore
from tests.test_ops_pipeline import SALT, noon_utc, snapshot_on, started, world  # noqa: F401 - synthetic fixtures


def _budget_fixture(tmp_path):
    # No benchmark is run here. These are invented measurements for the validator.
    bundle = SimpleNamespace(folder=tmp_path, manifest_sha256="c" * 64, bundle_id="made-up", recipe="counts")
    evidence = dict(manifest_sha256=bundle.manifest_sha256, bundle_id=bundle.bundle_id, recipe=bundle.recipe,
                    concurrency=20, requests=240, failed_requests=0, serving_cpus=1, memory_limit_mb=512,
                    p95_ms=250, ready_seconds=15, memory_mb=400, refresh_seconds=600,
                    training_cores=4, training_seconds=1800)
    return bundle, evidence


@pytest.mark.parametrize("field,value", [("requests", 20), ("requests", 219), ("requests", 220.0),
                                          ("requests", True), ("concurrency", 20.0), ("concurrency", True),
                                          ("failed_requests", False), ("p95_ms", float("inf"))])
def test_budget_percentile_needs_a_supported_upper_tail_and_discrete_measurements(tmp_path, field, value):
    bundle, evidence = _budget_fixture(tmp_path)
    with pytest.raises(RuntimeError, match="budgets"):
        promotion.require_budget({**evidence, field: value}, bundle)


@pytest.mark.parametrize("size", [220, 221, 239, 240, 2000])
def test_every_admitted_nearest_rank_has_a_safe_tail(tmp_path, size):
    bundle, evidence = _budget_fixture(tmp_path)
    rank = (95 * size + 99) // 100
    assert min(rank - 1, size - rank) >= 11
    promotion.require_budget(dict(evidence, requests=size), bundle)


def comparison():
    n = 420
    rows = pd.DataFrame({"match_key": [f"invented-{k}" for k in range(n)],
                         "service": np.repeat(["first", "second"], n // 2)})
    for h in (1, 3, 7):
        rows[f"label_{h}d"] = np.repeat([1, 0], n // 2)
    model = rows[["match_key"]].copy()
    for col in promotion.FORECAST:
        model[col] = np.repeat([.75, .03], n // 2)
    return rows, model


def test_late_sorted_replay_does_not_scramble_the_service_gate():
    labels, replay = comparison()
    correct = pipeline._window_metrics(replay, labels)
    permuted = pipeline._window_metrics(replay.iloc[::-1].reset_index(drop=True), labels)
    assert correct == permuted and correct["services_over_limit"] == ["first"]
    assert correct["primary_brier"] == pytest.approx((.25**2 + .03**2) / 2)


@pytest.mark.parametrize("error", ["duplicate", "missing", "foreign", "unknown", "impossible",
                                   "no_support", "incoherent", "bad_label", "late", "misassigned", "empty"])
def test_no_selection_on_model_availability(error):
    labels, model = comparison()
    if error == "duplicate":
        model.loc[0, "match_key"] = model.match_key.iloc[-1]
    elif error == "missing":
        model = model.iloc[:-1]
    elif error == "foreign":
        model.loc[0, "match_key"] = "wrong"
    elif error == "unknown":
        model.loc[0, "closed_within_7d"] = np.nan
    elif error == "impossible":
        model.loc[0, "closed_within_7d"] = 1.1
    elif error == "no_support":
        model["status"] = "limited"
    elif error == "incoherent":
        model.loc[0, "closed_within_3d"] = .1
    elif error == "bad_label":
        labels.loc[0, "label_1d"] = 2
    elif error == "late":
        labels.loc[0, "label_7d"] = np.nan
    elif error == "misassigned":
        model["service"] = labels.service.to_numpy()[::-1]
    elif error == "empty":
        labels, model = labels.iloc[:0], model.iloc[:0]
    with pytest.raises(promotion.IncompleteComparison) as exc:
        pipeline._window_metrics(model, labels)
    assert "invented-" not in str(exc.value)


def test_failed_publication_can_retry_same_input_without_replaying_or_duplication(world, started, monkeypatch):
    old = pipeline.load_active(started)
    snapshot = snapshot_on(world, 1)
    with monkeypatch.context() as patch:
        def fault(*args, **kw):
            raise BundleError("diagnostic that must not leave the boundary")
        patch.setattr(pipeline, "_build_and_check", fault)
        a = pipeline.daily(started, snapshot, salt=SALT, now_utc=noon_utc(1))
        assert a["in_service"]["bundle_id"] == old.bundle_id
    assert started.read_json(pipeline.APPLIED)["snapshots"][-1]["activation_pending"]
    previous = logs.read_all(started, verify=True)
    current = pipeline.daily(started, snapshot, salt=SALT, now_utc=noon_utc(1) + pd.Timedelta(hours=1))
    assert current["in_service"]["bundle_id"] != old.bundle_id
    assert "release_check_failed" in current["alerts"]["cleared_this_run"]
    assert not started.read_json(pipeline.APPLIED)["snapshots"][-1]["activation_pending"]
    assert len(started.read_json(pipeline.APPLIED)["snapshots"]) == 2
    pd.testing.assert_frame_equal(previous, logs.read_all(started, verify=True))
    assert "diagnostic that" not in json.dumps(started.runs("daily_refresh"))
    assert "diagnostic that" not in json.dumps(started.read_lines("alerts/history.jsonl"))


def test_an_older_input_is_refused_even_after_a_successful_refresh(world, started):
    pipeline.daily(started, snapshot_on(world, 1), salt=SALT, now_utc=noon_utc(1))
    before = pipeline.active_pointer(started)
    with pytest.raises(ValueError, match="older"):
        pipeline.daily(started, snapshot_on(world, 0), salt=SALT, now_utc=noon_utc(2))
    assert pipeline.active_pointer(started) == before


def test_weekly_bootstrap_does_not_invent_perfect_quality_or_disclose_cells(world, started, tmp_path):
    end = snapshot_on(world, 0).data_end
    report = cli.weekly_report(started, end)
    assert report["recent_window"]["primary"]["primary_brier"] is None
    assert not report["by_opening_week"] and not report["by_service_recent_window"]
    path, = started.path("reports/quality").glob("*.md")
    assert "withheld" in path.read_text("utf-8")
    first = snapshot_on(world, 1)
    pipeline.daily(started, first, salt=SALT, now_utc=noon_utc(1))
    report = cli.weekly_report(started)
    assert report["forecasts"] is None
    assert "Pothole" not in json.dumps(report) and "Street Light" not in json.dumps(report)
    safe = started.read_json(pipeline.MONITORING)
    assert safe["cohorts"] == [] and safe["jobs"] == []
    assert "by_status" not in json.dumps(safe)
    assert safe["quality_recent_window"]["state"] == "insufficient or withheld"


@pytest.mark.parametrize("bad", ["name", "recipe", "identity", "gate", "pending", "incomplete"])
def test_a_changed_decision_or_new_champion_blocks_activation(bad):
    active = SimpleNamespace(recipe="test", bundle_id="source", manifest_sha256="a" * 64)
    report = {"name": "reviewed", "status": "awaiting_approval", "candidate_bundle_id": "reviewed+release",
              "candidate_manifest_sha256": "b" * 64, "recipe": "test", "same_recipe_as_champion": True,
              "champion": {"bundle_id": active.bundle_id, "manifest_sha256": active.manifest_sha256},
              "gates": dict.fromkeys(promotion.GATES, True), "recommendation": "verify_budget"}
    promotion.verify_report(report, active, "reviewed")
    if bad == "name":
        report["name"] = "other"
    if bad == "recipe":
        report["recipe"] = "different"
    if bad == "identity":
        active.manifest_sha256 = "c" * 64
    if bad == "gate":
        report["gates"]["P1_data_checks_passed"] = "true"
    if bad == "pending":
        report["status"] = "promoted"
    if bad == "incomplete":
        report["gates"].pop("P2_enough_requests")
    with pytest.raises(RuntimeError):
        promotion.verify_report(report, active, "reviewed")


def test_protected_window_cannot_use_the_old_replay_or_training_path(tmp_path, monkeypatch):
    store = OpsStore(tmp_path)
    monkeypatch.setattr(cli, "ops_store", lambda: store)
    manifest = {"snapshot_id": "example", "resources": [{"retrieved_at_utc": "2026-12-23T00:00:00Z"}]}
    monkeypatch.setattr(cli, "snapshot_store", lambda: SimpleNamespace(load_manifest=lambda _: manifest))
    def refusal(*args, **kwargs):
        pytest.fail("Protected input opened before date gate")
    monkeypatch.setattr(cli, "load_snapshot", refusal)
    monkeypatch.setattr(cli, "verify_snapshot", refusal)
    with pytest.raises(SystemExit, match="development-only"):
        cli.cmd_train(SimpleNamespace(snapshot="example"))
    with pytest.raises(SystemExit, match="backfilled"):
        cli.cmd_backfill(SimpleNamespace())


@pytest.mark.parametrize("value", ["", "../escape", "nested/name", "A:B", "..", " "])
def test_candidate_names_never_escape_the_review_directory(value):
    with pytest.raises(ValueError, match="candidate name"):
        promotion.candidate_name(value)
