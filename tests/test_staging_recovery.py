"""Invented private recovery evidence only. No host, upload or alert delivery."""
from copy import deepcopy
from datetime import datetime, timezone
import json

import pandas as pd
import pytest

from b311.asof import as_of
from b311.dataset import mappings_hash, records_hash
from b311.ops import job_checks, pipeline, quality, source_evidence, staging_recovery as recovery
from b311.ops.store import OpsStore
from b311.serving import predictor
from b311.training import fit_recipe
from tests.test_source_evidence import fixture_source
from tests.worlds import two_system_world


NOW = datetime(2026, 10, 21, 19, 21, tzinfo=timezone.utc)
RECIPE = "blend_slot_curve_joint_gbm"
HOLDS = ["Illegal Graffiti", "Street Light Outage"]


def _approved(host, prior):
    scope = {
        "run_id": "12345678", "product_sha": "a" * 40, "writer_sha": "b" * 40,
        "host_pair_sha256": "9" * 64,
        "serving_sha256": job_checks.serving_digest(), "prior_manifest_sha256": prior.manifest_sha256,
        "prior_pointer_sha256": "c" * 64, "prior_state_sha256": "d" * 64,
        "model_sha256": prior.manifest["files"]["model.txt"]["sha256"], "host_state": host, "holds": HOLDS.copy(),
    }
    approval = {"owner": recovery._OWNER, "action": "recover-private-staging-once", "scope": deepcopy(scope),
                "approved_at_utc": "2026-10-21T18:30:00Z", "expires_at_utc": "2026-10-21T21:00:00Z"}
    context = {**scope, **dict.fromkeys(recovery._PREFLIGHT, True), "checked_at_utc": "2026-10-21T19:00:00Z",
               "actor": approval["owner"], "triggering_actor": approval["owner"], "run_attempt": "1",
               "event": "workflow_dispatch", "ref": "refs/heads/main", "repository_id": "1509376982",
               "repository": approval["owner"] + "/boston-311-state",
               "product_repository": approval["owner"] + "/boston-311-resolution-time-prediction",
               "state_release": "staging-state", "model_release": "staging-data",
               "paused": False, "pending_holds": [HOLDS[-1]], "prior_critical": []}
    return approval, context


def _observation(scope, draft):
    expected = draft["signed_choice"]
    verified = NOW.replace(minute=20)
    cutoff = datetime.fromisoformat(expected["data_cutoff"]).replace(tzinfo=job_checks.BOSTON)
    shared = {"resident_interface": job_checks.INTERFACE, "serving_sha256": scope["serving_sha256"],
              "data_origin": "city", "data_cutoff_boston_time": cutoff.replace(tzinfo=None).isoformat(),
              **{k: expected[k] for k in ("bundle_id", "manifest_sha256", "model_version")}}
    ready = {**shared, "status": "ready", "data_age_hours": round((verified - cutoff).total_seconds() / 3600, 1),
             **dict.fromkeys(job_checks.SIGNALS, False)}
    model = {**shared, "recipe": RECIPE, "enforced_floor": draft["floor"].copy(),
             "release_policy": deepcopy(draft["policy"]), "provenance": {"snapshot_id": draft["applied"]["snapshot_id"]}}
    source = source_evidence.from_manifest(draft["manifest"], expected["manifest_sha256"], now_utc=verified)
    day = job_checks.assess(expected, ready, model, verified, source=source)
    return {**dict.fromkeys(recovery._POST, True), "run_id": scope["run_id"], "ready_before": ready,
            "host_pair_sha256": scope["host_pair_sha256"],
            "ready_after": ready.copy(), "model": model, "activation_day": day.isoformat(), "verified_at_utc": verified,
            "page_sha": scope["product_sha"], "deployed_sha": scope["product_sha"],
            "active_pointer_sha256": draft["signed_pointer_sha256"], "final_pointer_sha256": draft["signed_pointer_sha256"],
            "catalog_published_utc": draft["catalog_published_utc"]}


@pytest.fixture(scope="module")
def examples(tmp_path_factory):
    """Produce the actual run, applied entry, active selection and projected quality records."""
    root = tmp_path_factory.mktemp("invented_recovery")
    floor = {"basis": "synthetic", "forecasts_released": True, "released_recipe": RECIPE, "limited_services": [HOLDS[0]],
             "longest_horizon_days": 30, "labelled_horizons": [30]}
    policy = {"forecasts_released": True, "released_recipe": RECIPE, "longest_horizon_days": 30,
              "limited_services": dict.fromkeys(HOLDS), "horizon_notes": {"30": "independent check pending"}}
    floor_path = root / "fixture-floor.json"
    floor_path.write_text(json.dumps(floor), encoding="utf-8")
    cases = two_system_world(root / "invented", new_start="2026-06-03 10:00:00", new_days=140)
    prior = pipeline.Snapshot("20261019T191000Z", "1" * 64, pd.Timestamp("2026-10-19 19:11"),
                              as_of(cases, pd.Timestamp("2026-10-19 15:00")), checks_verified=True)
    latest = pipeline.Snapshot("20261021T191000Z", "", pd.Timestamp("2026-10-21 19:11"),
                               as_of(cases, pd.Timestamp("2026-10-21 15:00")), checks_verified=True)
    latest.cases = latest.new_system.reset_index(drop=True)
    inventory, provenance = fixture_source(started=NOW.replace(minute=10), retrieved=NOW.replace(minute=11),
                                           published=NOW.replace(hour=18, minute=58), event=latest.data_end)
    resource = inventory["resources"][0]
    latest.content_hash = inventory["content_hash"]
    latest.source_evidence = provenance[source_evidence.FIELD]
    latest.source_evidence.update(mappings_hash=mappings_hash(), records_hash=records_hash(latest.cases))
    trees, _ = fit_recipe(RECIPE, prior.cases, pipeline.release_cutoff(prior), n_rounds=3)
    records = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(predictor, "FLOOR_FILE", floor_path)
        for host in ("suspended", "stale"):
            store = OpsStore(root / host, clock=lambda: NOW.replace(minute=13))
            synthetic = b"temporary-fixture-only"
            pipeline.bootstrap(store, prior, salt=synthetic, now_utc=prior.retrieved_at_utc, model_version="staging",
                               recipe=RECIPE, trained=trees, trigger="simulation", policy=policy)
            original = pipeline.load_active(store)
            approval, preflight = _approved(host, original)
            probe = ({"reachable": False} if host == "suspended" else
                     {"reachable": True, "active_publication": True, "degraded": False,
                      "data_age_hours": 49., "bundle_id": original.bundle_id})
            pipeline.daily(store, latest, salt=synthetic, now_utc=pd.Timestamp("2026-10-21 19:12"),
                           trigger="manual", service_probe=lambda: probe, webhook_url="", policy=policy)
            active = pipeline.active_pointer(store)
            selected = pipeline.load_active(store)
            run = store.runs("daily_refresh", limit=1)[0]
            assert run["result"]["critical_alerts"] == [recovery._CAUSE[host]]
            draft = {
                **dict.fromkeys(recovery._PREPARED, True), "command": "daily", "exit_code": "2", "run_id": preflight["run_id"],
                "prior_pointer_sha256": preflight["prior_pointer_sha256"], "prior_state_sha256": preflight["prior_state_sha256"],
                "saved": {"restore_verified": True, "monitoring_summary_stored": True,
                          "state": "state-20261021T191500Z-r12345678-1.tar.gz.gpg"},
                "signed_pointer_sha256": "3" * 64, "reviewed_pointer_sha256": "3" * 64,
                "signed_choice": {k: active["current"][k] for k in ("bundle_id", "manifest_sha256", "model_version", "recipe", "data_cutoff")},
                "active": active, "run": run, "monitoring": store.read_json(pipeline.MONITORING),
                "applied": store.read_json(pipeline.APPLIED)["snapshots"][-1], "manifest": selected.manifest,
                "resource": resource, "catalog_resource_id": resource["resource_id"], "catalog_published_utc": "2026-10-21T18:58:00Z",
                "checked_content_hash": latest.content_hash, "policy": selected.options["release_policy"], "floor": floor,
                "rollback_holds": HOLDS.copy(),
            }
            records[host] = approval, preflight, draft, _observation(preflight, draft)
    return records


@pytest.fixture
def sample(examples):
    return deepcopy(examples["suspended"])


@pytest.mark.parametrize("host", ["suspended", "stale"])
def test_only_matching_host_incidents_are_reviewable_and_the_normal_gate_is_unchanged(examples, host):
    args = deepcopy(examples[host])
    before = deepcopy(args)
    assert recovery.can_prepare(*args[:2], now_utc=NOW)
    assert recovery.can_recover(*args[:3], now_utc=NOW)
    assert recovery.confirmed(*args, now_utc=NOW)
    assert not recovery.confirmed(*args[:3], None, now_utc=NOW)
    assert job_checks.disposition("daily", "2") == "incident" and args == before


@pytest.mark.parametrize("field", [*recovery._PREFLIGHT, *recovery._SCOPE, "actor", "triggering_actor", "event",
                                   "ref", "repository", "repository_id", "product_repository", "state_release",
                                   "model_release", "run_attempt", "paused", "pending_holds", "prior_critical"])
def test_no_missing_replayed_or_mismatched_preflight(sample, field):
    sample[1][field] = 1 if field in recovery._PREFLIGHT else "wrong"
    assert not recovery.can_prepare(*sample[:2], now_utc=NOW)
    assert not recovery.can_recover(*sample[:3], now_utc=NOW)
    assert not recovery.confirmed(*sample, now_utc=NOW)


@pytest.mark.parametrize("field,bad", [("owner", "someone"), ("action", "approve"), ("expires_at_utc", NOW),
                                       ("approved_at_utc", "2026-10-21T19:50:00Z"), ("approved_at_utc", "2026-10-21")])
def test_identity_and_expiration_cannot_be_inferred(sample, field, bad):
    sample[0][field] = bad
    assert not recovery.can_prepare(*sample[:2], now_utc=NOW)


@pytest.mark.parametrize("field", recovery._PREPARED)
def test_no_partial_private_recovery(sample, field):
    del sample[2][field]
    assert not recovery.can_recover(*sample[:3], now_utc=NOW)


@pytest.mark.parametrize("critical", [k for k, rule in quality.RULES.items()
                                      if rule["severity"] == quality.CRITICAL and k != "service_unreachable"])
def test_simultaneous_nonhost_or_ambiguous_critical_blocks_even_a_successful_build(sample, critical):
    draft = sample[2]
    for key in ("critical_alerts", "alerts_open"):
        draft["run"]["result"][key].append(critical)
    draft["monitoring"]["alerts"]["open"].append({"id": critical, "severity": "critical"})
    assert not recovery.can_recover(*sample[:3], now_utc=NOW)


@pytest.mark.parametrize("path,bad", [
    ("command", "activate"), ("exit_code", "0"), ("exit_code", 2), ("exit_code", "137"),
    ("run.status", "failed"), ("run.trigger", "schedule"), ("run.result.new_data", False),
    ("run.result.what_may_be_shown_changed", True), ("run.result.alerts_open", []), ("run.steps", []),
    ("monitoring.run_id", "another"), ("monitoring.paused", True), ("monitoring.alerts.open", []),
    ("monitoring.service_probe.active_publication", True), ("monitoring.service_probe.degraded", True),
    ("saved.restore_verified", 1), ("saved.state", "state-20261021T191500Z-r999-1.tar.gz.gpg"),
    ("applied.activation_pending", True), ("applied.content_hash", "0" * 64), ("reviewed_pointer_sha256", "0" * 64),
    ("prior_state_sha256", None), ("prior_pointer_sha256", None), ("rollback_holds", [HOLDS[0]]),
    ("resource.carried_over_from", "old"), ("resource.columns", []), ("resource.projection_version", True),
    ("resource.schema.needs_review", True), ("resource.source_sha256", ""), ("resource.resource_id", "other"),
    ("resource.retrieved_at_utc", "2026-10-21T23:57:00Z"), ("catalog_published_utc", "2026-10-20T18:58:00Z"),
    ("manifest.model_version", "refit"), ("manifest.files.open_requests.json", {}),
    ("manifest.provenance.example_history", True), ("policy.limited_services", {HOLDS[0]: None}),
    ("policy.horizon_notes", {}), ("floor.forecasts_released", False), ("signed_choice.manifest_sha256", "f" * 64),
])
def test_damaged_or_out_of_scope_draft_cannot_progress(sample, path, bad):
    target = sample[2]
    fields = path.split(".", 2) if path.startswith("manifest.files.") else path.split(".")
    for key in fields[:-1]:
        target = target[key]
    target[fields[-1]] = bad
    assert not recovery.can_recover(*sample[:3], now_utc=NOW)
    assert not recovery.confirmed(*sample, now_utc=NOW)


def test_new_pending_hold_or_new_tree_bytes_require_a_separate_decision(sample):
    sample[1]["pending_holds"].append("Pothole")
    assert not recovery.can_prepare(*sample[:2], now_utc=NOW)
    sample[1]["pending_holds"].pop()
    sample[2]["manifest"]["files"]["model.txt"]["sha256"] = "0" * 64
    assert not recovery.can_recover(*sample[:3], now_utc=NOW)


def test_an_unresolved_earlier_failure_cannot_be_lost_by_a_later_run(sample):
    sample[1]["prior_critical"] = ["service_unreachable"]
    assert recovery.can_prepare(*sample[:2], now_utc=NOW)
    sample[1]["prior_critical"].append("release_check_failed")
    assert not recovery.can_recover(*sample[:3], now_utc=NOW)


@pytest.mark.parametrize("field,bad", [("reachable", False), ("degraded", True), ("active_publication", False),
                                       ("bundle_id", "other"), ("data_age_hours", 36), ("data_age_hours", float("nan"))])
def test_stale_recovery_requires_a_known_active_predecessor(examples, field, bad):
    approval, preflight, draft, _ = deepcopy(examples["stale"])
    draft["monitoring"]["service_probe"][field] = bad
    assert not recovery.can_recover(approval, preflight, draft, now_utc=NOW)


@pytest.mark.parametrize("field", [*recovery._POST, "activation_day", "active_pointer_sha256", "final_pointer_sha256",
                                   "deployed_sha", "page_sha", "verified_at_utc", "catalog_published_utc", "host_pair_sha256"])
def test_no_confirmation_from_partial_or_unrelated_observation(sample, field):
    sample[3][field] = "wrong"
    assert not recovery.confirmed(*sample, now_utc=NOW)


@pytest.mark.parametrize("view", ["ready_before", "ready_after"])
@pytest.mark.parametrize("field", [*job_checks.SIGNALS, "data_age_hours", "manifest_sha256", "serving_sha256",
                                   "bundle_id", "resident_interface", "data_origin", "data_cutoff_boston_time"])
def test_a_matching_id_cannot_hide_fallback_rollback_or_failure(sample, view, field):
    sample[3][view][field] = True if field in job_checks.SIGNALS else None
    assert not recovery.confirmed(*sample, now_utc=NOW)


def test_yesterdays_or_earlier_clock_cannot_be_reused(sample):
    for clock in (NOW.replace(tzinfo=None), NOW.replace(day=22), NOW.replace(hour=20)):
        assert not recovery.confirmed(*sample, now_utc=clock)
    sample[2]["monitoring"]["source"]["newest_event_boston_time"] = "2026-10-21 10:00:00"
    assert not recovery.can_recover(*sample[:3], now_utc=NOW)


def test_unknown_alerts_and_downgraded_severity_do_not_hide_incidents(sample):
    alarm = sample[2]["monitoring"]["alerts"]["open"][0]
    alarm["severity"] = "warning"
    assert not recovery.can_recover(*sample[:3], now_utc=NOW)
    alarm["id"] = "unrecognized"
    sample[2]["run"]["result"]["alerts_open"][0] = "unrecognized"
    assert not recovery.can_recover(*sample[:3], now_utc=NOW)
