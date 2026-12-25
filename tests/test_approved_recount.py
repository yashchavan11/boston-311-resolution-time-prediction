"""Private recount gates on generated data, a local signed fixture and fake transfers."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pandas as pd
import pytest
import requests

from b311 import snapshot
from b311.ops import approved_recount as gate, hosted, pipeline, publish
from b311.release import build_bundle
from b311.serving import fetch, predictor
from b311.training import fit_recipe
from tests.test_snapshot import catalog
from tests.test_source_evidence import City
from tests.test_source_projection import encode
from tests.worlds import new_rows, two_system_world

BASE = pd.Timestamp("2026-10-20 15:00")
NOW = datetime(2026, 10, 21, 19, 5, tzinfo=timezone.utc)
START = "2026-06-03 10:00:00"
KEY = b"synthetic signing material for offline fixtures"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return json.dumps(value, sort_keys=True).encode("ascii")


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded(value))


def forbidden(*args, **kwargs):
    pytest.fail("An unauthorized operation was attempted")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(requests.sessions.Session, "send", forbidden)
    monkeypatch.setattr(snapshot.requests, "Session", forbidden)
    for name in ("daily", "bootstrap", "activate", "train_candidate", "read_registry"):
        monkeypatch.setattr(pipeline, name, forbidden)
    monkeypatch.setattr(gate.cli, "load_snapshot", forbidden)
    monkeypatch.setattr(gate.cli, "fit_recipe", forbidden)
    monkeypatch.setattr(pipeline.prediction_log, "read_all", forbidden)
    # Restore the actual checked-in floor when the general synthetic suite
    # has disabled it. The operation must validate both the hash and policy.
    monkeypatch.setattr(predictor, "FLOOR_FILE", gate.FLOOR)
    monkeypatch.setattr(gate, "datetime", SimpleNamespace(now=lambda tz: NOW))


@pytest.fixture(scope="module")
def signed(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic_predecessor")
    # A pre-projection inventory with deliberately no blob on disk.
    prior = {"source_key": "new_system", "family": "new_system", "resource_id": "res-new",
             "row_count": 1700, "sha256": digest(b"earlier invented observations"),
             "size_bytes": 170000, "download_host": "data.boston.gov", "retrieved_at_utc": "2026-10-20T19:02:00Z",
             "catalog_last_modified": "2026-10-20T18:55:00"}
    old = {"snapshot_id": "20261020T190100Z", "status": "complete", "resources": [prior],
           "started_at_utc": "2026-10-20T19:01:00Z", "finished_at_utc": "2026-10-20T19:02:01Z",
           "dataset": {"dataset_name": "311-service-requests", "dataset_id": "dataset-id"},
           "content_hash": snapshot.content_hash([prior])}
    provenance = {"snapshot_id": old["snapshot_id"], "snapshot_content_hash": old["content_hash"]}
    policy = {"forecasts_released": True, "released_recipe": gate.RECIPE,
              "longest_horizon_days": 30, "horizon_notes": {"30": "Pending"},
              "limited_services": {"Illegal Graffiti": None, "Earlier hold": None}}
    # Fit a small stand-in before testing the recount. Only this fixture
    # constructs trees. A live approval does not authorize this model.
    source = two_system_world(root / "generated", new_start=START, new_days=140)
    learner, info = fit_recipe(gate.RECIPE, source, BASE, n_rounds=3)
    provenance.update(trained_as_of=info["trained_as_of"])
    folder = root / "bundle"
    build_bundle(source, folder, model_version="offline-test", trained=learner, as_of_time=BASE,
                 policy=policy, provenance=provenance, evaluation={"summary": "invented metadata"},
                 created_at_utc="2026-10-20T19:05:00Z")
    target = root / "announced"
    pointer = publish.publish(folder, target, KEY)
    return old, folder, target, pointer


def daily_metadata(ops, active, inventory, *, later=False, alerts=()):
    """Legacy daily_refresh activation or unchanged-input no-op, without registry rows."""
    when = datetime.fromisoformat(inventory["finished_at_utc"]) + timedelta(minutes=2)
    run = when.strftime("%Y%m%dT%H%M%SZ") + "-abcdef"
    started = when.strftime("%Y-%m-%dT%H:%M:%SZ")
    finished = (when + timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    opened = [{"id": name, "severity": gate.quality.RULES[name]["severity"], "run_id": run,
               "first_raised_at_utc": started, "last_seen_at_utc": started, "detail": "fixture only"}
              for name in alerts]
    result = {"snapshot_id": inventory["snapshot_id"], "new_data": not later, "what_may_be_shown_changed": False,
              "alerts_open": list(alerts), "critical_alerts": [a["id"] for a in opened if a["severity"] == "critical"]}
    if later:
        steps = [{"step": "registry", "note": "this snapshot was applied before; nothing to do"}]
    else:
        result["bundle_id"] = active["bundle_id"]
        steps = [{"step": "registry"}, {"step": "forecasts"}, {"step": "activate", **active}]
    job = {"run_id": run, "job": "daily_refresh", "status": "succeeded", "trigger": "schedule",
           "started_at_utc": started, "sequence": 123, "finished_at_utc": finished, "result": result, "steps": steps}
    stamp = inventory["resources"][0]["retrieved_at_utc"]
    monitor = {"run_id": run, "trigger": job["trigger"], "generated_at_utc": started, "paused": False,
               "source": {"snapshot_id": inventory["snapshot_id"], "retrieved_at_utc": str(pd.Timestamp(stamp).tz_localize(None))},
               "in_service": active, "alerts": {"open": opened, "raised_this_run": list(alerts), "cleared_this_run": []}}
    path = ops / "runs" / "daily_refresh" / (run + ".json")
    write(path, job)
    write(ops / "alerts" / "open.json", opened)
    write(ops / pipeline.MONITORING, monitor)
    return path, job, monitor


@pytest.fixture
def world(signed, tmp_path, monkeypatch):
    inventory, predecessor, target, pointer = signed
    ops, inventories, scratch = [tmp_path / x for x in ("ops", "snapshots", "scratch")]
    scratch.mkdir()
    folder = pointer["bundle_id"].replace("+", "_")
    installed = ops / "bundles" / folder
    installed.mkdir(parents=True)
    shutil.copyfile(predecessor / "manifest.json", installed / "manifest.json")
    local = {k: pointer[k] for k in ("bundle_id", "manifest_sha256", "recipe", "model_version", "data_cutoff")}
    current = {"folder": folder, "activated_at_utc": "2026-10-20T19:04:01Z", **local}
    write(ops / pipeline.ACTIVE, {"current": current, "previous": None})
    write(inventories / "runs" / inventory["snapshot_id"] / "manifest.json", inventory)
    (inventories / "LATEST").write_text(inventory["snapshot_id"], encoding="ascii")
    write(ops / pipeline.APPLIED, {"snapshots": [{"snapshot_id": inventory["snapshot_id"],
          "content_hash": inventory["content_hash"], "applied_at_utc": current["activated_at_utc"]}]})
    daily_metadata(ops, current, inventory)
    env = {"B311_OPS_STORE": str(ops), "B311_SNAPSHOT_STORE": str(inventories),
           "B311_LOADED_STATE": str(tmp_path / "loaded"), "B311_STATE_REPO": "yashchavan11/boston-311-state",
           "B311_STATE_RELEASE": "staging-state", "GITHUB_RUN_ID": "231", "GITHUB_RUN_ATTEMPT": "1"}
    head = ["state-20261020T190500Z-offline-1.tar.gz.gpg", 100, 200]
    hosted._write_receipt(env, "loaded", 314, head)
    authorization = {"version": 1, "purpose": "private_filing_recount",
                     "evaluation_completion_sha256": digest(b"invented completion"),
                     "floor_sha256": digest(gate.FLOOR.read_bytes().replace(b"\r\n", b"\n")),
                     "announcement_sha256": digest((target / "ACTIVE.json").read_bytes()),
                     "archive_sha256": pointer["archive_sha256"]}
    receipt = encoded(authorization)
    monkeypatch.setattr(gate, "RECEIPT_SHA256", digest(receipt))
    params = dict(state_env=env, scratch=scratch, reader=fetch.folder_reader(target),
                  signing_key=KEY, receipt=receipt)
    return SimpleNamespace(params=params, env=env, old=inventory, ops=ops, inventories=inventories, current=current,
                           active=installed, scratch=scratch, target=target, authorization=authorization)


def fake_source(monkeypatch, *, published=None):
    before = catalog()
    before["result"]["resources"][2]["last_modified"] = published or "2026-10-21T18:59:35"
    city = City(before)
    rows = new_rows(start=START, days=140)
    # Cap this generated history at the invented publication, retaining
    # enough past openings to pass the unmodified eligibility checks.
    for row in rows:
        if row["close_date"] and row["close_date"] >= "2026-10-21 14:59:30":
            row.update(close_date="", case_status="In progress", closure_reason="")
    rows[-1].update(open_date="2026-10-21 14:59:30+00", close_date="", case_status="In progress", closure_reason="")
    city.routes[city.live] = encode(rows)
    monkeypatch.setattr(snapshot.requests, "Session", lambda: city)
    monkeypatch.setattr(snapshot, "utc_now", lambda: NOW)
    monkeypatch.setattr(gate, "datetime", SimpleNamespace(now=lambda tz: NOW))
    return city


def tree(root):
    return {path.relative_to(root): digest(path.read_bytes()) for path in root.rglob("*") if path.is_file()}


def test_manual_check_uses_only_the_verified_archive_and_leaves_state_alone(world):
    before = tree(world.ops), tree(world.inventories)
    model = gate.verified_predecessor(**world.params)
    assert model.recipe == gate.RECIPE and model.trees_text and model.evaluation == {}
    assert model.data_cutoff == BASE and model.folder.parent == world.scratch
    assert model.open_requests is None and before == (tree(world.ops), tree(world.inventories))


def test_recount_keeps_the_trees_preserves_holds_and_never_activates(world, monkeypatch, capsys):
    write(world.ops / pipeline.OPERATOR_POLICY, {"limited": {"Needle Pickup": "fixture"}, "restored": {"Earlier hold": "fixture"}})
    before = tree(world.ops), tree(world.inventories)
    city = fake_source(monkeypatch)
    model = gate.recount(**world.params)
    original = (world.scratch / "predecessor" / "model.txt").read_text(encoding="utf-8")
    assert model.trees_text == original and model.evaluation == {} and model.open_requests is None
    assert model.folder.is_relative_to(world.scratch) and model.data_cutoff == pd.Timestamp("2026-10-21 15:00")
    assert set(model.options["release_policy"]["limited_services"]) == {"Illegal Graffiti", "Needle Pickup", "Earlier hold"}
    assert predictor.Predictor(model).services["Needle Pickup"]["status"] == "limited"
    assert model.manifest["provenance"]["daily_source"]["clock_checked"] is True
    assert not city.catalogs and city.calls.count(city.live) == 1 and len(city.calls) == 3
    assert before == (tree(world.ops), tree(world.inventories))
    assert not list(world.scratch.rglob("ACTIVE.json"))
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("path", ["verified_predecessor", "recount"])
@pytest.mark.parametrize("fault", ["wrong_pin", "changed_bytes", "forged", "wrong_floor", "version", "purpose",
                                   "extra", "duplicate", "floor_off", "missing_restore", "wrong_run", "wrong_release",
                                   "unknown_state", "not_loaded", "paused", "pending", "manifest", "latest", "scratch"])
def test_preflight_refuses_before_asset_or_source_access(world, monkeypatch, path, fault, capsys):
    params = world.params
    params["reader"] = forbidden
    approval = world.authorization
    if fault == "wrong_pin":
        monkeypatch.setattr(gate, "RECEIPT_SHA256", "")
    elif fault == "changed_bytes":
        params["receipt"] += b"\n"
    elif fault in ("forged", "wrong_floor", "version", "purpose", "extra", "duplicate"):
        if fault == "forged":
            approval["evaluation_completion_sha256"] = "unsupported"
        if fault == "wrong_floor":
            approval["floor_sha256"] = "e" * 64
        if fault == "version":
            approval["version"] = True
        if fault == "purpose":
            approval["purpose"] = "other"
        if fault == "extra":
            approval["extra"] = True
        params["receipt"] = encoded(approval)
        if fault == "duplicate":
            params["receipt"] = b'{"version":1,' + params["receipt"][1:]
        monkeypatch.setattr(gate, "RECEIPT_SHA256", digest(params["receipt"]))
    elif fault == "floor_off":
        monkeypatch.setattr(predictor, "FLOOR_FILE", None)
    elif fault == "missing_restore":
        params["state_env"] = {}
    elif fault == "wrong_run":
        world.env["GITHUB_RUN_ATTEMPT"] = "2"
    elif fault == "wrong_release":
        world.env["B311_STATE_RELEASE"] = "service-state"
    elif fault == "unknown_state":
        world.env["B311_STATE_REPO"] = "unapproved/other"
    elif fault == "not_loaded":
        hosted._write_receipt(world.env, "loading", 314)
    elif fault == "paused":
        write(world.ops / "PAUSE", {"reason": "fixture"})
    elif fault == "pending":
        write(world.ops / pipeline.OPERATOR_POLICY, {"limited": [], "restored": {}})
    elif fault == "manifest":
        (world.active / "manifest.json").write_bytes(b"changed")
    elif fault == "latest":
        (world.inventories / "LATEST").write_text("../escaped", encoding="ascii")
    else:
        (world.scratch / "occupied").write_text("existing", encoding="ascii")
    with pytest.raises(gate.RecountRefused):
        getattr(gate, path)(**params)
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("fault", ["unsigned", "announcement", "archive", "rotated", "exception", "paused", "inventory"])
def test_no_stale_fallback_or_unverified_model(world, fault, capsys):
    original = world.params["reader"]
    calls = []

    def read(name, limit):
        assert name != publish.FALLBACK
        calls.append(name)
        raw = original(name, limit)
        if fault == "exception":
            raise ValueError("untrusted detail")
        if fault == "paused" and name != publish.POINTER:
            write(world.ops / "PAUSE", {"held": True})
        if fault == "announcement" and name == publish.POINTER:
            return raw + b" "
        if fault == "archive" and name != publish.POINTER:
            return raw[::-1]
        if fault == "rotated" and calls.count(publish.POINTER) == 2:
            return raw + b" "
        return raw

    world.params["reader"] = read
    if fault == "unsigned":
        world.params["signing_key"] = b"invented, wrong value"
    if fault == "inventory":
        later = {**world.old, "snapshot_id": "20261021T190001Z"}
        write(world.inventories / "runs" / later["snapshot_id"] / "manifest.json", later)
        (world.inventories / "LATEST").write_text(later["snapshot_id"], encoding="ascii")
    with pytest.raises(gate.RecountRefused) as exc:
        gate.verified_predecessor(**world.params)
    assert "untrusted detail" not in str(exc.value)
    assert publish.FALLBACK not in calls and capsys.readouterr() == ("", "")


def test_manual_model_cannot_silently_ignore_a_new_operator_hold(world):
    write(world.ops / pipeline.OPERATOR_POLICY, {"limited": {"Pothole": "fixture"}, "restored": {}})
    with pytest.raises(gate.RecountRefused):
        gate.verified_predecessor(**world.params)


def test_a_future_catalog_cannot_start_a_recount(world, monkeypatch):
    city = fake_source(monkeypatch, published=(NOW + timedelta(days=1)).isoformat())
    monkeypatch.setattr(pipeline, "_build_and_check", forbidden)
    with pytest.raises(gate.RecountRefused):
        gate.recount(**world.params)
    assert city.live not in city.calls


@pytest.mark.parametrize("damage", ["recipe", "version", "cutoff", "missing_edits"])
def test_restore_metadata_cannot_contradict_the_signed_active_or_lose_the_operator_file(world, damage):
    if damage == "missing_edits":
        write(world.ops / pipeline.POLICY_HISTORY, {"synthetic": True})
    else:
        path = world.ops / pipeline.ACTIVE
        active = json.loads(path.read_bytes())
        current = active["current"]
        current[{"recipe": "recipe", "version": "model_version", "cutoff": "data_cutoff"}[damage]] = "changed"
        write(path, active)
    with pytest.raises(gate.RecountRefused):
        gate.recount(**world.params)


@pytest.mark.parametrize("damage", ["changed_trees", "new_hold", "paused"])
def test_changes_during_recount_cannot_escape_final_checks(world, monkeypatch, damage):
    fake_source(monkeypatch)
    build = pipeline._build_and_check

    def interrupted(*args, **kwargs):
        assert kwargs["trained"] is None and kwargs["recipe"] is None and kwargs["evaluation"] == {}
        folder, result = build(*args, **kwargs)
        if damage == "paused":
            write(world.ops / "PAUSE", {"held": True})
        elif damage == "new_hold":
            write(world.ops / pipeline.OPERATOR_POLICY, {"limited": {"Pothole": "fixture"}, "restored": {}})
        else:
            result.trees_text = "replacement"
        return folder, result

    monkeypatch.setattr(pipeline, "_build_and_check", interrupted)
    with pytest.raises(gate.RecountRefused):
        gate.recount(**world.params)


def test_no_fresh_source_can_change_the_previous_resource_identity(world, monkeypatch):
    city = fake_source(monkeypatch)
    city.catalogs[0]["result"]["resources"][2]["id"] = "replacement"
    monkeypatch.setattr(pipeline, "_build_and_check", forbidden)
    with pytest.raises(gate.RecountRefused):
        gate.recount(**world.params)
    assert city.live not in city.calls


def duplicate(world, *, alerts=()):
    earlier = world.old
    source = {**earlier["resources"][0], "retrieved_at_utc": "2026-10-20T20:02:00Z",
              "unchanged_since_previous": True, "previous_row_count": earlier["resources"][0]["row_count"]}
    current = {**earlier, "snapshot_id": "20261020T200100Z", "previous_snapshot_id": earlier["snapshot_id"],
               "resources": [source], "started_at_utc": "2026-10-20T20:01:00Z", "finished_at_utc": "2026-10-20T20:02:01Z"}
    target = world.inventories / "runs" / current["snapshot_id"] / "manifest.json"
    write(target, current)
    (world.inventories / "LATEST").write_text(current["snapshot_id"], encoding="ascii")
    path, job, monitor = daily_metadata(world.ops, world.current, current, later=True, alerts=alerts)
    return current, target, path, job, monitor


@pytest.mark.parametrize("mode", ["verified_predecessor", "recount"])
def test_a_later_noop_requires_and_uses_the_latest_proven_identical_inventory(world, monkeypatch, mode):
    current, _, _, _, monitor = duplicate(world, alerts=("forecast_drift",))
    # The historical pandas writer left missing metrics on unscored cohorts.
    monitor["cohorts"] = [{"scored": 0, "mean_forecast": float("nan"), "brier": float("nan")}]
    monitor["quality_recent_window"] = {"by_horizon": [{"scored": 0, "gap": float("nan")}]}
    write(world.ops / pipeline.MONITORING, monitor)
    if mode == "recount":
        fake_source(monkeypatch)
    before = tree(world.ops), tree(world.inventories)
    result = getattr(gate, mode)(**world.params)
    assert before == (tree(world.ops), tree(world.inventories))
    if mode == "recount":
        scratch_store = snapshot.SnapshotStore(world.scratch / "daily" / "snapshots")
        assert scratch_store.load_manifest()["previous_snapshot_id"] == current["snapshot_id"]
    else:
        assert result.manifest["provenance"]["snapshot_id"] == world.old["snapshot_id"]
    assert not (world.inventories / "blobs").exists()


@pytest.mark.parametrize("defect", ["changed_data", "missing_prior", "changed_rows", "changed_dataset", "resource",
                                    "duplicate_resource", "backwards", "carried", "loop", "row_claim", "changed_size"])
def test_duplicating_an_unverified_inventory_is_never_a_recovery(world, defect):
    latest, target, *_ = duplicate(world)
    source = latest["resources"][0]
    if defect == "changed_data":
        source["sha256"] = digest(b"other")
        latest["content_hash"] = snapshot.content_hash(latest["resources"])
    if defect == "missing_prior":
        (world.inventories / "runs" / world.old["snapshot_id"] / "manifest.json").unlink()
    if defect == "changed_rows":
        source["row_count"] += 100
        source["previous_row_count"] = source["row_count"]
    if defect == "changed_dataset":
        latest["dataset"] = {**latest["dataset"], "dataset_id": "different"}
    if defect == "resource":
        source["resource_id"] = "different"
    if defect == "duplicate_resource":
        latest["resources"].append(source.copy())
    if defect == "backwards":
        source["retrieved_at_utc"] = "2026-10-20T18:00:00Z"
    if defect == "carried":
        source["carried_over_from"] = world.old["snapshot_id"]
    if defect == "loop":
        latest["previous_snapshot_id"] = latest["snapshot_id"]
    if defect == "row_claim":
        source["unchanged_since_previous"] = False
    if defect == "changed_size":
        source["size_bytes"] += 1
    write(target, latest)
    with pytest.raises(gate.RecountRefused) as exc:
        gate.verified_predecessor(**world.params)
    assert exc.value.stage == "inventory"


@pytest.mark.parametrize("key,value", [
    ("activation_pending", True), ("activation_pending", 0), ("snapshot_id", "other"),
    ("content_hash", "bad"), ("retrieved_at_utc", "2026-10-18 10:00:00"),
])
def test_applied_tail_must_agree_with_the_original_signed_input(world, key, value):
    duplicate(world)
    path = world.ops / pipeline.APPLIED
    state = json.loads(path.read_bytes())
    state["snapshots"][-1][key] = value
    write(path, state)
    with pytest.raises(gate.RecountRefused) as exc:
        gate.recount(**world.params)
    assert exc.value.stage == "applied"


@pytest.mark.parametrize("wrong", ["absent", "failed", "paused", "error", "activation", "retry", "new", "policy",
                                    "wrong_id", "reused_id", "pending", "explicit_error", "simulation"])
def test_a_successful_noop_cannot_hide_a_failed_change_or_an_ambiguous_job(world, wrong):
    _, _, path, job, _ = duplicate(world)
    if wrong == "absent":
        path.unlink()
    if wrong in ("failed", "paused", "pending"):
        job["status"] = wrong
    if wrong == "error":
        job["error"] = "unverified detail"
    if wrong == "activation":
        job["steps"].append({"step": "activate", "failed": "unverified detail"})
    if wrong == "retry":
        job["result"]["bundle_id"] = world.current["bundle_id"]
    if wrong == "new":
        job["result"]["new_data"] = True
    if wrong == "policy":
        job["result"]["what_may_be_shown_changed"] = True
    if wrong == "wrong_id":
        job["result"]["snapshot_id"] = world.old["snapshot_id"]
    if wrong == "reused_id":
        job["run_id"] = "other"
    if wrong == "explicit_error":
        job["steps"][0]["failed"] = True
    if wrong == "simulation":
        job["trigger"] = "simulation"
    if wrong != "absent":
        write(path, job)
    with pytest.raises(gate.RecountRefused) as exc:
        gate.recount(**world.params)
    assert exc.value.stage == "prior_job" and "unverified detail" not in str(exc.value)


@pytest.mark.parametrize("alerts,stage", [
    (("service_unreachable",), "host_unreachable"),
    (("service_unreachable", "missing_fields"), "host_unreachable"),
    (("service_unreachable", "calibration_off"), "prior_critical"),
    (("source_stale",), "prior_critical"), (("release_check_failed",), "prior_critical"),
])
def test_every_prior_critical_blocks_even_the_authenticated_model(world, alerts, stage, capsys):
    duplicate(world, alerts=alerts)
    with pytest.raises(gate.RecountRefused) as exc:
        gate.recount(**world.params)
    assert exc.value.stage == stage and all(a not in str(exc.value) for a in alerts)
    assert capsys.readouterr() == ("", "")


def bind_suspended_host(world, monkeypatch, *, extra=()):
    *_, report = duplicate(world, alerts=("service_unreachable", *extra))
    report["service_probe"] = {"url": "https://retired.example.org", "reachable": False}
    write(world.ops / pipeline.MONITORING, report)
    restored = hosted._receipt(world.env)
    scope = "|".join(("pages-only", "private-state-restore", str(restored["release_id"]),
                      *map(str, restored["head"]), gate.RECEIPT_SHA256, report["service_probe"]["url"]))
    monkeypatch.setattr(gate, "STATIC_HANDOFF", digest(scope.encode()))
    return report


def test_verified_retired_host_is_only_for_the_separate_static_surface(world, monkeypatch):
    bind_suspended_host(world, monkeypatch)
    before = tree(world.ops), tree(world.inventories)
    model = gate.for_static_reader(**world.params, daily=False)
    assert model.recipe == gate.RECIPE and before == (tree(world.ops), tree(world.inventories))
    with pytest.raises(gate.RecountRefused) as failed:
        work = world.scratch.parent / "ordinary"
        work.mkdir()
        gate.verified_predecessor(**{**world.params, "scratch": work})
    assert failed.value.stage == "host_unreachable"


@pytest.mark.parametrize("fault", ["probe", "reachable", "unapproved", "extra_critical", "missing", "valid_id", "activation"])
def test_static_exception_is_bound_to_one_observation_and_no_other_failure(world, monkeypatch, fault):
    report = bind_suspended_host(world, monkeypatch, extra=("calibration_off",) if fault == "extra_critical" else ())
    if fault == "probe":
        report["service_probe"]["url"] = "https://different.example.org"
    if fault == "reachable":
        report["service_probe"]["reachable"] = True
    if fault == "unapproved":
        monkeypatch.setattr(gate, "STATIC_HANDOFF", "0" * 64)
    if fault == "missing":
        report.pop("service_probe")
    if fault == "valid_id":
        report["service_probe"]["bundle_id"] = world.current["bundle_id"]
    if fault == "activation":
        loaded = hosted._receipt(world.env)
        hosted._write_receipt(world.env, "loaded", loaded["release_id"] + 1, loaded["head"])
    write(world.ops / pipeline.MONITORING, report)
    with pytest.raises(gate.RecountRefused):
        gate.for_static_reader(**world.params, daily=False)


@pytest.mark.parametrize("damage", ["disagreement", "severity", "unknown", "duplicate", "run", "identity",
                                    "clock", "pause", "nonfinite", "scored_nan", "unknown_constant", "duplicate_key"])
def test_monitor_and_open_alerts_must_correspond_on_safe_metadata(world, damage):
    _, _, _, _, report = duplicate(world, alerts=("forecast_drift",))
    active = report["alerts"]["open"]
    path = world.ops / pipeline.MONITORING
    if damage == "disagreement":
        write(world.ops / "alerts" / "open.json", [])
    if damage == "severity":
        active[0]["severity"] = "critical"
    if damage == "unknown":
        active[0]["id"] = "unknown"
    if damage == "duplicate":
        active.append(active[0])
    if damage == "run":
        report["run_id"] = "other"
    if damage == "identity":
        report["in_service"] = {**report["in_service"], "manifest_sha256": "changed"}
    if damage == "clock":
        report["source"]["retrieved_at_utc"] = "2026-10-20 19:02:00"
    if damage == "pause":
        report["paused"] = 0
    if damage == "nonfinite":
        report["source"]["unrelated"] = float("nan")
    if damage == "scored_nan":
        report["cohorts"] = [{"scored": 300, "brier": float("nan")}]
    if damage == "unknown_constant":
        report["cohorts"] = [{"scored": 0, "brier": float("inf")}]
    write(path, report)
    if damage == "duplicate_key":
        path.write_bytes(b'{"paused":false,' + path.read_bytes()[1:])
    with pytest.raises(gate.RecountRefused) as exc:
        gate.verified_predecessor(**world.params)
    assert exc.value.stage in {"monitor", "prior_alerts"}


@pytest.mark.parametrize("cleared", [False, True])
def test_an_earlier_calibration_critical_requires_an_explicit_clearance(world, cleared):
    _, job, report = daily_metadata(world.ops, world.current, world.old, alerts=("calibration_off",))
    duplicate(world)
    if cleared:
        previous = report["alerts"]["open"][0]
        write(world.ops / "alerts" / "history.jsonl", {**previous, "cleared_at_utc": "2026-10-20T20:04:01Z"})
        assert gate.verified_predecessor(**world.params).bundle_id == world.current["bundle_id"]
    else:
        with pytest.raises(gate.RecountRefused) as exc:
            gate.verified_predecessor(**world.params)
        assert exc.value.stage == "prior_alerts"
