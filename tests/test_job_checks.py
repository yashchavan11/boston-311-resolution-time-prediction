"""Offline checks of command outcomes, live-version evidence and signal delivery."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import pytest

from b311.ops import job_checks as gate, source_evidence

NOW = datetime(2026, 12, 24, 20, tzinfo=timezone.utc)
RECIPE = "blend_slot_curve_joint_gbm"
BASE = "https://example.invalid"


def published(*, at=NOW):
    source = at - timedelta(hours=4)
    cutoff = source.astimezone(gate.BOSTON).replace(tzinfo=None)
    key = "example+" + cutoff.strftime("%Y%m%dT%H%M") + "+deadbeef"
    expected = {"model_version": "example", "recipe": RECIPE, "bundle_id": key, "data_cutoff": str(cutoff)}
    expected["manifest_sha256"] = "deadbeef" * 8
    serving = {"resident_interface": gate.INTERFACE, "serving_sha256": gate.serving_digest(), "data_origin": "city",
               "manifest_sha256": expected["manifest_sha256"]}
    ready = {"status": "ready", "model_version": "example", "bundle_id": key, "data_age_hours": 4., **serving,
             "data_cutoff_boston_time": cutoff.isoformat(), **dict.fromkeys(gate.SIGNALS, False)}
    floor = {"forecasts_released": True, "released_recipe": RECIPE, "longest_horizon_days": 30,
             "limited_services": ["Illegal Graffiti"], "labelled_horizons": [30]}
    policy = {"forecasts_released": True, "released_recipe": RECIPE, "longest_horizon_days": 30,
              "limited_services": {"Illegal Graffiti": None}, "horizon_notes": {"30": "pending"}}
    model = {**expected, **serving, "data_cutoff_boston_time": cutoff.isoformat(),
             "enforced_floor": floor, "release_policy": policy,
             "provenance": {"snapshot_id": (source + timedelta(minutes=1)).strftime("%Y%m%dT%H%M%SZ")}}
    return expected, ready, model


def proof(at=NOW):
    expected, _, model = published(at=at)
    snapshot = model["provenance"]["snapshot_id"]
    stamp = datetime.strptime(snapshot, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    return source_evidence.SourceProof(expected["manifest_sha256"], snapshot, "fake-resource",
                                       stamp - timedelta(seconds=30), stamp + timedelta(minutes=1),
                                       stamp + timedelta(minutes=2), datetime.fromisoformat(expected["data_cutoff"]))


@pytest.fixture
def local_receipt(monkeypatch):
    monkeypatch.setattr(gate, "local_source", lambda *a, **kw: proof())


@pytest.mark.parametrize("command", [*gate.hosted.COMMANDS, None, "", "unknown"])
def test_only_explicit_success_and_documented_incidents_can_advance(command):
    decide = lambda code: gate.disposition(command, code)
    assert all(decide(c) == "refused" for c in ("", "1", "-1", "137", "255", "00", " 0", "0 ", None, 0, 2, False))
    assert (decide("0") == "publish") == (command in {"daily", "start", "approve", "rollback", "activate"})
    assert (decide("0") == "persist") == (command in {"weekly-report", "decline", "limit", "restore", "pause", "resume"})
    assert (decide("0") == "no_write") == (command in {"status", "test-alert"})
    assert decide("2") == ("incident" if command in {"daily", "approve"} else "refused")
    assert decide("3") == ("paused" if command == "daily" else "refused")


@pytest.mark.parametrize("signal", gate.SIGNALS)
@pytest.mark.parametrize("wrong", [None, True, 0, "false"])
def test_health_flag_must_be_explicitly_false(signal, wrong):
    expected, ready, model = published()
    ready[signal] = wrong
    with pytest.raises(gate.Refused):
        gate.assess(expected, ready, model, NOW, source=proof())


@pytest.mark.parametrize("value", ["", "wrong", None])
@pytest.mark.parametrize("field", ["model_version", "bundle_id", "data_cutoff_boston_time", "resident_interface",
                                   "serving_sha256", "manifest_sha256", "data_origin"])
def test_both_endpoints_must_agree_with_the_signed_choice(field, value):
    for target in [1, 2]:
        args = published()
        args[target][field] = value
        with pytest.raises((gate.Refused, ValueError)):
            gate.assess(*args, NOW, source=proof())


def test_happy_path_and_source_calendar_boundary_use_boston_time():
    assert gate.assess(*published(), NOW, source=proof()) == NOW.date()
    start = datetime(2026, 12, 25, 2, 45, tzinfo=timezone.utc)
    assert gate.assess(*published(at=start), start, source=proof(start)) == NOW.date()
    assert gate.assess(*published(at=start), start, source=proof(start)) != start.date()
    for when in (datetime(2026, 11, 1, 8, tzinfo=timezone.utc), datetime(2026, 3, 8, 10, tzinfo=timezone.utc)):
        expected, ready, model = published(at=when)
        assert gate.assess(expected, ready, model, when, source=proof(when)) == when.astimezone(gate.BOSTON).date()


@pytest.mark.parametrize("bad", [None, -1., 0, 4.25, "4", float("inf"), float("nan"), True, 49])
def test_missing_inconsistent_and_excessive_age_cannot_be_current(bad):
    expected, ready, model = published()
    ready["data_age_hours"] = bad
    with pytest.raises(gate.Refused):
        gate.assess(expected, ready, model, NOW, source=proof())


@pytest.mark.parametrize("field,value", [("forecasts_released", False), ("limited_services", []),
                                         ("released_recipe", "other"), ("longest_horizon_days", 60)])
def test_floor_and_actual_policy_are_required(field, value):
    for block in ["enforced_floor", "release_policy"]:
        expected, ready, model = published()
        model[block][field] = value
        with pytest.raises(gate.Refused):
            gate.assess(expected, ready, model, NOW, source=proof())


@pytest.mark.parametrize("signal", ["label", "note", "future", "early", "timezone", "size"])
def test_source_clock_warning_and_identifiers_cannot_be_absent(signal):
    expected, ready, model = published()
    if signal == "label":
        model["enforced_floor"]["labelled_horizons"] = []
    elif signal == "note":
        model["release_policy"]["horizon_notes"] = {}
    elif signal == "future":
        model["provenance"]["snapshot_id"] = "20261225T000000Z"
    elif signal == "early":
        model["provenance"]["snapshot_id"] = "20261223T230000Z"
    elif signal == "size":
        model["bundle_id"] = expected["bundle_id"] = ready["bundle_id"] = "b"*2049
    else:
        model["data_cutoff_boston_time"] += "Z"
    with pytest.raises(gate.Refused):
        gate.assess(expected, ready, model, NOW, source=proof())


def test_activation_needs_consistent_observations_across_refresh():
    expected, ready, model = published()
    replies = iter([ready, model, {**ready, "rolled_back": True}, ready, model, ready])
    elapsed, calls = [0], []
    def ask(path):
        calls.append(path)
        return next(replies)
    day = gate.wait_for_activation(expected, ask, source=proof(), clock=lambda: NOW, pause=elapsed.append, deadline=lambda: sum(elapsed))
    assert calls == ["/readyz", "/api/v1/model", "/readyz"] * 2
    assert day == NOW.date() and elapsed == [0, 15]
    with pytest.raises(gate.Refused):
        gate.wait_for_activation(expected, lambda _: {}, patience=0, source=proof())


def test_arbitrary_error_is_redacted(monkeypatch, capsys):
    def fail(*args):
        raise RuntimeError("made-up operator content")
    monkeypatch.setattr(gate, "run", fail)
    assert gate.main(["verify"]) == 1
    out = capsys.readouterr()
    assert "unconfirmed" in out.out and "made-up" not in out.out and not out.err


@pytest.mark.parametrize("url", ["", "http://example.invalid", BASE + "/path", BASE + "?q=one",
                                 BASE + "#fragment", "https://user:pass@example.invalid", BASE + ":1234"])
def test_receiver_rejects_non_origin_destinations_before_network(url):
    with pytest.raises(gate.Refused):
        gate.receiver(url)
    with pytest.raises(gate.Refused):
        gate._NoRedirect().redirect_request(None)


def decision_env(tmp_path, expected, cmd="daily", code="0"):
    state = tmp_path / "state"
    target = tmp_path / "target"
    target.mkdir()
    (target / gate.POINTER).write_text(json.dumps(expected), encoding="utf8")
    receipt = state / gate.ROTATION
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps({"version": 1, "offered": {gate.POINTER: gate.pointer_digest(expected)}}), encoding="utf8")
    return {"INPUT_COMMAND": cmd, "EXIT_CODE": code, "B311_PUBLISH_DIR": str(target), "B311_OPS_STORE": str(state),
            "B311_STATE_REPO": "example/state", "B311_PUBLIC_REPO": "example/state", "B311_PUBLIC_TOKEN": "fixture",
            "B311_SERVICE_URL": BASE, "GITHUB_OUTPUT": str(tmp_path / "result")}


def test_ordinary_success_requires_state_readback_the_right_target_and_an_active_choice(monkeypatch, tmp_path, local_receipt):
    expected, _, _ = published()
    env = decision_env(tmp_path, expected)
    monkeypatch.setattr(gate.hosted, "save_state", lambda _: {"state": "uploaded"})
    with pytest.raises(gate.Refused):
        gate.run("save", env)
    monkeypatch.setattr(gate.hosted, "save_state", lambda _: {"restore_verified": True})
    gate.run("save", env)
    calls = []
    monkeypatch.setattr(gate.hosted, "publish_bundle", lambda _: calls.append(True) or {"published": expected["bundle_id"]})
    for change in ({"B311_PUBLIC_REPO": "elsewhere"}, {"B311_PUBLIC_TOKEN": ""}, {"EXIT_CODE": "2"}):
        with pytest.raises(gate.Refused):
            gate.run("publish", {**env, **change})
    assert not calls
    gate.run("publish", env)
    assert calls == [True]
    (Path(env["B311_PUBLISH_DIR"]) / gate.POINTER).write_text("{}", encoding="utf8")
    with pytest.raises(gate.Refused):
        gate.run("publish", env)
    assert calls == [True]


def test_status_incident_and_crash_paths_do_not_acknowledge(monkeypatch, tmp_path):
    env = decision_env(tmp_path, published()[0])
    def forbidden(*args):
        pytest.fail("Unexpected storage or monitor call")
    for function in ("save_state", "publish_bundle", "heartbeat"):
        monkeypatch.setattr(gate.hosted, function, forbidden)
    for command, code in (("status", "0"), ("daily", "1"), ("daily", "3"), ("daily", "137"), ("approve", "2"),
                          ("daily", "2"), ("start", "2"), ("test-alert", "0")):
        current = {**env, "INPUT_COMMAND": command, "EXIT_CODE": code}
        todo = ["verify", "publish", "archive", "heartbeat"]
        if code != "2" or command == "start":
            todo.append("save")
        for task in todo:
            with pytest.raises(gate.Refused):
                gate.run(task, current)


def test_no_current_signal_before_the_new_day_is_available_or_after_midnight(tmp_path, monkeypatch, local_receipt):
    expected, ready, model = published()
    env = decision_env(tmp_path, expected)
    check = gate.wait_for_activation
    monkeypatch.setattr(gate, "wait_for_activation", lambda *a, **kw: check(*a, **kw, patience=0))
    monkeypatch.setattr(gate, "now", lambda: NOW)
    monkeypatch.setattr(gate, "receiver", lambda base: lambda path: ready if path == "/readyz" else model)
    gate.run("verify", env)
    output = Path(env["GITHUB_OUTPUT"])
    assert output.read_text().strip() == "confirmed=2026-12-24"
    verified = {**env, "CONFIRMED_DAY": "2026-12-24"}
    sent = []
    monkeypatch.setattr(gate.hosted, "heartbeat", lambda _: sent.append(True) or {"heartbeat": "sent"})
    gate.run("heartbeat", verified)
    assert sent == [True]
    monkeypatch.setattr(gate.hosted, "heartbeat", lambda _: {"heartbeat": "not sent"})
    with pytest.raises(gate.Refused):
        gate.run("heartbeat", verified)
    output.unlink()
    morning = NOW + timedelta(hours=19)
    ready["data_age_hours"] = 23.
    monkeypatch.setattr(gate, "now", lambda: morning)
    gate.run("verify", env)
    assert not output.exists()
    with pytest.raises(gate.Refused):
        gate.run("heartbeat", verified)
    ready["data_age_hours"] = 28.
    monkeypatch.setattr(gate, "now", lambda: NOW + timedelta(days=1))
    with pytest.raises(gate.Refused):
        gate.run("verify", env)
    assert not output.exists()


def test_private_archive_check_has_no_writer_credentials_and_wrong_identity_stops(tmp_path, monkeypatch, local_receipt):
    from b311.serving import fetch
    expected, _, _ = published()
    env = decision_env(tmp_path, expected)
    seen = []
    monkeypatch.setattr(fetch, "verified_active_source", lambda pointer, **kw: seen.append(pointer["bundle_id"]) or proof())
    with pytest.raises(gate.Refused):
        gate.run("archive", env)
    assert not seen
    env.pop("B311_PUBLIC_TOKEN")
    gate.run("archive", env)
    assert seen == [expected["bundle_id"]]
    monkeypatch.setattr(fetch, "verified_active_source", lambda *args, **kwargs: None)
    with pytest.raises(gate.Refused):
        gate.run("archive", env)


def test_historical_archive_can_be_verified_but_cannot_confirm_a_publication(tmp_path, monkeypatch):
    import pandas as pd
    from fastapi.testclient import TestClient
    from b311.release import build_bundle
    from b311.ops.publish import publish
    from b311.serving import fetch, predictor
    from b311.serving.app import create_app
    from b311.training import fit_recipe
    from tests.worlds import two_system_world

    stamp = pd.Timestamp("2026-10-21 15:00")
    source = two_system_world(tmp_path / "raw", new_start="2026-06-03 10:00:00", new_days=140)
    model, info = fit_recipe(RECIPE, source, stamp, n_rounds=3)
    path = tmp_path / "bundle"
    floor = Path(__file__).resolve().parents[1] / "b311" / "release_floor.json"
    monkeypatch.setattr(predictor, "FLOOR_FILE", floor)
    build_bundle(source, path, model_version="example", trained=model, as_of_time=stamp,
                 provenance={"trained_as_of": info["trained_as_of"], "snapshot_id": "20261021T190100Z"},
                 policy={"forecasts_released": True, "released_recipe": RECIPE, "longest_horizon_days": 30,
                         "limited_services": {"Illegal Graffiti": None}, "horizon_notes": {"30": "pending"}})
    target = tmp_path / "published"
    expected = publish(path, target, b"synthetic")
    monkeypatch.setattr(fetch, "private_release_reader", lambda *a, **kw: fetch.folder_reader(target))
    assert fetch.verify_active_release(expected["bundle_id"], env={
        "B311_STATE_REPO": "example/state", "B311_BUNDLE_RELEASE": "test", "B311_STATE_READ_TOKEN": "fixture",
        "B311_BUNDLE_KEY": "synthetic"})
    fixed = datetime(2026, 10, 21, 19, 30, tzinfo=timezone.utc)
    env = {"B311_STATE_REPO": "example/state", "B311_BUNDLE_RELEASE": "test", "B311_STATE_READ_TOKEN": "fixture",
           "B311_BUNDLE_KEY": "synthetic"}
    assert fetch.verified_active_source(expected, resource_id="res-new", published_utc=fixed, now_utc=fixed, env=env) is None
    with TestClient(create_app(path, start_refresher=False, settings={}, now=lambda: stamp + pd.Timedelta(minutes=30))) as api:
        def read(route):
            return api.get(route).json()
        assert gate.wait_for_activation(expected, read, clock=lambda: fixed, patience=0, integrity_only=True) is None
        with pytest.raises(gate.Refused):
            gate.wait_for_activation(expected, read, clock=lambda: fixed, patience=0)
