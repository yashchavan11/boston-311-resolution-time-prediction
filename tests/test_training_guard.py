"""The training exception belongs to one invented process-local rehearsal."""

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import pandas as pd
import pytest

from b311.ops import cli, pipeline, simulate, training_guard as guard
from b311.ops.store import OpsStore
from b311.serving import predictor


def _snapshot(name="invented", date="2026-12-14"):
    return pipeline.Snapshot(name, "invented-hash", pd.Timestamp(date),
                             pd.DataFrame({"invented": [True, False]}), checks_verified=True)


def _unexpected(*args, **kwargs):
    pytest.fail("An authorization failure reached protected work")


class _NeverRead:
    def __getattribute__(self, name):
        _unexpected()


@pytest.mark.parametrize("trigger", ["manual", "schedule", "simulation", "invented"])
def test_no_marker_trigger_or_environment_can_authorize_an_ordinary_store(tmp_path, monkeypatch, trigger):
    store = OpsStore(tmp_path / "synthetic")
    store.write_json("simulation.json", {"approved": True})
    monkeypatch.setenv("B311_ALLOW_TRAINING", "true")
    monkeypatch.setenv("B311_TRIGGER", "simulation")
    for method in ("run", "path", "read_lines", "read_json", "write_json"):
        monkeypatch.setattr(store, method, _unexpected)
    with pytest.raises(guard.TrainingLocked):
        pipeline.train_candidate(store, _NeverRead(), name="invented", recipe="service_curve_daily",
                                 now_utc=None, fit=_unexpected, trigger=trigger)
    with pytest.raises(guard.TrainingLocked):
        pipeline.approve_promotion(store, "invented", approved_by="simulation", now_utc=None,
                                   budget=_NeverRead(), post_check=_unexpected, override_reason="invented")
    # A date before the reservation says nothing about the other contents
    # of a registry, or whether the input lineage was independently checked.
    with pytest.raises(guard.TrainingLocked):
        guard.require_training(store, _snapshot(date="2026-10-01"))


@pytest.mark.parametrize("injected", [False, True])
def test_production_commands_refuse_before_any_store_source_or_budget_access(tmp_path, monkeypatch, injected):
    for function in ("ops_store", "snapshot_store", "load_snapshot", "shown_policy", "publish_if_asked"):
        monkeypatch.setattr(cli, function, _unexpected)
    args = SimpleNamespace(snapshot="invented", recipe="service_curve_daily", name="synthetic",
                           budget=_NeverRead(), publish=_NeverRead(), by="example")
    if injected:
        args.reviewed_store = guard.synthetic_store(tmp_path / "fixture", snapshots=[_snapshot()])
    with pytest.raises(SystemExit, match="development-only"):
        cli.cmd_train(args)
    with pytest.raises(SystemExit, match="(?i)promotion"):
        cli.cmd_approve(args)


def test_constructor_never_adopts_or_changes_existing_state(tmp_path):
    root = tmp_path / "prior"
    root.mkdir()
    with pytest.raises(guard.TrainingLocked):
        guard.synthetic_store(root, snapshots=[_snapshot()])
    assert not list(root.iterdir())
    note = root / "keep"
    note.write_bytes(b"untouched")
    with pytest.raises(guard.TrainingLocked):
        guard.synthetic_store(root, snapshots=[_snapshot()])
    assert list(root.iterdir()) == [note] and note.read_bytes() == b"untouched"


def test_only_the_constructed_instance_can_use_the_exact_predeclared_input(tmp_path):
    snap = _snapshot()
    store = guard.synthetic_store(tmp_path / "fixture", snapshots=[snap])
    assert guard.synthetic_snapshot(store, snap.snapshot_id) is snap
    guard.require_training(store, snap)
    guard.require_review(store)
    assert not any(p.is_file() for p in store.root.rglob("*"))
    for other in (OpsStore(store.root), copy.copy(store)):
        with pytest.raises(guard.TrainingLocked):
            guard.require_training(other, snap)
        with pytest.raises(guard.TrainingLocked):
            guard.require_review(other)
    for different in (_NeverRead(), _snapshot(), copy.copy(snap)):
        with pytest.raises(guard.TrainingLocked):
            guard.require_training(store, different)
    with pytest.raises(guard.TrainingLocked):
        guard.synthetic_snapshot(store, "different")
    with pytest.raises(guard.TrainingLocked):
        store.path("../outside")


@pytest.mark.parametrize("field", ["snapshot_id", "content_hash", "retrieved_at_utc", "checks_verified",
                                   "replaced-frame", "edited-values", "changed-columns"])
def test_replacing_or_editing_the_fixture_invalidates_it_before_job_creation(tmp_path, field):
    snap = _snapshot()
    store = guard.synthetic_store(tmp_path / "fixture", snapshots=[snap])
    if field == "replaced-frame":
        snap.cases = snap.cases.copy()
    elif field == "edited-values":
        snap.cases.iloc[0, 0] = False
    elif field == "changed-columns":
        snap.cases.columns = ["changed"]
    else:
        setattr(snap, field, None)
    with pytest.raises(guard.TrainingLocked):
        pipeline.train_candidate(store, snap, name="example", recipe="service_curve_daily",
                                 now_utc=pd.Timestamp("2026-12-15"))
    with pytest.raises(guard.TrainingLocked):
        guard.require_review(store)
    assert not list(store.path("runs").iterdir())


def test_empty_duplicate_and_unverified_inputs_cannot_register(tmp_path):
    bad = _snapshot()
    bad.checks_verified = False
    for inputs in ([], [_snapshot(), _snapshot()], [bad]):
        with pytest.raises(guard.TrainingLocked):
            guard.synthetic_store(tmp_path / "fixture", snapshots=inputs)
        assert not (tmp_path / "fixture").exists()


def test_process_change_blocks_training_and_review(tmp_path, monkeypatch):
    snap = _snapshot()
    store = guard.synthetic_store(tmp_path / "fixture", snapshots=[snap])
    monkeypatch.setattr(guard, "os", SimpleNamespace(getpid=lambda: -1))
    with pytest.raises(guard.TrainingLocked):
        guard.require_training(store, snap)
    with pytest.raises(guard.TrainingLocked):
        guard.require_review(store)


@pytest.mark.parametrize("change", ["redirect", "root", "registry", "predictions", "linked-file"])
def test_store_identity_and_private_subtrees_remain_bound(tmp_path, monkeypatch, change):
    snap = _snapshot()
    store = guard.synthetic_store(tmp_path / "fixture", snapshots=[snap])
    if change == "redirect":
        store.root = tmp_path / "different"
    elif change == "linked-file":
        item = store.write_json("registry/sample.json", {"synthetic": True})
        real = guard._identity
        def linked(path):
            info = real(path)
            return SimpleNamespace(st_mode=info.st_mode, st_nlink=2) if path == item else info
        monkeypatch.setattr(guard, "_identity", linked)
    else:
        original = store.root if change == "root" else store.path(change)
        assert original.resolve().is_relative_to(tmp_path.resolve())
        original.rename(tmp_path / "original")
        original.mkdir()
    with pytest.raises(guard.TrainingLocked):
        guard.require_training(store, snap)
    with pytest.raises(guard.TrainingLocked):
        guard.require_review(store)


def test_old_replay_paths_and_parameters_are_refused_without_echoing_or_modifying_them(tmp_path, capsys):
    work = tmp_path / "prior-study"
    work.mkdir()
    file = work / "keep.txt"
    file.write_bytes(b"existing history")
    floor = predictor.FLOOR_FILE
    assert simulate.main(["--work", str(work), "--report", str(work), "--days", "46"]) == 2
    assert str(work) not in capsys.readouterr().out
    with pytest.raises(TypeError):
        simulate.run(source_store=work, work=work, report_dir=work)
    assert file.read_bytes() == b"existing history" and list(work.iterdir()) == [file]
    assert predictor.FLOOR_FILE == floor


def test_rehearsal_errors_do_not_print_untrusted_diagnostics_or_change_the_floor(monkeypatch, tmp_path, capsys):
    def failed():
        print("private fixture diagnostic")
        raise RuntimeError("private fixture error")
    floor = predictor.FLOOR_FILE
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(simulate, "_rehearse", failed)
    assert simulate.main([]) == 1
    out = capsys.readouterr()
    assert "private" not in out.out and not out.err and not list(tmp_path.iterdir())
    assert predictor.FLOOR_FILE == floor


def test_invented_rehearsal_exercises_the_original_pipeline_with_the_real_floor(tmp_path, monkeypatch, capsys):
    floor = Path(predictor.__file__).parents[1] / "release_floor.json"
    monkeypatch.setattr(predictor, "FLOOR_FILE", floor)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    original = pipeline.daily
    def offline(*args, **kwargs):
        assert kwargs["webhook_url"] == "" and kwargs["trigger"] == "simulation"
        return original(*args, **kwargs)
    monkeypatch.setattr(pipeline, "daily", offline)
    assert simulate.main([]) == 0
    captured = capsys.readouterr()
    assert not captured.err
    assert json.loads(captured.out) == {"mode": "invented", "pause": "verified", "refresh": "verified",
                                        "duplicate": "unchanged", "challenger": "wait", "rollback": "verified"}
    assert predictor.FLOOR_FILE == floor
    assert not list(tmp_path.iterdir())
