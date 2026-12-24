"""Offline pointer rotation and clean restore checks with invented bundles only."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from b311.github_releases import StorageError
from b311.ops import cli, hosted, pipeline
from b311.ops import publish as publication
from b311.ops.publish import FALLBACK, MAX_RECEIPTS, POINTER, ROTATION, publish, remember_publication
from b311.ops.store import OpsStore
from tests.fake_github import FakeGitHub
from tests.test_failed_publication import (
    ENV, KEY, RELEASE, REPOSITORY, RefusingToStore, RunnerTakenAway, Until,
    a_release_after, a_service_starts, a_store_run_for, named_by, send, signing_key, three_days, whole,
)
from tests.test_ops_pipeline import SALT, noon_utc, snapshot_on
from tests.test_private_state import client, fill, first_start, machine, restored_machine, write


def _bad_signature(github, name):
    """Leave both pointer targets and all archive hashes intact."""
    asset_id = next(i for i, asset in github.releases[101]["assets"].items() if asset["name"] == name)
    signed = github.content[asset_id]
    original = json.loads(signed)["signature"].encode()
    github.content[asset_id] = signed.replace(original, b"0" * len(original))
    assert whole(github, name)


def _bad_active(run):
    github = a_release_after(run, 1)
    _bad_signature(github, POINTER)
    assert whole(github, FALLBACK)
    return github


def _snapshot(github):
    return {name: github.data(RELEASE, name) for name in github.names(RELEASE)}


def _mutations(github):
    return [method for _, method, _, _ in github.calls if method in {"POST", "DELETE", "PATCH"}]


def test_unverified_active_and_an_unknown_fallback_stop_before_writing(three_days, tmp_path):
    github = _bad_active(three_days)
    before = _snapshot(github)
    github.calls.clear()
    with pytest.raises(StorageError, match="No trusted stored pointer"):
        send(github, three_days.folders[2])
    assert not _mutations(github) and _snapshot(github) == before
    assert a_service_starts(github, tmp_path / "cold")[0] == three_days.ids[0]


def test_the_only_valid_fallback_survives_every_interruption_and_a_retry(three_days, tmp_path):
    first, second, third = three_days.ids
    target, ops = three_days.folders[2], three_days.store.root
    _, total = send(_bad_active(three_days), target, ops=ops)
    seen = set()
    for stop in range(1, total + 1):
        github = _bad_active(three_days)
        with pytest.raises(RunnerTakenAway):
            send(github, target, Until(github, stop_before=stop), ops=ops)
        loaded, state = a_service_starts(github, tmp_path / f"stop-{stop}")
        assert loaded in (first, third)
        if loaded == first:
            assert named_by(github, FALLBACK) == first and state["on_fallback"] is not None
        seen.add(loaded)
        send(github, target, ops=ops)
        assert (named_by(github, POINTER), named_by(github, FALLBACK)) == (third, second)
        loaded, state = a_service_starts(github, tmp_path / f"retry-{stop}")
        assert loaded == third and not state["on_fallback"] and not state["last_error"]
    assert seen == {first, third}


def test_a_later_day_recovers_when_the_previous_upload_never_reached_activation(tmp_path, signing_key):
    # The private job state advances first. Losing the publication can leave
    # the remote release several days behind the next signer's two choices.
    run = a_store_run_for(tmp_path, 1)
    github = _bad_active(run)
    day_two = tmp_path / "day-two"
    pipeline.daily(run.store, snapshot_on(run.world, 2), salt=SALT, now_utc=noon_utc(2))
    second = cli.do_publish(run.store, day_two)
    state = tmp_path / "private-state.tar.gz"
    hosted.pack_state(state, run.store.root, tmp_path / "snapshots")
    with pytest.raises(StorageError):
        send(github, day_two, RefusingToStore(github, second["archive"]), ops=run.store.root)
    assert a_service_starts(github, tmp_path / "before")[0] == run.ids[0]

    hosted.unpack_state(state, tmp_path / "fresh/ops", tmp_path / "fresh/snapshots")
    fresh = OpsStore(tmp_path / "fresh/ops")
    pipeline.daily(fresh, snapshot_on(run.world, 3), salt=SALT, now_utc=noon_utc(3))
    day_three = tmp_path / "day-three"
    third = cli.do_publish(fresh, day_three)
    assert send(github, day_three, ops=fresh.root)[0]["published"] == third["bundle_id"]
    assert a_service_starts(github, tmp_path / "after")[0] == third["bundle_id"]
    assert named_by(github, FALLBACK) == second["bundle_id"]


@pytest.mark.parametrize("refuse", [POINTER, FALLBACK])
def test_a_failed_upload_preserves_an_authenticated_start(three_days, tmp_path, refuse):
    github = _bad_active(three_days)
    old = github.data(RELEASE, FALLBACK)
    with pytest.raises(StorageError):
        send(github, three_days.folders[2], RefusingToStore(github, refuse), ops=three_days.store.root)
    if refuse == POINTER:
        assert github.data(RELEASE, FALLBACK) == old
    assert a_service_starts(github, tmp_path / "interrupted")[0] == three_days.ids[0 if refuse == POINTER else 2]
    send(github, three_days.folders[2], ops=three_days.store.root)
    assert a_service_starts(github, tmp_path / "after")[0] == three_days.ids[2]


def test_direct_publication_can_recognize_an_exact_new_choice_without_state(three_days, tmp_path):
    github = _bad_active(three_days)
    target = three_days.folders[2]
    store = hosted.public_store(ENV, opener=github, plain_opener=github.cdn)
    store.upload(FALLBACK, (target / FALLBACK).read_bytes(), replace=True)
    prior = github.data(RELEASE, FALLBACK)
    assert send(github, target)[0]["published"] == three_days.ids[2]
    assert github.data(RELEASE, FALLBACK) == prior
    assert a_service_starts(github, tmp_path / "cold")[0] == three_days.ids[2]


def test_historical_evidence_cannot_override_the_current_service_checks(three_days, tmp_path, monkeypatch):
    from b311.serving import predictor
    github = _bad_active(three_days)
    github.calls.clear()
    with monkeypatch.context() as scoped:
        def refuse(_):
            raise ValueError("untrusted detail")
        scoped.setattr(predictor, "release_check", refuse)
        with pytest.raises(StorageError, match="No trusted stored pointer"):
            send(github, three_days.folders[2], ops=three_days.store.root)
    assert not _mutations(github)
    assert a_service_starts(github, tmp_path / "still-serving")[0] == three_days.ids[0]


def test_a_changed_local_choice_or_an_unreadable_signing_record_is_not_trusted(three_days, tmp_path):
    github = a_release_after(three_days, 1)
    github.calls.clear()
    target = tmp_path / "pending"
    shutil.copytree(three_days.folders[2], target)
    pointer = json.loads((target / POINTER).read_bytes())
    (target / POINTER).write_text(json.dumps({**pointer, "signature": "1" * 64}), encoding="utf8")
    with pytest.raises(StorageError, match="signing record"):
        send(github, target, ops=three_days.store.root)
    synthetic = tmp_path / "ops"
    write(synthetic / ROTATION, '{"untrusted":')
    with pytest.raises(StorageError, match="signing record"):
        send(github, three_days.folders[2], ops=synthetic)
    assert not _mutations(github)


def test_an_inconsistent_download_is_never_used_to_replace_the_only_archive(three_days, tmp_path, monkeypatch):
    github = a_release_after(three_days, 0)
    archive = json.loads(github.data(RELEASE, POINTER))["archive"]
    store = hosted.public_store(ENV, opener=github, plain_opener=github.cdn)
    original = store.read
    calls = []
    def read(name, limit):
        body = original(name, limit)
        if name == archive:
            calls.append(name)
            if len(calls) == 1:
                return body[::-1]
        return body
    monkeypatch.setattr(store, "read", read)
    github.calls.clear()
    with pytest.raises(StorageError, match="inconsistent"):
        hosted.publish_bundle({**ENV, "B311_PUBLISH_DIR": str(three_days.folders[0]), "B311_OPS_STORE": str(tmp_path / "empty")}, store=store)
    assert not _mutations(github)
    assert a_service_starts(github, tmp_path / "service")[0] == three_days.ids[0]


def test_no_key_signature_or_rotation_record_goes_to_the_uploader_output(three_days, tmp_path, monkeypatch, capsys):
    store = three_days.store
    target = tmp_path / "published"
    cli.do_publish(store, target)
    record = store.path(ROTATION).read_bytes()
    assert KEY not in record and b'"signature"' not in record
    assert not any(path.name == Path(ROTATION).name for path in target.iterdir())
    monkeypatch.delenv("B311_BUNDLE_KEY", raising=False)
    github = _bad_active(three_days)
    result, _ = send(github, target, ops=store.root)
    log = capsys.readouterr()
    public_text = log.out + log.err + json.dumps(result)
    for name in (POINTER, FALLBACK):
        pointer = json.loads((target / name).read_bytes())
        assert pointer["signature"] not in public_text and pointer["archive_sha256"] not in public_text
    assert KEY.decode() not in public_text
    assert not any(name.endswith("rotation.json") for name in github.names(RELEASE))


def test_private_history_is_bounded_and_duplicates_do_not_evict_other_choices(three_days, tmp_path, monkeypatch):
    ops = OpsStore(tmp_path / "private")
    monkeypatch.setattr(publication, "MAX_RECEIPTS", 2)
    for folder in [*three_days.folders, three_days.folders[-1]]:
        remember_publication(ops, folder, KEY)
    recent = ops.read_json(ROTATION)["recent"]
    assert [record["fields"]["bundle_id"] for record in recent] == three_days.ids[:0:-1]


def test_a_different_signer_does_not_inherit_previous_choices(three_days, tmp_path):
    ops = OpsStore(tmp_path / "private")
    target = tmp_path / "signed"
    latest = three_days.store.read_json("bundles/ACTIVE.json")["current"]
    bundle = three_days.store.path("bundles", latest["folder"])
    for name in (POINTER, FALLBACK):
        publish(bundle, target, b"new-synthetic-credential", pointer_name=name)
    ops.write_json(ROTATION, three_days.store.read_json(ROTATION))
    remember_publication(ops, target, b"new-synthetic-credential")
    record = ops.read_json(ROTATION)
    assert len(record["recent"]) == 1 <= MAX_RECEIPTS
    assert not set(record["offered"].values()).intersection(three_days.store.read_json(ROTATION)["offered"].values())
    github = a_release_after(three_days, 1)
    github.calls.clear()
    with pytest.raises(StorageError, match="No trusted stored pointer"):
        send(github, target, ops=ops.root)
    assert not _mutations(github)


def _old_states(tmp_path, monkeypatch):
    # Isolate restore semantics from the real GPG round-trip suite in test_private_state.
    def pass_through(source, dest, _):
        shutil.copyfile(source, dest)
    monkeypatch.setattr(hosted, "encrypt", pass_through)
    monkeypatch.setattr(hosted, "decrypt", pass_through)
    return restored_machine(tmp_path)


def test_missing_predecessor_blocks_an_unrelated_new_start(tmp_path, monkeypatch):
    env, github, store = _old_states(tmp_path, monkeypatch)
    for asset in next(iter(github.releases.values()))["assets"].values():
        asset["hidden_for"] = 50
    with pytest.raises(StorageError, match="no longer listed"):
        hosted.save_state(env, work=tmp_path / "work", store=store)
    assert not _mutations(github)


@pytest.mark.parametrize("damage", ["missing", "truncated", "legacy", "directory", "malformed", "wrong-id",
                                     "run", "attempt", "other-runner", "other-repository", "other-release"])
def test_save_requires_this_restore_on_this_runner(tmp_path, monkeypatch, damage):
    env, github, store = _old_states(tmp_path, monkeypatch)
    marker = Path(env["B311_LOADED_STATE"])
    before = set(github.names("service-state"))
    if damage == "missing":
        marker.unlink()
    elif damage == "truncated":
        marker.write_bytes(b"")
    elif damage == "legacy":
        write(marker, hosted.stored_states(store)[-1])
    elif damage == "directory":
        marker.unlink()
        marker.mkdir()
    elif damage == "malformed":
        marker.write_bytes(b"\xff")
    elif damage == "wrong-id":
        altered = json.loads(marker.read_bytes())
        altered["head"][1] += 1
        write(marker, json.dumps(altered, sort_keys=True))
    elif damage == "run":
        env["GITHUB_RUN_ID"] = "7002"
    elif damage == "attempt":
        env["GITHUB_RUN_ATTEMPT"] = "2"
    elif damage == "other-runner":
        env["B311_SNAPSHOT_STORE"] = str(tmp_path / "elsewhere")
    elif damage == "other-repository":
        env["B311_STATE_REPO"] = "someone/private"
    else:
        env["B311_STATE_RELEASE"] = "other-state"
    monkeypatch.setattr(hosted, "pack_state", lambda *a, **kw: pytest.fail("must refuse before packaging"))
    with pytest.raises(StorageError):
        hosted.save_state(env, work=tmp_path / "save", store=store)
    assert not _mutations(github) and set(github.names("service-state")) == before


@pytest.mark.parametrize("damage", ["same-name", "new-release", "duplicate-tag", "incomplete", "inconsistent"])
def test_predecessor_identity_requires_agreeing_release_and_asset_views(tmp_path, monkeypatch, damage):
    env, github, store = _old_states(tmp_path, monkeypatch)
    release = next(iter(github.releases.values()))
    newest = max(release["assets"])
    asset = release["assets"][newest]
    if damage == "same-name":
        del release["assets"][newest]
        github.put("service-state", asset["name"], github.content[newest])
    elif damage == "new-release":
        github.releases.clear()
        new = github.new_release("service-state")
        github.releases[new]["assets"] = release["assets"]
        store = client(github)
    elif damage == "duplicate-tag":
        github.new_release("service-state", draft=True)
    elif damage == "incomplete":
        github.put("service-state", "state-20270102T133000Z-r8000-1.tar.gz.gpg", b"", state="starter")
    else:
        files = store.files()
        monkeypatch.setattr(store, "files", lambda: files[:-1])
    with pytest.raises(StorageError):
        hosted.save_state(env, work=tmp_path / "save", store=store)
    assert not _mutations(github)


@pytest.mark.parametrize("when", ["prepare", "readback"])
def test_receipt_change_during_save_blocks_upload_or_cleanup(tmp_path, monkeypatch, when):
    env, github, store = _old_states(tmp_path, monkeypatch)
    before = set(github.names("service-state"))
    original = hosted.encrypt if when == "prepare" else hosted.decrypt
    def changed(*args):
        original(*args)
        write(Path(env["B311_LOADED_STATE"]), "synthetic invalid receipt")
    monkeypatch.setattr(hosted, "encrypt" if when == "prepare" else "decrypt", changed)
    with pytest.raises(StorageError, match="restore receipt"):
        hosted.save_state(env, work=tmp_path / "save", store=store)
    assert _mutations(github) == ([] if when == "prepare" else ["POST"])
    assert before <= set(github.names("service-state")) and "monitoring.json" not in github.names("service-state")


def test_failed_reload_cannot_reuse_earlier_evidence(tmp_path, monkeypatch):
    env, github, store = _old_states(tmp_path, monkeypatch)
    def fail(*args):
        raise StorageError("simulated interrupted restore")
    monkeypatch.setattr(hosted, "decrypt", fail)
    with pytest.raises(StorageError, match="interrupted restore"):
        hosted.load_state(env, work=tmp_path / "restart", store=store)
    with pytest.raises(StorageError, match="could not be verified"):
        hosted.save_state(env, work=tmp_path / "save", store=store)
    assert not _mutations(github)


@pytest.mark.parametrize("existing", ["empty", "state", "invisible-state", "lagging-tag"])
def test_first_start_refuses_an_existing_release_even_when_it_looks_empty(tmp_path, existing):
    env = machine(tmp_path, "first", INPUT_COMMAND="start")
    github = FakeGitHub()
    release_id = github.new_release("service-state", hidden_for=3 if existing == "lagging-tag" else 0)
    if existing != "empty":
        asset = github.put("service-state", "state-20270102T133000Z-r8000-1.tar.gz.gpg", b"earlier")
        if existing == "invisible-state":
            github.releases[release_id]["assets"][asset]["hidden_for"] = 1000
    before = set(github.names("service-state"))
    hosted.probe_storage(env, store=client(github))
    assert not Path(env["B311_LOADED_STATE"]).exists()
    github.calls.clear()
    with pytest.raises(StorageError, match="created by this run"):
        hosted.load_state(env, work=tmp_path / "load", store=client(github))
    assert not _mutations(github) and set(github.names("service-state")) == before


def test_setup_alone_and_an_unclean_runner_cannot_start_training(tmp_path, monkeypatch):
    env = machine(tmp_path, "first", INPUT_COMMAND="start", INPUT_RECIPE="service_curve_daily")
    github = FakeGitHub()
    monkeypatch.setattr("b311.snapshot.take_snapshot", lambda *a, **kw: pytest.fail("must refuse before fetching"))
    with pytest.raises(StorageError, match="restore receipt"):
        hosted.run_from_environment(env)
    hosted.probe_storage(env, store=client(github))
    with pytest.raises(StorageError, match="explicit start load"):
        hosted.run_from_environment(env)
    github.calls.clear()
    fill(env)
    with pytest.raises(StorageError, match="empty state directories"):
        hosted.load_state(env, work=tmp_path / "load", store=client(github))
    with pytest.raises(StorageError, match="could not be verified"):
        hosted.save_state(env, work=tmp_path / "save", store=client(github))
    assert not _mutations(github)


def test_staging_must_load_after_setup_and_cannot_bootstrap_a_recreated_release(tmp_path):
    env = machine(tmp_path, "first", INPUT_COMMAND="start")
    github = FakeGitHub()
    hosted.probe_storage(env, store=client(github))
    github.releases.clear()
    github.new_release("service-state")
    github.calls.clear()
    with pytest.raises(StorageError, match="created by this run"):
        hosted.load_state(env, work=tmp_path / "load", store=client(github))
    assert not _mutations(github)


def test_clean_start_and_daily_save_share_only_the_verified_predecessor(tmp_path, monkeypatch):
    github = FakeGitHub()
    env = first_start(github, tmp_path)
    env["INPUT_RECIPE"] = "service_curve_daily"
    class BeforeFetch(Exception):
        pass
    def interrupted(*args, **kwargs):
        raise BeforeFetch
    monkeypatch.setattr("b311.snapshot.take_snapshot", interrupted)
    with pytest.raises(BeforeFetch):
        hosted.run_from_environment(env)
    fill(env)
    marker = Path(env["B311_LOADED_STATE"])
    receipt = marker.read_bytes()
    for name in ("B311_STATE_TOKEN", "B311_STORE_KEY", "B311_STATE_REPO", "B311_OPS_STORE"):
        assert env[name].encode() not in receipt
    env["B311_JOB_OUTPUT"] = str(write(tmp_path / "diagnostic", "start finished"))
    assert hosted.save_output(env, store=client(github))["output"].endswith("-start.txt")
    def mirror(source, destination, _):
        shutil.copyfile(source, destination)
    monkeypatch.setattr(hosted, "encrypt", mirror)
    monkeypatch.setattr(hosted, "decrypt", mirror)
    # jobs.yml selects start at load and omits the command on its save step.
    env.pop("INPUT_COMMAND")
    first = hosted.save_state(env, work=tmp_path / "first", store=client(github))
    assert marker.read_bytes() != receipt
    first_saved = marker.read_bytes()
    env["INPUT_COMMAND"] = "daily"
    second = hosted.save_state(env, work=tmp_path / "second", store=client(github))
    assert hosted.stored_states(client(github)) == [first["state"], second["state"]]
    assert marker.read_bytes() != first_saved
    with pytest.raises(StorageError, match="explicit start load"):
        hosted.run_from_environment({**env, "INPUT_COMMAND": "start"})


@pytest.mark.parametrize("damage", ["readback", "decrypt", "plaintext", "unpack", "restored_file", "extra_record", "missing_current", "invalid_manifest"])
def test_failed_restore_keeps_all_previous_versions_and_never_prunes_the_runner(tmp_path, monkeypatch, damage):
    env, github, store = _old_states(tmp_path, monkeypatch)
    original_receipt = Path(env["B311_LOADED_STATE"]).read_bytes()
    ops = Path(env["B311_OPS_STORE"])
    snapshots = Path(env["B311_SNAPSHOT_STORE"])
    for index in range(hosted.KEEP_MANIFESTS + 2):
        write(snapshots / "runs" / f"earlier-{index:03d}" / "manifest.json", "{}")
    earlier = set(github.names("service-state"))
    files = {path for path in snapshots.rglob("*") if path.is_file()}
    if damage == "missing_current":
        write(ops / "bundles/ACTIVE.json", "{}")
    if damage == "invalid_manifest":
        write(ops / "bundles/fixture/manifest.json", "{}")
    def fail(*args, **kwargs):
        raise RuntimeError("diagnostic must not leave the restore process")
    original = hosted.unpack_state
    def changed(archive, fresh_ops, new_snapshots):
        assert fresh_ops != ops and new_snapshots != snapshots and not fresh_ops.exists()
        result = original(archive, fresh_ops, new_snapshots)
        if damage == "restored_file":
            (fresh_ops / "registry/cases.parquet").write_bytes(b"wrong")
        if damage == "extra_record":
            github.put("service-state", "state-20270101T123000Z-r8091-1.tar.gz.gpg", b"concurrent")
        return result
    if damage == "readback":
        monkeypatch.setattr(store, "download", lambda name, path, limit: path.write_bytes(b"damaged"))
    elif damage == "decrypt":
        monkeypatch.setattr(hosted, "decrypt", fail)
    elif damage == "plaintext":
        monkeypatch.setattr(hosted, "decrypt", lambda source, path, key: path.write_bytes(b"damaged"))
    else:
        monkeypatch.setattr(hosted, "unpack_state", fail if damage == "unpack" else changed)
    with pytest.raises(StorageError, match="previous states retained") as refusal:
        hosted.save_state(env, work=tmp_path / "work", store=store, now_utc="2027-01-02")
    assert "diagnostic must not leave" not in str(refusal.value)
    assert earlier <= set(github.names("service-state")) and "monitoring.json" not in github.names("service-state")
    assert "DELETE" not in _mutations(github)
    assert Path(env["B311_LOADED_STATE"]).read_bytes() == original_receipt
    assert {path for path in snapshots.rglob("*") if path.is_file()} == files
    assert not list((tmp_path / "work").rglob("*.tar.gz"))


def test_successful_restore_verifies_current_and_previous_bundle_before_cleanup(tmp_path, monkeypatch, three_days):
    env, github, store = _old_states(tmp_path, monkeypatch)
    ops = Path(env["B311_OPS_STORE"])
    shutil.copytree(three_days.store.root, ops, dirs_exist_ok=True)
    write(ops / "bundles/unused/model.txt", "outdated")
    loaded = []
    original = hosted.load_bundle
    def check(folder, expected):
        assert not ops.is_relative_to(folder) and not folder.is_relative_to(ops)
        assert not _mutations(github).count("DELETE")
        loaded.append(expected)
        return original(folder, expected)
    monkeypatch.setattr(hosted, "load_bundle", check)
    result = hosted.save_state(env, work=tmp_path / "work", store=store, now_utc="2027-01-02")
    assert result["restore_verified"] is True and len(loaded) == 2
    assert result["older_states_removed"] == 1 and not (ops / "bundles/unused").exists()
    assert not list((tmp_path / "work").rglob("*.tar.gz"))
