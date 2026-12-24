"""Synthetic checks for fresh publication proof, unchanged IDs and recovery."""

import json
import shutil
import threading

import pytest
from fastapi.testclient import TestClient

from b311 import github_releases
from b311.ops.publish import FALLBACK, POINTER, UntrustedBundle
from b311.serving import fetch, predictor
from b311.serving.app import create_app
from benchmarks.service import check_service
from tests.fake_github import FakeGitHub
from tests.test_publish_and_fetch import KEY, NOW, TOKEN, bundle_dir, published, world  # noqa: F401


@pytest.fixture(autouse=True)
def isolated_reader(tmp_path, monkeypatch):
    for name in ("B311_BUNDLE_DIR", "B311_STATE_REPO", "B311_STATE_READ_TOKEN", "B311_BUNDLE_RELEASE", "B311_MONITORING_FILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("B311_BUNDLE_CACHE", str(tmp_path / "service-cache"))


def _app(reader):
    return create_app(bundle_source=reader, bundle_key=KEY, admin_token=TOKEN, now=lambda: NOW,
                      start_refresher=False, warm_in_background=False)


def _same_model_fallback(folder, pointer):
    legacy = "bundle-" + pointer["bundle_id"].replace("+", "_") + ".tar.gz"
    shutil.copyfile(folder / pointer["archive"], folder / legacy)
    (folder / FALLBACK).write_text(json.dumps({**pointer, "archive": legacy}), encoding="utf-8")


def test_same_id_fallback_stays_flagged_until_the_active_archive_is_verified(published):
    folder, pointer = published
    _same_model_fallback(folder, pointer)
    archive = folder / pointer["archive"]
    good = archive.read_bytes()
    archive.write_bytes(good[::-1])
    app = _app(fetch.folder_reader(folder))
    client, refresher = TestClient(app), app.state.refresher
    serving = app.state.service.predictor
    original = refresher.last_result["on_fallback"].copy()
    for _ in range(2):
        assert refresher.check() is False
        status = client.get("/readyz").json()
        assert status["bundle_id"] == pointer["bundle_id"]
        assert status["answering_from_fallback"] is True and status["refresh_failed"] is True
        assert refresher.last_result["on_fallback"] == original
    archive.write_bytes(good)
    assert refresher.check() is False
    assert app.state.service.predictor is serving and refresher.last_result["loaded"] == 1
    status = client.get("/readyz").json()
    assert status["answering_from_fallback"] is False and status["refresh_failed"] is False
    admin = client.get("/admin/metrics", headers={"X-Admin-Token": TOKEN}).json()
    assert admin["last_bundle_error"] is None and admin["bundle_refresh"]["on_fallback"] is None


def test_checker_and_ready_endpoint_agree_before_and_after_repair(published, monkeypatch, capsys):
    folder, pointer = published
    app = _app(fetch.folder_reader(folder))
    client = TestClient(app)
    def offline(base, path, **_):
        response = client.get(path)
        return response.status_code, response.json()
    monkeypatch.setattr(check_service, "fetch", offline)
    monkeypatch.setattr(check_service, "_say", lambda _: None)
    args = ["--base", "synthetic", "--requests", "0", "--expect-bundle-from", str(folder / POINTER)]
    assert check_service.main(args) == 0
    archive = folder / pointer["archive"]
    valid = archive.read_bytes()
    archive.write_bytes(b"broken")
    assert app.state.refresher.check() is False and check_service.main(args) == 1
    archive.write_bytes(valid)
    assert check_service.main(args) == 1
    assert app.state.refresher.check() is False and check_service.main(args) == 0
    assert pointer["signature"] not in capsys.readouterr().out


def test_healthy_timer_poll_is_bounded_and_a_failed_poll_cannot_reuse_old_proof(published):
    folder, pointer = published
    reads = []
    def read(name, limit):
        reads.append(name)
        return fetch.folder_reader(folder)(name, limit)
    app = _app(read)
    refresher = app.state.refresher
    refresher.thread = threading.current_thread()
    reads.clear()
    assert refresher.check() is False and reads == [POINTER]
    assert 0 < fetch.AUDIT_SECONDS <= 6 * 3600
    refresher._audit_at = 0
    archive = folder / pointer["archive"]
    valid = archive.read_bytes()
    archive.write_bytes(b"broken")
    assert refresher.check() is False and refresher.last_result["last_error"]
    assert TestClient(app).get("/readyz").json()["refresh_failed"] is True
    reads.clear()
    refresher._audit_at = float("inf")
    archive.write_bytes(valid)
    assert refresher.check() is False and reads == [POINTER, pointer["archive"], POINTER]
    assert refresher.last_result["last_error"] is None


def test_explicit_noop_reads_the_archive_without_deleting_a_valid_cache(published, tmp_path):
    folder, pointer = published
    reader = fetch.folder_reader(folder)
    cache = tmp_path / "cache"
    loaded = fetch.fetch_once(reader, KEY, cache, None)
    manifest = (loaded / "manifest.json").read_bytes()
    (folder / pointer["archive"]).unlink()
    with pytest.raises(FileNotFoundError):
        fetch.fetch_once(reader, KEY, cache, pointer["bundle_id"])
    assert (loaded / "manifest.json").read_bytes() == manifest
    assert list(cache.iterdir()) == [loaded]


def test_operator_hold_does_not_clear_a_previous_error(published):
    folder, pointer = published
    reads = []
    def read(name, limit):
        reads.append(name)
        return fetch.folder_reader(folder)(name, limit)
    app = _app(read)
    refresher = app.state.refresher
    (folder / pointer["archive"]).unlink()
    assert not refresher.check() and refresher.last_result["last_error"]
    earlier = refresher.last_result["last_error"]
    refresher.left_by_the_operator = lambda: pointer["bundle_id"]
    reads.clear()
    assert not refresher.check() and reads == [POINTER]
    assert refresher.last_result["last_error"] == earlier
    assert app.state.service.last_error == earlier


def test_repaired_pointer_without_a_usable_release_still_fails(published, monkeypatch):
    folder, pointer = published
    app = _app(fetch.folder_reader(folder))
    refresher = app.state.refresher
    def refuse(_):
        raise RuntimeError("synthetic policy refusal")
    monkeypatch.setattr(predictor, "release_check", refuse)
    assert refresher.check() is False
    assert refresher.last_result["last_error"] and app.state.service.last_error
    assert app.state.service.predictor.bundle.bundle_id == pointer["bundle_id"]


def test_pointer_must_stay_fixed_through_archive_verification(published, tmp_path):
    folder, pointer = published
    _same_model_fallback(folder, pointer)
    calls = []
    def moving(name, limit):
        calls.append(name)
        use = FALLBACK if name == POINTER and len(calls) > 1 else name
        return fetch.folder_reader(folder)(use, limit)
    with pytest.raises(UntrustedBundle, match="changed during verification"):
        fetch.fetch_once(moving, KEY, tmp_path / "cache", None)
    assert calls == [POINTER, pointer["archive"], POINTER]
    assert not list((tmp_path / "cache").iterdir())


@pytest.mark.parametrize("change", ["archive", "length", "recipe", "model", "cutoff", "duplicate", "extra"])
def test_unsigned_metadata_must_agree_with_the_verified_archive(published, tmp_path, change):
    folder, pointer = published
    field = {"length": "archive_bytes", "model": "model_version", "cutoff": "data_cutoff"}.get(change, change)
    modified = {**pointer, field: True if change == "length" else "different"}
    if change == "archive":
        modified[field] = "alternate.tar.gz"
        shutil.copyfile(folder / pointer["archive"], folder / modified[field])
    raw = json.dumps(modified)
    if change == "duplicate":
        raw = '{"recipe":"other",' + json.dumps(pointer)[1:]
    (folder / POINTER).write_text(raw, encoding="utf-8")
    with pytest.raises(UntrustedBundle):
        fetch.fetch_once(fetch.folder_reader(folder), KEY, tmp_path / "cache", pointer["bundle_id"])


@pytest.mark.parametrize("damage", ["none", "public", "missing", "bad-signature", "wrong-id", "broken", "missing-reader",
                                      "bad-source", "failed-policy", "unconfigured", "empty-id", "null-id",
                                      "duplicate-release", "duplicate-pointer"])
def test_standalone_proof_uses_only_the_private_active_release(published, monkeypatch, capsys, damage):
    folder, pointer = published
    _same_model_fallback(folder, pointer)
    if damage == "missing":
        (folder / POINTER).unlink()
    if damage == "broken":
        (folder / pointer["archive"]).write_bytes(b"broken")
    if damage == "bad-signature":
        (folder / POINTER).write_text(json.dumps({**pointer, "signature": "f" * 64}), encoding="utf-8")
    if damage == "failed-policy":
        def refuse(_):
            raise RuntimeError("private review detail")
        monkeypatch.setattr(predictor, "release_check", refuse)
    github = FakeGitHub()
    github.private = damage != "public"
    release = "staging-data"
    github.new_release(release)
    for path in folder.iterdir():
        github.put(release, path.name, path.read_bytes())
    if damage == "duplicate-release":
        github.new_release(release, draft=True)
    if damage == "duplicate-pointer":
        github.put(release, POINTER, (folder / POINTER).read_bytes())
    github.read_only = True
    fetched = []
    real = github_releases.ReleaseStore
    def simulated(repository, tag, token, **_):
        store = real(repository, tag, token, opener=github, plain_opener=github.cdn, sleep=lambda _: None)
        original = store.read
        def track(name, limit):
            fetched.append(name)
            return original(name, limit)
        store.read = track
        return store
    monkeypatch.setattr(github_releases, "ReleaseStore", simulated)
    env = {"B311_STATE_REPO": github.repository, "B311_BUNDLE_RELEASE": release, "B311_BUNDLE_KEY": KEY.decode(),
           "B311_STATE_READ_TOKEN": github.token, "B311_BUNDLE_FOLDER": str(folder), "B311_STATE_TOKEN": github.token}
    if damage == "missing-reader":
        del env["B311_STATE_READ_TOKEN"]
    if damage == "bad-source":
        env["B311_STATE_REPO"] = "someone/boston-311-research"
    if damage == "unconfigured":
        del env["B311_BUNDLE_RELEASE"]
    expected = {"empty-id": "", "wrong-id": "other", "null-id": None}.get(damage, pointer["bundle_id"])
    assert fetch.verify_active_release(expected, env=env) is (damage == "none")
    assert FALLBACK not in fetched and all(method == "GET" for _, method, _, _ in github.calls)
    if damage == "none":
        assert fetched == [POINTER, pointer["archive"], POINTER]
    if damage in {"empty-id", "null-id", "missing-reader", "bad-source", "unconfigured"}:
        assert not github.calls
    assert capsys.readouterr() == ("", "")
