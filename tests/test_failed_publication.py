"""A publication that stops halfway must leave a starting service something it can load.

On 24 December 2026 the staging copy answered "not ready" for hours. A
refresh had left a pointer on the release that named contents which were
not stored, and the free host forgets its bundle every time it sleeps.
That fault was fixed first (tests/test_publishing_again.py). An
independent review then showed two more ways to the same end: a file on a
release cannot be overwritten, only removed and written again, and a run
that stops between the two leaves nothing to load.

The rule these tests hold the code to is the owner's: a failed refresh
must leave the last working version available whenever it is still safe
to serve. So the job is stopped before every single call it makes to the
storage, and after each stop a service is started from what is left.

Three things together keep the rule:

* an archive's name carries its hash, so an archive is added and never
  replaced;
* the job publishes a second pointer, the fallback, and replaces the two
  pointers in an order in which one of them is whole at every moment;
* a service that starts and cannot use the newest publication uses the
  fallback, under the same checks, and moves on as soon as it can.
"""

import hashlib
import json
import shutil
import sys
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b311.bundle import BundleError, load_bundle
from b311.github_releases import NoSuchFile, StorageError
from b311.ops import cli, hosted, pipeline
from b311.ops.pipeline import active_pointer, bootstrap, daily, fallback_for_publication
from b311.ops.publish import FALLBACK, POINTER, signature
from b311.ops.store import OpsStore
from b311.serving.app import create_app
from b311.serving.fetch import Refresher, folder_reader, private_release_reader
from b311.serving.predictor import Predictor, release_check
from tests.fake_github import FakeGitHub
from tests.test_ops_pipeline import SALT, noon_utc, snapshot_on
from tests.test_publishing_again import as_it_was_packed_before
from tests.test_target_and_features import cases_from, history_rows

KEY = b"k" * 40
TOKEN = "token-for-tests"
ADMIN = "admin-token-for-tests"
REPOSITORY, RELEASE = "someone/private", "staging-data"
ENV = {"B311_PUBLIC_REPO": REPOSITORY, "B311_PUBLIC_TOKEN": TOKEN, "B311_PUBLIC_RELEASE": RELEASE}


class RunnerTakenAway(BaseException):
    """The machine the job ran on is gone. Nothing in the job catches this, as nothing catches a machine being taken away."""


class Until:
    """GitHub as the job reaches it, until the job's machine is taken away just before its Nth call."""

    def __init__(self, github, stop_before=None):
        self.github, self.stop_before, self.calls = github, stop_before, 0
        self.cdn = SimpleNamespace(open=lambda request, timeout=None: self._pass(self.github.cdn, request, timeout))

    def _pass(self, target, request, timeout):
        self.calls += 1
        if self.stop_before is not None and self.calls >= self.stop_before:
            raise RunnerTakenAway()
        return target.open(request, timeout)

    def open(self, request, timeout=None):
        return self._pass(self.github, request, timeout)


class RefusingToStore:
    """GitHub answering 502 to every upload of one file name, as its upload host does on a bad day."""

    def __init__(self, github, name):
        self.github, self.name, self.cdn = github, name, github.cdn

    def open(self, request, timeout=None):
        if request.get_method() == "POST" and f"name={self.name}" in request.full_url:
            raise urllib.error.HTTPError(request.full_url, 502, "Bad Gateway", {}, None)
        return self.github.open(request, timeout)


def send(github, folder, link=None, *, ops=None):
    """One run of the publishing step. Returns what it reported and how many calls it made."""
    link = link or Until(github)
    env = {**ENV, "B311_PUBLISH_DIR": str(folder), "B311_OPS_STORE": str(ops or folder.parent / "no-private-history")}
    result = hosted.publish_bundle(env, store=hosted.public_store(env, opener=link, plain_opener=link.cdn, sleep=lambda seconds: None))
    return result, getattr(link, "calls", None)


def a_service_starts(github, work: Path):
    """What a service with nothing loaded ends up answering from: (bundle id or None, what its refresher recorded)."""
    reader = private_release_reader(REPOSITORY, RELEASE, TOKEN, opener=github, plain_opener=github.cdn, sleep=lambda seconds: None)
    loaded = {}

    def load(folder):
        bundle = load_bundle(folder)
        release_check(Predictor(bundle))
        loaded["id"] = bundle.bundle_id
        return {}
    refresher = Refresher(reader, KEY, work, load, lambda: loaded.get("id"))
    refresher.check()
    return loaded.get("id"), refresher.last_result


def named_by(github, pointer_name):
    return json.loads(github.data(RELEASE, pointer_name))["bundle_id"]


def whole(github, pointer_name) -> bool:
    """Is the archive this pointer names on the release, with the contents the pointer states?"""
    if pointer_name not in github.names(RELEASE):
        return False
    pointer = json.loads(github.data(RELEASE, pointer_name))
    return pointer["archive"] in github.names(RELEASE) and hashlib.sha256(github.data(RELEASE, pointer["archive"])).hexdigest() == pointer["archive_sha256"]


def a_store_run_for(tmp: Path, days: int, policy=None):
    """The job's own store after ``days`` daily runs, and what it wrote for the service after each of them."""
    (tmp / "world").mkdir(parents=True, exist_ok=True)
    world = cases_from(tmp / "world", history_rows(days=95) + history_rows(days=95, service="Street Light Outage", neighborhood="Roxbury", id_base=50000))
    store = OpsStore(tmp / "store")
    bootstrap(store, snapshot_on(world, 0), salt=SALT, now_utc=noon_utc(0), model_version="counting-v1", recipe="service_curve_daily", policy=policy)
    folders, ids = [], []
    for day in range(days + 1):
        if day:
            daily(store, snapshot_on(world, day), salt=SALT, now_utc=noon_utc(day), policy=pipeline.merged_policy(store, policy))
        folders.append(tmp / f"published-day-{day}")
        cli.do_publish(store, folders[-1])
        ids.append(active_pointer(store)["current"]["bundle_id"])
    return SimpleNamespace(world=world, store=store, folders=folders, ids=ids, tmp=tmp)


@pytest.fixture(scope="module")
def signing_key():
    patch = pytest.MonkeyPatch()
    patch.setenv("B311_BUNDLE_KEY", KEY.decode("ascii"))
    yield
    patch.undo()


@pytest.fixture(scope="module")
def three_days(tmp_path_factory, signing_key):
    """Day 0 starts the job. Days 1 and 2 are ordinary refreshes: new data, the same model, the same things shown."""
    return a_store_run_for(tmp_path_factory.mktemp("three-days"), 2)


def a_release_after(run, days: int) -> FakeGitHub:
    """The release as it stands once the first ``days`` + 1 publications have gone through in full."""
    github = FakeGitHub(REPOSITORY)
    github.new_release(RELEASE)
    for folder in run.folders[:days + 1]:
        send(github, folder)
    return github


# ---------------------------------------------------------------------------
class TestWhatTheJobPublishes:
    def test_an_archive_is_named_after_its_own_contents(self, three_days):
        for folder in three_days.folders:
            for name in (POINTER, FALLBACK):
                pointer = json.loads((folder / name).read_text(encoding="utf-8"))
                assert pointer["archive"].endswith(f"-{pointer['archive_sha256'][:12]}.tar.gz"), "other bytes can never want the same name"
                assert hashlib.sha256((folder / pointer["archive"]).read_bytes()).hexdigest() == pointer["archive_sha256"]
                assert pointer["signature"] == signature(KEY, pointer["archive_sha256"], pointer["manifest_sha256"], pointer["bundle_id"])

    def test_the_fallback_is_the_day_before_when_only_the_data_moved_on(self, three_days):
        first, second, third = three_days.ids
        assert len({first, second, third}) == 3
        named = [(json.loads((folder / POINTER).read_text())["bundle_id"], json.loads((folder / FALLBACK).read_text())["bundle_id"]) for folder in three_days.folders]
        assert named == [(first, first), (second, first), (third, second)], "with nothing earlier to offer, the fallback is the bundle in service itself"
        assert fallback_for_publication(three_days.store)["why"] == "the daily state before the one in service"

    def test_a_whole_publication_stores_both_pointers_and_keeps_both_archives(self, three_days):
        first, second, third = three_days.ids
        github = a_release_after(three_days, 1)
        result, _ = send(github, three_days.folders[2])
        assert result == {"published": third, "fallback": second, "changed": True, "archive_uploaded": True, "older_archives_removed": 0}
        assert (named_by(github, POINTER), named_by(github, FALLBACK)) == (third, second) and whole(github, POINTER) and whole(github, FALLBACK)
        assert sorted(name for name in github.names(RELEASE) if not name.startswith("bundle-")) == [POINTER, FALLBACK], "nothing else goes to that release"
        before = len([call for call in github.calls if call[1] in ("POST", "DELETE")])
        assert send(github, three_days.folders[2])[0] == {"published": third, "fallback": second, "changed": False}
        assert len([call for call in github.calls if call[1] in ("POST", "DELETE")]) == before, "the same publication again writes nothing"

    def test_the_rehearsal_on_github_checks_both_pointers(self, three_days):
        # The rehearsal insisted on one pointer and would have failed on its first run with this code.
        import importlib.util
        path = Path(__file__).resolve().parents[1] / "benchmarks" / "service" / "rehearsal_storage.py"
        spec = importlib.util.spec_from_file_location("rehearsal_storage_for_pointers", path)
        rehearsal = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rehearsal)
        github = a_release_after(three_days, 2)
        store = hosted.public_store(ENV, opener=github, plain_opener=github.cdn, sleep=lambda seconds: None)
        rehearsal.check_pointers(store)
        named = json.loads(github.data(RELEASE, FALLBACK))["archive"]
        for asset in github.releases[101]["assets"].values():
            if asset["name"] == named:
                github.content[asset["id"]] = github.content[asset["id"]][::-1]        # same size, other contents: last night's fault
        with pytest.raises(AssertionError, match="FALLBACK.json names contents that are not the stored ones"):
            rehearsal.check_pointers(store)

    def test_old_archives_are_thinned_and_never_one_a_pointer_names(self, three_days):
        github = a_release_after(three_days, 1)
        for day in range(1, 21):
            github.put(RELEASE, f"bundle-old_{day:02d}.tar.gz", b"old")
        result, _ = send(github, three_days.folders[2])
        archives = [name for name in github.names(RELEASE) if name.startswith("bundle-")]
        assert len(archives) == hosted.KEEP_PUBLIC_BUNDLES and whole(github, POINTER) and whole(github, FALLBACK)
        assert result["older_archives_removed"] > 0


# ---------------------------------------------------------------------------
class TestTheRunStopsAndAServiceStarts:
    def test_wherever_an_ordinary_refresh_stops_the_service_has_yesterdays_bundle_or_todays(self, three_days, tmp_path):
        first, second, third = three_days.ids
        _, calls = send(a_release_after(three_days, 1), three_days.folders[2])
        assert calls > 10
        seen = set()
        for stop in range(1, calls + 1):
            github = a_release_after(three_days, 1)
            with pytest.raises(RunnerTakenAway):
                send(github, three_days.folders[2], Until(github, stop_before=stop))
            answering, record = a_service_starts(github, tmp_path / f"stopped-{stop}")
            assert answering in (second, third), f"stopped before call {stop} of {calls}: a starting service answers from {answering!r}"
            assert whole(github, POINTER) or whole(github, FALLBACK)
            seen.add((answering == third, record["on_fallback"] is not None))
            # The next run is the same publication again. It finishes what was left.
            assert send(github, three_days.folders[2])[0]["published"] == third
            answering, record = a_service_starts(github, tmp_path / f"finished-{stop}")
            assert (answering, record["on_fallback"], record["last_error"]) == (third, None, None)
            assert (named_by(github, POINTER), named_by(github, FALLBACK)) == (third, second) and whole(github, POINTER) and whole(github, FALLBACK)
        assert seen == {(False, False), (False, True), (True, False)}, \
            "the stops cover: nothing changed yet, the gap between removing the old pointer and storing the new one, and all done"

    def test_legacy_single_pointer_publishers_are_given_a_fallback_before_replacing_active(self, three_days, tmp_path):
        # A legacy producer sends only ACTIVE. Protect the only working pointer even in that case.
        folders = []
        for day in (1, 2):
            folder = tmp_path / f"one-pointer-day-{day}"
            shutil.copytree(three_days.folders[day], folder)
            (folder / FALLBACK).unlink()
            folders.append(folder)

        def with_one_pointer():
            github = FakeGitHub(REPOSITORY)
            github.new_release(RELEASE)
            send(github, folders[0])
            return github
        _, calls = send(with_one_pointer(), folders[1])
        nothing_to_load = []
        for stop in range(1, calls + 1):
            github = with_one_pointer()
            with pytest.raises(RunnerTakenAway):
                send(github, folders[1], Until(github, stop_before=stop))
            if a_service_starts(github, tmp_path / f"stopped-{stop}")[0] is None:
                nothing_to_load.append(stop)
        assert not nothing_to_load

    def test_the_first_run_of_this_code_over_a_release_written_by_the_earlier_code(self, three_days, tmp_path):
        # The earlier code named an archive after the bundle alone and let gzip write the time into it. Publishing the same
        # bundle with this code gives other bytes. Under the earlier naming they wanted the same name, and the stored
        # archive had to be removed first. A run that stopped there left a pointer naming a file that was not there.
        first, second, third = three_days.ids
        entry = active_pointer(three_days.store)["current"]
        old_bytes = as_it_was_packed_before(three_days.store.path("bundles", entry["folder"]))
        digest = hashlib.sha256(old_bytes).hexdigest()
        old_pointer = {"bundle_id": third, "archive": f"bundle-{third.replace('+', '_')}.tar.gz", "archive_sha256": digest, "archive_bytes": len(old_bytes),
                       "manifest_sha256": entry["manifest_sha256"], "signature": signature(KEY, digest, entry["manifest_sha256"], third)}

        def as_the_earlier_code_left_it():
            github = FakeGitHub(REPOSITORY)
            github.new_release(RELEASE)
            github.put(RELEASE, old_pointer["archive"], old_bytes)
            github.put(RELEASE, POINTER, json.dumps(old_pointer).encode("utf-8"))
            return github
        assert json.loads((three_days.folders[2] / POINTER).read_text())["archive_sha256"] != digest, "the same bundle, other bytes"
        _, calls = send(as_the_earlier_code_left_it(), three_days.folders[2])
        seen = set()
        for stop in range(1, calls + 1):
            github = as_the_earlier_code_left_it()
            with pytest.raises(RunnerTakenAway):
                send(github, three_days.folders[2], Until(github, stop_before=stop))
            answering, record = a_service_starts(github, tmp_path / f"stopped-{stop}")
            assert answering in (second, third), f"stopped before call {stop} of {calls}: a starting service answers from {answering!r}"
            assert (answering == second) == (record["on_fallback"] is not None), "yesterday's bundle only in the gap, through the fallback"
            assert old_pointer["archive"] in github.names(RELEASE), "the archive the earlier code stored is not removed to make room for the new one"
            seen.add(answering)
        assert seen == {second, third}

    def test_githubs_upload_host_refuses_the_new_pointer(self, three_days, tmp_path):
        first, second, third = three_days.ids
        github = a_release_after(three_days, 1)
        with pytest.raises(StorageError, match="ACTIVE.json could not be uploaded"):
            send(github, three_days.folders[2], RefusingToStore(github, POINTER))
        assert POINTER not in github.names(RELEASE), "this is the gap: the old pointer is gone and the new one is not there"
        answering, record = a_service_starts(github, tmp_path / "service")
        assert answering == second and record["on_fallback"] is not None and "ACTIVE.json" in record["last_error"]
        send(github, three_days.folders[2])
        assert a_service_starts(github, tmp_path / "after")[0] == third

    def test_githubs_upload_host_refuses_the_new_fallback(self, three_days, tmp_path):
        first, second, third = three_days.ids
        github = a_release_after(three_days, 1)
        with pytest.raises(StorageError, match="FALLBACK.json could not be uploaded"):
            send(github, three_days.folders[2], RefusingToStore(github, FALLBACK))
        assert named_by(github, POINTER) == second and whole(github, POINTER), "the current pointer is not touched before the fallback is in place"
        assert a_service_starts(github, tmp_path / "service")[0] == second

    def test_github_cannot_be_reached_at_all(self, three_days, tmp_path):
        first, second, third = three_days.ids
        github = a_release_after(three_days, 1)
        stored = {name: github.data(RELEASE, name) for name in github.names(RELEASE)}
        github.network_down = 10 ** 6
        with pytest.raises(StorageError, match="could not be reached"):
            send(github, three_days.folders[2])
        assert a_service_starts(github, tmp_path / "while-down")[0] is None, "a service that starts while GitHub is down has nothing yet, and tries again"
        github.network_down = 0
        assert {name: github.data(RELEASE, name) for name in github.names(RELEASE)} == stored, "nothing on the release was touched"
        assert a_service_starts(github, tmp_path / "back")[0] == second

    @pytest.mark.parametrize("unreadable", ["the archive in service", "the current pointer", "the fallback pointer"])
    @pytest.mark.parametrize("uploads_work", [True, False])
    def test_a_stored_file_that_cannot_be_read_is_never_removed(self, three_days, tmp_path, unreadable, uploads_work):
        # The second review broke a publication 467 times. The six cases that left nothing to load had one cause: GitHub listed
        # a file and did not hand it over, the job took that for wrong contents, removed the file, and then could not replace it.
        # On the first day both pointers name the same bundle, so nothing is left to fall back on.
        first = three_days.ids[0]
        github = a_release_after(three_days, 0)
        assert named_by(github, POINTER) == named_by(github, FALLBACK) == first
        name = {"the archive in service": json.loads(github.data(RELEASE, POINTER))["archive"], "the current pointer": POINTER, "the fallback pointer": FALLBACK}[unreadable]
        stored = {n: github.data(RELEASE, n) for n in github.names(RELEASE)}

        class NotHandedOver:
            """Lists every file. A download of one of them never finishes, and uploads may fail as well."""
            asked = 0

            def open(self, request, timeout=None):
                asset = next(a for a in github.releases[101]["assets"].values() if str(a["id"]) == request.full_url.rsplit("/", 1)[1])
                if asset["name"] == name:
                    raise urllib.error.URLError("the download stopped")
                return github.cdn.open(request, timeout)

        class Link:
            cdn = NotHandedOver()

            def open(self, request, timeout=None):
                if request.get_method() == "POST" and not uploads_work:
                    raise urllib.error.HTTPError(request.full_url, 502, "Bad Gateway", {}, None)
                return github.open(request, timeout)
        with pytest.raises(StorageError):
            send(github, three_days.folders[0], Link())
        assert {n: github.data(RELEASE, n) for n in github.names(RELEASE)} == stored, "nothing is removed that could not be read"
        assert a_service_starts(github, tmp_path / "service")[0] == first
        assert send(github, three_days.folders[1])[0]["published"] == three_days.ids[1], "and the next healthy run goes through"

    def test_a_folder_whose_pointer_does_not_name_its_archive_changes_nothing(self, three_days, tmp_path):
        github = a_release_after(three_days, 1)
        stored = {name: github.data(RELEASE, name) for name in github.names(RELEASE)}
        for broken in (POINTER, FALLBACK):
            folder = tmp_path / f"broken-{broken}"
            shutil.copytree(three_days.folders[2], folder)
            pointer = json.loads((folder / broken).read_text(encoding="utf-8"))
            (folder / broken).write_text(json.dumps({**pointer, "archive_sha256": "0" * 64}), encoding="utf-8")
            with pytest.raises(SystemExit, match="not the one its pointer names"):
                send(github, folder)
            assert {name: github.data(RELEASE, name) for name in github.names(RELEASE)} == stored

    @pytest.mark.parametrize("asset", [POINTER, FALLBACK, "archive"])
    def test_disappearing_from_a_second_listing_is_not_permission_to_delete(self, asset, three_days, monkeypatch):
        github = a_release_after(three_days, 0)
        if asset == "archive":
            asset = json.loads(github.data(RELEASE, POINTER))["archive"]
        store = hosted.public_store(ENV, opener=github, plain_opener=github.cdn)
        original = store.read

        def unavailable(name, limit):
            if name == asset:
                raise NoSuchFile("stale second listing")
            return original(name, limit)

        monkeypatch.setattr(store, "read", unavailable)
        github.calls.clear()
        with pytest.raises(StorageError, match="listed file"):
            hosted.publish_bundle({**ENV, "B311_PUBLISH_DIR": str(three_days.folders[0])}, store=store)
        assert not any(method in ("POST", "DELETE") for _, method, _, _ in github.calls)
        assert whole(github, POINTER) and whole(github, FALLBACK)

    @pytest.mark.parametrize("changed", ["archive", FALLBACK, POINTER])
    def test_upload_same_size_corruption_never_costs_both_pointers(self, three_days, changed, tmp_path, monkeypatch):
        github = a_release_after(three_days, 1)
        store = hosted.public_store(ENV, opener=github, plain_opener=github.cdn)
        upload = store.upload
        touched = []

        def damaged(name, data, **kwargs):
            result = upload(name, data, **kwargs)
            touched.append(name)
            if changed == name or (changed == "archive" and name.endswith(".tar.gz")):
                number = next(i for i, a in github.releases[101]["assets"].items() if a["name"] == name)
                github.content[number] = b"x" * len(github.content[number])
            return result

        monkeypatch.setattr(store, "upload", damaged)
        with pytest.raises(StorageError, match="readback"):
            hosted.publish_bundle({**ENV, "B311_PUBLISH_DIR": str(three_days.folders[2])}, store=store)
        if changed != POINTER:
            assert POINTER not in touched
        assert a_service_starts(github, tmp_path / "before")[0] == three_days.ids[1]
        send(github, three_days.folders[2])
        assert a_service_starts(github, tmp_path / "after")[0] == three_days.ids[2]

    def test_a_local_archive_changed_after_inspection_is_not_sent(self, three_days, tmp_path, monkeypatch):
        github = a_release_after(three_days, 1)
        folder = tmp_path / "out"
        shutil.copytree(three_days.folders[2], folder)
        store = hosted.public_store(ENV, opener=github, plain_opener=github.cdn)
        listing = store.files

        def changed():
            for path in folder.glob("*.tar.gz"):
                path.write_bytes(b"not inspected")
            return listing()

        monkeypatch.setattr(store, "files", changed)
        hosted.publish_bundle({**ENV, "B311_PUBLISH_DIR": str(folder)}, store=store)
        assert a_service_starts(github, tmp_path / "recovered")[0] == three_days.ids[2]


# ---------------------------------------------------------------------------
class TestTheCitysSiteIsDown:
    def refresh(self, tmp_path, monkeypatch):
        """Two days of an ordinary job, then the daily command on a day the City's site cannot be reached."""
        import requests
        from b311.snapshot import take_snapshot
        run = a_store_run_for(tmp_path, 1)

        class City:
            def get(self, *args, **kwargs):
                raise requests.ConnectionError("no route to the City")
        monkeypatch.setattr(cli, "take_snapshot", lambda store, **kwargs: take_snapshot(store, session=City(), sleep=lambda seconds: None, **kwargs))
        monkeypatch.setenv("B311_OPS_STORE", str(tmp_path / "store"))
        monkeypatch.setenv("B311_SNAPSHOT_STORE", str(tmp_path / "snapshots"))
        monkeypatch.delenv("B311_SERVICE_URL", raising=False)
        pointer, published = active_pointer(run.store), tmp_path / "published-now"
        assert cli.main(["daily", "--publish", str(published)]) == 2, "a refresh that was refused, with its alert, and not a crash (1)"
        assert active_pointer(run.store) == pointer
        return run, published

    def test_the_daily_command_says_so_and_leaves_everything_as_it_was(self, tmp_path, signing_key, monkeypatch, capsys):
        run, published = self.refresh(tmp_path, monkeypatch)
        assert "catalog could not be read" in capsys.readouterr().out
        assert [a["id"] for a in run.store.read_json("alerts/open.json")] == ["refresh_rejected"]
        github = a_release_after(run, 1)
        stored = {name: github.data(RELEASE, name) for name in github.names(RELEASE)}
        assert send(github, published)[0]["changed"] is False
        assert {name: github.data(RELEASE, name) for name in github.names(RELEASE)} == stored, "on a release that is whole nothing is written"
        assert a_service_starts(github, tmp_path / "service")[0] == run.ids[1]

    @pytest.mark.parametrize("lost", [(POINTER, FALLBACK), ("archives",)])
    def test_a_service_without_a_bundle_does_not_have_to_wait_for_the_city(self, tmp_path, signing_key, monkeypatch, lost):
        run, published = self.refresh(tmp_path, monkeypatch)
        github = a_release_after(run, 1)
        assets = github.releases[101]["assets"]
        for asset_id in [i for i, a in assets.items() if a["name"] in lost or (lost == ("archives",) and a["name"].startswith("bundle-"))]:
            del assets[asset_id]
        assert a_service_starts(github, tmp_path / "before")[0] is None
        assert send(github, published)[0]["changed"] is True
        answering, record = a_service_starts(github, tmp_path / "after")
        assert answering == run.ids[1] and record["on_fallback"] is None


# ---------------------------------------------------------------------------
class TestWhatIsNeverOfferedAsTheFallback:
    def test_a_bundle_that_was_withdrawn(self, tmp_path, signing_key):
        run = a_store_run_for(tmp_path, 2)
        first, second, third = run.ids
        github = a_release_after(run, 2)
        pipeline.rollback(run.store, noon_utc(2) + pd.Timedelta(hours=1), "its forecasts were wrong")
        assert fallback_for_publication(run.store) == {"folder": active_pointer(run.store)["current"]["folder"], "bundle_id": second, "why": "no earlier bundle is kept"}
        rolled_back = tmp_path / "published-rollback"
        cli.do_publish(run.store, rolled_back)
        _, calls = send(a_release_after(run, 2), rolled_back)
        for stop in range(1, calls + 1):
            github = a_release_after(run, 2)
            with pytest.raises(RunnerTakenAway):
                send(github, rolled_back, Until(github, stop_before=stop))
            assert a_service_starts(github, tmp_path / f"stopped-{stop}")[0] in (third, second), "until the rollback lands, the bundle in service is still in service"
        github = a_release_after(run, 2)
        assert send(github, rolled_back)[0] == {"published": second, "fallback": second, "changed": True, "archive_uploaded": False, "older_archives_removed": 0}
        assert (named_by(github, POINTER), named_by(github, FALLBACK)) == (second, second), "no pointer names the withdrawn bundle any more"
        github.releases[101]["assets"] = {asset_id: asset for asset_id, asset in github.releases[101]["assets"].items() if asset["name"] != POINTER}
        answering, record = a_service_starts(github, tmp_path / "pointer-lost")
        assert answering == second and record["on_fallback"] is not None, "with the current pointer lost, the service still never returns to what was withdrawn"

    def test_a_bundle_that_shows_an_issue_type_held_back_since(self, tmp_path, signing_key):
        base = {"forecasts_released": True, "released_recipe": "service_curve_daily", "limited_services": {}, "longest_horizon_days": 30, "horizon_notes": {}, "basis": "a test"}
        run = a_store_run_for(tmp_path, 1, policy=base)
        showing = run.ids[1]
        github = a_release_after(run, 1)
        pipeline.limit_service(run.store, "Pothole", reason="Off by 12 points for two weeks.", by="Yash", now_utc=noon_utc(1) + pd.Timedelta(hours=2))
        daily(run.store, snapshot_on(run.world, 1), salt=SALT, now_utc=noon_utc(1) + pd.Timedelta(hours=2), policy=pipeline.merged_policy(run.store, base))
        held = active_pointer(run.store)["current"]["bundle_id"]
        assert held != showing and active_pointer(run.store)["previous"]["bundle_id"] == showing, "the job keeps the earlier bundle, for a rollback by a person"
        assert fallback_for_publication(run.store)["bundle_id"] == held and fallback_for_publication(run.store)["why"] == "the earlier bundle shows other things"
        folder = tmp_path / "published-held"
        cli.do_publish(run.store, folder)
        send(github, folder, ops=run.store.root)
        github.releases[101]["assets"] = {asset_id: asset for asset_id, asset in github.releases[101]["assets"].items() if asset["name"] != POINTER}
        reader = private_release_reader(REPOSITORY, RELEASE, TOKEN, opener=github, plain_opener=github.cdn, sleep=lambda seconds: None)
        app = create_app(None, admin_token=ADMIN, now=lambda: snapshot_on(run.world, 1).data_end + pd.Timedelta(hours=3), bundle_source=reader, bundle_key=KEY,
                         start_refresher=False, warm_in_background=False)
        client = TestClient(app)
        assert client.get("/readyz").json()["bundle_id"] == held and client.get("/readyz").json()["answering_from_fallback"] is True
        answer = client.get("/api/v1/predictions", params={"service": "Pothole"}).json()
        assert answer["status"] == "limited" and answer["estimate"] is None, "a hold is never undone by falling back"

    def test_another_model_or_a_bundle_stepped_away_from_by_name(self, tmp_path, signing_key):
        run = a_store_run_for(tmp_path, 2)
        first, second, third = run.ids
        pipeline.activate_by_id(run.store, first, noon_utc(2) + pd.Timedelta(hours=1), "the operator went back two steps")
        assert active_pointer(run.store)["previous"]["bundle_id"] == third
        offered = fallback_for_publication(run.store)
        assert offered["bundle_id"] == first and offered["why"] == "the earlier bundle is not an earlier state of the same data"
        pipeline.activate_by_id(run.store, third, noon_utc(2) + pd.Timedelta(hours=2), "and forward again")
        assert fallback_for_publication(run.store)["bundle_id"] == first, "going forward again, the older daily state is an honest fallback"
        # Another model in service: the earlier bundle is not the same model a day younger.
        pointer = active_pointer(run.store)
        run.store.write_json(pipeline.ACTIVE, {**pointer, "previous": {**pointer["previous"], "manifest_sha256": "0" * 64}})
        assert fallback_for_publication(run.store) == {"folder": pointer["current"]["folder"], "bundle_id": third, "why": "the earlier bundle cannot be used (BundleError)"}

    def test_an_earlier_bundle_that_no_longer_passes_the_release_check(self, tmp_path, signing_key, monkeypatch):
        run = a_store_run_for(tmp_path, 1)

        def refuse(_predictor):
            raise BundleError("a later horizon is less likely than an earlier one")
        monkeypatch.setattr(pipeline, "release_check", refuse)
        offered = fallback_for_publication(run.store)
        assert offered["bundle_id"] == run.ids[1] and offered["why"] == "the earlier bundle cannot be used (BundleError)"


# ---------------------------------------------------------------------------
class TestTheServiceAndTheFallback:
    """Through the service itself, reading a folder the job publishes to."""

    def app(self, folder, tmp_path, moment):
        return create_app(None, admin_token=ADMIN, now=lambda: moment, bundle_source=folder_reader(folder), bundle_key=KEY, start_refresher=False,
                          warm_in_background=False)

    def published(self, three_days, tmp_path):
        folder = tmp_path / "downloads"
        shutil.copytree(three_days.folders[2], folder)
        return folder, snapshot_on(three_days.world, 2).data_end + pd.Timedelta(hours=3)

    def test_the_newest_publication_is_used_when_it_can_be(self, three_days, tmp_path):
        folder, moment = self.published(three_days, tmp_path)
        client = TestClient(self.app(folder, tmp_path, moment))
        ready = client.get("/readyz").json()
        assert ready["bundle_id"] == three_days.ids[2] and ready["answering_from_fallback"] is False
        refresh = client.get("/admin/metrics", headers={"X-Admin-Token": ADMIN}).json()["bundle_refresh"]
        assert refresh["on_fallback"] is None and refresh["last_error"] is None

    @pytest.mark.parametrize("damage, said", [
        ("pointer missing", "ACTIVE.json"),
        ("pointer not signed by the job", "signature"),
        ("archive missing", "bundle-"),
        ("archive with other contents", "does not match the hash"),
        ("archive cut short", "does not match the hash"),
    ])
    def test_a_starting_service_that_cannot_use_the_newest_publication_answers_from_the_fallback(self, three_days, tmp_path, damage, said):
        first, second, third = three_days.ids
        folder, moment = self.published(three_days, tmp_path)
        pointer = json.loads((folder / POINTER).read_text(encoding="utf-8"))
        archive = folder / pointer["archive"]
        if damage == "pointer missing":
            (folder / POINTER).unlink()
        elif damage == "pointer not signed by the job":
            (folder / POINTER).write_text(json.dumps({**pointer, "signature": "f" * 64}), encoding="utf-8")
        elif damage == "archive missing":
            archive.unlink()
        elif damage == "archive with other contents":
            archive.write_bytes(archive.read_bytes()[::-1])
        else:
            archive.write_bytes(archive.read_bytes()[:-200])
        app = self.app(folder, tmp_path, moment)
        client = TestClient(app)
        ready = client.get("/readyz")
        assert ready.status_code == 200 and ready.json()["bundle_id"] == second and ready.json()["answering_from_fallback"] is True
        assert client.get("/api/v1/predictions", params={"service": "Pothole"}).json()["bundle_id"] == second
        metrics = client.get("/admin/metrics", headers={"X-Admin-Token": ADMIN}).json()
        assert said in metrics["last_bundle_error"] and said in metrics["bundle_refresh"]["on_fallback"]["the_newest_publication_failed_with"]
        assert metrics["counters"]["bundle_refresh_failed"] == 1
        # The job publishes again. The service moves to the newest publication without being restarted.
        shutil.rmtree(folder)
        shutil.copytree(three_days.folders[2], folder)
        assert app.state.refresher.check() is True
        ready = client.get("/readyz").json()
        assert ready["bundle_id"] == third and ready["answering_from_fallback"] is False
        assert client.get("/admin/metrics", headers={"X-Admin-Token": ADMIN}).json()["last_bundle_error"] is None

    def test_a_newest_bundle_that_fails_the_release_check_in_the_service(self, three_days, tmp_path, monkeypatch):
        first, second, third = three_days.ids
        folder, moment = self.published(three_days, tmp_path)
        from b311.serving import app as service_module
        real = service_module.release_check

        def refuse_the_newest(predictor):
            if predictor.bundle.bundle_id == third:
                raise BundleError("a later horizon is less likely than an earlier one")
            return real(predictor)
        monkeypatch.setattr(service_module, "release_check", refuse_the_newest)
        client = TestClient(self.app(folder, tmp_path, moment))
        ready = client.get("/readyz").json()
        assert ready["bundle_id"] == second and ready["answering_from_fallback"] is True
        assert "later horizon" in client.get("/admin/metrics", headers={"X-Admin-Token": ADMIN}).json()["last_bundle_error"]

    def test_a_service_that_already_answers_never_moves_to_the_fallback(self, three_days, tmp_path):
        first, second, third = three_days.ids
        folder, moment = self.published(three_days, tmp_path)
        app = self.app(folder, tmp_path, moment)
        client = TestClient(app)
        assert client.get("/readyz").json()["bundle_id"] == third
        (folder / POINTER).unlink()                       # a publication is under way, or stopped halfway
        asked = []
        reader = app.state.refresher.reader
        app.state.refresher.reader = lambda name, limit: (asked.append(name), reader(name, limit))[1]
        assert app.state.refresher.check() is False
        ready = client.get("/readyz").json()
        assert ready["bundle_id"] == third and ready["answering_from_fallback"] is False, "what it has is at least as new as the fallback"
        assert asked == [POINTER], "it does not even look at the fallback"
        assert "ACTIVE.json" in client.get("/admin/metrics", headers={"X-Admin-Token": ADMIN}).json()["last_bundle_error"]

    def test_with_no_usable_fallback_either_it_is_not_ready_and_recovers_without_a_restart(self, three_days, tmp_path):
        first, second, third = three_days.ids
        folder, moment = self.published(three_days, tmp_path)
        fallback = json.loads((folder / FALLBACK).read_text(encoding="utf-8"))
        (folder / POINTER).unlink()
        (folder / FALLBACK).write_text(json.dumps({**fallback, "signature": "e" * 64}), encoding="utf-8")   # someone without the key wrote it
        app = self.app(folder, tmp_path, moment)
        client = TestClient(app)
        assert client.get("/healthz").status_code == 200 and client.get("/readyz").status_code == 503
        refresh = client.get("/admin/metrics", headers={"X-Admin-Token": ADMIN}).json()["bundle_refresh"]
        assert "ACTIVE.json" in refresh["last_error"] and "signature" in refresh["fallback_error"] and refresh["on_fallback"] is None
        shutil.copy(three_days.folders[2] / POINTER, folder / POINTER)
        assert app.state.refresher.check() is True
        assert client.get("/readyz").json()["bundle_id"] == third

    def test_on_the_fallback_it_goes_on_looking_and_does_not_load_the_fallback_twice(self, three_days, tmp_path):
        first, second, third = three_days.ids
        folder, moment = self.published(three_days, tmp_path)
        (folder / POINTER).unlink()
        app = self.app(folder, tmp_path, moment)
        refresher = app.state.refresher
        assert refresher.last_result["loaded"] == 1 and refresher.last_result["on_fallback"] is not None
        since = refresher.last_result["on_fallback"]["since_utc"]
        assert refresher.check() is False and refresher.check() is False
        assert refresher.last_result["loaded"] == 1 and refresher.last_result["on_fallback"]["since_utc"] == since
        assert TestClient(app).get("/readyz").json()["bundle_id"] == second


# ---------------------------------------------------------------------------
class TestAnOperatorsRollbackInsideTheService:
    """``/admin/rollback`` returns to the bundle held in memory at once. The lasting rollback is the job's own command.

    The review of 24 December 2026 read in the code that the next check for a new bundle would undo it, a minute later on
    staging, because the pointer still names the bundle the operator had just left.
    """

    def running(self, three_days, tmp_path):
        """A service that started on yesterday's publication and has since moved to today's."""
        folder = tmp_path / "downloads"
        shutil.copytree(three_days.folders[1], folder)
        moment = snapshot_on(three_days.world, 2).data_end + pd.Timedelta(hours=3)
        app = create_app(None, admin_token=ADMIN, now=lambda: moment, bundle_source=folder_reader(folder), bundle_key=KEY, start_refresher=False,
                         warm_in_background=False)
        shutil.copytree(three_days.folders[2], folder, dirs_exist_ok=True)
        assert app.state.refresher.check() is True
        return app, TestClient(app), folder

    def in_service(self, client):
        return client.get("/readyz").json()["bundle_id"]

    def test_it_holds_until_the_job_publishes_another_bundle(self, three_days, tmp_path):
        first, second, third = three_days.ids
        app, client, folder = self.running(three_days, tmp_path)
        assert self.in_service(client) == third
        assert client.post("/admin/rollback", headers={"X-Admin-Token": ADMIN}).json()["bundle_id"] == second
        assert [app.state.refresher.check() for _ in range(3)] == [False, False, False]
        assert self.in_service(client) == second, "the next check must not bring back what the operator has just left"
        board = client.get("/admin/dashboard", headers={"X-Admin-Token": ADMIN}).json()["service"]
        assert board["rolled_back_from"] == third, "and the operator page says why the service is not on the newest publication"
        # The job publishes something else: here its own rollback, to the bundle before. The service follows as usual.
        shutil.copytree(three_days.folders[0], folder, dirs_exist_ok=True)
        assert app.state.refresher.check() is True
        assert self.in_service(client) == first
        assert client.get("/admin/dashboard", headers={"X-Admin-Token": ADMIN}).json()["service"]["rolled_back_from"] is None

    def test_rolling_back_twice_returns_to_the_newest_and_leaves_no_hold(self, three_days, tmp_path):
        first, second, third = three_days.ids
        app, client, _ = self.running(three_days, tmp_path)
        client.post("/admin/rollback", headers={"X-Admin-Token": ADMIN})
        assert client.post("/admin/rollback", headers={"X-Admin-Token": ADMIN}).json()["bundle_id"] == third
        assert app.state.refresher.check() is False and self.in_service(client) == third
