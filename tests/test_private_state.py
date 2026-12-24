"""Where the jobs keep what they remember, and what is allowed to become public.

The state and the monitoring summary are kept on a release of a private
repository. Only the signed model bundle goes to the public release. These
tests hold the rules that keep that true:

* the token reaches GitHub's own two hosts and no other;
* a failed upload can never lose the earlier state;
* storage that cannot be read is an error, never mistaken for "nothing
  stored yet";
* nothing but the bundle and its pointer is ever uploaded to the public
  release, and the job never creates that release itself;
* no key is written to disk, packed into the state, or tracked by Git.
"""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b311.github_releases import NoSuchFile, NotReachable, ReleaseStore, StorageError
from b311.ops import hosted
from tests.fake_github import API, CDN, UPLOADS, FakeGitHub

ROOT = Path(__file__).resolve().parents[1]
TOKEN = "token-for-tests"
STORE_KEY = "k" * 40
GPG = shutil.which("gpg")
needs_gpg = pytest.mark.skipif(GPG is None, reason="needs gpg")
T = pd.Timestamp


def client(github, release="service-state", token=TOKEN, **more):
    return ReleaseStore(github.repository, release, token, opener=github, plain_opener=github.cdn, sleep=lambda seconds: None, **more)


def write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def tree(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


# ---------------------------------------------------------------------------
class TestTheReleaseClient:
    def test_a_release_is_found_by_listing_also_one_that_was_never_published(self):
        github = FakeGitHub()
        github.new_release("something-else"); github.new_release("service-state", draft=True)
        assert client(github).find()["tag_name"] == "service-state"
        assert client(github, release="not-there").find() is None

    def test_a_missing_release_is_created_and_never_marked_as_the_latest(self):
        github = FakeGitHub()
        client(github).ensure("Service state", "notes")
        assert github.last_created == {"tag_name": "service-state", "name": "Service state", "body": "notes", "draft": False, "prerelease": False, "make_latest": "false"}
        client(github, release="rehearsal-1", draft=True).ensure("Rehearsal", "")
        assert github.last_created["draft"] is True and "make_latest" not in github.last_created, "an unpublished release cannot be the latest, so the question is not asked"
        assert len(github.releases) == 2 and client(github).ensure("again", "")["tag_name"] == "service-state" and len(github.releases) == 2

    def test_a_file_goes_up_and_comes_back_and_the_token_stays_with_github(self, tmp_path):
        github = FakeGitHub()
        store = client(github)
        source = tmp_path / "big.bin"; source.write_bytes(b"0123456789" * 300_000)
        assert store.upload("big.bin", source, title="Service state") == {"name": "big.bin", "size": 3_000_000, "created_at": github.releases[101]["assets"][102]["created_at"]}
        assert store.download("big.bin", tmp_path / "back.bin", limit=5_000_000) == 3_000_000
        assert (tmp_path / "back.bin").read_bytes() == source.read_bytes()
        assert github.hosts_that_saw_the_token() == [API, UPLOADS]
        assert github.cdn_calls == [(f"{CDN}/signed/102", None)], "the signed address is fetched without the token"

    def test_a_download_answered_directly_also_works(self, tmp_path):
        github = FakeGitHub(redirect=False)
        github.new_release("service-state"); github.put("service-state", "monitoring.json", b'{"alerts": []}')
        assert client(github).read("monitoring.json", 1000, work_dir=tmp_path) == b'{"alerts": []}' and github.cdn_calls == []

    def test_a_name_is_used_once_unless_the_file_is_being_replaced(self):
        github = FakeGitHub()
        store = client(github)
        store.upload("monitoring.json", b"one", title="Service state")
        with pytest.raises(StorageError, match="already on the release"):
            store.upload("monitoring.json", b"two")
        assert github.data("service-state", "monitoring.json") == b"one"
        store.upload("monitoring.json", b"two", replace=True)
        assert github.data("service-state", "monitoring.json") == b"two" and github.names("service-state") == ["monitoring.json"]

    def test_a_new_release_is_waited_for_until_the_listing_shows_it(self):
        """Seen on GitHub on 23 December 2026: a release created by one call was missing from the listing made right after."""
        github = FakeGitHub()
        github.listing_lag = 4
        waits = []
        first_step = ReleaseStore("someone/state", "service-state", TOKEN, opener=github, plain_opener=github.cdn, sleep=waits.append)
        created = first_step.ensure("Service state", "notes")
        assert first_step.listing_lag_seconds == 8.0 and waits == [2.0, 2.0, 2.0, 2.0], "it waited through the four listings that did not show it"
        later_step = client(github)
        assert later_step.find()["id"] == created["id"], "so a later step finds it"
        later_step.ensure("Service state", "notes")
        assert len(github.releases) == 1, "and does not make a second one"

    def test_a_release_the_listing_never_shows_is_removed_again(self):
        github = FakeGitHub()
        github.sees_drafts = False
        with pytest.raises(StorageError, match="still did not show it after 60 seconds, so it was removed again"):
            client(github, release="rehearsal-1", draft=True).ensure("Rehearsal", "")
        assert github.releases == {}, "nothing is left that could not be found again"

    def test_a_release_that_exists_but_is_not_listed_yet_is_found_and_not_made_twice(self):
        github = FakeGitHub()
        github.new_release("service-state", hidden_for=3)
        found = client(github).ensure("Service state", "notes")
        assert found["tag_name"] == "service-state" and len(github.releases) == 1

    def test_what_this_object_uploaded_or_removed_is_known_before_the_listing_catches_up(self):
        github = FakeGitHub()
        github.file_lag = 50
        store = client(github)
        store.upload("state-1.bin", b"one", title="Service state")
        store.upload("state-2.bin", b"two")
        assert store.names() == ["state-1.bin", "state-2.bin"], "its own uploads are listed at once"
        assert client(github).names() == [], "a listing that lags shows another object nothing yet"
        github.file_lag = 0
        store.upload("state-3.bin", b"three")
        for asset in next(iter(github.releases.values()))["assets"].values():
            asset["hidden_for"] = 0
        store.delete("state-1.bin")
        assert store.names() == ["state-2.bin", "state-3.bin"]

    def test_a_long_lived_reader_notices_a_release_that_was_deleted_and_made_again(self, tmp_path):
        """The web service keeps one reader for days. A staging run deletes its releases and makes them again under the same names."""
        github = FakeGitHub()
        first = github.new_release("staging-data"); github.put("staging-data", "ACTIVE.json", b'{"bundle_id": "one"}')
        reader = client(github, release="staging-data")
        assert reader.read("ACTIVE.json", 1000, work_dir=tmp_path) == b'{"bundle_id": "one"}'
        del github.releases[first]
        github.new_release("staging-data"); github.put("staging-data", "ACTIVE.json", b'{"bundle_id": "two"}')
        assert reader.read("ACTIVE.json", 1000, work_dir=tmp_path) == b'{"bundle_id": "two"}'
        github.releases.clear()
        with pytest.raises(FileNotFoundError):
            reader.read("ACTIVE.json", 1000, work_dir=tmp_path)

    def test_a_refusal_says_which_field_github_objected_to(self):
        github = FakeGitHub()
        store = client(github)
        problem = store._fail("creating the release", 422, json.dumps({"message": "Validation Failed", "errors": [{"resource": "Release", "code": "invalid", "field": "make_latest"}]}).encode())
        assert str(problem) == "creating the release: GitHub answered 422 (Validation Failed: make_latest/invalid)"

    def test_without_a_title_the_release_is_never_created(self):
        github = FakeGitHub()
        with pytest.raises(StorageError, match="does not exist"):
            client(github).upload("monitoring.json", b"one")
        assert github.releases == {}

    def test_a_failed_upload_is_tried_again_and_leaves_no_stub(self):
        github = FakeGitHub()
        github.failing_uploads = 2
        client(github).upload("state-1.bin", b"payload", title="Service state")
        assert github.names("service-state") == ["state-1.bin"] and github.data("service-state", "state-1.bin") == b"payload"

    def test_an_upload_that_keeps_failing_is_an_error_and_leaves_nothing_behind(self):
        github = FakeGitHub()
        github.new_release("service-state"); github.put("service-state", "earlier.bin", b"earlier")
        github.failing_uploads = 99
        with pytest.raises(StorageError, match="could not be uploaded"):
            client(github).upload("state-2.bin", b"payload")
        assert github.names("service-state") == ["earlier.bin"]

    def test_a_half_written_file_is_never_listed_or_read(self, tmp_path):
        github = FakeGitHub()
        github.new_release("service-state"); github.put("service-state", "whole.bin", b"whole"); github.put("service-state", "half.bin", b"", state="starter")
        store = client(github)
        assert store.names() == ["whole.bin"]
        with pytest.raises(NoSuchFile):
            store.download("half.bin", tmp_path / "half.bin", limit=100)
        with pytest.raises(FileNotFoundError):
            store.read("never-there.bin", 100, work_dir=tmp_path)

    def test_a_download_that_arrives_short_is_refused_and_removed(self, tmp_path):
        github = FakeGitHub()
        github.new_release("service-state"); github.put("service-state", "state.bin", b"complete")
        github.cdn.truncate = True
        with pytest.raises(StorageError, match="arrived as 7 bytes where GitHub lists 8"):
            client(github).download("state.bin", tmp_path / "state.bin", limit=100)
        assert not (tmp_path / "state.bin").exists()

    def test_a_file_over_the_limit_is_refused(self, tmp_path):
        github = FakeGitHub()
        github.new_release("service-state"); github.put("service-state", "huge.bin", b"x" * 500)
        with pytest.raises(StorageError, match="larger than allowed"):
            client(github).download("huge.bin", tmp_path / "huge.bin", limit=100)

    def test_a_repository_that_cannot_be_read_is_an_error_and_not_an_empty_store(self):
        github = FakeGitHub()
        github.new_release("service-state"); github.put("service-state", "state.bin", b"x")
        expired = client(github, token="an-expired-token")
        with pytest.raises(NotReachable, match="has not expired"):
            expired.names()
        elsewhere = ReleaseStore("someone/renamed", "service-state", TOKEN, opener=github, plain_opener=github.cdn, sleep=lambda s: None)
        with pytest.raises(NotReachable):
            elsewhere.find()

    def test_a_read_only_token_reads_and_cannot_write(self, tmp_path):
        github = FakeGitHub()
        github.new_release("service-state"); github.put("service-state", "monitoring.json", b"{}")
        github.read_only = True
        store = client(github)
        assert store.read("monitoring.json", 100, work_dir=tmp_path) == b"{}"
        with pytest.raises(NotReachable):
            store.upload("monitoring.json", b"[]", replace=True)
        assert github.data("service-state", "monitoring.json") == b"{}"

    def test_the_token_is_in_no_error_and_not_in_the_object_s_own_text(self):
        github = FakeGitHub()
        secret = "ghp_THIS-IS-THE-TOKEN-0123456789"
        store = client(github, token=secret)
        assert secret not in repr(store) and secret not in str(store) and secret not in json.dumps([k for k in vars(store) if not k.startswith("_")])
        github.network_down = 99
        for attempt in (store.find, store.names, lambda: store.upload("a.bin", b"x", title="t")):
            with pytest.raises(Exception) as raised:
                attempt()
            assert secret not in str(raised.value) and secret not in repr(raised.value)
        github.network_down = 0
        with pytest.raises(NotReachable) as raised:
            store.find()
        assert secret not in str(raised.value) and "someone/state" not in str(raised.value), "the private repository's name stays out of public logs too"

    def test_a_retired_api_version_is_asked_again_without_naming_one(self):
        github = FakeGitHub()
        github.new_release("service-state")
        github.retired_versions = {"2026-03-10"}
        store = client(github)
        assert store.find()["tag_name"] == "service-state"
        assert github.versions_seen[:2] == ["2026-03-10", None]
        store.upload("a.bin", b"x")
        assert set(github.versions_seen[2:]) == {None}, "once refused, the version is not named again"

    def test_the_network_failing_once_is_tried_again(self):
        github = FakeGitHub()
        github.new_release("service-state")
        github.network_down = 2
        assert client(github).find() is not None
        github.network_down = 3
        with pytest.raises(StorageError, match="could not be reached"):
            client(github).find()

    def test_names_and_addresses_are_checked_before_anything_is_sent(self):
        github = FakeGitHub()
        for repository, release, token in (("no-slash", "r", "t"), ("a/b/c", "r", "t"), ("a/b", "has space", "t"), ("a/b", "r", ""), ("a/b", "../x", "t")):
            with pytest.raises(ValueError):
                ReleaseStore(repository, release, token)
        store = client(github)
        for name in ("../escape", "a/b.txt", "", "a b.txt", ".hidden"):
            with pytest.raises(ValueError):
                store.upload(name, b"x", title="t")
        for url in ("https://example.org/repos/someone/state/releases", f"{API}/repos/someone/state-evil/releases", f"{API}/user", "http://api.github.com/repos/someone/state/releases"):
            with pytest.raises(StorageError, match="refusing to send the token"):
                store._call("GET", url)
        assert github.calls == []

    def test_a_listing_that_points_outside_the_repository_is_refused(self, tmp_path):
        github = FakeGitHub()
        github.new_release("service-state"); github.put("service-state", "monitoring.json", b"{}")
        github._asset_json = lambda asset: {**asset, "url": "https://evil.example/steal"}
        with pytest.raises(StorageError, match="outside the repository"):
            client(github).download("monitoring.json", tmp_path / "m.json", limit=100)
        assert github.cdn_calls == [] and all(host == API for host, _, _, _ in github.calls)


# ---------------------------------------------------------------------------
def machine(tmp_path: Path, name: str, **more) -> dict:
    return {"B311_STATE_REPO": "someone/state", "B311_STATE_TOKEN": TOKEN, "B311_STORE_KEY": STORE_KEY, "INPUT_COMMAND": "daily", "GITHUB_RUN_ID": "7001",
            "GITHUB_RUN_ATTEMPT": "1", "B311_OPS_STORE": str(tmp_path / name / "ops"), "B311_SNAPSHOT_STORE": str(tmp_path / name / "snapshots"),
            "B311_LOADED_STATE": str(tmp_path / name / "loaded-state.txt"), **more}


def fill(env: dict, marker: str = "first") -> None:
    ops, snapshots = Path(env["B311_OPS_STORE"]), Path(env["B311_SNAPSHOT_STORE"])
    write(ops / "bundles" / "ACTIVE.json", "{}"); write(ops / "registry" / "cases.parquet", f"registry {marker} CASE-ROWS-IN-THE-CLEAR")
    write(ops / "predictions" / "index.jsonl", "{}\n"); write(ops / "monitoring" / "latest.json", json.dumps({"alerts": {"open": []}, "marker": marker}))
    write(snapshots / "runs" / "20270101T140000Z" / "manifest.json", '{"rows": 1}'); write(snapshots / "LATEST", "20270101T140000Z")


@needs_gpg
class TestSavingAndLoadingTheState:
    def save(self, github, env, tmp_path, when):
        return hosted.save_state(env, work=tmp_path / "out" / when.replace(":", "").replace(" ", "T"), store=hosted.state_store(env, opener=github, plain_opener=github.cdn, sleep=lambda s: None), now_utc=T(when))

    def load(self, github, env, tmp_path, tag="in"):
        return hosted.load_state(env, work=tmp_path / tag, store=hosted.state_store(env, opener=github, plain_opener=github.cdn, sleep=lambda s: None), sleep=lambda s: None)

    def test_the_state_survives_the_trip_to_a_second_machine_and_is_unreadable_on_the_way(self, tmp_path):
        github = FakeGitHub()
        one, two = machine(tmp_path, "one"), machine(tmp_path, "two")
        fill(one)
        saved = self.save(github, one, tmp_path, "2027-01-05 14:40:12")
        assert saved["state"] == "state-20270105T144012Z-r7001-1.tar.gz.gpg" and saved["files"] == 6 and saved["monitoring_summary_stored"] is True
        stored = github.data("service-state", saved["state"])
        assert b"CASE-ROWS-IN-THE-CLEAR" not in stored and stored[:2] != b"\x1f\x8b", "what is stored is neither readable nor a plain archive"
        loaded = self.load(github, two, tmp_path)
        assert loaded["state"] == saved["state"] and loaded["files"] == 6
        assert tree(Path(two["B311_OPS_STORE"])) == tree(Path(one["B311_OPS_STORE"])) and tree(Path(two["B311_SNAPSHOT_STORE"])) == tree(Path(one["B311_SNAPSHOT_STORE"]))
        assert not list((tmp_path / "in").glob("*.tar.gz")), "the decrypted archive is removed after unpacking"
        assert not list((tmp_path / "out").rglob("state.tar.gz")), "and so is the one made before encrypting"
        assert github.hosts_that_saw_the_token() == [API, UPLOADS] and all(auth is None for _, auth in github.cdn_calls)

    def test_another_key_cannot_open_it(self, tmp_path):
        github = FakeGitHub()
        one = machine(tmp_path, "one"); fill(one)
        self.save(github, one, tmp_path, "2027-01-05 14:40:12")
        thief = machine(tmp_path, "thief", B311_STORE_KEY="z" * 40)
        with pytest.raises(StorageError, match="the key may be wrong"):
            self.load(github, thief, tmp_path)
        assert not Path(thief["B311_OPS_STORE"]).exists() or not any(Path(thief["B311_OPS_STORE"]).iterdir())

    def test_a_short_key_is_refused_before_anything_is_stored(self, tmp_path):
        github = FakeGitHub()
        one = machine(tmp_path, "one", B311_STORE_KEY="short"); fill(one)
        with pytest.raises(SystemExit, match="shorter than 32"):
            self.save(github, one, tmp_path, "2027-01-05 14:40:12")
        assert github.names("service-state") == []

    def test_every_run_writes_a_new_name_and_the_six_newest_are_kept(self, tmp_path):
        github = FakeGitHub()
        one = machine(tmp_path, "one"); fill(one)
        names = [self.save(github, {**one, "GITHUB_RUN_ID": str(8000 + day)}, tmp_path, f"2027-01-{day:02d} 14:40:00")["state"] for day in range(1, 10)]
        kept = [n for n in github.names("service-state") if n.startswith("state-")]
        assert kept == names[-6:] and len(set(names)) == 9
        assert github.names("service-state").count("monitoring.json") == 1

    def test_a_failed_upload_leaves_the_earlier_state_as_the_one_the_next_run_loads(self, tmp_path):
        github = FakeGitHub()
        one = machine(tmp_path, "one"); fill(one, "first")
        first = self.save(github, one, tmp_path, "2027-01-05 14:40:12")["state"]
        write(Path(one["B311_OPS_STORE"]) / "registry" / "cases.parquet", "registry second")
        github.failing_uploads = 99
        with pytest.raises(StorageError):
            self.save(github, one, tmp_path, "2027-01-06 14:40:12")
        github.failing_uploads = 0
        assert [n for n in github.names("service-state") if n.startswith("state-")] == [first]
        two = machine(tmp_path, "two")
        assert self.load(github, two, tmp_path)["state"] == first
        assert (Path(two["B311_OPS_STORE"]) / "registry" / "cases.parquet").read_text(encoding="utf-8").startswith("registry first")

    def test_a_clock_that_runs_backwards_cannot_hide_the_new_state(self, tmp_path):
        github = FakeGitHub()
        one = machine(tmp_path, "one"); fill(one)
        first = self.save(github, one, tmp_path, "2027-01-05 14:40:12")["state"]
        second = self.save(github, {**one, "GITHUB_RUN_ID": "7002"}, tmp_path, "2027-01-04 09:00:00")["state"]
        assert second == "state-20270105T144013Z-r7002-1.tar.gz.gpg" and sorted([first, second])[-1] == second

    def test_a_run_that_started_from_an_older_state_cannot_save_over_a_newer_one(self, tmp_path):
        """Two runs overlap, or the listing was behind when the second one loaded. The second must not discard the first one's work."""
        github = FakeGitHub()
        one = machine(tmp_path, "one"); fill(one, "first")
        first = self.save(github, one, tmp_path, "2027-01-05 14:40:12")["state"]
        late = machine(tmp_path, "late")
        assert self.load(github, late, tmp_path, "late-in")["state"] == first
        fill(one, "second")
        second = self.save(github, {**one, "GITHUB_RUN_ID": "7002"}, tmp_path, "2027-01-05 18:40:12")["state"]
        with pytest.raises(StorageError, match="a newer state was stored after this run loaded its own"):
            self.save(github, {**late, "GITHUB_RUN_ID": "7003"}, tmp_path, "2027-01-05 18:41:00")
        assert [n for n in github.names("service-state") if n.startswith("state-")] == [first, second]
        again = machine(tmp_path, "again")
        assert self.load(github, again, tmp_path, "again-in")["state"] == second
        assert self.save(github, {**again, "GITHUB_RUN_ID": "7004"}, tmp_path, "2027-01-05 18:45:00")["state"].startswith("state-20270105T184500Z-r7004")

    def test_a_first_start_cannot_save_over_a_state_that_appeared_meanwhile(self, tmp_path):
        github = FakeGitHub()
        starting = machine(tmp_path, "starting", INPUT_COMMAND="start")
        assert self.load(github, starting, tmp_path, "starting-in")["state"] is None
        one = machine(tmp_path, "one"); fill(one, "first")
        first = self.save(github, one, tmp_path, "2027-01-05 14:40:12")["state"]
        fill(starting, "a second first start")
        with pytest.raises(StorageError, match="a newer state was stored"):
            self.save(github, starting, tmp_path, "2027-01-05 14:50:00")
        assert [n for n in github.names("service-state") if n.startswith("state-")] == [first]

    def test_two_saves_in_one_run_build_on_each_other(self, tmp_path):
        github = FakeGitHub()
        one = machine(tmp_path, "one", INPUT_COMMAND="start"); fill(one, "first")
        assert self.load(github, one, tmp_path)["state"] is None
        first = self.save(github, one, tmp_path, "2027-01-05 14:40:12")["state"]
        fill(one, "after the daily job")
        second = self.save(github, one, tmp_path, "2027-01-05 14:55:00")["state"]
        assert [n for n in github.names("service-state") if n.startswith("state-")] == [first, second]

    def test_a_state_the_listing_does_not_show_yet_is_waited_for(self, tmp_path):
        """A run that starts seconds after another one saved must not be told that nothing is stored."""
        github = FakeGitHub()
        one = machine(tmp_path, "one"); fill(one)
        saved = self.save(github, one, tmp_path, "2027-01-05 14:40:12")["state"]
        for asset in next(iter(github.releases.values()))["assets"].values():
            asset["hidden_for"] = 3                                  # the listing is three calls behind
        assert self.load(github, machine(tmp_path, "two"), tmp_path)["state"] == saved

    def test_with_nothing_stored_only_the_first_start_may_run(self, tmp_path):
        github = FakeGitHub()
        with pytest.raises(SystemExit, match="The first command to run is start"):
            self.load(github, machine(tmp_path, "two"), tmp_path)
        assert self.load(github, machine(tmp_path, "two", INPUT_COMMAND="start"), tmp_path)["state"] is None

    def test_storage_that_cannot_be_read_is_never_mistaken_for_a_first_start(self, tmp_path):
        github = FakeGitHub()
        one = machine(tmp_path, "one"); fill(one)
        self.save(github, one, tmp_path, "2027-01-05 14:40:12")
        expired = machine(tmp_path, "two", INPUT_COMMAND="start", B311_STATE_TOKEN="an-expired-token")
        with pytest.raises(NotReachable):
            self.load(github, expired, tmp_path)
        assert not Path(expired["B311_OPS_STORE"]).exists()

    def test_a_stray_file_on_the_release_is_never_taken_for_a_state(self, tmp_path):
        github = FakeGitHub()
        one = machine(tmp_path, "one"); fill(one)
        saved = self.save(github, one, tmp_path, "2027-01-05 14:40:12")["state"]
        for stray in ("state-99999999T999999Z.tar.gz.gpg", "state-zzz.tar.gz.gpg", "statement.txt", "zz-last.bin"):
            github.put("service-state", stray, b"not a state")
        assert self.load(github, machine(tmp_path, "two"), tmp_path)["state"] == saved

    def test_the_monitoring_summary_is_stored_privately_and_replaced_each_run(self, tmp_path):
        github = FakeGitHub()
        one = machine(tmp_path, "one"); fill(one, "first")
        self.save(github, one, tmp_path, "2027-01-05 14:40:12")
        assert json.loads(github.data("service-state", "monitoring.json"))["marker"] == "first"
        fill(one, "second")
        self.save(github, one, tmp_path, "2027-01-06 14:40:12")
        assert json.loads(github.data("service-state", "monitoring.json"))["marker"] == "second"

    def test_nothing_is_saved_when_no_bundle_is_in_service(self, tmp_path):
        github = FakeGitHub()
        empty = machine(tmp_path, "one")
        assert self.save(github, empty, tmp_path, "2027-01-05 14:40:12")["state"] is None and github.calls == []

    def test_the_passphrase_is_never_on_a_command_line(self, tmp_path, monkeypatch):
        seen = []
        real = subprocess.run

        def watching(command, **kwargs):
            seen.append((list(command), kwargs.get("input")))
            return real(command, **kwargs)
        monkeypatch.setattr(hosted.subprocess, "run", watching)
        source = write(tmp_path / "plain.txt", "content")
        hosted.encrypt(source, tmp_path / "plain.txt.gpg", STORE_KEY)
        hosted.decrypt(tmp_path / "plain.txt.gpg", tmp_path / "back.txt", STORE_KEY)
        assert (tmp_path / "back.txt").read_text(encoding="utf-8") == "content"
        for command, piped in seen:
            assert STORE_KEY not in " ".join(command) and "--passphrase-fd" in command and piped == (STORE_KEY + "\n").encode()


class TestNoKeyTravels:
    def test_key_files_are_left_out_of_the_state_even_though_it_is_encrypted(self, tmp_path):
        ops, snapshots = tmp_path / "ops", tmp_path / "snapshots"
        write(ops / "bundles" / "ACTIVE.json", "{}"); write(ops / "registry" / "cases.parquet", "registry")
        for name in ("match_salt", ".env", ".env.local", "signing.key", "server.pem", "old-state.tar.gz.gpg", "nested/match_salt"):
            write(ops / name, "A-KEY-THAT-MUST-NOT-TRAVEL")
        hosted.pack_state(tmp_path / "state.tar.gz", ops, snapshots)
        hosted.unpack_state(tmp_path / "state.tar.gz", tmp_path / "two" / "ops", tmp_path / "two" / "snapshots")
        assert sorted(tree(tmp_path / "two" / "ops")) == ["bundles/ACTIVE.json", "registry/cases.parquet"]

    def test_the_jobs_write_no_key_to_disk(self, tmp_path, monkeypatch):
        """Run the loop with recognisable keys, publish, pack, then search every file that was written for them."""
        from b311.ops.pipeline import active_pointer, bootstrap, daily
        from b311.ops.publish import publish
        from b311.ops.registry import load_or_create_salt
        from b311.ops.store import OpsStore
        from tests.test_ops_pipeline import noon_utc, snapshot_on
        from tests.test_target_and_features import cases_from, history_rows
        salt_text, signing_key = "SALT" + "5a" * 30, b"SIGNING" + b"6b" * 30
        monkeypatch.setenv("B311_MATCH_SALT", salt_text)
        salt = load_or_create_salt(tmp_path / "work" / "ops" / "match_salt")
        assert salt == salt_text.encode() and not (tmp_path / "work" / "ops" / "match_salt").exists(), "with the key in the environment no key file is made"
        (tmp_path / "world").mkdir()
        world = cases_from(tmp_path / "world", history_rows(days=95) + history_rows(days=95, service="Street Light Outage", neighborhood="Roxbury", id_base=50000))
        store = OpsStore(tmp_path / "work" / "ops")
        bootstrap(store, snapshot_on(world, 0), salt=salt, now_utc=noon_utc(0), model_version="counting-v1", recipe="service_curve_daily")
        daily(store, snapshot_on(world, 1), salt=salt, now_utc=noon_utc(1), trigger="simulation")
        publish(store.path("bundles", active_pointer(store)["current"]["folder"]), tmp_path / "work" / "published", signing_key, monitoring={"alerts": {"open": []}})
        hosted.pack_state(tmp_path / "work" / "state.tar.gz", store.root, tmp_path / "work" / "snapshots")
        hosted.unpack_state(tmp_path / "work" / "state.tar.gz", tmp_path / "work" / "unpacked" / "ops", tmp_path / "work" / "unpacked" / "snapshots")
        written = [p for p in (tmp_path / "work").rglob("*") if p.is_file() and p.name != "state.tar.gz"]
        assert len(written) > 20
        for path in written:
            data = path.read_bytes()
            assert salt_text.encode() not in data and signing_key not in data and signing_key.hex().encode() not in data, f"a key was written to {path.name}"


# ---------------------------------------------------------------------------
class TestWhatACommandPrints:
    def test_it_goes_to_a_file_and_the_log_gets_one_line(self, tmp_path, capsys):
        def command(argv):
            print("recent Brier 0.1105; open alert: service_off Illegal Parking"); print("a second line", file=sys.stderr)
            return 2
        assert hosted.run_quietly(["daily"], tmp_path / "job-output.txt", command) == 2
        shown = capsys.readouterr()
        assert shown.out.strip() == "python -m b311.ops daily: finished, and a critical alert is open (exit status 2). Its 2 lines of output are kept out of this log and stored privately."
        assert shown.err == "" and "0.1105" in (tmp_path / "job-output.txt").read_text(encoding="utf-8")

    def test_a_crash_shows_its_kind_and_keeps_its_details_private(self, tmp_path, capsys):
        def command(argv):
            raise RuntimeError("row 5 of the registry is broken: 101004912345")
        assert hosted.run_quietly(["daily"], tmp_path / "job-output.txt", command) == 1
        shown = capsys.readouterr().out
        assert "failed (exit status 1), RuntimeError" in shown and "101004912345" not in shown and "registry" not in shown
        assert "101004912345" in (tmp_path / "job-output.txt").read_text(encoding="utf-8"), "the owner can still read why"

    @pytest.mark.parametrize("ending, code, words", [(0, 0, "finished (exit status 0)"), (3, 3, "did not run: the jobs are paused"), ("B311_BUNDLE_KEY is not set", 1, "failed (exit status 1)")])
    def test_every_ending_is_reported(self, tmp_path, capsys, ending, code, words):
        def command(argv):
            raise SystemExit(ending)
        assert hosted.run_quietly(["status"], tmp_path / "job-output.txt", command) == code
        assert words in capsys.readouterr().out

    def test_it_is_stored_privately_under_the_command_s_name_and_old_ones_are_dropped(self, tmp_path):
        github = FakeGitHub()
        env = machine(tmp_path, "one", INPUT_COMMAND="weekly-report", B311_JOB_OUTPUT=str(write(tmp_path / "job-output.txt", "the weekly report")))
        for day in range(1, 26):
            store = hosted.state_store(env, opener=github, plain_opener=github.cdn, sleep=lambda s: None)
            assert hosted.save_output(env, store=store, now_utc=T(f"2027-01-{day:02d} 14:40:00"))["output"] == f"output-202701{day:02d}T144000Z-weekly-report.txt"
        names = github.names("service-state")
        assert len(names) == 20 and names[0] == "output-20270106T144000Z-weekly-report.txt"
        assert github.data("service-state", names[-1]) == b"the weekly report"

    def test_failing_to_store_it_is_a_warning_and_never_the_reason_a_run_fails(self, tmp_path):
        github = FakeGitHub()
        env = machine(tmp_path, "one", B311_STATE_TOKEN="an-expired-token", B311_JOB_OUTPUT=str(write(tmp_path / "job-output.txt", "text")))
        result = hosted.save_output(env, store=hosted.state_store(env, opener=github, plain_opener=github.cdn, sleep=lambda s: None))
        assert result["output"] is None and "could not be stored" in result["warning"]
        assert hosted.save_output({**env, "B311_STATE_REPO": ""})["output"] is None
        assert hosted.save_output({**env, "B311_JOB_OUTPUT": str(tmp_path / "nothing.txt")}) == {"output": None, "note": "the command printed nothing"}


# ---------------------------------------------------------------------------
def small_archive(**files) -> bytes:
    """A real archive with a few JSON files in it: small_archive(manifest={"a": 1}) holds manifest.json."""
    import io
    import tarfile
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, content in files.items():
            data = json.dumps(content).encode("utf-8")
            info = tarfile.TarInfo(f"{name}.json"); info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def published(tmp_path: Path, bundle_id: str = "blend-1+20270105T0831+abcd1234", content: bytes = b"archive bytes") -> dict:
    """A publish folder. ``content`` tells one archive from another. Bytes that are an archive already are taken as they are."""
    folder = tmp_path / "published"
    folder.mkdir(exist_ok=True)
    if not content.startswith(b"\x1f\x8b"):
        content = small_archive(manifest={"text": content.decode("utf-8")})
    archive = f"bundle-{bundle_id.replace('+', '_')}.tar.gz"
    (folder / archive).write_bytes(content)
    pointer = {"bundle_id": bundle_id, "archive": archive, "archive_sha256": hashlib.sha256(content).hexdigest(), "archive_bytes": len(content), "signature": "f" * 64}
    (folder / "ACTIVE.json").write_text(json.dumps(pointer), encoding="utf-8")
    (folder / "monitoring.json").write_text(json.dumps({"alerts": {"open": ["PRIVATE-MONITORING-DATA"]}}), encoding="utf-8")
    return {"GITHUB_REPOSITORY": "someone/public", "GITHUB_TOKEN": TOKEN, "B311_PUBLISH_DIR": str(folder)}


class TestPublishingTheBundle:
    def public(self, github, env):
        return hosted.public_store(env, opener=github, plain_opener=github.cdn, sleep=lambda s: None)

    def test_only_the_archive_and_the_pointer_go_public_and_the_pointer_goes_last(self, tmp_path):
        github = FakeGitHub("someone/public")
        github.new_release("service-data")
        env = published(tmp_path)
        result = hosted.publish_bundle(env, store=self.public(github, env))
        assert result == {"published": "blend-1+20270105T0831+abcd1234", "changed": True, "archive_uploaded": True, "older_archives_removed": 0}
        assert github.names("service-data") == ["ACTIVE.json", "bundle-blend-1_20270105T0831_abcd1234.tar.gz"]
        created = {a["name"]: a["created_at"] for a in github.releases[101]["assets"].values()}
        assert created["bundle-blend-1_20270105T0831_abcd1234.tar.gz"] < created["ACTIVE.json"], "a pointer is never published before the file it points to"
        assert all(b"PRIVATE-MONITORING-DATA" not in data for data in github.content.values())

    def test_the_job_never_creates_the_public_release(self, tmp_path):
        github = FakeGitHub("someone/public")
        env = published(tmp_path)
        with pytest.raises(SystemExit, match="owner's decision"):
            hosted.publish_bundle(env, store=self.public(github, env))
        assert github.releases == {} and not any(method == "POST" for _, method, _, _ in github.calls)

    def test_publishing_the_same_bundle_again_uploads_nothing(self, tmp_path):
        github = FakeGitHub("someone/public")
        github.new_release("service-data")
        env = published(tmp_path)
        hosted.publish_bundle(env, store=self.public(github, env))
        before = len([c for c in github.calls if c[1] in ("POST", "DELETE")])
        assert hosted.publish_bundle(env, store=self.public(github, env)) == {"published": "blend-1+20270105T0831+abcd1234", "changed": False}
        assert len([c for c in github.calls if c[1] in ("POST", "DELETE")]) == before

    def test_a_new_pointer_for_the_same_archive_replaces_only_the_pointer(self, tmp_path):
        github = FakeGitHub("someone/public")
        github.new_release("service-data")
        env = published(tmp_path)
        hosted.publish_bundle(env, store=self.public(github, env))
        pointer_path = Path(env["B311_PUBLISH_DIR"]) / "ACTIVE.json"
        pointer = json.loads(pointer_path.read_text(encoding="utf-8")); pointer["signature"] = "e" * 64
        pointer_path.write_text(json.dumps(pointer), encoding="utf-8")
        assert hosted.publish_bundle(env, store=self.public(github, env))["archive_uploaded"] is False
        assert json.loads(github.data("service-data", "ACTIVE.json"))["signature"] == "e" * 64

    def test_an_archive_made_again_with_the_same_size_and_other_bytes_is_not_taken_for_the_stored_one(self, tmp_path):
        # What broke staging on 24 December 2026: the same bundle was packed again a moment later. Same name, same size,
        # other bytes. The stored archive was kept and the pointer replaced, so the pointer named contents that were not there.
        github = FakeGitHub("someone/public")
        github.new_release("service-data")
        env = published(tmp_path, content=b"archive bytes, packed at one moment")
        hosted.publish_bundle(env, store=self.public(github, env))
        env = published(tmp_path, content=b"archive bytes, packed at another one")
        assert hosted.publish_bundle(env, store=self.public(github, env))["archive_uploaded"] is True
        pointer = json.loads(github.data("service-data", "ACTIVE.json"))
        stored = github.data("service-data", pointer["archive"])
        assert hashlib.sha256(stored).hexdigest() == pointer["archive_sha256"], "what the pointer names is what is stored"

    def test_a_pointer_that_does_not_name_its_own_archive_is_never_published(self, tmp_path):
        github = FakeGitHub("someone/public")
        github.new_release("service-data")
        env = published(tmp_path)
        pointer_path = Path(env["B311_PUBLISH_DIR"]) / "ACTIVE.json"
        pointer = json.loads(pointer_path.read_text(encoding="utf-8")); pointer["archive_sha256"] = "0" * 64
        pointer_path.write_text(json.dumps(pointer), encoding="utf-8")
        with pytest.raises(SystemExit, match="not the one its pointer names"):
            hosted.publish_bundle(env, store=self.public(github, env))
        assert github.names("service-data") == []

    def test_old_archives_are_thinned_and_the_one_in_service_always_stays(self, tmp_path):
        github = FakeGitHub("someone/public")
        github.new_release("service-data")
        for day in range(1, 21):
            github.put("service-data", f"bundle-old_{day:02d}.tar.gz", b"old")
        github.put("service-data", "notes.txt", b"something the owner attached by hand")
        env = published(tmp_path)
        assert hosted.publish_bundle(env, store=self.public(github, env))["older_archives_removed"] == 7
        names = github.names("service-data")
        bundles = [n for n in names if n.startswith("bundle-")]
        assert len(bundles) == 14 and "bundle-blend-1_20270105T0831_abcd1234.tar.gz" in bundles and "bundle-old_07.tar.gz" not in bundles and "bundle-old_08.tar.gz" in bundles
        assert "notes.txt" in names, "only files this job made are ever removed"

    @pytest.mark.parametrize("archive", ["../state.tar.gz", "monitoring.json", "bundle-x.tar.gz/../../y", "state-20270105T144012Z-r1-1.tar.gz.gpg", "bundle-not-there.tar.gz", ""])
    def test_a_pointer_naming_anything_but_a_bundle_in_the_folder_is_refused(self, tmp_path, archive):
        github = FakeGitHub("someone/public")
        github.new_release("service-data")
        env = published(tmp_path)
        pointer_path = Path(env["B311_PUBLISH_DIR"]) / "ACTIVE.json"
        pointer_path.write_text(json.dumps({**json.loads(pointer_path.read_text(encoding="utf-8")), "archive": archive}), encoding="utf-8")
        with pytest.raises(SystemExit, match="not in the publish folder"):
            hosted.publish_bundle(env, store=self.public(github, env))
        assert github.names("service-data") == []

    def bundle_holding(self, tmp_path, **files):
        return published(tmp_path, content=small_archive(manifest={"model": 1}, **files))

    @pytest.mark.parametrize("files, named", [({"remaining": {"table": [1]}}, "remaining.json"), ({"extra": {"private": True, "table": [1]}}, "extra.json")])
    def test_numbers_for_open_requests_never_reach_a_public_repository(self, tmp_path, files, named):
        # The owner allows them on staging, which is private. The plan for production puts the bundle on a public release.
        env = self.bundle_holding(tmp_path, **files)
        github = FakeGitHub("someone/public")
        github.new_release("service-data")
        with pytest.raises(SystemExit, match=f"{named}, which may be stored on a private repository only"):
            hosted.publish_bundle(env, store=self.public(github, env))
        assert github.names("service-data") == [] and not any(method == "POST" for _, method, _, _ in github.calls)
        github.private = True
        assert hosted.publish_bundle(env, store=self.public(github, env))["changed"] is True

    def test_a_repository_github_says_nothing_clear_about_counts_as_public(self, tmp_path):
        env = self.bundle_holding(tmp_path, remaining={"table": [1]})
        github = FakeGitHub("someone/public")
        github.new_release("service-data")
        github.private = "true"                          # a text and not a yes
        with pytest.raises(SystemExit, match="private repository only"):
            hosted.publish_bundle(env, store=self.public(github, env))
        assert github.names("service-data") == []

    def test_an_archive_that_cannot_be_opened_is_not_published_anywhere(self, tmp_path):
        env = published(tmp_path, content=b"\x1f\x8b and then nothing an archive would hold")
        github = FakeGitHub("someone/public")
        github.new_release("service-data"); github.private = True
        with pytest.raises(SystemExit, match="cannot be opened"):
            hosted.publish_bundle(env, store=self.public(github, env))
        assert github.names("service-data") == []

    def test_an_ordinary_bundle_goes_to_a_public_release_as_before(self, tmp_path):
        env = self.bundle_holding(tmp_path, evidence={"private": False}, options=["private"])
        github = FakeGitHub("someone/public")
        github.new_release("service-data")
        assert hosted.publish_bundle(env, store=self.public(github, env))["changed"] is True

    def test_a_command_that_published_nothing_uploads_nothing(self, tmp_path):
        assert hosted.publish_bundle({"B311_PUBLISH_DIR": str(tmp_path / "empty")}) == {"published": None, "note": "this command published nothing"}

    def test_the_two_stores_are_different_places_with_different_tokens(self, tmp_path):
        env = {"B311_STATE_REPO": "someone/state", "B311_STATE_TOKEN": "state-token", "GITHUB_REPOSITORY": "someone/public", "GITHUB_TOKEN": "run-token"}
        private, public = hosted.state_store(env), hosted.public_store(env)
        assert (private.repository, private.release, private._token) == ("someone/state", "service-state", "state-token")
        assert (public.repository, public.release, public._token) == ("someone/public", "service-data", "run-token")
        with pytest.raises(SystemExit, match="B311_STATE_REPO"):
            hosted.state_store({"GITHUB_REPOSITORY": "someone/public", "GITHUB_TOKEN": "run-token"})


# ---------------------------------------------------------------------------
class Watchdog:
    def __init__(self, status=200, down=False):
        self.status, self.down, self.seen = status, down, []

    def open(self, request, timeout=None):
        from tests.fake_github import Answer
        self.seen.append(request.full_url)
        if self.down:
            raise OSError("no route to host")
        return Answer(b"OK", self.status)


class TestTheHeartbeat:
    URL = "https://watchdog.example/ping/1b9d6bcd-secret-address"

    def test_it_is_sent_once_and_its_address_is_never_shown(self, capsys):
        watchdog = Watchdog()
        result = hosted.heartbeat({"B311_HEARTBEAT_URL": self.URL}, opener=watchdog)
        assert result == {"heartbeat": "sent"} and watchdog.seen == [self.URL]
        assert "watchdog.example" not in json.dumps(result) and capsys.readouterr().out == ""

    def test_a_watchdog_that_cannot_be_reached_never_fails_the_job(self):
        result = hosted.heartbeat({"B311_HEARTBEAT_URL": self.URL}, opener=Watchdog(down=True))
        assert result == {"heartbeat": "not sent (OSError)"} and "watchdog.example" not in json.dumps(result)
        assert hosted.heartbeat({"B311_HEARTBEAT_URL": self.URL}, opener=Watchdog(status=500)) == {"heartbeat": "not sent (status 500)"}

    def test_it_is_optional_and_only_ever_https(self):
        assert hosted.heartbeat({}) == {"heartbeat": "not configured"}
        watchdog = Watchdog()
        assert hosted.heartbeat({"B311_HEARTBEAT_URL": "http://watchdog.example/ping/x"}, opener=watchdog)["heartbeat"].startswith("refused") and watchdog.seen == []


class TestTheSetupCheck:
    def test_it_names_what_is_missing_and_shows_no_value(self):
        good = {"B311_STORE_KEY": "a" * 40, "B311_BUNDLE_KEY": "b" * 40, "B311_MATCH_SALT": "c" * 64, "B311_STATE_REPO": "someone/state", "B311_STATE_TOKEN": "t"}
        assert hosted.check_setup(good) == []
        assert hosted.check_setup({**good, "B311_STORE_KEY": "short", "B311_STATE_TOKEN": " "}) == ["B311_STORE_KEY", "B311_STATE_TOKEN"]
        assert hosted.check_setup({}) == ["B311_STORE_KEY", "B311_BUNDLE_KEY", "B311_MATCH_SALT", "B311_STATE_REPO", "B311_STATE_TOKEN"]

    def test_the_storage_is_written_to_read_back_and_cleaned_before_any_work_is_done(self, tmp_path):
        github = FakeGitHub()
        env = machine(tmp_path, "one")
        store = hosted.state_store(env, opener=github, plain_opener=github.cdn, sleep=lambda s: None)
        assert hosted.probe_storage(env, store=store) == {"private_storage": "written, read back and removed"}
        assert github.names("service-state") == [], "the probe leaves nothing behind"

    def test_a_token_that_can_only_read_is_found_before_the_command_runs(self, tmp_path):
        github = FakeGitHub()
        github.new_release("service-state"); github.put("service-state", "state-20270105T144012Z-r1-1.tar.gz.gpg", b"a state")
        github.read_only = True
        env = machine(tmp_path, "one")
        with pytest.raises(NotReachable):
            hosted.probe_storage(env, store=hosted.state_store(env, opener=github, plain_opener=github.cdn, sleep=lambda s: None))
        assert github.names("service-state") == ["state-20270105T144012Z-r1-1.tar.gz.gpg"]

    def test_storage_that_gives_back_something_else_is_an_error(self, tmp_path):
        github = FakeGitHub()
        env = machine(tmp_path, "one")
        store = hosted.state_store(env, opener=github, plain_opener=github.cdn, sleep=lambda s: None)
        store.read = lambda name, limit, work_dir=None: b"something else"
        with pytest.raises(StorageError, match="something other than what was written"):
            hosted.probe_storage(env, store=store)
        assert github.names("service-state") == [], "the probe is removed even then"


class TestSayingWhyAStepFailed:
    """A run's log can be read only after signing in. The reason for a failure is also put where anyone who sees the run can read it."""

    def test_the_reason_is_shown_on_github_and_nowhere_else(self, capsys, monkeypatch):
        monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
        hosted.annotate("A step failed", SystemExit("save failed: the state could not be uploaded"))
        shown = capsys.readouterr()
        assert shown.out == "" and shown.err == ""
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
        hosted.annotate("A step failed", SystemExit("save failed: 100% sure\nsecond line"))
        shown = capsys.readouterr()
        assert shown.err == "::error title=A step failed::save failed: 100%25 sure%0Asecond line\n"
        assert shown.out == "", "standard output is left alone: the next step may read a report from it"
        hosted.annotate("A step failed", KeyError("upload_url"))
        assert capsys.readouterr().err == "::error title=A step failed::KeyError: 'upload_url'\n"

    def test_a_storage_error_never_carries_the_token_or_the_repository_into_it(self, capsys, monkeypatch):
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
        github = FakeGitHub()
        store = ReleaseStore("someone/state", "service-state", "ghp_A-TOKEN-0123456789abcdef", opener=github, plain_opener=github.cdn, sleep=lambda s: None)
        with pytest.raises(NotReachable) as refused:
            store.names()
        hosted.annotate("A step failed", SystemExit(f"load failed: {refused.value}"))
        shown = capsys.readouterr().err
        assert "ghp_A-TOKEN" not in shown and "someone/state" not in shown and "has not expired" in shown


class TestTheRehearsalsOwnChecks:
    def load(self, name):
        import importlib.util
        spec = importlib.util.spec_from_file_location(name, ROOT / "benchmarks" / "service" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_the_storage_self_test_passes_and_leaves_nothing_behind(self, monkeypatch):
        rehearsal = self.load("rehearsal_storage")
        monkeypatch.setattr(rehearsal, "outsider_sees", lambda url: 404)
        github = FakeGitHub("someone/public")
        store = ReleaseStore("someone/public", "rehearsal-selftest-1-1", TOKEN, draft=True, opener=github, plain_opener=github.cdn, sleep=lambda s: None)
        later = ReleaseStore("someone/public", "rehearsal-selftest-1-1", TOKEN, draft=True, opener=github, plain_opener=github.cdn, sleep=lambda s: None)
        github.listing_lag = 2
        result = rehearsal.self_test({"GITHUB_REPOSITORY": "someone/public", "GITHUB_TOKEN": TOKEN}, store=store, later_step=later)
        assert "deleted" in result["storage self-test"] and github.releases == {}
        assert result["seconds until the listing showed the new release"] == 4.0 and result["seconds until a later step saw the new files"] == 0

    def test_a_failing_stage_is_named_and_the_release_is_still_deleted(self, monkeypatch):
        rehearsal = self.load("rehearsal_storage")
        monkeypatch.setattr(rehearsal, "outsider_sees", lambda url: 404)
        github = FakeGitHub("someone/public")
        github.failing_uploads = 99
        store = ReleaseStore("someone/public", "rehearsal-selftest-1-1", TOKEN, draft=True, opener=github, plain_opener=github.cdn, sleep=lambda s: None)
        later = ReleaseStore("someone/public", "rehearsal-selftest-1-1", TOKEN, draft=True, opener=github, plain_opener=github.cdn, sleep=lambda s: None)
        with pytest.raises(SystemExit, match="failed while uploading a small file from memory"):
            rehearsal.self_test({"GITHUB_REPOSITORY": "someone/public", "GITHUB_TOKEN": TOKEN}, store=store, later_step=later)
        assert github.releases == {}

    def test_a_release_that_the_listing_hides_is_reported_and_removed_by_its_id(self, monkeypatch):
        rehearsal = self.load("rehearsal_storage")
        github = FakeGitHub("someone/public")
        github.sees_drafts = False
        store = ReleaseStore("someone/public", "rehearsal-selftest-1-1", TOKEN, draft=True, opener=github, plain_opener=github.cdn, sleep=lambda s: None)
        later = ReleaseStore("someone/public", "rehearsal-selftest-1-1", TOKEN, draft=True, opener=github, plain_opener=github.cdn, sleep=lambda s: None)
        with pytest.raises(SystemExit, match="creating an unpublished release and waiting for the listing to show it.*removed again"):
            rehearsal.self_test({"GITHUB_REPOSITORY": "someone/public", "GITHUB_TOKEN": TOKEN}, store=store, later_step=later)
        assert github.releases == {}, "nothing is left behind even when it cannot be listed"

    def test_leftovers_of_earlier_rehearsals_are_swept_and_nothing_else_is(self):
        rehearsal = self.load("rehearsal_storage")
        github = FakeGitHub("someone/public")
        github.new_release("rehearsal-state-111-1", draft=True); github.new_release("rehearsal-state-111-1", draft=True); github.new_release("rehearsal-public-111-1", draft=True)
        github.new_release("rehearsal-published-by-hand"); github.new_release("service-data"); github.new_release("v1.0", draft=True)
        store = ReleaseStore("someone/public", "service-data", TOKEN, opener=github, plain_opener=github.cdn, sleep=lambda s: None)
        assert sorted(rehearsal.sweep(store)) == ["rehearsal-public-111-1", "rehearsal-state-111-1", "rehearsal-state-111-1"]
        assert sorted(r["tag_name"] for r in github.releases.values()) == ["rehearsal-published-by-hand", "service-data", "v1.0"]

    def test_only_rehearsal_and_staging_releases_are_ever_created_or_deleted_by_the_script(self, monkeypatch):
        rehearsal = self.load("rehearsal_storage")
        for name in ("B311_STATE_REPO", "B311_STATE_TOKEN", "GITHUB_REPOSITORY", "GITHUB_TOKEN"):
            monkeypatch.setenv(name, "someone/public" if name.endswith("REPO") or name.endswith("REPOSITORY") else TOKEN)
        for release in ("B311_STATE_RELEASE", "B311_PUBLIC_RELEASE", "B311_PUBLIC_REPO", "B311_PUBLIC_TOKEN"):
            monkeypatch.delenv(release, raising=False)
        with pytest.raises(SystemExit, match="Refusing to delete the release 'service-state'"):
            rehearsal.main(["cleanup"])
        with pytest.raises(SystemExit, match="Refusing to create the release 'service-data'"):
            rehearsal.main(["stand-in"])

    def test_a_title_with_a_comma_or_a_colon_is_not_cut_short(self, capsys, monkeypatch):
        """Seen on GitHub: a notice titled "... (limits: ready in 15 s, 250 ms, 400 MB)" was cut at its first comma."""
        notes = self.load("_annotate")
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
        notes.note("Real bundle (limits: 15 s, 250 ms)", "ready after 3.28 s, 95 in 100 answers within 19.8 ms")
        assert capsys.readouterr().out == "::notice title=Real bundle (limits%3A 15 s%2C 250 ms)::ready after 3.28 s, 95 in 100 answers within 19.8 ms\n"
        monkeypatch.delenv("GITHUB_ACTIONS")
        notes.note("A title", "a result")
        assert capsys.readouterr().out == "A title: a result\n"

    def test_a_failed_check_leaves_its_report_readable_as_json(self, tmp_path):
        """CI pipes a check's report into a file that the next step reads. The reason for a failure must not land in that file."""
        import os
        done = subprocess.run([sys.executable, str(ROOT / "benchmarks" / "service" / "check_service.py"), "--base", "http://127.0.0.1:9", "--wait-ready-seconds", "0", "--requests", "0"],
                              capture_output=True, text=True, env={**os.environ, "GITHUB_ACTIONS": "true"})
        assert done.returncode == 1 and json.loads(done.stdout)["problems"] == ["the service did not become ready"]
        assert done.stderr.startswith("::error title=Service check::The service at http://127.0.0.1:9 did not become ready")
        quiet = subprocess.run([sys.executable, str(ROOT / "benchmarks" / "service" / "check_service.py"), "--base", "http://127.0.0.1:9", "--wait-ready-seconds", "0", "--requests", "0"],
                               capture_output=True, text=True, env={**os.environ, "GITHUB_ACTIONS": "true", "B311_NO_ANNOTATIONS": "1"})
        assert quiet.returncode == 1 and "::error" not in quiet.stderr + quiet.stdout

    @pytest.mark.parametrize("child, passes, says", [
        ("import sys; sys.exit('refusing: the owner has not agreed')", True, "refused as expected"),
        ("raise RuntimeError('a different fault')", False, "not with the expected refusal"),
        ("print('went ahead')", False, "went ahead instead"),
    ])
    def test_an_expected_refusal_counts_only_when_it_is_the_expected_one(self, child, passes, says):
        done = subprocess.run([sys.executable, str(ROOT / "benchmarks" / "service" / "expect_refusal.py"), "the owner has not agreed", "--", sys.executable, "-c", child],
                              capture_output=True, text=True)
        assert (done.returncode == 0) is passes and says in done.stdout + done.stderr

    def test_the_bundle_made_for_ci_passes_the_floor_the_service_enforces(self, tmp_path):
        """CI starts the real container on a bundle made from invented cases. The service must accept it for the same reason it accepts a real one."""
        from b311.bundle import load_bundle
        from b311.serving import predictor
        fixture = self.load("make_fixture_bundle")
        assert fixture.main([str(tmp_path / "bundle"), "--rounds", "20"]) == 0
        bundle = load_bundle(tmp_path / "bundle")
        floor = json.loads((ROOT / "b311" / "release_floor.json").read_text(encoding="utf-8"))
        predictor.check_floor(bundle, floor)                       # raises if the bundle shows more than the final evaluation allows
        assert bundle.options["release_policy"]["released_recipe"] == floor["released_recipe"]
