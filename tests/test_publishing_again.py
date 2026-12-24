"""Publishing the same bundle a second time must leave something a starting service can load.

On 24 December 2026 it did not, on the staging copy. A refresh found no
new City file and published the bundle already in service again. The
archive it made had the same name and size as the stored one and other
bytes, because gzip writes the current second into its header. The
publishing code took same name and size for the same file, kept the
stored archive and replaced the pointer. The pointer then named contents
that were not stored. The running service did not notice, since it had
loaded that bundle earlier. After its next restart it had no bundle, and
it was right to refuse.

Two things are fixed and tested here: the archive is the same to the byte
whenever it is made, and a stored archive is compared by its contents.
"""

import gzip
import hashlib
import io
import json
import sys
import tarfile
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b311.bundle import load_bundle
from b311.ops import hosted
from b311.ops.publish import UntrustedBundle, pack, publish
from b311.serving.fetch import fetch_once, private_release_reader
from tests.fake_github import FakeGitHub
from tests.test_serving import bundle_dir, world  # noqa: F401 - fixtures

TOKEN = "token-for-tests"
KEY = b"k" * 40
ANOTHER_DAY = 1_900_000_000.0


def as_it_was_packed_before(folder: Path) -> bytes:
    """The archive the earlier code made: the same files, and gzip left to write the time into its header."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz", compresslevel=6) as archive:
        for path in sorted(Path(folder).iterdir()):
            data = path.read_bytes()
            info = tarfile.TarInfo(path.name)
            info.size, info.mtime, info.mode, info.uid, info.gid, info.uname, info.gname = len(data), 0, 0o644, 0, 0, "", ""
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


class TestTheArchiveIsTheSameWheneverItIsMade:
    def test_the_cause_gzip_writes_the_time_into_its_header(self, bundle_dir, monkeypatch):
        first = as_it_was_packed_before(bundle_dir)
        monkeypatch.setattr(time, "time", lambda: ANOTHER_DAY)
        second = as_it_was_packed_before(bundle_dir)
        assert len(first) == len(second) and first != second, "same size, other bytes: what a comparison by size cannot see"

    def test_packed_on_another_day_it_is_the_same_to_the_byte(self, bundle_dir, monkeypatch):
        first = pack(bundle_dir)
        monkeypatch.setattr(time, "time", lambda: ANOTHER_DAY)
        assert pack(bundle_dir) == first

    def test_it_still_unpacks_to_the_same_files(self, bundle_dir):
        with tarfile.open(fileobj=io.BytesIO(gzip.decompress(pack(bundle_dir)))) as archive:
            inside = {member.name: archive.extractfile(member).read() for member in archive.getmembers()}
        assert inside == {path.name: path.read_bytes() for path in Path(bundle_dir).iterdir()}


class TestAStartingServiceCanLoadWhatWasPublishedAgain:
    def setup(self, tmp_path):
        github = FakeGitHub("someone/private")
        github.new_release("staging-data")
        out = tmp_path / "published"
        env = {"B311_PUBLIC_REPO": "someone/private", "B311_PUBLIC_TOKEN": TOKEN, "B311_PUBLIC_RELEASE": "staging-data", "B311_PUBLISH_DIR": str(out)}
        return github, out, env

    def send(self, github, env):
        return hosted.publish_bundle(env, store=hosted.public_store(env, opener=github, plain_opener=github.cdn, sleep=lambda s: None))

    def a_service_starts(self, github, tmp_path, name="service"):
        reader = private_release_reader("someone/private", "staging-data", TOKEN, opener=github, plain_opener=github.cdn)
        return load_bundle(fetch_once(reader, KEY, tmp_path / name, None))

    def test_the_daily_job_on_a_day_without_a_new_file(self, bundle_dir, tmp_path, monkeypatch):
        github, out, env = self.setup(tmp_path)
        publish(bundle_dir, out, KEY)
        assert self.send(github, env)["changed"] is True
        first = self.a_service_starts(github, tmp_path, "first")
        monkeypatch.setattr(time, "time", lambda: ANOTHER_DAY)           # the next run, on another machine, at another time
        publish(bundle_dir, out, KEY)
        assert self.send(github, env) == {"published": first.bundle_id, "changed": False}, "the same bundle again changes nothing on the release"
        assert self.a_service_starts(github, tmp_path, "second").bundle_id == first.bundle_id

    def test_a_release_left_in_the_broken_state_is_repaired_by_the_next_run(self, bundle_dir, tmp_path):
        # The state staging was in: the stored archive was packed at one moment, and the pointer names the one packed at another.
        github, out, env = self.setup(tmp_path)
        pointer = publish(bundle_dir, out, KEY)
        stale = as_it_was_packed_before(bundle_dir)
        assert hashlib.sha256(stale).hexdigest() != pointer["archive_sha256"]
        github.put("staging-data", pointer["archive"], stale)
        github.put("staging-data", "ACTIVE.json", (out / "ACTIVE.json").read_bytes())
        with pytest.raises(UntrustedBundle, match="does not match the hash"):
            self.a_service_starts(github, tmp_path, "before")
        result = self.send(github, env)
        assert result["changed"] is True and result["archive_uploaded"] is True
        assert self.a_service_starts(github, tmp_path, "after").bundle_id == pointer["bundle_id"]

    def test_a_new_signing_key_replaces_the_pointer_and_leaves_the_archive(self, bundle_dir, tmp_path):
        github, out, env = self.setup(tmp_path)
        publish(bundle_dir, out, KEY)
        self.send(github, env)
        publish(bundle_dir, out, b"n" * 40)
        result = self.send(github, env)
        assert result["changed"] is True and result["archive_uploaded"] is False
        stored = json.loads(github.data("staging-data", "ACTIVE.json"))
        assert stored == json.loads((out / "ACTIVE.json").read_text(encoding="utf-8"))
        with pytest.raises(UntrustedBundle, match="signature"):
            self.a_service_starts(github, tmp_path, "old-key")
