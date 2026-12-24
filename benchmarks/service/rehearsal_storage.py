"""Historical storage checks retained for injected, invented test stores.

The retired live rehearsal named both temporary and long-lived releases.
A prefix cannot prove that a release is disposable or belongs to this run.
The public review branch now runs only synthetic checks.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from b311.github_releases import StorageError
from b311.ops import hosted


def outsider_sees(url: str) -> int:
    """The status a visitor without any token gets."""
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "b311-rehearsal"}), timeout=30) as response:
            return response.status
    except urllib.error.HTTPError as answer:
        return answer.code


def inspect(env, states_expected: int, outputs_expected: int) -> dict:
    state, public = hosted.state_store(env), hosted.public_store(env)
    waited = 0
    while True:
        state_names, public_names = state.names(), public.names()
        states = [n for n in state_names if hosted.STATE_NAME.match(n)]
        outputs = [n for n in state_names if hosted.OUTPUT_NAME.match(n)]
        other = sorted(set(state_names) - set(states) - set(outputs))
        complete = len(states) >= states_expected and len(outputs) >= outputs_expected and {hosted.POINTER, hosted.FALLBACK} <= set(public_names)
        if complete or waited >= 30:        # the listing can be a few seconds behind the uploads of the step before
            break
        time.sleep(3); waited += 3
    assert len(states) == states_expected, f"expected {states_expected} stored states, found {states}"
    assert len(outputs) == outputs_expected, f"expected {outputs_expected} stored outputs, found {outputs}"
    assert other == ["monitoring.json"], f"unexpected files beside the states and outputs: {other}"
    bundles = [n for n in public_names if hosted.PUBLIC_ARCHIVE.match(n)]
    assert sorted(public_names) == sorted(bundles + [hosted.POINTER, hosted.FALLBACK]) and bundles, \
        f"the public release must hold bundles and the two pointers only, found {public_names}"
    check_pointers(public)

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        newest = folder / states[-1]
        size = state.download(states[-1], newest, hosted.MAX_STATE_BYTES)
        head = newest.read_bytes()[:4]
        assert head[:2] != b"\x1f\x8b", "the stored state is a plain archive: it was not encrypted"
        try:
            hosted.decrypt(newest, folder / "wrong.tar.gz", "0" * 64)
            raise AssertionError("the stored state opened with a key that is not the store key")
        except StorageError:
            pass
        hosted.decrypt(newest, folder / "state.tar.gz", env.get("B311_STORE_KEY", ""))
        with tarfile.open(folder / "state.tar.gz", "r:gz") as archive:
            members = archive.getnames()
        assert any(m.startswith("ops/registry/") for m in members) and any(m.startswith("snapshots/runs/") for m in members)
        assert not any(Path(m).name in hosted.KEY_FILES or m.endswith((".key", ".pem", ".env")) for m in members), "a key file travelled in the state"
        summary = json.loads(state.read("monitoring.json", 5 * 1024 * 1024).decode("utf-8"))
        printed = state.read(outputs[-1], hosted.MAX_OUTPUT_BYTES + 1).decode("utf-8", errors="replace")

    repository = env["GITHUB_REPOSITORY"]
    hidden = {name: outsider_sees(f"https://github.com/{repository}/releases/download/{release}/{name}")
              for release, name in ((state.release, states[-1]), (state.release, "monitoring.json"), (public.release, hosted.POINTER))}
    assert all(status == 404 for status in hidden.values()), f"a visitor without a token must get 404 for every rehearsal file, got {hidden}"
    facts = {"states stored": states, "newest state bytes": size, "files inside the newest state": len(members), "outputs stored": outputs,
             "lines in the last output": len(printed.splitlines()), "monitoring summary keys": sorted(summary)[:12],
             "public release holds": sorted(public_names), "what a visitor without a token gets": hidden}
    return facts


def check_pointers(public) -> None:
    """Each of the two published pointers names an archive that is on the release, with the contents the pointer states."""
    import hashlib
    for name in (hosted.POINTER, hosted.FALLBACK):
        pointer = json.loads(public.read(name, 64 * 1024).decode("utf-8"))
        assert pointer["archive"] in public.names(), f"{name} names an archive that is not there"
        stored = public.read(pointer["archive"], hosted.MAX_ARCHIVE_BYTES)
        assert hashlib.sha256(stored).hexdigest() == pointer["archive_sha256"], f"{name} names contents that are not the stored ones"


def self_test(env, store=None, later_step=None) -> dict:
    """Create an unpublished release, put a small and a larger file on it, read both back, and delete it.

    Run before the long steps, so that a storage problem shows up in the
    first minute and not after the training. Each stage is named, so a
    failure says which one it was.
    """
    if store is None or later_step is None:
        raise SystemExit("The storage self-test requires injected synthetic stores.")
    stage, created = "creating an unpublished release and waiting for the listing to show it", None
    try:
        created = store.ensure("Rehearsal: storage self-test", "Made by the staging rehearsal and deleted within the minute. Never published.")
        stage = "finding that release from a later step, by listing"
        found = later_step.find()
        if found is None or found.get("id") != created.get("id"):
            raise StorageError("a later step does not find the release the first step created")
        stage = "uploading a small file from memory"
        store.upload("small.txt", b"a small file")
        stage = "uploading a larger file from disk"
        with tempfile.TemporaryDirectory() as folder:
            larger = Path(folder) / "larger.bin"
            larger.write_bytes(os.urandom(3 * 1024 * 1024))
            store.upload("larger.bin", larger)
            stage = "listing the files"
            names = store.names()
            if names != ["larger.bin", "small.txt"]:
                raise StorageError(f"the release lists {names}")
            stage = "listing the files from a later step"
            seen_later, waited = later_step.names(), 0
            while seen_later != names and waited < 30:           # how far the listing of files lags, if it does
                time.sleep(2); waited += 2
                seen_later = later_step.names()
            if seen_later != names:
                raise StorageError(f"30 seconds after the uploads a later step still lists {seen_later}")
            file_lag = waited
            stage = "reading the small file back"
            if store.read("small.txt", 1024) != b"a small file":
                raise StorageError("the small file came back changed")
            stage = "downloading the larger file"
            store.download("larger.bin", Path(folder) / "back.bin", 10 * 1024 * 1024)
            if (Path(folder) / "back.bin").read_bytes() != larger.read_bytes():
                raise StorageError("the larger file came back changed")
        stage = "replacing a file"
        store.upload("small.txt", b"replaced", replace=True)
        stage = "removing a file"
        store.delete("larger.bin")
        if store.names() != ["small.txt"]:
            raise StorageError(f"after the removal the release lists {store.names()}")
        stage = "what a visitor without a token gets"
        seen = outsider_sees(f"https://github.com/{env['GITHUB_REPOSITORY']}/releases/download/{store.release}/small.txt")
        if seen != 404:
            raise StorageError(f"a visitor without a token got status {seen} for a file on an unpublished release")
    except Exception as problem:
        raise SystemExit(f"The storage self-test failed while {stage}: {type(problem).__name__}: {problem}") from None
    finally:
        try:
            if created is not None:                      # by its id, so that it goes even if the listing does not show it
                store._call("DELETE", f"https://api.github.com/repos/{store.repository}/releases/{int(created['id'])}")
        except Exception:  # noqa: BLE001 - the cleanup step reports what is left
            pass
    return {"storage self-test": "created, listed, filled from memory and from disk, read back, replaced, removed, hidden from visitors, deleted",
            "seconds until the listing showed the new release": store.listing_lag_seconds, "seconds until a later step saw the new files": file_lag}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["self-test", "sweep", "stand-in", "inspect", "cleanup"])
    parser.add_argument("--states", type=int, default=2)
    parser.add_argument("--outputs", type=int, default=2)
    parser.parse_args(argv)
    raise SystemExit("The remote rehearsal is retired. No storage was contacted or changed. "
                     "Run the synthetic private-state and publication tests instead.")


if __name__ == "__main__":
    import _annotate
    _annotate.run("Storage", main)
