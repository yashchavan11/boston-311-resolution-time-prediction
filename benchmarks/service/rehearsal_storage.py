"""The storage half of the staging rehearsal: what the jobs left on GitHub, and cleaning it up.

The rehearsal keeps its files on two releases of this repository that are
never published. GitHub shows an unpublished release only to people who
can push to the repository. One stands in for the private state
repository, the other for the public release. Both are deleted at the end.

    python benchmarks/service/rehearsal_storage.py stand-in     # make the stand-in for the public release, as the owner would by hand
    python benchmarks/service/rehearsal_storage.py inspect --states 2 --outputs 2
    python benchmarks/service/rehearsal_storage.py cleanup

Every check raises if it does not hold.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
import tempfile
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
    state_names, public_names = state.names(), public.names()
    states = [n for n in state_names if hosted.STATE_NAME.match(n)]
    outputs = [n for n in state_names if hosted.OUTPUT_NAME.match(n)]
    other = sorted(set(state_names) - set(states) - set(outputs))
    assert len(states) == states_expected, f"expected {states_expected} stored states, found {states}"
    assert len(outputs) == outputs_expected, f"expected {outputs_expected} stored outputs, found {outputs}"
    assert other == ["monitoring.json"], f"unexpected files beside the states and outputs: {other}"
    bundles = [n for n in public_names if hosted.PUBLIC_ARCHIVE.match(n)]
    assert sorted(public_names) == sorted(bundles + [hosted.POINTER]) and bundles, f"the public release must hold bundles and one pointer only, found {public_names}"
    pointer = json.loads(public.read(hosted.POINTER, 64 * 1024).decode("utf-8"))
    assert pointer["archive"] in bundles, "the public pointer names an archive that is not there"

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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["stand-in", "inspect", "cleanup"])
    parser.add_argument("--states", type=int, default=2)
    parser.add_argument("--outputs", type=int, default=2)
    args = parser.parse_args(argv)
    env = os.environ
    if args.action == "stand-in":
        store = hosted.public_store(env)
        if not store.release.startswith(("rehearsal-", "staging-")):
            raise SystemExit(f"Refusing to create the release {store.release!r}. The real public release is created by the owner, by hand.")
        store.ensure("Stand-in for the public release", "Made by a rehearsal or a staging run, in place of the public release. It is not the public release.")
        print(f"made {store.release}, the stand-in for the public release")
        return 0
    if args.action == "inspect":
        facts = inspect(env, args.states, args.outputs)
        print(json.dumps(facts, indent=1))
        print(f"::notice title=Storage::{len(facts['states stored'])} encrypted states, the monitoring summary and {len(facts['outputs stored'])} outputs were kept on the "
              f"private stand-in. The public stand-in holds {facts['public release holds']}. The newest state opened with the store key and with no other. "
              "A visitor without a token gets 404 for every file.")
        if env.get("GITHUB_STEP_SUMMARY"):
            with open(env["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as handle:
                handle.write("### Storage\n\n```json\n" + json.dumps(facts, indent=1) + "\n```\n")
        return 0
    left = []
    for store in (hosted.state_store(env), hosted.public_store(env)):
        if not store.release.startswith(("rehearsal-", "staging-")):
            raise SystemExit(f"Refusing to delete the release {store.release!r}. This script only ever deletes releases named rehearsal-... or staging-...")
        try:
            store.delete_release()
            if store.find() is not None:
                left.append(store.release)
        except StorageError as problem:
            left.append(f"{store.release} ({problem})")
    if left:
        print(f"::error title=Rehearsal files left behind::These unpublished releases could not be deleted and must be removed by hand: {left}")
        return 1
    print("both rehearsal releases are deleted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
