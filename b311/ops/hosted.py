"""Run the jobs on a hosted runner, which starts with an empty disk every time.

A hosted runner (GitHub Actions) keeps nothing between runs. What the
jobs must remember travels in one archive, the *state*:

* the monitoring store (case registry, forecast log, bundles, alerts, run
  records, policy edits);
* the snapshot manifests, which hold each file's row count and hash. The
  refresh needs the previous one to notice a file that lost rows. The raw
  files themselves are not kept: the daily job downloads the current one.

The workflow downloads the state, decrypts it, unpacks it here, runs one
command, prunes, packs, encrypts and uploads it again. Encryption is done
by the workflow with gpg, because the state holds case-level rows and the
place it is stored is public.

    python -m b311.ops.hosted unpack state.tar.gz
    python -m b311.ops.hosted run            # the command comes from INPUT_* environment variables
    python -m b311.ops.hosted prune
    python -m b311.ops.hosted pack state.tar.gz

``run`` exists so that what a person types into the "Run workflow" form
never passes through a shell: each field is one argument, whatever
characters it holds.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sys
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import pandas as pd

from b311.snapshot import DEFAULT_STORE, PROJECT_ROOT

DEFAULT_OPS = PROJECT_ROOT / "data" / "ops"
KEEP_BUNDLE_DAYS = 14
KEEP_MANIFESTS = 45
MAX_STATE_BYTES = 1_500_000_000
SKIPPED_IN_OPS = ("locks",)                         # a lock left by a run that died must not block the next run on a fresh machine

# command -> the form fields it takes, as (field, flag, required)
COMMANDS: Dict[str, List[tuple]] = {
    "daily": [],
    "start": [("recipe", "--recipe", True), ("model_version", "--model-version", False)],
    "weekly-report": [],
    "train-candidate": [("name", "--name", True), ("recipe", "--recipe", True)],
    "approve": [("name", "--name", True), ("by", "--by", True), ("reason", "--override-reason", False)],
    "decline": [("name", "--name", True), ("by", "--by", True), ("reason", "--reason", True)],
    "rollback": [("reason", "--reason", True)],
    "activate": [("bundle_id", "--bundle-id", True), ("reason", "--reason", True)],
    "limit": [("service", "--service", True), ("reason", "--reason", True), ("by", "--by", True)],
    "restore": [("service", "--service", True), ("reason", "--reason", True), ("by", "--by", True)],
    "pause": [("reason", "--reason", True)],
    "resume": [],
    "test-alert": [],
    "status": [],
}
PUBLISHING = {"daily", "start", "approve", "rollback", "activate"}      # commands that can change what the service should serve
NEEDS_EVERY_FILE = {"start", "train-candidate"}                         # commands that train, and so need the legacy files too


def _inside(base: Path, name: str) -> Path:
    target = (base / name).resolve()
    if base.resolve() not in target.parents and target != base.resolve():
        raise ValueError(f"{name!r} would be written outside {base}")
    return target


def pack_state(target: Path, ops_dir: Path = DEFAULT_OPS, snapshots_dir: Path = DEFAULT_STORE) -> Dict[str, Any]:
    """Write the state archive: the monitoring store and the snapshot manifests, no raw files."""
    ops_dir, snapshots_dir, target = Path(ops_dir), Path(snapshots_dir), Path(target)
    files = 0
    target.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(target, "w:gz") as archive:
        for path in sorted(ops_dir.rglob("*")):
            relative = path.relative_to(ops_dir)
            if not path.is_file() or relative.parts[0] in SKIPPED_IN_OPS or any(part.startswith(".staging-") or part.endswith(".tmp") for part in relative.parts):
                continue
            archive.add(path, arcname=("ops" / relative).as_posix(), recursive=False); files += 1
        for path in sorted((snapshots_dir / "runs").rglob("*")) if (snapshots_dir / "runs").exists() else []:
            if path.is_file():
                archive.add(path, arcname=("snapshots" / path.relative_to(snapshots_dir)).as_posix(), recursive=False); files += 1
        if (snapshots_dir / "LATEST").is_file():
            archive.add(snapshots_dir / "LATEST", arcname="snapshots/LATEST", recursive=False); files += 1
    return {"archive": str(target), "files": files, "bytes": target.stat().st_size}


def unpack_state(archive_path: Path, ops_dir: Path = DEFAULT_OPS, snapshots_dir: Path = DEFAULT_STORE) -> Dict[str, Any]:
    """Unpack a state archive onto an empty machine. Refuses anything but plain files under the two known folders."""
    ops_dir, snapshots_dir, archive_path = Path(ops_dir), Path(snapshots_dir), Path(archive_path)
    if archive_path.stat().st_size > MAX_STATE_BYTES:
        raise ValueError("the state archive is larger than allowed")
    if ops_dir.exists() and any(ops_dir.iterdir()):
        raise ValueError(f"{ops_dir} is not empty: the state is only unpacked onto a fresh machine")
    files = 0
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError(f"{member.name!r} is not a plain file")
            top, _, rest = member.name.partition("/")
            if top not in ("ops", "snapshots") or not rest:
                raise ValueError(f"{member.name!r} is not part of the state")
            if top == "snapshots" and not (rest == "LATEST" or rest.startswith("runs/")):
                raise ValueError(f"{member.name!r} is not a snapshot manifest")
            target = _inside(ops_dir if top == "ops" else snapshots_dir, rest)
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            with open(target, "wb") as handle:
                shutil.copyfileobj(source, handle)
            files += 1
    return {"files": files}


def prune(ops_dir: Path = DEFAULT_OPS, snapshots_dir: Path = DEFAULT_STORE, now_utc: Optional[pd.Timestamp] = None,
          keep_bundle_days: int = KEEP_BUNDLE_DAYS, keep_manifests: int = KEEP_MANIFESTS) -> Dict[str, Any]:
    """Drop what the jobs no longer need, so that the state does not grow by a model file every day.

    Kept: the bundle in service, the one kept for rollback, and every
    bundle put in service in the last ``keep_bundle_days`` days (a case
    first seen today may have been opened under any of them). The record
    of every bundle that was ever in service stays in the history file.
    """
    ops_dir, snapshots_dir = Path(ops_dir), Path(snapshots_dir)
    now = pd.Timestamp(now_utc) if now_utc is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)
    removed_bundles, removed_manifests = [], []
    bundles = ops_dir / "bundles"
    pointer = json.loads((bundles / "ACTIVE.json").read_text(encoding="utf-8")) if (bundles / "ACTIVE.json").exists() else {}
    keep = {entry["folder"] for entry in (pointer.get("current"), pointer.get("previous")) if entry}
    history = bundles / "history.jsonl"
    if history.exists():
        for line in history.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entry = json.loads(line)
                if pd.Timestamp(entry["activated_at_utc"]).tz_localize(None) >= now - pd.Timedelta(days=keep_bundle_days):
                    keep.add(entry["folder"])
    if pointer.get("current"):                       # never prune a store that has no bundle in service: something is wrong with it
        for folder in sorted(p for p in bundles.iterdir() if p.is_dir()):
            if folder.name not in keep:
                shutil.rmtree(folder); removed_bundles.append(folder.name)
    runs = snapshots_dir / "runs"
    if runs.exists():
        latest = (snapshots_dir / "LATEST").read_text(encoding="utf-8").strip() if (snapshots_dir / "LATEST").exists() else None
        folders = sorted(p for p in runs.iterdir() if p.is_dir())
        for folder in folders[:-keep_manifests] if len(folders) > keep_manifests else []:
            if folder.name != latest:
                shutil.rmtree(folder); removed_manifests.append(folder.name)
    return {"bundles_removed": removed_bundles, "bundles_kept": sorted(keep), "manifests_removed": removed_manifests}


def argv_from_environment(env: Mapping[str, str]) -> List[str]:
    """Build the command line of ``python -m b311.ops`` from the workflow's form fields.

    Each field becomes exactly one argument. Nothing is split, joined or
    handed to a shell, so quotes, spaces and semicolons in a reason are
    just characters in that reason.
    """
    command = (env.get("INPUT_COMMAND") or "daily").strip()
    if command not in COMMANDS:
        raise SystemExit(f"unknown command {command!r}. Known: {', '.join(sorted(COMMANDS))}")
    argv = [command]
    for field, flag, required in COMMANDS[command]:
        value = (env.get(f"INPUT_{field.upper()}") or "").strip()
        if not value and required:
            raise SystemExit(f"the command {command!r} needs the field {field!r}")
        if value:
            argv += [flag, value]
    if command in PUBLISHING and (env.get("B311_PUBLISH_DIR") or "").strip():
        argv += ["--publish", env["B311_PUBLISH_DIR"].strip()]
    return argv


def run_from_environment(env: Mapping[str, str]) -> int:
    from b311.ops import cli
    from b311.snapshot import SnapshotStore, take_snapshot
    argv = argv_from_environment(env)
    if argv[0] in NEEDS_EVERY_FILE:
        # Training reads the legacy files too. A fresh machine has none, so every file is fetched first.
        manifest = take_snapshot(SnapshotStore(Path(env.get("B311_SNAPSHOT_STORE") or DEFAULT_STORE)), log=lambda message: print(message, flush=True))
        print(f"full snapshot {manifest['snapshot_id']}: {len(manifest['resources'])} files")
    print("running: python -m b311.ops " + " ".join(json.dumps(a) for a in argv), flush=True)
    return cli.main(argv)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["pack", "unpack", "prune", "run"])
    parser.add_argument("archive", nargs="?", type=Path)
    args = parser.parse_args(argv)
    ops_dir = Path(os.environ.get("B311_OPS_STORE") or DEFAULT_OPS)
    snapshots_dir = Path(os.environ.get("B311_SNAPSHOT_STORE") or DEFAULT_STORE)
    if args.action == "run":
        return run_from_environment(os.environ)
    if args.action == "prune":
        print(json.dumps(prune(ops_dir, snapshots_dir), indent=1)); return 0
    if args.archive is None:
        parser.error(f"{args.action} needs the path of the archive")
    result = pack_state(args.archive, ops_dir, snapshots_dir) if args.action == "pack" else unpack_state(args.archive, ops_dir, snapshots_dir)
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
