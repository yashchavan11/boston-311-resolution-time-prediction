"""Run the jobs on a hosted runner, which starts with an empty disk every time.

A hosted runner (GitHub Actions) keeps nothing between runs. What the
jobs must remember travels in one archive, the *state*:

* the monitoring store (case registry, forecast log, bundles, alerts, run
  records, policy edits);
* the snapshot manifests, which hold each file's row count and hash. The
  refresh needs the previous one to notice a file that lost rows. The raw
  files themselves are not kept: the daily job downloads the current one.

Where things are kept, and why:

* The state goes to a verified private release. It is encrypted with GPG.
  Monitoring and command output rely on repository access controls.
* Signed bundles and both pointers also require verified private storage.
  The state table and support counts make all current bundles unsuitable
  for public release. The service uses a separate read-only credential.
* No key is ever part of either. Keys come from the host's secret store.

One run of the workflow is:

    python -m b311.ops.hosted check-setup    # are the keys and the storage configured?
    python -m b311.ops.hosted load           # newest stored state: download, decrypt, unpack
    python -m b311.ops.hosted run            # the command, from INPUT_* environment variables
    python -m b311.ops.hosted save-output    # what the command printed, to the private release
    python -m b311.ops.hosted save           # prune, pack, encrypt, store under a new name, verify
    python -m b311.ops.hosted publish        # archives first, then the pointers, to private model storage
    python -m b311.ops.hosted heartbeat      # tell the outside watchdog that the daily job completed

``run`` exists so that what a person types into the "Run workflow" form
never passes through a shell: each field is one argument, whatever
characters it holds. What the command prints is kept out of the run's
log, which is public when the repository is.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import pandas as pd

from b311.bundle import load_bundle, sha256_file
from b311.github_releases import ReleaseStore, StorageError
from b311.ops.disclosure import safe_monitoring
from b311.ops.publish import FALLBACK, MAX_ARCHIVE_BYTES, MAX_RECEIPTS, POINTER_FIELDS, ROTATION, pointer_digest, strict_json, unpack
from b311.snapshot import DEFAULT_STORE, PROJECT_ROOT

DEFAULT_OPS = PROJECT_ROOT / "data" / "ops"
KEEP_BUNDLE_DAYS = 14
KEEP_MANIFESTS = 45
MAX_STATE_BYTES = 1_500_000_000
SKIPPED_IN_OPS = ("locks",)                         # a lock left by a run that died must not block the next run on a fresh machine
KEY_FILES = ("match_salt",)                         # a key kept beside a local store. On a hosted runner keys come from the secret store only
KEY_SUFFIXES = (".key", ".pem", ".gpg", ".env")

STATE_RELEASE = "service-state"                     # on the private repository
PUBLIC_RELEASE = "service-data"                     # on the public repository
STATE_NAME = re.compile(r"^state-(\d{8}T\d{6})Z-[A-Za-z0-9]+-\d+\.tar\.gz\.gpg$")
OUTPUT_NAME = re.compile(r"^output-\d{8}T\d{6}Z-[a-z-]+\.txt$")
PUBLIC_ARCHIVE = re.compile(r"^bundle-[A-Za-z0-9_.-]+\.tar\.gz$")
POINTER = "ACTIVE.json"
MONITORING_FILE = "monitoring/latest.json"          # inside the monitoring store (b311.ops.pipeline.MONITORING)
KEEP_STATES = 6                                     # three days of twice-daily runs to fall back on
KEEP_OUTPUTS = 20
KEEP_PUBLIC_BUNDLES = 14
JOB_OUTPUT = "job-output.txt"
LOADED_STATE = "loaded-state.txt"                   # ephemeral restore receipt, never part of the state
MAX_OUTPUT_BYTES = 2_000_000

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


def _state_files(ops_dir: Path, snapshots_dir: Path, plan: Optional[dict] = None):
    """The exact files to preserve, without first deleting anything from the runner."""
    bundles = set((plan or {}).get("bundles_removed", ()))
    manifests = set((plan or {}).get("manifests_removed", ()))
    for path in sorted(ops_dir.rglob("*")):
        relative = path.relative_to(ops_dir)
        if path.is_symlink() or not path.is_file() or relative.parts[0] in SKIPPED_IN_OPS or any(part.startswith(".staging-") or part.endswith(".tmp") for part in relative.parts):
            continue
        if path.name in KEY_FILES or path.name.startswith(".env") or path.suffix.lower() in KEY_SUFFIXES:
            continue
        if len(relative.parts) >= 3 and relative.parts[0] == "bundles" and relative.parts[1] in bundles:
            continue
        yield path, ("ops" / relative).as_posix()
    runs = snapshots_dir / "runs"
    for path in sorted(runs.glob("*/manifest.json")):
        if (path.is_file() and not path.is_symlink() and not path.parent.is_symlink()
                and path.parent.name not in manifests):
            yield path, ("snapshots" / path.relative_to(snapshots_dir)).as_posix()
    latest = snapshots_dir / "LATEST"
    if latest.is_file() and not latest.is_symlink():
        yield latest, "snapshots/LATEST"


def pack_state(target: Path, ops_dir: Path = DEFAULT_OPS, snapshots_dir: Path = DEFAULT_STORE, *, plan: Optional[dict] = None) -> Dict[str, Any]:
    """Write the state archive: the monitoring store and the snapshot manifests, no raw files."""
    ops_dir, snapshots_dir, target = Path(ops_dir), Path(snapshots_dir), Path(target)
    files = 0
    target.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(target, "w:gz") as archive:
        for path, name in _state_files(ops_dir, snapshots_dir, plan):
            archive.add(path, arcname=name, recursive=False)
            files += 1
    return {"archive": str(target), "files": files, "bytes": target.stat().st_size}


def unpack_state(archive_path: Path, ops_dir: Path = DEFAULT_OPS, snapshots_dir: Path = DEFAULT_STORE) -> Dict[str, Any]:
    """Unpack a state archive onto an empty machine. Refuses anything but plain files under the two known folders."""
    ops_dir, snapshots_dir, archive_path = Path(ops_dir), Path(snapshots_dir), Path(archive_path)
    if archive_path.stat().st_size > MAX_STATE_BYTES:
        raise ValueError("the state archive is larger than allowed")
    if any(folder.exists() and any(folder.iterdir()) for folder in (ops_dir, snapshots_dir)):
        raise ValueError("The state is only unpacked into empty folders.")
    files = 0
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError("A state member is not a plain file.")
            top, _, rest = member.name.partition("/")
            if (top not in ("ops", "snapshots") or not rest or "\\" in rest or ":" in rest
                    or any(part in ("", ".", "..") for part in rest.split("/"))):
                raise ValueError("The archive has an invalid state path.")
            if top == "snapshots" and not (rest == "LATEST" or rest.startswith("runs/")):
                raise ValueError("A state member is not a snapshot manifest.")
            target = _inside(ops_dir if top == "ops" else snapshots_dir, rest)
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            with open(target, "xb") as handle:
                shutil.copyfileobj(source, handle)
            files += 1
    return {"files": files}


def prune(ops_dir: Path = DEFAULT_OPS, snapshots_dir: Path = DEFAULT_STORE, now_utc: Optional[pd.Timestamp] = None,
          keep_bundle_days: int = KEEP_BUNDLE_DAYS, keep_manifests: int = KEEP_MANIFESTS, *, preview: bool = False) -> Dict[str, Any]:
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
                if not preview:
                    shutil.rmtree(folder)
                removed_bundles.append(folder.name)
    runs = snapshots_dir / "runs"
    if runs.exists():
        latest = (snapshots_dir / "LATEST").read_text(encoding="utf-8").strip() if (snapshots_dir / "LATEST").exists() else None
        folders = sorted(p for p in runs.iterdir() if p.is_dir())
        for folder in folders[:-keep_manifests] if len(folders) > keep_manifests else []:
            if folder.name != latest:
                if not preview:
                    shutil.rmtree(folder)
                removed_manifests.append(folder.name)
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
        if argv[0] == "train-candidate":
            raise SystemExit("Use the verified development cache for challenger training. A fresh file contains protected openings.")
        # Training is expensive and reads the source. The credential-free
        # command step must see the explicit bootstrap decision first.
        if _receipt(env)["phase"] != "start":
            raise StorageError("A first start needs a verified empty release and an explicit start load.")
        _empty_runner(env)
        manifest = take_snapshot(SnapshotStore(Path(env.get("B311_SNAPSHOT_STORE") or DEFAULT_STORE)), log=lambda _message: None)
        print(f"full snapshot {manifest['snapshot_id']}: {len(manifest['resources'])} files")
    return run_quietly(argv, Path(env.get("B311_JOB_OUTPUT") or JOB_OUTPUT), cli.main)


def run_quietly(argv: List[str], output_file: Path, main) -> int:
    """Run one command and keep what it prints out of the public log.

    Neither the hosted log nor the private job receipt is a safe channel
    for arbitrary stdout, exception text, case counts or tracebacks.
    Store just the known command, outcome and exception class. Monitoring
    evidence is projected separately in the application.
    """
    import contextlib
    command = argv[0] if argv and argv[0] in COMMANDS else "unknown"
    buffer = io.StringIO()
    code, crashed = 1, None
    try:
        with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
            try:
                code = int(main(argv) or 0)
            except SystemExit as stop:
                code = stop.code if isinstance(stop.code, int) else (0 if stop.code is None else 1)
            except BaseException as error:  # noqa: BLE001 - the crash is recorded, then reported by exit status
                crashed = type(error).__name__
    finally:
        try:
            target = Path(output_file)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(f"command {command}\nexit status {code}\nexception {crashed or 'none'}\n", encoding="utf-8")
        except OSError:
            pass
    meaning = {0: "finished", 2: "finished, and a critical alert is open", 3: "did not run: the jobs are paused"}.get(code, "failed")
    print(f"python -m b311.ops {command}: {meaning} (exit status {code})" + (f", {crashed}" if crashed else ""), flush=True)
    return code


# ---------------------------------------------------------------------------
# Storage: where the state, the summary and the bundle are kept between runs
# ---------------------------------------------------------------------------
def _require_private(store: ReleaseStore) -> None:
    """All current bundles include counts. Draft visibility is insufficient."""
    if store.repository.casefold().endswith("/boston-311-research") or not store.is_private():
        raise StorageError("this operation requires verified private model storage")


def state_store(env: Mapping[str, str], **overrides) -> ReleaseStore:
    """The release of the private repository that holds the jobs' state."""
    repository, token = (env.get("B311_STATE_REPO") or "").strip(), (env.get("B311_STATE_TOKEN") or "").strip()
    if not repository or not token:
        raise SystemExit("The private storage is not configured: set the variable B311_STATE_REPO (owner/name) and the secret B311_STATE_TOKEN.")
    return ReleaseStore(repository, (env.get("B311_STATE_RELEASE") or STATE_RELEASE).strip(), token,
                        draft=(env.get("B311_STATE_DRAFT") or "") == "1", user_agent="b311-jobs", **overrides)


def public_store(env: Mapping[str, str], **overrides) -> ReleaseStore:
    """Model store. Keep the existing configuration names for workflow compatibility."""
    repository = (env.get("B311_PUBLIC_REPO") or env.get("GITHUB_REPOSITORY") or "").strip()
    token = (env.get("B311_PUBLIC_TOKEN") or env.get("GITHUB_TOKEN") or "").strip()
    if not repository or not token:
        raise SystemExit("GITHUB_REPOSITORY and GITHUB_TOKEN are needed to publish the bundle.")
    return ReleaseStore(repository, (env.get("B311_PUBLIC_RELEASE") or PUBLIC_RELEASE).strip(), token,
                        draft=(env.get("B311_PUBLIC_DRAFT") or "") == "1", user_agent="b311-jobs", **overrides)


def _gpg(arguments: List[str], key: str) -> None:
    """Run gpg with the passphrase on a pipe. It is never on a command line, in a file or in the log."""
    key = (key or "").strip()
    if len(key) < 32:
        raise SystemExit("B311_STORE_KEY is missing or shorter than 32 characters")
    done = subprocess.run(["gpg", "--batch", "--yes", "--quiet", "--no-tty", "--no-symkey-cache", "--pinentry-mode", "loopback", "--passphrase-fd", "0", *arguments],
                          input=(key + "\n").encode("utf-8"), capture_output=True)
    if done.returncode != 0:
        raise StorageError("gpg could not process the state: the key may be wrong or the file damaged")


def encrypt(source: Path, target: Path, key: str) -> None:
    _gpg(["--symmetric", "--cipher-algo", "AES256", "--output", str(target), str(source)], key)


def decrypt(source: Path, target: Path, key: str) -> None:
    _gpg(["--decrypt", "--output", str(target), str(source)], key)


def stored_states(store: ReleaseStore) -> List[str]:
    """Names of the complete states on the release, oldest first. The name carries the time, so the order is by time."""
    return sorted(name for name in store.names() if STATE_NAME.fullmatch(name))


def _state_destination(env, store):
    _require_private(store)
    if (store.repository.casefold() != (env.get("B311_STATE_REPO") or "").strip().casefold()
            or store.release != (env.get("B311_STATE_RELEASE") or STATE_RELEASE).strip()):
        raise StorageError("The configured private state destination does not match this store.")


def _receipt_path(env) -> Path:
    path = Path(env.get("B311_LOADED_STATE") or LOADED_STATE)
    if path.is_symlink():
        raise StorageError("Invalid restore receipt path.")
    for root in (env.get("B311_OPS_STORE") or DEFAULT_OPS, env.get("B311_SNAPSHOT_STORE") or DEFAULT_STORE):
        if path.resolve().is_relative_to(Path(root).resolve()):
            raise StorageError("The restore receipt must be outside the state directories.")
    return path


def _empty_runner(env) -> None:
    for root in (env.get("B311_OPS_STORE") or DEFAULT_OPS, env.get("B311_SNAPSHOT_STORE") or DEFAULT_STORE):
        path = Path(root)
        if path.is_symlink() or (path.exists() and (not path.is_dir() or any(path.iterdir()))):
            raise StorageError("A first start requires empty state directories.")


def _receipt_bytes(env, phase, release_id, head) -> bytes:
    """Bind the handoff to this runner, attempt, destination and exact predecessor.

    This checksum detects accidental changes. The job's separate steps trust
    the same isolated runner. No credential or private repository name travels.
    """
    scope = [(env.get("B311_STATE_REPO") or "").strip().casefold(),
             (env.get("B311_STATE_RELEASE") or STATE_RELEASE).strip(),
             env.get("GITHUB_RUN_ID"), env.get("GITHUB_RUN_ATTEMPT"),
             str(Path(env.get("B311_OPS_STORE") or DEFAULT_OPS).resolve()),
             str(Path(env.get("B311_SNAPSHOT_STORE") or DEFAULT_STORE).resolve())]
    body = {"version": 1, "phase": phase, "release_id": release_id, "head": head}
    body["checksum"] = hashlib.sha256(json.dumps([scope, body], sort_keys=True).encode()).hexdigest()
    return json.dumps(body, sort_keys=True).encode()


def _receipt(env) -> dict:
    try:
        path = _receipt_path(env)
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 2048:
            raise ValueError
        raw = path.read_bytes()
        record = strict_json(raw)
        phase, release_id, head = record["phase"], record["release_id"], record["head"]
        if (phase not in ("created", "start", "loaded", "loading") or type(release_id) is not int or release_id <= 0
                or (phase == "loaded") != (head is not None)
                or (head is not None and (not isinstance(head, list) or len(head) != 3 or not STATE_NAME.fullmatch(head[0])
                    or any(type(number) is not int or number <= 0 for number in head[1:])))
                or raw != _receipt_bytes(env, phase, release_id, head)):
            raise ValueError
        return record
    except (KeyError, ValueError, TypeError, OSError, RecursionError, RuntimeError):
        raise StorageError("Missing or invalid restore receipt. Load the state on a clean runner.") from None


def _write_receipt(env, phase, release_id, head=None) -> None:
    path = _receipt_path(env)
    if os.path.lexists(path):
        _receipt(env)  # never replace an unrelated file or a symbolic link
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(_receipt_bytes(env, phase, release_id, head))
    try:
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _inventory(store: ReleaseStore) -> tuple[Optional[int], list, list[str]]:
    """Read the tag again, independently of cached release and upload IDs."""
    matches = [r for r in store.releases() if r.get("tag_name") == store.release]
    if not matches:
        if store.find() is not None:
            raise StorageError("The state release listing changed. Retry on a clean runner.")
        return None, [], []
    if len(matches) != 1 or (store.find() or {}).get("id") != matches[0].get("id"):
        raise StorageError("The state release identity is ambiguous or changed.")
    release = matches[0]
    if type(release.get("id")) is not int or release["id"] <= 0 or not isinstance(release.get("assets"), list):
        raise StorageError("The state release listing is incomplete.")
    files = store.files()

    def states(rows):
        items = []
        for a in rows:
            if STATE_NAME.fullmatch(a["name"]):
                if a.get("state", "uploaded") != "uploaded" or any(type(a.get(k)) is not int or a[k] <= 0 for k in ("id", "size")):
                    raise StorageError("An incomplete state requires review.")
                items.append([a["name"], a["id"], a["size"]])
        return sorted(items)

    versions = states(files)
    if versions != states(release["assets"]) or len({v[0] for v in versions}) != len(versions):
        raise StorageError("The stored state listing is incomplete or inconsistent.")
    names = {a["name"] for a in [*files, *release["assets"]]}
    return release["id"], versions, sorted(names)


def _check_predecessor(env, store, expected=None):
    receipt = _receipt(env)
    if expected is not None and receipt != expected:
        raise StorageError("The restore receipt changed during the save.")
    release_id, versions, names = _inventory(store)
    if receipt["phase"] not in ("start", "loaded") or release_id != receipt["release_id"]:
        raise StorageError("The restored state release could not be verified. Nothing was saved.")
    if receipt["head"] and not versions:
        raise StorageError("The state this run restored is no longer listed. No new state was uploaded.")
    if versions and versions[-1] != receipt["head"]:
        raise StorageError("a newer state was stored after this run loaded its own, or the predecessor changed. "
                           "Start again from the newest verified state.")
    if receipt["phase"] == "start":
        # The workflow may store this command's diagnostic output between
        # loading an empty release and saving the very first state.
        if ((env.get("INPUT_COMMAND") or "start").strip() != "start" or len(names) > 1
                or any(not OUTPUT_NAME.fullmatch(name) or not name.endswith("-start.txt") for name in names)):
            raise StorageError("The first start could not verify an empty state release.")
    return receipt, versions


def _stamp(now_utc: Optional[pd.Timestamp] = None) -> pd.Timestamp:
    now = pd.Timestamp(now_utc) if now_utc is not None else pd.Timestamp.now(tz="UTC")
    return (now.tz_convert("UTC").tz_localize(None) if now.tzinfo is not None else now).floor("s")


def load_state(env: Mapping[str, str], work: Path = Path("incoming"), store: Optional[ReleaseStore] = None, sleep=time.sleep) -> Dict[str, Any]:
    """Bring the newest stored state onto this empty machine."""
    command = (env.get("INPUT_COMMAND") or "daily").strip()
    ops_dir, snapshots_dir = Path(env.get("B311_OPS_STORE") or DEFAULT_OPS), Path(env.get("B311_SNAPSHOT_STORE") or DEFAULT_STORE)
    prior = _receipt(env) if os.path.lexists(_receipt_path(env)) else None
    if prior and prior["phase"] != "created":
        # A failed second load must not leave a previous load usable for save.
        _write_receipt(env, "loading", prior["release_id"])
    store = store or state_store(env)
    _state_destination(env, store)
    release_id, states, names = _inventory(store)
    if command == "start":
        # Empty listings can be stale indefinitely. Only the setup step
        # which actually created this exact private release can authorize
        # a first start. Existing stores require independent recovery.
        if (not prior or prior["phase"] != "created" or prior["release_id"] != release_id or names or states):
            raise StorageError("A first start requires a new private state release created by this run's setup.")
        _empty_runner(env)
        _write_receipt(env, "start", release_id)
        return {"state": None, "note": "new state release verified for a first start"}
    waited = 0
    while not states and waited < 24:
        # GitHub's listing can be a few seconds behind an upload. Before telling a command that nothing is stored, look again.
        sleep(4); waited += 4
        release_id, states, _ = _inventory(store)
    if not states:
        raise SystemExit("No stored state could be verified. On a new release only: The first command to run is start.")
    newest, work = states[-1][0], Path(work)
    encrypted, plain = work / newest, work / "state.tar.gz"
    size = store.download(newest, encrypted, MAX_STATE_BYTES)
    try:
        decrypt(encrypted, plain, env.get("B311_STORE_KEY", ""))
        unpacked = unpack_state(plain, ops_dir, snapshots_dir)
    finally:
        plain.unlink(missing_ok=True)
    if _inventory(store)[:2] != (release_id, states):
        raise StorageError("The stored state changed during restore. Start again on a clean runner.")
    _write_receipt(env, "loaded", release_id, states[-1])
    return {"state": newest, "bytes": size, "files": unpacked["files"], "states_on_the_release": len(states)}


def _restore_readback(copy: Path, key: str, plain_hash: str, ops_dir: Path, snapshots_dir: Path, plan: dict) -> None:
    """Test decryption and actual extraction in the readback's fresh temporary directory."""
    scratch = copy.parent
    plain = scratch / "state.tar.gz"
    try:
        decrypt(copy, plain, key)
        if sha256_file(plain) != plain_hash:
            raise ValueError
        restored = unpack_state(plain, scratch / "ops", scratch / "snapshots")
        expected = {name: original for original, name in _state_files(ops_dir, snapshots_dir, plan)}
        if "ops/bundles/ACTIVE.json" not in expected or restored["files"] != len(expected):
            raise ValueError
        for name, original in expected.items():
            path = scratch / name
            if path.is_symlink() or not path.is_file() or sha256_file(path) != sha256_file(original):
                raise ValueError
        # Check the actual manifests, without activating either model.
        pointer = strict_json((scratch / "ops/bundles/ACTIVE.json").read_bytes())
        if not pointer.get("current"):
            raise ValueError
        for role in ("current", "previous"):
            entry = pointer.get(role)
            if entry:
                if (not isinstance(entry["manifest_sha256"], str)
                        or not re.fullmatch("[0-9a-f]{64}", entry["manifest_sha256"])):
                    raise ValueError
                folder = _inside(scratch / "ops/bundles", entry["folder"])
                bundle = load_bundle(folder, entry["manifest_sha256"])
                if bundle.bundle_id != entry["bundle_id"]:
                    raise ValueError
    except (Exception, SystemExit):
        raise StorageError("state restore verification failed, previous states retained") from None
    finally:
        plain.unlink(missing_ok=True)


def save_state(env: Mapping[str, str], work: Path = Path("outgoing"), store: Optional[ReleaseStore] = None, now_utc: Optional[pd.Timestamp] = None) -> Dict[str, Any]:
    """Store the state under a new name, check that it arrived whole, then drop the oldest ones.

    Nothing is replaced. If the upload fails, the state the run started
    from is still the newest one on the release, and the next run starts
    from it as if this run had not happened.

    A run saves only on top of the state it loaded. If a newer state has
    appeared since, another run got in between, or the listing was behind
    when this run loaded. Saving then would discard that run's work, so
    this one refuses, and nothing is lost: running the command again
    starts from the newer state.
    """
    ops_dir, snapshots_dir = Path(env.get("B311_OPS_STORE") or DEFAULT_OPS), Path(env.get("B311_SNAPSHOT_STORE") or DEFAULT_STORE)
    if not (ops_dir / "bundles" / POINTER).exists():
        return {"state": None, "note": "there is no state to save"}
    store, work = store or state_store(env), Path(work)
    _state_destination(env, store)
    work.mkdir(parents=True, exist_ok=True)
    receipt, versions = _check_predecessor(env, store)
    before = [v[0] for v in versions]
    stamp = _stamp(now_utc)
    if before:                                        # a new state always sorts after every stored one, whatever the clocks say
        stamp = max(stamp, pd.Timestamp(STATE_NAME.match(before[-1]).group(1)) + pd.Timedelta(seconds=1))
    run_id = re.sub(r"[^A-Za-z0-9]", "", env.get("GITHUB_RUN_ID") or "") or "local"
    attempt = re.sub(r"[^0-9]", "", env.get("GITHUB_RUN_ATTEMPT") or "") or "1"
    name = f"state-{stamp:%Y%m%dT%H%M%S}Z-r{run_id}-{attempt}.tar.gz.gpg"
    # Exclude expired files from this archive without discarding a local or
    # remote recovery option until the uploaded state has actually restored.
    plan = prune(ops_dir, snapshots_dir, now_utc=stamp, preview=True)
    plain, encrypted = work / "state.tar.gz", work / name
    try:
        packed = pack_state(plain, ops_dir, snapshots_dir, plan=plan)
        plain_hash = sha256_file(plain)
        encrypt(plain, encrypted, env.get("B311_STORE_KEY", ""))
    finally:
        plain.unlink(missing_ok=True)
    encrypted_hash = sha256_file(encrypted)
    if _check_predecessor(env, store, receipt)[1] != versions:
        raise StorageError("The state listing changed while preparing the save. No state was uploaded.")
    stored = store.upload(name, encrypted)
    with tempfile.TemporaryDirectory(dir=work) as check:
        copy = Path(check) / "readback.gpg"
        store.download(name, copy, MAX_STATE_BYTES)
        if sha256_file(copy) != encrypted_hash:
            raise StorageError("state readback mismatch, previous states retained")
        _restore_readback(copy, env.get("B311_STORE_KEY", ""), plain_hash, ops_dir, snapshots_dir, plan)
    release_id, updated, _ = _inventory(store)
    after = [v[0] for v in updated]
    if (release_id != receipt["release_id"] or updated[:-1] != versions or after != [*before, name]
            or updated[-1][2] != stored["size"] or _receipt(env) != receipt):
        raise StorageError("the state listing changed during verification, previous states retained")
    if prune(ops_dir, snapshots_dir, now_utc=stamp, preview=True) != plan:
        raise StorageError("the local state changed during verification, previous states retained")
    pruned = prune(ops_dir, snapshots_dir, now_utc=stamp)
    removed = []
    for old in after[:-KEEP_STATES]:
        store.delete(old); removed.append(old)
    _write_receipt(env, "loaded", release_id, updated[-1])    # a later save in the same run builds on this one
    summary = ops_dir / MONITORING_FILE
    if summary.is_file():
        projected = safe_monitoring(strict_json(summary.read_bytes()))
        store.upload("monitoring.json", json.dumps(projected, allow_nan=False).encode("utf-8"), replace=True)
    return {"state": name, "bytes": stored["size"], "files": packed["files"], "restore_verified": True,
            "older_states_removed": len(removed), "states_on_the_release": len(after) - len(removed),
            "bundles_pruned": len(pruned["bundles_removed"]), "monitoring_summary_stored": summary.is_file()}


def save_output(env: Mapping[str, str], store: Optional[ReleaseStore] = None, now_utc: Optional[pd.Timestamp] = None) -> Dict[str, Any]:
    """Store what the command printed where only the owner can read it. Never the reason a run fails."""
    path = Path(env.get("B311_JOB_OUTPUT") or JOB_OUTPUT)
    if not path.is_file():
        return {"output": None, "note": "the command printed nothing"}
    command = re.sub(r"[^a-z-]", "", (env.get("INPUT_COMMAND") or "daily").strip().lower()) or "command"
    name = f"output-{_stamp(now_utc):%Y%m%dT%H%M%S}Z-{command}.txt"
    try:
        store = store or state_store(env)
        _require_private(store)
        store.upload(name, path.read_bytes()[-MAX_OUTPUT_BYTES:], replace=True, title="Service state", notes="Private files of the scheduled jobs.")
        outputs = sorted(n for n in store.names() if OUTPUT_NAME.match(n))
        for old in outputs[:-KEEP_OUTPUTS]:
            store.delete(old)
    except (StorageError, SystemExit) as problem:
        return {"output": None, "warning": f"the command's output could not be stored privately ({type(problem).__name__})"}
    return {"output": name}


def _signed_history(env: Mapping[str, str], wanted: dict) -> set[str]:
    """Read the signer's bounded private evidence, never a file from the model release."""
    path = Path(env.get("B311_OPS_STORE") or DEFAULT_OPS) / ROTATION
    if not os.path.lexists(path):
        return set()  # Earlier producers and direct, single-pointer publications.
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
            raise ValueError
        record = strict_json(path.read_bytes())
        expected = {name: pointer_digest(value) for name, value in wanted.items()}
        if (set(record) != {"version", "offered", "recent"} or type(record["version"]) is not int or record["version"] != 1
                or record["offered"] != expected or not isinstance(record["recent"], list)
                or not 0 < len(record["recent"]) <= MAX_RECEIPTS):
            raise ValueError
        trusted = set()
        for item in record["recent"]:
            if (set(item) != {"digest", "fields"} or set(item["fields"]) != POINTER_FIELDS - {"signature"}
                    or not re.fullmatch("[a-f0-9]{64}", item["digest"]) or item["digest"] in trusted):
                raise ValueError
            trusted.add(item["digest"])
        if not set(expected.values()) <= trusted:
            raise ValueError
        return trusted
    except Exception:
        raise StorageError("The private signing record is invalid or does not match this publication.") from None


def _publication(folder: Path, name: str) -> tuple[dict, bytes, bytes]:
    """Validate the actual content to be sent. Never re-open an input after checking it.

    The uploader deliberately has no signing key. The service must independently
    verify the signature and start from the exact new bundle after publication.
    """
    from b311.serving.predictor import check_floor, load_floor
    try:
        path = folder / name
        if path.is_symlink() or path.stat().st_size > 65536:
            raise ValueError
        raw = path.read_bytes()
        pointer = strict_json(raw)
        if not isinstance(pointer, dict) or set(pointer) != POINTER_FIELDS:
            raise ValueError
        archive = pointer["archive"]
        if (not isinstance(archive, str) or not PUBLIC_ARCHIVE.fullmatch(archive)
                or (folder / archive).is_symlink() or not (folder / archive).is_file()):
            raise SystemExit("the pointer names an archive that is not in the publish folder")
        if any(not re.fullmatch("[0-9a-f]{64}", pointer[k]) for k in ("archive_sha256", "manifest_sha256", "signature")):
            raise ValueError
        if type(pointer["archive_bytes"]) is not int or not 0 < pointer["archive_bytes"] <= MAX_ARCHIVE_BYTES:
            raise ValueError
        with (folder / archive).open("rb") as stream:
            data = stream.read(MAX_ARCHIVE_BYTES + 1)
        digest = hashlib.sha256(data).hexdigest()
        if digest != pointer["archive_sha256"] or len(data) != pointer["archive_bytes"]:
            raise SystemExit("the archive in the publish folder is not the one its pointer names. Nothing was published.")
        with tempfile.TemporaryDirectory() as scratch:
            bundle_path = unpack(data, pointer, Path(scratch))
            bundle = load_bundle(bundle_path, pointer["manifest_sha256"])
            if (archive != f"bundle-{bundle.bundle_id.replace('+', '_')}-{digest[:12]}.tar.gz"
                    or pointer["model_version"] != bundle.model_version or pointer["recipe"] != bundle.recipe
                    or pointer["data_cutoff"] != str(bundle.data_cutoff)):
                raise ValueError
            check_floor(bundle, load_floor())
        return pointer, raw, data
    except Exception:
        # Neither JSON errors nor archive member names belong in a job log.
        raise SystemExit("the pointer or archive cannot be opened and verified. Nothing was published.") from None


def publish_bundle(env: Mapping[str, str], store: Optional[ReleaseStore] = None) -> Dict[str, Any]:
    """Publish to verified private storage while keeping a recoverable pointer.

    Preflight both versions before mutating the release. Bind every replacement
    to the observed asset id. Read back each archive before changing a pointer,
    and each pointer before removing the other one. Prune last.
    """
    folder = Path(env.get("B311_PUBLISH_DIR") or "published")
    if not (folder / POINTER).is_file():
        return {"published": None, "note": "this command published nothing"}
    store = store or public_store(env)
    if store.find() is None:
        raise SystemExit("Creating the model release is the owner's decision. Nothing was published.")
    _require_private(store)
    wanted, payloads, archives = {}, {}, {}
    for name in (POINTER, FALLBACK):
        if name == FALLBACK and not (folder / name).exists():
            continue
        pointer, raw, data = _publication(folder, name)
        wanted[name], payloads[name] = pointer, raw
        if archives.setdefault(pointer["archive"], data) != data:
            raise SystemExit("two different archives have the same name. Nothing was published.")
    history = _signed_history(env, wanted)
    fresh = {pointer_digest(p) for p in wanted.values()}

    listing = store.files()
    versions = {asset["name"]: asset["id"] for asset in listing}
    if len(versions) != len(listing):
        raise StorageError("ambiguous release listing")

    def read_stored(name: str, limit: int) -> Optional[bytes]:
        if name not in versions:
            return None
        try:
            return store.read(name, limit)
        except StorageError:
            # Even a second listing that omits the file may just be stale.
            raise StorageError("listed file could not be read, so nothing was changed") from None

    def stored(name: str) -> Optional[dict]:
        contents = read_stored(name, 65536)
        if contents is None:
            return None
        try:
            pointer = strict_json(contents)
        except (ValueError, RecursionError):
            return None
        return pointer if isinstance(pointer, dict) else None

    before = {name: stored(name) for name in (POINTER, FALLBACK)}
    held: dict[str, Optional[str]] = {}

    def on_release(archive: str) -> Optional[str]:
        if archive not in held:
            blob = read_stored(archive, MAX_ARCHIVE_BYTES)
            held[archive] = None if blob is None else hashlib.sha256(blob).hexdigest()
        return held[archive]

    def whole(pointer: Optional[dict]) -> bool:
        if not pointer or not isinstance(pointer.get("archive"), str) or not PUBLIC_ARCHIVE.fullmatch(pointer["archive"]):
            return False
        return bool(pointer.get("archive_sha256")) and on_release(pointer["archive"]) == pointer["archive_sha256"]

    intact = {name: whole(pointer) for name, pointer in before.items()}

    def trusted(name: str) -> bool:
        """An intact archive alone says nothing about its pointer's signature."""
        if not intact[name]:
            return False
        pointer = before[name]
        try:
            digest = pointer_digest(pointer)
        except (TypeError, ValueError, RecursionError):
            return False
        if digest in fresh:
            return True
        if digest not in history:
            return False
        # An older signed bundle must also satisfy the current service's
        # release policy. Check its exact bytes before relying on it.
        from b311.serving.predictor import Predictor, release_check
        data = read_stored(pointer["archive"], MAX_ARCHIVE_BYTES)
        try:
            with tempfile.TemporaryDirectory() as scratch:
                verified = unpack(data, pointer, Path(scratch))
                release_check(Predictor(load_bundle(verified, pointer["manifest_sha256"])))
        except Exception:
            return False
        return True

    changing = any(before[name] != pointer for name, pointer in wanted.items())
    order = (POINTER, FALLBACK)
    if changing and POINTER in versions:
        if FALLBACK not in versions or trusted(POINTER):
            order = (FALLBACK, POINTER)
        elif not trusted(FALLBACK):
            # Both names exist. Neither is known to survive a cold start.
            # Do not guess which one is the only live recovery path.
            raise StorageError("No trusted stored pointer to protect during rotation. Review required. Nothing was changed.")
    if FALLBACK not in wanted and order[0] == FALLBACK and trusted(FALLBACK):
        order = (POINTER, FALLBACK)
    if FALLBACK not in wanted and order[0] == FALLBACK:
        # A legacy one-pointer producer must not take down the only working pointer.
        wanted[FALLBACK], payloads[FALLBACK] = wanted[POINTER], payloads[POINTER]
    to_upload = [name for name, data in archives.items() if on_release(name) != hashlib.sha256(data).hexdigest()]
    if any(intact[name] and old["archive"] in to_upload for name, old in before.items()):
        raise StorageError("refusing to overwrite a recoverable archive")
    # A short-lived bad read is not proof an existing archive needs repair.
    # Confirm the same mismatch before removing its observed asset ID.
    for name in to_upload:
        if name in versions:
            reread = read_stored(name, MAX_ARCHIVE_BYTES)
            if hashlib.sha256(reread).hexdigest() != held[name]:
                raise StorageError("archive readback was inconsistent, so nothing was changed")

    def put(name: str, data: bytes) -> None:
        store.upload(name, data, replace=name in versions, replace_id=versions.get(name))
        if store.read(name, len(data)) != data:
            raise StorageError("the uploaded file failed byte-for-byte readback")

    for archive in to_upload:
        put(archive, archives[archive])
    replaced = []
    for name in order:
        if name in wanted and before[name] != wanted[name]:
            put(name, payloads[name])
            replaced.append(name)

    result: Dict[str, Any] = {"published": wanted[POINTER]["bundle_id"], "changed": bool(to_upload or replaced)}
    if FALLBACK in wanted:
        result["fallback"] = wanted[FALLBACK]["bundle_id"]
    if not result["changed"]:
        return result
    keep = set(archives)
    if FALLBACK not in wanted and intact[FALLBACK]:
        keep.add(before[FALLBACK]["archive"])
    # Another publication or a lagging listing must not cause pruning of
    # any archive whose pointer we didn't verify.
    for name in (POINTER, FALLBACK):
        if name in wanted or intact[name]:
            if strict_json(store.read(name, 65536)) != wanted.get(name, before[name]):
                raise StorageError("the published pointer changed before cleanup")
    old = sorted((f for f in listing if PUBLIC_ARCHIVE.fullmatch(f["name"]) and f["name"] not in keep),
                 key=lambda f: (f["created_at"], f["name"]))
    removed = 0
    for extra in old[:max(0, len(old) - (KEEP_PUBLIC_BUNDLES - len(keep)))]:
        removed += int(store.delete(extra["name"]))
    result.update(archive_uploaded=wanted[POINTER]["archive"] in to_upload, older_archives_removed=removed)
    return result


def heartbeat(env: Mapping[str, str], opener=None) -> Dict[str, Any]:
    """Tell the outside watchdog that the daily job completed.

    The watchdog is a service outside this project that expects this call
    every day and emails the owner when it stops coming. It is the only
    thing that can notice a job that never ran, for example because its
    schedule was switched off. The address is a secret: whoever holds it
    can send the call. It is never printed.
    """
    url = (env.get("B311_HEARTBEAT_URL") or "").strip()
    if not url:
        return {"heartbeat": "not configured"}
    if not url.startswith("https://"):
        return {"heartbeat": "refused: the address is not https"}
    opener = opener or urllib.request.build_opener()
    problem = "no answer"
    for attempt in range(3):
        try:
            with opener.open(urllib.request.Request(url, headers={"User-Agent": "b311-jobs"}), timeout=10) as response:
                if 200 <= getattr(response, "status", 200) < 300:
                    return {"heartbeat": "sent"}
                problem = f"status {getattr(response, 'status', '?')}"
        except Exception as error:  # noqa: BLE001 - a watchdog that cannot be reached must not fail the job. Its own alarm will say so
            problem = type(error).__name__
    return {"heartbeat": f"not sent ({problem})"}


def check_setup(env: Mapping[str, str]) -> List[str]:
    """What is missing before a run can start. Names only, never values."""
    missing = [name for name in ("B311_STORE_KEY", "B311_BUNDLE_KEY", "B311_MATCH_SALT") if len((env.get(name) or "").strip()) < 32]
    missing += [name for name in ("B311_STATE_REPO", "B311_STATE_TOKEN") if not (env.get(name) or "").strip()]
    return missing


def probe_storage(env: Mapping[str, str], store: Optional[ReleaseStore] = None) -> Dict[str, Any]:
    """Write a small file to the private release, read it back and remove it, before any work is done.

    A token that can read but not write would pass the loading of the
    state and fail only when the state is saved, after the whole command
    has run. This finds it in the first seconds instead.
    """
    store = store or state_store(env)
    _state_destination(env, store)
    absent = store.find() is None and store.listing_lag_seconds is None
    run_id = re.sub(r"[^A-Za-z0-9]", "", env.get("GITHUB_RUN_ID") or "") or "local"
    name, content = f"probe-{run_id}-{os.getpid()}.txt", os.urandom(16).hex().encode("ascii")
    store.upload(name, content, replace=True, title="Service state", notes="Private files of the scheduled jobs. state-*.tar.gz.gpg is encrypted.")
    try:
        back = store.read(name, 1024)
    finally:
        store.delete(name)
    if back != content:
        raise StorageError("the private storage gave back something other than what was written to it")
    # ensure() may discover an existing release after a lagging listing or
    # a duplicate-tag response. Only a confirmed creation sets this field.
    if absent and store.listing_lag_seconds is not None:
        release_id, states, names = _inventory(store)
        if not release_id or states or names:
            raise StorageError("The newly created release could not be verified as empty.")
        _write_receipt(env, "created", release_id)
    return {"private_storage": "written, read back and removed"}


def annotate(title: str, problem: BaseException) -> None:
    """On GitHub, show why a step failed on the run's summary page. A log can be read only after signing in.

    The text comes from this module's own errors, which never hold a key,
    a token or the name of the private repository.
    """
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return
    text = str(problem.code) if isinstance(problem, SystemExit) else f"{type(problem).__name__}: {problem}"
    print(f"::error title={title}::" + text.replace("%", "%25").replace("\r", "").replace("\n", "%0A")[:1500], file=sys.stderr, flush=True)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["configured", "check-setup", "load", "run", "save-output", "save", "publish", "heartbeat", "pack", "unpack", "prune"])
    parser.add_argument("archive", nargs="?", type=Path)
    args = parser.parse_args(argv)
    env = os.environ
    ops_dir = Path(env.get("B311_OPS_STORE") or DEFAULT_OPS)
    snapshots_dir = Path(env.get("B311_SNAPSHOT_STORE") or DEFAULT_STORE)
    if args.action == "run":
        return run_from_environment(env)
    if args.action == "configured":
        # For a workflow that should do nothing, quietly, until the owner has set the keys: it writes configured=true or false
        # as a step output and always succeeds.
        missing = check_setup(env)
        if env.get("GITHUB_OUTPUT"):
            with open(env["GITHUB_OUTPUT"], "a", encoding="utf-8") as handle:
                handle.write(f"configured={'false' if missing else 'true'}\n")
        print("configured" if not missing else "::notice title=Not set up yet::Nothing was done. Still to be set by the owner: " + ", ".join(missing))
        return 0
    if args.action == "check-setup":
        missing = check_setup(env)
        if missing:
            raise SystemExit("Not configured, or too short: " + ", ".join(missing) + ". See docs/product/deployment.md.")
        print("the keys and the private storage are configured")
        try:
            print(json.dumps(probe_storage(env), indent=1)); return 0
        except StorageError as problem:
            raise SystemExit(f"The private storage cannot be written to: {problem}") from None
    actions = {"load": load_state, "save": save_state, "save-output": save_output, "publish": publish_bundle, "heartbeat": heartbeat}
    if args.action in actions:
        try:
            print(json.dumps(actions[args.action](env), indent=1)); return 0
        except StorageError as problem:
            raise SystemExit(f"{args.action} failed: {problem}") from None
    if args.action == "prune":
        print(json.dumps(prune(ops_dir, snapshots_dir), indent=1)); return 0
    if args.archive is None:
        parser.error(f"{args.action} needs the path of the archive")
    result = pack_state(args.archive, ops_dir, snapshots_dir) if args.action == "pack" else unpack_state(args.archive, ops_dir, snapshots_dir)
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit as stop:
        if stop.code not in (0, None) and not isinstance(stop.code, int):
            annotate("A step of the job failed", stop)
        raise
    except Exception as problem:  # noqa: BLE001 - shown on the summary page, then raised as it was
        annotate("A step of the job failed unexpectedly", problem)
        raise
