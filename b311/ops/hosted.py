"""Run the jobs on a hosted runner, which starts with an empty disk every time.

A hosted runner (GitHub Actions) keeps nothing between runs. What the
jobs must remember travels in one archive, the *state*:

* the monitoring store (case registry, forecast log, bundles, alerts, run
  records, policy edits);
* the snapshot manifests, which hold each file's row count and hash. The
  refresh needs the previous one to notice a file that lost rows. The raw
  files themselves are not kept: the daily job downloads the current one.

Where things are kept, and why:

* The state, the monitoring summary and what each command printed go to a
  release of a PRIVATE repository, written with a token that reaches that
  one repository. The state is also encrypted (gpg, AES-256) with a key
  only the owner holds, so a leaked token or a repository made public by
  mistake still shows nothing.
* The signed model bundle and its pointer go to a release of the public
  repository, together with a second pointer that names the bundle to fall
  back on. They hold a model and counts, no case rows. The web service
  fetches them from there without any credential.
* No key is ever part of either. Keys come from the host's secret store.

One run of the workflow is:

    python -m b311.ops.hosted check-setup    # are the keys and the storage configured?
    python -m b311.ops.hosted load           # newest stored state: download, decrypt, unpack
    python -m b311.ops.hosted run            # the command, from INPUT_* environment variables
    python -m b311.ops.hosted save-output    # what the command printed, to the private release
    python -m b311.ops.hosted save           # prune, pack, encrypt, store under a new name, verify
    python -m b311.ops.hosted publish        # archives first, then the two pointers, to the public release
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
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import pandas as pd

from b311.github_releases import NoSuchFile, ReleaseStore, StorageError
from b311.ops.publish import FALLBACK, MAX_ARCHIVE_BYTES, private_files_in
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
LOADED_STATE = "loaded-state.txt"                   # which stored state this run started from, written by load and read by save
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
            if path.name in KEY_FILES or path.name.startswith(".env") or path.suffix.lower() in KEY_SUFFIXES:
                continue                                   # no key ever travels in the state, encrypted or not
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
    return run_quietly(argv, Path(env.get("B311_JOB_OUTPUT") or JOB_OUTPUT), cli.main)


def run_quietly(argv: List[str], output_file: Path, main) -> int:
    """Run one command and keep what it prints out of the public log.

    A hosted runner's log is public when the repository is. What the jobs
    print is monitoring data: scores, alerts, counts. It is written to a
    file, which ``save-output`` stores privately, and the log gets one
    line: the command and how it ended. A crash also gets the kind of
    error, without its text.
    """
    import contextlib
    import traceback
    buffer = io.StringIO()
    code, crashed = 1, None
    try:
        with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
            try:
                code = int(main(argv) or 0)
            except SystemExit as stop:
                code = stop.code if isinstance(stop.code, int) else (0 if stop.code is None else 1)
                if not isinstance(stop.code, int) and stop.code is not None:
                    print(str(stop.code))
            except BaseException as error:  # noqa: BLE001 - the crash is recorded, then reported by exit status
                crashed = type(error).__name__
                traceback.print_exc()
    finally:
        try:
            target = Path(output_file)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(f"$ python -m b311.ops {argv[0]}\n{buffer.getvalue()}\nexit status {code}\n", encoding="utf-8")
        except OSError:
            pass
    meaning = {0: "finished", 2: "finished, and a critical alert is open", 3: "did not run: the jobs are paused"}.get(code, "failed")
    print(f"python -m b311.ops {argv[0]}: {meaning} (exit status {code})" + (f", {crashed}" if crashed else "")
          + f". Its {len(buffer.getvalue().splitlines())} lines of output are kept out of this log and stored privately.", flush=True)
    return code


# ---------------------------------------------------------------------------
# Storage: where the state, the summary and the bundle are kept between runs
# ---------------------------------------------------------------------------
def state_store(env: Mapping[str, str], **overrides) -> ReleaseStore:
    """The release of the private repository that holds the jobs' state."""
    repository, token = (env.get("B311_STATE_REPO") or "").strip(), (env.get("B311_STATE_TOKEN") or "").strip()
    if not repository or not token:
        raise SystemExit("The private storage is not configured: set the variable B311_STATE_REPO (owner/name) and the secret B311_STATE_TOKEN.")
    return ReleaseStore(repository, (env.get("B311_STATE_RELEASE") or STATE_RELEASE).strip(), token,
                        draft=(env.get("B311_STATE_DRAFT") or "") == "1", user_agent="b311-jobs", **overrides)


def public_store(env: Mapping[str, str], **overrides) -> ReleaseStore:
    """The release of the public repository that the web service reads the bundle from.

    A staging copy publishes somewhere that is not public instead: it names
    another repository and token with B311_PUBLIC_REPO and B311_PUBLIC_TOKEN.
    """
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
    return sorted(name for name in store.names() if STATE_NAME.match(name))


def _stamp(now_utc: Optional[pd.Timestamp] = None) -> pd.Timestamp:
    now = pd.Timestamp(now_utc) if now_utc is not None else pd.Timestamp.now(tz="UTC")
    return (now.tz_convert("UTC").tz_localize(None) if now.tzinfo is not None else now).floor("s")


def load_state(env: Mapping[str, str], work: Path = Path("incoming"), store: Optional[ReleaseStore] = None, sleep=time.sleep) -> Dict[str, Any]:
    """Bring the newest stored state onto this empty machine."""
    command = (env.get("INPUT_COMMAND") or "daily").strip()
    ops_dir, snapshots_dir = Path(env.get("B311_OPS_STORE") or DEFAULT_OPS), Path(env.get("B311_SNAPSHOT_STORE") or DEFAULT_STORE)
    store = store or state_store(env)
    states = stored_states(store)                    # raises if the repository cannot be read: never mistaken for "no state"
    waited = 0
    while not states and command != "start" and waited < 24:
        # GitHub's listing can be a few seconds behind an upload. Before telling a command that nothing is stored, look again.
        sleep(4); waited += 4
        states = stored_states(store)
    record = Path(env.get("B311_LOADED_STATE") or LOADED_STATE)
    if not states:
        if command != "start":
            raise SystemExit("There is no stored state, so there is nothing for this command to work on. The first command to run is start.")
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text("", encoding="utf-8")
        return {"state": None, "note": "no stored state: this is a first start"}
    newest, work = states[-1], Path(work)
    encrypted, plain = work / newest, work / "state.tar.gz"
    size = store.download(newest, encrypted, MAX_STATE_BYTES)
    try:
        decrypt(encrypted, plain, env.get("B311_STORE_KEY", ""))
        unpacked = unpack_state(plain, ops_dir, snapshots_dir)
    finally:
        plain.unlink(missing_ok=True)
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(newest, encoding="utf-8")
    return {"state": newest, "bytes": size, "files": unpacked["files"], "states_on_the_release": len(states)}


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
    work.mkdir(parents=True, exist_ok=True)
    before = stored_states(store)
    record = Path(env.get("B311_LOADED_STATE") or LOADED_STATE)
    if record.is_file():
        loaded = record.read_text(encoding="utf-8").strip()
        if before and before[-1] != loaded:
            raise StorageError("a newer state was stored after this run loaded its own, so this run's state was not saved on top of it. "
                               "Nothing is lost. Run the command again: it will start from the newer state.")
    stamp = _stamp(now_utc)
    if before:                                        # a new state always sorts after every stored one, whatever the clocks say
        stamp = max(stamp, pd.Timestamp(STATE_NAME.match(before[-1]).group(1)) + pd.Timedelta(seconds=1))
    run_id = re.sub(r"[^A-Za-z0-9]", "", env.get("GITHUB_RUN_ID") or "") or "local"
    attempt = re.sub(r"[^0-9]", "", env.get("GITHUB_RUN_ATTEMPT") or "") or "1"
    name = f"state-{stamp:%Y%m%dT%H%M%S}Z-r{run_id}-{attempt}.tar.gz.gpg"
    pruned = prune(ops_dir, snapshots_dir)
    plain, encrypted = work / "state.tar.gz", work / name
    packed = pack_state(plain, ops_dir, snapshots_dir)
    try:
        encrypt(plain, encrypted, env.get("B311_STORE_KEY", ""))
    finally:
        plain.unlink(missing_ok=True)
    stored = store.upload(name, encrypted, title="Service state", notes="Private files of the scheduled jobs. state-*.tar.gz.gpg is encrypted.")
    after = stored_states(store)
    if not after or after[-1] != name:
        raise StorageError("the state was uploaded but is not listed as the newest complete one")
    removed = []
    for old in after[:-KEEP_STATES]:
        store.delete(old); removed.append(old)
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(name, encoding="utf-8")            # a later save in the same run builds on this one
    summary = ops_dir / MONITORING_FILE
    if summary.is_file():
        store.upload("monitoring.json", summary.read_bytes(), replace=True)
    return {"state": name, "bytes": stored["size"], "files": packed["files"], "older_states_removed": len(removed), "states_on_the_release": len(after) - len(removed),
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
        store.upload(name, path.read_bytes()[-MAX_OUTPUT_BYTES:], replace=True, title="Service state", notes="Private files of the scheduled jobs.")
        outputs = sorted(n for n in store.names() if OUTPUT_NAME.match(n))
        for old in outputs[:-KEEP_OUTPUTS]:
            store.delete(old)
    except (StorageError, SystemExit) as problem:
        return {"output": None, "warning": f"the command's output could not be stored privately ({type(problem).__name__})"}
    return {"output": name}


def publish_bundle(env: Mapping[str, str], store: Optional[ReleaseStore] = None) -> Dict[str, Any]:
    """Attach the signed bundles to the public release, so that a service starting at any moment finds one it can load.

    Only three kinds of file ever go there: ``bundle-*.tar.gz``,
    ``ACTIVE.json`` and ``FALLBACK.json``. The release itself is never
    created from here. Putting the model in public is the owner's
    decision, made once by creating that release by hand.

    A file on a release cannot be overwritten. It is removed and written
    again, and the run can stop in between: GitHub may not answer, or the
    runner may be taken away. So the order is chosen such that, whenever
    it stops, one of the two pointers still names an archive that is
    there with the contents the pointer states:

    0. Everything that is needed from the release is read first. If a file
       is listed there and cannot be read, the run stops with nothing
       changed.
    1. Every archive a pointer is going to name is put in place. An
       archive's name carries its hash, so this adds files and removes
       none.
    2. If the current pointer on the release is whole, the fallback is
       replaced first, while the current one answers for it, and then the
       current one, while the new fallback answers for it. If the current
       pointer is missing or names contents that are not stored, it is
       written first, because nothing is lost by that.
    3. Both pointers are read back.
    4. Only then are old archives thinned, and never one a pointer names.

    The folder comes from ``b311.ops.cli.do_publish``, which decides what
    the fallback is. A folder without ``FALLBACK.json`` leaves the stored
    fallback as it is.
    """
    folder = Path(env.get("B311_PUBLISH_DIR") or "published")
    if not (folder / POINTER).is_file():
        return {"published": None, "note": "this command published nothing"}
    wanted: Dict[str, Dict[str, Any]] = {}
    as_written: Dict[str, bytes] = {}
    for name in (POINTER, FALLBACK):
        if not (folder / name).is_file():
            continue
        as_written[name] = (folder / name).read_bytes()
        wanted[name] = json.loads(as_written[name].decode("utf-8"))
        archive = str(wanted[name].get("archive") or "")
        if not PUBLIC_ARCHIVE.match(archive) or not (folder / archive).is_file():
            raise SystemExit("the pointer names an archive that is not in the publish folder")
    store = store or public_store(env)
    if store.find() is None:
        raise SystemExit(f"The public release {store.release!r} does not exist. Putting the model in public is the owner's decision: "
                         "create that release once by hand (docs/product/deployment.md). Nothing was published.")
    made: Dict[str, str] = {}
    for pointer in wanted.values():
        archive = pointer["archive"]
        made.setdefault(archive, hashlib.sha256((folder / archive).read_bytes()).hexdigest())
        if made[archive] != pointer.get("archive_sha256"):
            raise SystemExit("the archive in the publish folder is not the one its pointer names. Nothing was published.")
    try:
        private_only = sorted({name for archive in made for name in private_files_in(folder / archive)})
    except (tarfile.TarError, OSError, EOFError):
        raise SystemExit("the archive in the publish folder cannot be opened, so what it holds is not known. Nothing was published.") from None
    if private_only and not store.is_private():
        raise SystemExit(f"The bundle holds {', '.join(private_only)}, which may be stored on a private repository only, and {store.repository} is not one "
                         "(or GitHub did not say). Nothing was published.")
    files = {f["name"] for f in store.files()}
    held: Dict[str, Optional[str]] = {}

    def read_stored(name: str, limit: int) -> Optional[bytes]:
        """What is stored under this name, or None if nothing is.

        A file that GitHub lists and does not hand over stops the run. It may be
        perfectly good, and a run that took it for a wrong one would remove
        it. If the upload that follows fails as well, the last working
        version is gone. Stopping costs one refresh.
        """
        if name not in files:
            return None
        try:
            return store.read(name, limit)
        except NoSuchFile:
            return None                                       # removed since it was listed
        except StorageError as unreadable:
            raise StorageError(f"{name} is on the release and could not be read, so nothing was changed there: {unreadable}") from None

    def on_the_release(archive: str) -> Optional[str]:
        """The hash of the contents stored under this name, or None if there is no such file. A stored file of the same name
        is the same file only if its contents are: name and size are not enough (staging, 24 December 2026)."""
        if archive not in held:
            contents = read_stored(archive, MAX_ARCHIVE_BYTES)
            held[archive] = None if contents is None else hashlib.sha256(contents).hexdigest()
        return held[archive]

    def stored(name: str) -> Optional[Dict[str, Any]]:
        contents = read_stored(name, 64 * 1024)
        try:
            pointer = json.loads((contents or b"").decode("utf-8"))
        except ValueError:
            return None                                       # there is none, or it was read and is no pointer
        return pointer if isinstance(pointer, dict) else None

    def whole(pointer: Optional[Dict[str, Any]]) -> bool:
        """Does the release hold the archive this pointer names, with the contents the pointer states?"""
        if not pointer or not isinstance(pointer.get("archive"), str) or not pointer.get("archive_sha256"):
            return False
        return on_the_release(pointer["archive"]) == pointer["archive_sha256"]

    before = {name: stored(name) for name in (POINTER, FALLBACK)}
    to_upload = [archive for archive, digest in made.items() if on_the_release(archive) != digest]
    whole(before[POINTER])                                # reads the archive in service too, while nothing has been written yet
    uploaded = []
    for archive in to_upload:
        store.upload(archive, folder / archive, replace=True)
        held[archive] = made[archive]; files.add(archive); uploaded.append(archive)
    replaced = []
    for name in ([FALLBACK, POINTER] if whole(before[POINTER]) else [POINTER, FALLBACK]):
        if name in wanted and before[name] != wanted[name]:
            store.upload(name, as_written[name], replace=True)
            files.add(name); replaced.append(name)
    result: Dict[str, Any] = {"published": wanted[POINTER].get("bundle_id"), "changed": bool(uploaded or replaced)}
    if FALLBACK in wanted:
        result["fallback"] = wanted[FALLBACK].get("bundle_id")
    if not result["changed"]:
        return result
    for name in replaced:
        if stored(name) != wanted[name]:
            raise StorageError(f"{name} was written to the release and does not read back as it was written")
    keep = {pointer["archive"] for pointer in wanted.values()}
    if FALLBACK not in wanted and before[FALLBACK] and isinstance(before[FALLBACK].get("archive"), str):
        keep.add(before[FALLBACK]["archive"])               # a fallback this run did not write still needs its archive
    old = sorted((f for f in store.files() if PUBLIC_ARCHIVE.match(f["name"]) and f["name"] not in keep), key=lambda f: (f["created_at"], f["name"]))
    removed = []
    for extra in old[:max(0, len(old) - (KEEP_PUBLIC_BUNDLES - len(keep)))]:
        store.delete(extra["name"]); removed.append(extra["name"])
    result.update(archive_uploaded=wanted[POINTER]["archive"] in uploaded, older_archives_removed=len(removed))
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
    run_id = re.sub(r"[^A-Za-z0-9]", "", env.get("GITHUB_RUN_ID") or "") or "local"
    name, content = f"probe-{run_id}-{os.getpid()}.txt", os.urandom(16).hex().encode("ascii")
    store.upload(name, content, replace=True, title="Service state", notes="Private files of the scheduled jobs. state-*.tar.gz.gpg is encrypted.")
    try:
        back = store.read(name, 1024)
    finally:
        store.delete(name)
    if back != content:
        raise StorageError("the private storage gave back something other than what was written to it")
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
