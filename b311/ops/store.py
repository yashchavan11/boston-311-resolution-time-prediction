"""Durable state of the monitoring loop: one folder of plain files.

Everything the scheduled jobs need to remember between runs lives under
one root, so that the whole state can be copied to and from any storage
that can hold files. Nothing here depends on the machine that ran the
previous job.

``registry/``      one row per case ever seen, and which snapshots were applied
``predictions/``   forecasts for real cases. Files are written once and never changed
``bundles/``       every bundle the service has run from, and ``ACTIVE.json``
``candidates/``    trained challengers and their comparison reports
``monitoring/``    the latest operator summary and its history
``alerts/``        open and resolved alerts
``runs/``          one record per job run: what it did, how long it took, how it ended
``locks/``         one file per running job
``PAUSE``          if this file exists, scheduled jobs do nothing and say so

Rules
-----
* A file is written to a temporary name and renamed, so a reader never
  sees half a file and a crash never leaves one behind.
* ``write_once`` refuses to replace an existing file. Predictions are
  stored that way.
* A job takes a lock before it changes anything. A lock older than its
  time limit belongs to a job that died and may be taken over.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


class StoreError(RuntimeError):
    pass


class Paused(StoreError):
    """The pause switch is on."""


class Locked(StoreError):
    """Another run of the same job holds the lock."""


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class OpsStore:
    def __init__(self, root: Path, clock=utc_now):
        self.root = Path(root)
        self.clock = clock
        for name in ("registry", "predictions", "bundles", "candidates", "monitoring", "alerts", "runs", "locks", "reports"):
            (self.root / name).mkdir(parents=True, exist_ok=True)

    # -- files ------------------------------------------------------------------
    def path(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)

    def write_bytes_atomic(self, relative: str, data: bytes) -> Path:
        target = self.path(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, target)
        return target

    def write_json(self, relative: str, payload: Any) -> Path:
        return self.write_bytes_atomic(relative, json.dumps(payload, indent=1, sort_keys=True, default=str).encode("utf-8"))

    def read_json(self, relative: str, default: Any = None) -> Any:
        target = self.path(relative)
        if not target.exists():
            return default
        return json.loads(target.read_text(encoding="utf-8"))

    def write_once(self, relative: str, data: bytes) -> Path:
        """Write a file that must never change. Writing the same bytes again is fine; different bytes are refused."""
        target = self.path(relative)
        if target.exists():
            if sha256_file(target) == sha256_bytes(data):
                return target
            raise StoreError(f"{relative} already exists with different content and may not be replaced")
        return self.write_bytes_atomic(relative, data)

    def append_line(self, relative: str, record: Dict[str, Any]) -> None:
        target = self.path(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")

    def read_lines(self, relative: str) -> List[Dict[str, Any]]:
        target = self.path(relative)
        if not target.exists():
            return []
        return [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]

    # -- pause switch ---------------------------------------------------------------
    def paused(self) -> bool:
        return self.path("PAUSE").exists()

    def pause(self, reason: str) -> None:
        self.write_json("PAUSE", {"paused_at_utc": iso(self.clock()), "reason": reason})

    def resume(self) -> None:
        self.path("PAUSE").unlink(missing_ok=True)

    # -- locks ------------------------------------------------------------------------
    @contextmanager
    def lock(self, name: str, limit_seconds: float = 3600.0) -> Iterator[None]:
        target = self.path("locks", f"{name}.lock")
        token = uuid.uuid4().hex
        record = json.dumps({"token": token, "taken_at_unix": time.time(), "pid": os.getpid()}).encode("utf-8")
        try:
            handle = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                held = json.loads(target.read_text(encoding="utf-8"))
                age = time.time() - float(held.get("taken_at_unix", 0))
            except (OSError, ValueError):
                age = float("inf")
            if age < limit_seconds:
                raise Locked(f"job '{name}' is already running (lock taken {age:.0f}s ago)")
            target.unlink(missing_ok=True)            # the earlier run died without releasing it
            handle = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        try:
            os.write(handle, record)
        finally:
            os.close(handle)
        try:
            yield
        finally:
            try:
                if json.loads(target.read_text(encoding="utf-8")).get("token") == token:
                    target.unlink(missing_ok=True)
            except (OSError, ValueError):
                pass

    # -- run log ------------------------------------------------------------------------
    @contextmanager
    def run(self, job: str, trigger: str = "manual", respect_pause: bool = True, lock_seconds: float = 3600.0) -> Iterator[Dict[str, Any]]:
        """Record one run of a job. The record is written at the start, and again when the run ends or fails.

        ``trigger`` says how the run was started: "schedule", "manual" or
        "simulation". It is kept so that a simulated or hand-started run is
        never mistaken for a scheduled one.
        """
        started = self.clock()
        run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
        record: Dict[str, Any] = {"job": job, "run_id": run_id, "trigger": trigger, "started_at_utc": iso(started), "sequence": time.time_ns(),
                                  "status": "running", "steps": []}
        relative = f"runs/{job}/{run_id}.json"
        if respect_pause and self.paused():
            record["status"] = "paused"; record["finished_at_utc"] = iso(self.clock())
            record["note"] = self.read_json("PAUSE", {}).get("reason", "")
            self.write_json(relative, record)
            raise Paused(f"job '{job}' did not run: the pause switch is on")
        try:
            with self.lock(job, lock_seconds):
                self.write_json(relative, record)
                clock_start = time.time()
                try:
                    yield record
                except Exception as exc:
                    record["status"] = "failed"; record["error"] = f"{type(exc).__name__}: {exc}"
                    raise
                else:
                    if record["status"] == "running":
                        record["status"] = "succeeded"
                finally:
                    record["finished_at_utc"] = iso(self.clock()); record["seconds"] = round(time.time() - clock_start, 2)
                    self.write_json(relative, record)
        except Locked as exc:
            record["status"] = "skipped_locked"; record["finished_at_utc"] = iso(self.clock()); record["note"] = str(exc)
            self.write_json(relative, record)
            raise

    def runs(self, job: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        folders = [self.path("runs", job)] if job else [p for p in self.path("runs").iterdir() if p.is_dir()]
        records = []
        for folder in folders:
            if folder.exists():
                records += [json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*.json")]
        return sorted(records, key=lambda r: (r["started_at_utc"], r.get("sequence", 0)), reverse=True)[:limit]
