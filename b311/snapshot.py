"""Take immutable, verifiable snapshots of permitted City 311 data.

Why this exists
---------------
The City rewrites its files in place. The live files change every day, and
older years are occasionally re-issued (every year from 2011 on was
re-published in September 2026). A model can only be reproduced, and a
later change to an old record can only be noticed, if we keep the exact
bytes we trained on. So every refresh produces a *snapshot*:

``<root>/blobs/<sha256>.csv``
    For new-system downloads, the approved 22-column CSV. Only its bytes
    are retained. The historical legacy path is separate. Identical
    retained bytes share one file named by their SHA-256 hash.
``<root>/runs/<snapshot_id>/manifest.json``
    Selected provenance including retrieval, sizes, row counts, retained
    header and hash. The source digest and projection version distinguish
    incoming new-system data from the approved bytes.
``<root>/LATEST``
    The id of the newest snapshot that passed every check.

Safety rules
------------
* Files are downloaded to a staging area and validated *before* anything
  is published. A truncated download, a changed header or a file that has
  lost rows fails the whole run.
* ``LATEST`` is only moved after the full manifest is written, using an
  atomic rename. A failed run therefore leaves the previous valid snapshot
  in place, and nothing downstream can read a half-finished one.
* A lock file stops two refreshes from running at the same time.

Snapshots live outside Git (``data/snapshots/`` is ignored).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

import requests

from b311 import __version__
from b311.catalog import (
    USER_AGENT,
    Resource,
    city_get,
    data_resources,
    fetch_catalog,
    parse_catalog,
    require_official,
    unknown_resources,
)
from b311.raw_schema import MIN_ROWS, NEW_SYSTEM_ARCHIVE_COLUMNS, compare_header, normalise_header

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STORE = PROJECT_ROOT / "data" / "snapshots"

MANIFEST_VERSION = 1
CHUNK_BYTES = 1 << 20  # 1 MiB
MAX_ATTEMPTS = 4
LOCK_STALE_SECONDS = 6 * 3600

# A live file should only gain rows. A historical year should not change
# much at all. A drop larger than this fraction fails the refresh unless the
# operator explicitly allows it (for example after a known City correction).
MAX_ROW_DROP_FRACTION = 0.02

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


class SnapshotError(RuntimeError):
    """A refresh failed validation. The previous snapshot is still valid."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso_utc(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_text(path: Path, text: str) -> None:
    """Write a small file so readers see either the old or the new content."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def content_hash(entries: Iterable[Dict[str, Any]]) -> str:
    """One hash for a whole snapshot, independent of when it was taken.

    Two snapshots holding byte-identical files get the same value, which is
    how we check that re-reading a snapshot yields the same records.
    """
    pairs = sorted((e["resource_id"], e["sha256"]) for e in entries)
    digest = hashlib.sha256()
    for resource_id, sha in pairs:
        digest.update(f"{resource_id}:{sha}\n".encode("ascii"))
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# The on-disk store
# ---------------------------------------------------------------------------

class SnapshotStore:
    """Folder layout and read access for snapshots."""

    def __init__(self, root: Path = DEFAULT_STORE):
        self.root = Path(root)
        self.blobs = self.root / "blobs"
        self.runs = self.root / "runs"
        self.staging = self.root / "staging"
        self.latest_file = self.root / "LATEST"
        self.lock_file = self.root / ".lock"

    def ensure(self) -> None:
        for folder in (self.blobs, self.runs, self.staging):
            folder.mkdir(parents=True, exist_ok=True)

    def blob_path(self, sha256: str) -> Path:
        return self.blobs / f"{sha256}.csv"

    def latest_id(self) -> Optional[str]:
        if not self.latest_file.exists():
            return None
        value = self.latest_file.read_text(encoding="utf-8").strip()
        return value or None

    def load_manifest(self, snapshot_id: Optional[str] = None) -> Dict[str, Any]:
        """Load a manifest. Refuses anything that did not complete."""
        snapshot_id = snapshot_id or self.latest_id()
        if snapshot_id is None:
            raise SnapshotError(f"No completed snapshot in {self.root}")
        path = self.runs / snapshot_id / "manifest.json"
        if not path.exists():
            raise SnapshotError(f"Snapshot {snapshot_id} has no manifest")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("status") != "complete":
            raise SnapshotError(
                f"Snapshot {snapshot_id} is '{manifest.get('status')}', not complete. "
                "Training and scoring must not read it."
            )
        return manifest

    def list_complete(self) -> List[str]:
        ids = []
        if not self.runs.exists():
            return ids
        for folder in sorted(self.runs.iterdir()):
            manifest = folder / "manifest.json"
            if not manifest.exists():
                continue
            try:
                if json.loads(manifest.read_text(encoding="utf-8")).get("status") == "complete":
                    ids.append(folder.name)
            except json.JSONDecodeError:
                continue
        return ids

    def resource_path(self, manifest: Dict[str, Any], source_key: str) -> Path:
        for entry in manifest["resources"]:
            if entry["source_key"] == source_key:
                return self.blob_path(entry["sha256"])
        raise KeyError(f"{source_key} is not in snapshot {manifest['snapshot_id']}")

    # -- locking ------------------------------------------------------------
    def acquire_lock(self) -> None:
        self.ensure()
        if self.lock_file.exists():
            age = time.time() - self.lock_file.stat().st_mtime
            if age < LOCK_STALE_SECONDS:
                raise SnapshotError(
                    f"Another refresh holds {self.lock_file} (age {age:.0f}s). "
                    "If no refresh is running, delete the lock file."
                )
            self.lock_file.unlink()
        fd = os.open(self.lock_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(f"pid={os.getpid()} started={iso_utc(utc_now())}\n")

    def release_lock(self) -> None:
        try:
            self.lock_file.unlink()
        except FileNotFoundError:
            pass


# ---------------------------------------------------------------------------
# Download and validation
# ---------------------------------------------------------------------------

@dataclass
class Download:
    path: Path
    sha256: str
    size_bytes: int
    attempts: int
    http_status: int
    final_url_host: str
    projection: Optional[Dict[str, Any]] = None


def download_resource(
    resource: Resource,
    dest: Path,
    session: requests.Session,
    sleep: Callable[[float], None] = time.sleep,
    timeout: float = 120.0,
    *,
    daily_utc: bool = False,
) -> Download:
    """Stream one file to ``dest`` and hash it, retrying transient failures."""
    last_error: Optional[BaseException] = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        digest = hashlib.sha256()
        size = 0
        try:
            with city_get(
                session,
                resource.url,
                resource_id=resource.resource_id,
                stream=True,
                timeout=timeout,
                headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"},
            ) as resp:
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
                resp.raise_for_status()
                projection = None
                with open(dest, "wb") as handle:
                    chunks = resp.iter_content(chunk_size=CHUNK_BYTES)
                    if resource.family == "new_system":
                        from b311.adapters.projected_snapshot import ProjectionError, project_new_system
                        try:
                            projection = project_new_system(chunks, handle, daily_utc=daily_utc)
                        except ProjectionError:
                            raise SnapshotError("new_system: source layout, timestamps or vocabulary require review") from None
                        size = projection["source_size_bytes"]
                    else:
                        for chunk in chunks:
                            if chunk:
                                handle.write(chunk)
                                digest.update(chunk)
                                size += len(chunk)
                declared = resp.headers.get("Content-Length")
                encoded = resp.headers.get("Content-Encoding", "identity").lower()
                if declared and encoded in ("identity", "") and int(declared) != size:
                    raise SnapshotError(
                        f"{resource.source_key}: received {size} bytes but the server "
                        f"declared {declared} (truncated transfer)"
                    )
                if size == 0:
                    raise SnapshotError(f"{resource.source_key}: empty response")
                host = requests.utils.urlparse(resp.url).hostname
                if projection is not None:
                    return Download(dest, projection["sha256"], projection["size_bytes"], attempt, resp.status_code, host, projection)
                return Download(dest, digest.hexdigest(), size, attempt, resp.status_code, host)
        except (requests.RequestException, SnapshotError, OSError, ValueError) as exc:
            last_error = exc
            dest.unlink(missing_ok=True)
            status = getattr(getattr(exc, "response", None), "status_code", None)
            permanent = status is not None and 400 <= status < 500 and status != 429
            if permanent or attempt == MAX_ATTEMPTS:
                break
            sleep(2.0 ** attempt)
    raise SnapshotError(f"{resource.source_key}: download failed after {attempt} attempts ({type(last_error).__name__})") from None


def read_catalog(session: requests.Session, sleep: Callable[[float], None] = time.sleep) -> Dict[str, Any]:
    """The City's list of files, as it sends it, retrying transient failures like a download does.

    Whatever keeps it from being read ends as a ``SnapshotError``. The
    daily job then records a rejected refresh, says why on the operator
    page and leaves everything as it was. Before, one unanswered request
    crashed the job, which records nothing.
    """
    last_error: Optional[BaseException] = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            payload = fetch_catalog(session)
            parse_catalog(payload)                        # a page of the City's site, or a refusal, is not a catalog
            return payload
        except (requests.RequestException, ValueError, RuntimeError, KeyError, TypeError, AttributeError) as exc:
            last_error = exc
            status = getattr(getattr(exc, "response", None), "status_code", None)
            permanent = status is not None and 400 <= status < 500 and status != 429
            if permanent or attempt == MAX_ATTEMPTS:
                break
            sleep(2.0 ** attempt)
    raise SnapshotError(f"the City's catalog could not be read ({type(last_error).__name__}), asked {attempt} times")


def inspect_csv(path: Path) -> Dict[str, Any]:
    """Read the header and count data rows, handling quoted line breaks."""
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            raise SnapshotError(f"{path.name}: file has no header row")
        width = len(header)
        rows = 0
        ragged = 0
        for row in reader:
            rows += 1
            if len(row) != width:
                ragged += 1
    return {"header": header, "row_count": rows, "ragged_rows": ragged}


def validate_resource(
    resource: Resource,
    info: Dict[str, Any],
    previous: Optional[Dict[str, Any]],
    allow_shrink: bool,
) -> List[str]:
    """Raise on anything that would corrupt downstream data. Return warnings."""
    warnings: List[str] = []
    key = resource.source_key
    if resource.family == "new_system":
        if tuple(info["header"]) != tuple(NEW_SYSTEM_ARCHIVE_COLUMNS) or len(set(info["header"])) != 22:
            raise SnapshotError("new_system: only the reviewed 22-column projection may be retained")
        if info.get("schema", {}).get("needs_review") is not False:
            raise SnapshotError("new_system: changed source columns require review before refresh")
        diff = {"missing": [], "unexpected": []}
    else:
        diff = compare_header(resource.family, info["header"])
    if diff["missing"]:
        raise SnapshotError(f"{key}: schema change, missing columns {diff['missing']}")
    if diff["unexpected"]:
        warnings.append(f"{key}: new columns {diff['unexpected']}")
    if info["ragged_rows"]:
        raise SnapshotError(f"{key}: records have the wrong number of fields")
    if info["row_count"] < MIN_ROWS[resource.family]:
        raise SnapshotError(
            f"{key}: file below the minimum of "
            f"{MIN_ROWS[resource.family]} (incomplete export?)"
        )
    if previous is not None:
        before = int(previous["row_count"])
        after = int(info["row_count"])
        if before > 0 and after < before * (1.0 - MAX_ROW_DROP_FRACTION):
            message = f"{key}: row count fell past the review limit. The source may be incomplete."
            if not allow_shrink:
                raise SnapshotError(message + " Re-run with --allow-shrink to accept it.")
            warnings.append(message + " Accepted by --allow-shrink.")
        elif after < before:
            warnings.append(f"{key}: row count fell slightly")
    return warnings


# ---------------------------------------------------------------------------
# The refresh itself
# ---------------------------------------------------------------------------

def take_snapshot(
    store: SnapshotStore,
    only: Optional[List[str]] = None,
    allow_shrink: bool = False,
    session: Optional[requests.Session] = None,
    catalog_payload: Optional[Dict[str, Any]] = None,
    now: Optional[datetime] = None,
    log: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
    *,
    verified_daily: bool = False,
) -> Dict[str, Any]:
    """Fetch, validate and publish a snapshot. Returns its manifest.

    ``only`` restricts the run to some source keys (for example
    ``["legacy_2026", "new_system"]`` for the daily refresh). Resources that
    are not fetched are carried over from the previous snapshot, so every
    manifest describes the complete set of files a reader needs.
    """
    if verified_daily and (only != ["new_system"] or allow_shrink or catalog_payload is not None or now is not None):
        raise SnapshotError("A daily observation requires the live catalog, clock and approved projection")
    store.ensure()
    store.acquire_lock()
    started = now or utc_now()
    snapshot_id = started.strftime("%Y%m%dT%H%M%SZ")
    stage_dir = store.staging / snapshot_id
    sess = session or requests.Session()
    created = False
    try:
        if os.path.lexists(stage_dir):
            raise SnapshotError("Snapshot staging location is already occupied")
        stage_dir.mkdir(parents=True, exist_ok=False)
        created = True

        payload = catalog_payload if catalog_payload is not None else read_catalog(sess, sleep)
        catalog = parse_catalog(payload)
        # The manifest below carries reviewed provenance. Do not retain a copy
        # of the whole catalog or free-form metadata for unrelated resources.

        previous_manifest: Optional[Dict[str, Any]] = None
        previous_by_key: Dict[str, Dict[str, Any]] = {}
        if store.latest_id() is not None:
            previous_manifest = store.load_manifest()
            previous_by_key = {e["source_key"]: e for e in previous_manifest["resources"]}

        if verified_daily:
            from b311.ops import source_evidence
            def current_resource(source):
                try:
                    current = source_evidence.continuity(source, previous_manifest)
                    require_official(current.url)
                    return (current.resource_id, source_evidence.utc(current.catalog_last_modified, catalog=True),
                            current.catalog_size_bytes, current.catalog_hash)
                except (TypeError, ValueError, KeyError, AttributeError, OverflowError):
                    raise SnapshotError("The current City resource could not be verified") from None
            original = current_resource(catalog)

        resources = data_resources(catalog)
        if verified_daily:
            # The writer consumes one live file. A newly advertised legacy
            # year cannot widen the job or force another historical fetch.
            resources = [r for r in resources if r.family == "new_system"]
        if not resources:
            raise SnapshotError("The catalog lists no readable 311 data files")
        available = {r.source_key for r in resources}
        if only:
            unknown = sorted(set(only) - available)
            if unknown:
                raise SnapshotError(f"Not in the catalog: {unknown}. Available: {sorted(available)}")

        warnings: List[str] = []
        for stray in unknown_resources(catalog):
            warnings.append(
                f"Unrecognised CSV in the catalog: '{stray.name}' ({stray.resource_id}). "
                "It was not ingested. Check whether the City released a new file."
            )

        entries: List[Dict[str, Any]] = []
        if verified_daily:
            for old in previous_manifest["resources"]:
                if old.get("family") == "legacy":
                    entries.append({**old, "carried_over_from": old.get("carried_over_from") or previous_manifest["snapshot_id"]})
        for resource in resources:
            key = resource.source_key
            previous = previous_by_key.get(key)
            if only and key not in only:
                if previous is None:
                    raise SnapshotError(
                        f"{key} was not requested and no earlier snapshot holds it. "
                        "Run a full refresh first."
                    )
                if resource.family == "new_system":
                    from b311.adapters.projected_snapshot import PROJECTION_VERSION
                    if (tuple(previous.get("columns", ())) != tuple(NEW_SYSTEM_ARCHIVE_COLUMNS)
                            or tuple(previous.get("header", ())) != tuple(NEW_SYSTEM_ARCHIVE_COLUMNS)
                            or previous.get("projection_version") != PROJECTION_VERSION
                            or previous.get("schema", {}).get("needs_review") is not False
                            or not previous.get("source_sha256")):
                        raise SnapshotError("Cannot carry forward an unverified or unprojected new-system file")
                carried = dict(previous)
                carried["carried_over_from"] = previous.get("carried_over_from") or previous_manifest["snapshot_id"]
                carried["catalog_last_modified_now"] = resource.catalog_last_modified
                if resource.catalog_last_modified != previous.get("catalog_last_modified"):
                    warnings.append(
                        f"{key}: the catalog says it changed "
                        f"({previous.get('catalog_last_modified')} -> {resource.catalog_last_modified}) "
                        "but it was not re-fetched in this run."
                    )
                entries.append(carried)
                continue

            log(f"  fetching {key} ...")
            part = stage_dir / f"{key}.part"
            t0 = time.time()
            transfer = utc_now() if now is None else now
            if verified_daily and original[1] > transfer.replace(microsecond=0):
                raise SnapshotError("The City's publication is dated after the transfer started")
            options = {}
            if verified_daily:
                from b311.clock import DAILY_UTC
                contract = source_evidence.clock_contract(catalog["dataset_id"], resource.resource_id,
                                                          resource.catalog_last_modified)
                if contract["clock"] == DAILY_UTC:
                    options["daily_utc"] = True
            got = download_resource(resource, part, sess, sleep=sleep, **options)
            retrieved = utc_now() if now is None else now
            info = got.projection or inspect_csv(part)
            warnings.extend(validate_resource(resource, info, previous, allow_shrink))
            if verified_daily:
                if (type(info.get("projection_version")) is not int
                        or info["projection_version"] != contract["projection_version"]):
                    raise SnapshotError("The file was projected under the wrong time convention")
                if not started <= transfer <= retrieved:
                    raise SnapshotError("The acquisition clock changed during download")
                claimed = original[3]
                if isinstance(claimed, str) and len(claimed) == 64 and all(c in "0123456789abcdefABCDEF" for c in claimed):
                    if claimed.lower() != info["source_sha256"]:
                        raise SnapshotError("City source digest disagrees with the catalog")
                if current_resource(parse_catalog(read_catalog(sess, sleep))) != original:
                    raise SnapshotError("The City resource changed during download")

            blob = store.blob_path(got.sha256)
            if blob.exists():
                with blob.open("rb") as stored:
                    if hashlib.file_digest(stored, "sha256").hexdigest() != got.sha256:
                        raise SnapshotError("An existing snapshot file failed verification")
                part.unlink()
            else:
                os.replace(part, blob)
            unchanged = previous is not None and previous["sha256"] == got.sha256
            entries.append(
                {
                    "source_key": key,
                    "family": resource.family,
                    "year": resource.year,
                    "resource_id": resource.resource_id,
                    "name": resource.name,
                    "download_host": got.final_url_host,
                    "catalog_last_modified": resource.catalog_last_modified,
                    "retrieved_at_utc": iso_utc(retrieved),
                    **({"transfer_started_utc": iso_utc(transfer)} if verified_daily else {}),
                    "size_bytes": got.size_bytes,
                    "sha256": got.sha256,
                    **({field: info[field] for field in ("projection_version", "source_size_bytes", "source_sha256", "schema")}
                       if got.projection is not None else {}),
                    "row_count": info["row_count"],
                    "header": info["header"],
                    "columns": normalise_header(info["header"]),
                    "attempts": got.attempts,
                    "unchanged_since_previous": unchanged,
                    "previous_row_count": previous["row_count"] if previous else None,
                }
            )
            log(
                f"    {info['row_count']:>9,} rows  {got.size_bytes / 1e6:8.1f} MB  "
                f"sha256 {got.sha256[:12]}  {'unchanged' if unchanged else 'new content'}  "
                f"({time.time() - t0:.1f}s)"
            )

        manifest = {
            "manifest_version": MANIFEST_VERSION,
            "snapshot_id": snapshot_id,
            "status": "complete",
            "tool_version": __version__,
            "started_at_utc": iso_utc(started),
            "finished_at_utc": iso_utc(utc_now() if now is None else now),
            "previous_snapshot_id": previous_manifest["snapshot_id"] if previous_manifest else None,
            "dataset": {k: v for k, v in catalog.items() if k != "resources"},
            "content_hash": content_hash(entries),
            "total_rows": sum(e["row_count"] for e in entries),
            "resources": entries,
            "warnings": warnings,
        }

        run_dir = store.runs / snapshot_id
        if run_dir.exists():
            raise SnapshotError(f"Snapshot id {snapshot_id} already exists")
        (stage_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        os.replace(stage_dir, run_dir)
        _atomic_write_text(store.latest_file, snapshot_id + "\n")
        return manifest
    except Exception as exc:
        # Record the failure for the operator, leave LATEST untouched.
        failed_dir = store.runs / f"{snapshot_id}-failed"
        failed_dir.mkdir(parents=True, exist_ok=True)
        (failed_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "manifest_version": MANIFEST_VERSION,
                    "snapshot_id": snapshot_id,
                    "status": "failed",
                    "started_at_utc": iso_utc(started),
                    "failed_at_utc": iso_utc(utc_now()),
                    "error": type(exc).__name__,
                    "latest_still_points_to": store.latest_id(),
                },
                indent=1,
            ),
            encoding="utf-8",
        )
        if created:
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise
    finally:
        store.release_lock()


def import_local_files(
    store: SnapshotStore,
    files: Dict[str, Path],
    snapshot_id: str,
    note: str,
) -> Dict[str, Any]:
    """Register files already on disk as an immutable snapshot.

    Used once, to preserve the yearly files downloaded in March 2026 that
    the original research was run on. The City has since re-issued those
    years with different content, so the local copies are the only record
    of that version. The files are copied into the blob store by hash;
    ``LATEST`` is not moved, because this is a historical version and not
    the current state of the source.

    ``files`` maps a source key such as ``legacy_2019`` to a path.
    """
    store.ensure()
    run_dir = store.runs / snapshot_id
    if run_dir.exists():
        return store.load_manifest(snapshot_id)
    entries: List[Dict[str, Any]] = []
    for key in sorted(files):
        if not key.startswith("legacy_") or not key.removeprefix("legacy_").isdigit():
            raise SnapshotError("The historical importer only accepts archived legacy years")
        path = Path(files[key])
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
                digest.update(chunk)
        sha = digest.hexdigest()
        blob = store.blob_path(sha)
        if not blob.exists():
            tmp = store.staging / f"{sha}.import"
            shutil.copyfile(path, tmp)
            os.replace(tmp, blob)
        info = inspect_csv(blob)
        family, _, year = key.partition("_")
        entries.append(
            {
                "source_key": key,
                "family": "legacy" if family == "legacy" else key,
                "year": int(year) if year.isdigit() else None,
                "resource_id": f"local:{path.name}",
                "name": path.name,
                "download_host": None,
                "catalog_last_modified": None,
                "retrieved_at_utc": iso_utc(datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)),
                "size_bytes": path.stat().st_size,
                "sha256": sha,
                "row_count": info["row_count"],
                "header": info["header"],
                "columns": normalise_header(info["header"]),
                "attempts": 0,
                "unchanged_since_previous": False,
                "previous_row_count": None,
            }
        )
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "snapshot_id": snapshot_id,
        "status": "complete",
        "kind": "imported_local_copy",
        "note": note,
        "tool_version": __version__,
        "started_at_utc": iso_utc(utc_now()),
        "finished_at_utc": iso_utc(utc_now()),
        "previous_snapshot_id": None,
        "dataset": {},
        "content_hash": content_hash(entries),
        "total_rows": sum(e["row_count"] for e in entries),
        "resources": entries,
        "warnings": ["retrieved_at_utc is the file modification time of the local copy"],
    }
    run_dir.mkdir(parents=True)
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def verify_snapshot(store: SnapshotStore, snapshot_id: Optional[str] = None) -> Dict[str, Any]:
    """Re-hash every file of a snapshot and confirm it matches the manifest."""
    manifest = store.load_manifest(snapshot_id)
    problems: List[str] = []
    for entry in manifest["resources"]:
        blob = store.blob_path(entry["sha256"])
        if not blob.exists():
            problems.append(f"{entry['source_key']}: file is missing")
            continue
        digest = hashlib.sha256()
        with open(blob, "rb") as handle:
            for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
                digest.update(chunk)
        if digest.hexdigest() != entry["sha256"]:
            problems.append(f"{entry['source_key']}: content does not match its recorded hash")
    recomputed = content_hash(manifest["resources"])
    if recomputed != manifest["content_hash"]:
        problems.append("manifest content_hash does not match its resource list")
    return {"snapshot_id": manifest["snapshot_id"], "ok": not problems, "problems": problems}


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Snapshot the City of Boston 311 open data.")
    parser.add_argument("command", choices=["refresh", "verify", "list", "show"])
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE)
    parser.add_argument("--only", nargs="*", help="source keys, e.g. legacy_2026 new_system")
    parser.add_argument("--snapshot", help="snapshot id (default: LATEST)")
    parser.add_argument(
        "--allow-shrink",
        action="store_true",
        help="accept a file that lost more than 2%% of its rows",
    )
    args = parser.parse_args(argv)
    store = SnapshotStore(args.store)

    if args.command == "refresh":
        try:
            manifest = take_snapshot(store, only=args.only, allow_shrink=args.allow_shrink)
        except Exception as exc:  # noqa: BLE001 - report and exit non-zero
            print(f"Refresh failed ({type(exc).__name__}). Check source integrity, clock and schema.")
            print(f"LATEST still points to: {store.latest_id()}")
            return 1
        print(f"snapshot {manifest['snapshot_id']} complete: "
              f"{len(manifest['resources'])} files, {manifest['total_rows']:,} rows, "
              f"content {manifest['content_hash'][:12]}")
        if manifest["warnings"]:
            print("Warnings were recorded. Review the source metadata before proceeding.")
        return 0

    if args.command == "verify":
        report = verify_snapshot(store, args.snapshot)
        print(json.dumps(report, indent=1))
        return 0 if report["ok"] else 1

    if args.command == "list":
        latest = store.latest_id()
        for snapshot_id in store.list_complete():
            print(f"{snapshot_id}{'  <- LATEST' if snapshot_id == latest else ''}")
        return 0

    manifest = store.load_manifest(args.snapshot)
    slim = {k: v for k, v in manifest.items() if k != "resources"}
    slim["resources"] = [
        {k: e.get(k) for k in ("source_key", "row_count", "size_bytes", "sha256",
                                "catalog_last_modified", "retrieved_at_utc", "carried_over_from")}
        for e in manifest["resources"]
    ]
    print(json.dumps(slim, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
