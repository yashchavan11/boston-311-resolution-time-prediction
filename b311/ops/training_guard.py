"""Fail closed before a retraining job reads any operational history.

There is no independently approved historical source/store pair. The only
exception is a disposable store made here for explicit, invented fixtures.
This is a control against accidental reuse, not a sandbox for untrusted code.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import stat
import tempfile
from typing import Iterable, TYPE_CHECKING
from weakref import WeakKeyDictionary

import pandas as pd

from b311.ops.store import OpsStore

if TYPE_CHECKING:
    from b311.ops.pipeline import Snapshot


class TrainingLocked(RuntimeError):
    """No verified authorization for this store or this exact input."""


_LOCKED = "No independently verified training source and store are authorized. Training and promotion are locked."
_INVALID = "The isolated rehearsal or its approved fixture could not be verified."
_PROJECT = Path(__file__).resolve().parents[2]


class _FixtureStore(OpsStore):
    def path(self, *parts):
        # Paths from a synthetic index must stay inside the disposable store.
        target = super().path(*parts)
        if not target.is_relative_to(self.root) or ".." in target.parts:
            raise TrainingLocked(_INVALID)
        return target


@dataclass(frozen=True)
class _Input:
    snapshot: Snapshot
    frame: pd.DataFrame
    fingerprint: bytes


@dataclass(frozen=True)
class _Permit:
    process: int
    root: Path
    directories: dict[Path, tuple]
    inputs: dict[str, _Input]


# No marker on disk, no environment switch, no reusable credential.
_PERMITS: WeakKeyDictionary = WeakKeyDictionary()


def _identity(path: Path):
    info = path.lstat()
    if (not info.st_ino or stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)):
        raise TrainingLocked(_INVALID)
    return info


def _directory(path: Path) -> tuple:
    info = _identity(path)
    if not stat.S_ISDIR(info.st_mode):
        raise TrainingLocked(_INVALID)
    return info.st_dev, info.st_ino


def _fingerprint(snapshot: Snapshot) -> bytes:
    # Only explicitly registered, in-memory invented frames reach this line.
    frame = snapshot.cases
    if (snapshot.checks_verified is not True or type(frame) is not pd.DataFrame or frame.empty
            or not frame.columns.is_unique or type(snapshot.snapshot_id) is not str or not snapshot.snapshot_id
            or type(snapshot.content_hash) is not str or not snapshot.content_hash
            or not isinstance(snapshot.retrieved_at_utc, pd.Timestamp) or pd.isna(snapshot.retrieved_at_utc)):
        raise TrainingLocked(_INVALID)
    metadata = (snapshot.snapshot_id, snapshot.content_hash, snapshot.retrieved_at_utc.isoformat(),
                tuple(frame.columns), tuple(map(str, frame.dtypes)))
    digest = hashlib.sha256(repr(metadata).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return digest.digest()


def synthetic_store(root: Path, *, snapshots: Iterable[Snapshot]) -> OpsStore:
    """Construct a new test store before bootstrap, binding only the given invented objects.

    The caller generates these fixtures in memory. No existing store or
    archive can be registered, including an empty or freshly restored one.
    """
    from b311.ops.pipeline import Snapshot

    try:
        root = Path(root).absolute()
        scratch = Path(tempfile.gettempdir()).resolve(strict=True)
        if (".." in root.parts or root.parent == scratch or not root.is_relative_to(scratch)
                or root.is_relative_to(_PROJECT) or root.parent.resolve(strict=True) != root.parent
                or os.path.lexists(root)):
            raise TrainingLocked(_INVALID)
        inputs = {}
        for snapshot in snapshots:
            if type(snapshot) is not Snapshot:
                raise TrainingLocked(_INVALID)
            fingerprint = _fingerprint(snapshot)
            if snapshot.snapshot_id in inputs:
                raise TrainingLocked(_INVALID)
            inputs[snapshot.snapshot_id] = _Input(snapshot, snapshot.cases, fingerprint)
        if not inputs:
            raise TrainingLocked(_INVALID)
        root.mkdir(mode=0o700, exist_ok=False)
        store = _FixtureStore(root)
        directories = {path: _directory(path) for path in (root, *root.iterdir())}
        _PERMITS[store] = _Permit(os.getpid(), root, directories, inputs)
        return store
    except Exception:
        raise TrainingLocked(_INVALID) from None


def _permit(store: OpsStore) -> _Permit:
    # Ordinary stores are refused by identity *before* inspecting any path,
    # snapshot, registry, forecast, candidate, receipt, trigger or timestamp.
    if type(store) is not _FixtureStore:
        raise TrainingLocked(_LOCKED)
    permit = _PERMITS.get(store)
    if permit is None or permit.process != os.getpid() or store.root != permit.root:
        raise TrainingLocked(_LOCKED)
    try:
        if permit.root.resolve(strict=True) != permit.root:
            raise TrainingLocked(_INVALID)
        for path, identity in permit.directories.items():
            if _directory(path) != identity:
                raise TrainingLocked(_INVALID)
        # Check metadata only. Replacing a subtree, linking to a real store
        # or adding a linked file must never redirect a fixture's reads.
        pending = [permit.root]
        while pending:
            for child in pending.pop().iterdir():
                info = _identity(child)
                if stat.S_ISDIR(info.st_mode):
                    pending.append(child)
                elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise TrainingLocked(_INVALID)
    except Exception:
        raise TrainingLocked(_INVALID) from None
    return permit


def _unchanged(registered: _Input) -> None:
    snapshot = registered.snapshot
    try:
        if snapshot.cases is not registered.frame or _fingerprint(snapshot) != registered.fingerprint:
            raise TrainingLocked(_INVALID)
    except Exception:
        raise TrainingLocked(_INVALID) from None


def require_training(store: OpsStore, snapshot: Snapshot) -> None:
    permit = _permit(store)
    registered = next((item for item in permit.inputs.values() if snapshot is item.snapshot), None)
    if registered is None:
        raise TrainingLocked(_INVALID)
    _unchanged(registered)


def synthetic_snapshot(store: OpsStore, snapshot_id: str) -> Snapshot:
    """Retrieve the exact object registered before this fixture bootstrapped."""
    item = _permit(store).inputs.get(snapshot_id)
    if item is None:
        raise TrainingLocked(_INVALID)
    return item.snapshot


def require_review(store: OpsStore) -> None:
    """Review is confined to the same ephemeral rehearsal as training."""
    for registered in _permit(store).inputs.values():
        _unchanged(registered)
