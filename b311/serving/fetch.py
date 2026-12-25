"""Read one signed local release at startup, preserving the release floor on fallback.

No URL, polling thread, environment variable, unsigned cache or refresh route.
Both the model and its feature tables are loaded before the temporary files go away.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import stat
from tempfile import TemporaryDirectory

from b311.bundle import load_bundle
from b311.ops.publish import (
    FALLBACK, MAX_ARCHIVE_BYTES, POINTER, POINTER_FIELDS, UntrustedBundle,
    strict_json, unpack, verify_pointer,
)
from b311.serving.predictor import Predictor, release_check


def _local_mode(path: Path) -> os.stat_result:
    # Reject network shares and redirections before processing the leaf.
    if str(path).startswith(("//", "\\\\")) or ".." in path.parts:
        raise UntrustedBundle("Choose an explicit local path")
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
        raise UntrustedBundle("A release path may not redirect to another location")
    return info


def _read(path: Path, maximum: int) -> bytes:
    expected = _local_mode(path)
    if not stat.S_ISREG(expected.st_mode) or not 0 < expected.st_size <= maximum:
        raise UntrustedBundle("The local file is invalid or too large")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as handle:
        actual = os.fstat(handle.fileno())
        if not os.path.samestat(expected, actual) or not stat.S_ISREG(actual.st_mode):
            raise UntrustedBundle("The local file changed while opening")
        data = handle.read(maximum + 1)
    if len(data) != expected.st_size:
        raise UntrustedBundle("The local file changed while reading")
    return data


def read_verifier(path: Path) -> bytes:
    key = _read(Path(path), 32)
    if len(key) != 32:
        raise UntrustedBundle("The local verifier requires exactly 32 bytes")
    return key


def _verified(folder: Path, name: str, key: bytes) -> Predictor:
    pointer = strict_json(_read(folder / name, 16 * 1024))
    if not isinstance(pointer, dict) or set(pointer) != POINTER_FIELDS:
        raise UntrustedBundle("Unrecognized local pointer")
    verify_pointer(pointer, key)
    digest, size = pointer["archive_sha256"], pointer["archive_bytes"]
    if type(size) is not int or not 0 < size <= MAX_ARCHIVE_BYTES:
        raise UntrustedBundle("Invalid release size")
    expected = "bundle-" + pointer["bundle_id"].replace("+", "_") + "-" + digest[:12] + ".tar.gz"
    if pointer["archive"] != expected or not re.fullmatch(r"bundle-[a-zA-Z0-9_.-]{1,180}\.tar\.gz", expected):
        raise UntrustedBundle("Invalid local archive name")
    data = _read(folder / expected, size)
    if len(data) != size:
        raise UntrustedBundle("The size does not match the release")
    with TemporaryDirectory(prefix="b311-verified-") as scratch:
        target = unpack(data, pointer, Path(scratch))
        bundle = load_bundle(target, pointer["manifest_sha256"])
        if (bundle.model_version != pointer["model_version"] or bundle.recipe != pointer["recipe"]
                or str(bundle.data_cutoff) != pointer["data_cutoff"] or bundle.open_requests is not None):
            raise UntrustedBundle("The signed contents and pointer disagree")
        model = Predictor(bundle)
        release_check(model)
        return model


def load_signed(folder: Path, key: bytes, *, rehearsal: bool = False) -> tuple[Predictor, bool]:
    """Recover only the generated pair. An unreadable release may have added holds."""
    folder = Path(folder)
    if type(rehearsal) is not bool or type(key) is not bytes or len(key) != 32:
        raise UntrustedBundle("A 32-byte local verifier is required")
    try:
        if not stat.S_ISDIR(_local_mode(folder).st_mode):
            raise UntrustedBundle("Choose a local release directory")
    except OSError:
        raise UntrustedBundle("The local release directory is unavailable") from None
    for pointer in ((POINTER, FALLBACK) if rehearsal else (POINTER,)):
        try:
            model = _verified(folder, pointer, key)
            if rehearsal:
                origin = model.bundle.manifest.get("provenance") or {}
                expected = "local-example" if pointer == POINTER else "local-backup"
                if (origin.get("example_history") is not True or origin.get("snapshot_id") != "invented"
                        or model.bundle.model_version != expected):
                    raise UntrustedBundle("The rehearsal requires the generated release pair")
            return model, pointer == FALLBACK
        except Exception:
            # A malformed artifact, including its description, cannot enter a response or log.
            continue
    raise UntrustedBundle("No verified local release is available")
