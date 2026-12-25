"""Bundle format shared by the local signer and verifier.

The signature covers the bundle identifier, archive digest and manifest digest.
The isolated open-request preview is deliberately outside this format.
"""
from __future__ import annotations

import gzip
import hashlib
import hmac
import io
import json
import math
import tarfile
from pathlib import Path
from typing import Any, Dict

from b311.bundle import load_bundle

ALLOWED_FILES = {"manifest.json", "state.json", "options.json", "evidence.json", "evaluation.json", "curves.json", "model.txt", "legacy.json"}
# Both draft names are reserved. A complete bundle also contains private state
# and support counts. No current bundle format is approved for public storage.
PRIVATE_FILES = {"remaining.json", "open_requests.json"}
MAX_ARCHIVE_BYTES = 100 * 1024 * 1024
MAX_MEMBER_BYTES = 80 * 1024 * 1024
POINTER = "ACTIVE.json"
FALLBACK = "FALLBACK.json"
POINTER_FIELDS = frozenset({"bundle_id", "model_version", "recipe", "data_cutoff", "archive",
                            "archive_sha256", "archive_bytes", "manifest_sha256", "signature"})


def signature(key: bytes, archive_sha256: str, manifest_sha256: str, bundle_id: str) -> str:
    if type(key) is not bytes or len(key) != 32:
        raise ValueError("a signing key is required")
    return hmac.new(key, f"{bundle_id}\n{archive_sha256}\n{manifest_sha256}".encode("utf-8"), hashlib.sha256).hexdigest()


def pack(bundle_dir: Path) -> bytes:
    """A reproducible archive of a bundle: fixed order, no timestamps, no owner names.

    The same bundle gives the same bytes whenever it is packed. That
    includes the time gzip writes into its own header, which is set to
    zero here. Left to itself, gzip writes the current second, and an
    archive made a second later has the same size and another hash.
    """
    plain = io.BytesIO()
    with tarfile.open(fileobj=plain, mode="w") as archive:
        for path in sorted(Path(bundle_dir).iterdir()):
            if path.name in PRIVATE_FILES:
                raise ValueError("unexpected file in bundle: the open-request module has no release approval")
            if path.name not in ALLOWED_FILES or path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_MEMBER_BYTES:
                raise ValueError("unexpected file in bundle")
            data = path.read_bytes()
            info = tarfile.TarInfo(path.name)
            info.size, info.mtime, info.mode, info.uid, info.gid, info.uname, info.gname = len(data), 0, 0o644, 0, 0, "", ""
            archive.addfile(info, io.BytesIO(data))
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", fileobj=buffer, mode="wb", compresslevel=6, mtime=0) as packed:
        packed.write(plain.getvalue())
    return buffer.getvalue()


def strict_json(data: bytes) -> Any:
    """Reject ambiguous objects and nonfinite JSON numbers before use."""
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON field")
            result[key] = value
        return result

    def invalid(_):
        raise ValueError("nonfinite JSON number")

    def finite(text):
        value = float(text)
        if not math.isfinite(value):
            raise ValueError("nonfinite JSON number")
        return value

    return json.loads(data.decode("utf-8"), object_pairs_hook=unique, parse_constant=invalid, parse_float=finite)


class UntrustedBundle(RuntimeError):
    pass


def verify_pointer(pointer: Dict[str, Any], key: bytes) -> None:
    for field in ("bundle_id", "archive", "archive_sha256", "manifest_sha256", "signature"):
        if not isinstance(pointer.get(field), str) or not pointer[field]:
            raise UntrustedBundle(f"the pointer has no {field}")
    expected = signature(key, pointer["archive_sha256"], pointer["manifest_sha256"], pointer["bundle_id"])
    if not hmac.compare_digest(expected, pointer["signature"]):
        raise UntrustedBundle("the pointer's signature does not match: it cannot be used")
    if Path(pointer["archive"]).name != pointer["archive"] or not pointer["archive"].endswith(".tar.gz"):
        raise UntrustedBundle("the pointer names an archive outside the download folder")



def unpack(data: bytes, pointer: Dict[str, Any], target: Path) -> Path:
    """Check an archive against its pointer and unpack it into an empty folder."""
    if len(data) > MAX_ARCHIVE_BYTES:
        raise UntrustedBundle("the archive is larger than any bundle should be")
    if hashlib.sha256(data).hexdigest() != pointer["archive_sha256"]:
        raise UntrustedBundle("the archive does not match the hash in the pointer")
    target = Path(target)
    if target.is_symlink() or (target.exists() and (not target.is_dir() or any(target.iterdir()))):
        raise UntrustedBundle("refusing to unpack into a folder that is not empty")
    target.mkdir(parents=True, exist_ok=True)
    seen = set()
    total = 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for member in archive:
            total += member.size
            if (member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or member.name not in ALLOWED_FILES
                    or member.name in seen or member.size < 0 or member.size > MAX_MEMBER_BYTES
                    or total > 2 * MAX_ARCHIVE_BYTES or member.sparse is not None or member.pax_headers):
                raise UntrustedBundle("unexpected, duplicate or oversized bundle member")
            seen.add(member.name)
            body = archive.extractfile(member).read()
            if member.name.endswith(".json"):
                try:
                    strict_json(body)
                except (ValueError, RecursionError):
                    raise UntrustedBundle("invalid bundle JSON") from None
            with (target / member.name).open("xb") as output:
                output.write(body)
    bundle = load_bundle(target, pointer["manifest_sha256"])
    if seen != set(bundle.manifest["files"]) | {"manifest.json"} or bundle.bundle_id != pointer.get("bundle_id"):
        raise UntrustedBundle("bundle contents or identity disagree with the pointer")
    return target
