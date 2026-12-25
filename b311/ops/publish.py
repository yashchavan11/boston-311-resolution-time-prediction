"""Hand a bundle from the scheduled job to the web service, with proof of where it came from.

The job writes these files into a folder that is then copied to wherever
the service can download from:

``bundle-<id>-<hash>.tar.gz``   a bundle. The name carries the start of the archive's own hash
``ACTIVE.json``                 which archive is current, its hash, and a signature
``FALLBACK.json``               the same for the bundle to use when the current one cannot be used
``monitoring.json``             the operator summary of the same run

The service trusts an archive only if a pointer carries a valid
signature over the archive's hash and the bundle's manifest hash. The
signature is an HMAC with a key that exists in two places only: the
secret store of the job and the secret store of the service. Someone who
can write to the download location but does not have the key cannot make
the service load anything.

The archive holds text files only, and it is unpacked by name against an
allow-list, never by following paths stored inside it.

Why an archive's name carries its hash. Two archives with other bytes
then never want the same name, so an archive is never replaced where it
lies. Replacing one means removing it first, and for that moment a
pointer names a file that is not there. The same bundle packs to the same
bytes today, but nothing promises that a later version of the compression
library writes them the same way.

Why there is a second pointer. A pointer has one fixed name, so it can
only be replaced by removing it and writing it again, and a publication
can stop in between. A service that starts at that moment, or that finds
the current bundle unusable, uses the fallback and keeps answering. The
job decides what the fallback is (``b311.ops.cli.do_publish``): the daily
state that was in service before the current one, when both come from
the same model and show the same things, and otherwise the current bundle
itself. A bundle that was withdrawn, or that shows something since held
back, is never offered as the fallback.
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
from typing import Any, Dict, Optional

from b311.bundle import load_bundle
from b311.ops.store import OpsStore

ALLOWED_FILES = {"manifest.json", "state.json", "options.json", "evidence.json", "evaluation.json", "curves.json", "model.txt", "legacy.json"}
# Both draft names are reserved. A complete bundle also contains private state
# and support counts. No current bundle format is approved for public storage.
PRIVATE_FILES = {"remaining.json", "open_requests.json"}
MAX_ARCHIVE_BYTES = 100 * 1024 * 1024
MAX_MEMBER_BYTES = 80 * 1024 * 1024
POINTER = "ACTIVE.json"
FALLBACK = "FALLBACK.json"
ROTATION = "publication/rotation.json"
MAX_RECEIPTS = 16
POINTER_FIELDS = frozenset({"bundle_id", "model_version", "recipe", "data_cutoff", "archive",
                            "archive_sha256", "archive_bytes", "manifest_sha256", "signature"})


def signature(key: bytes, archive_sha256: str, manifest_sha256: str, bundle_id: str) -> str:
    if not key:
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


def publish(bundle_dir: Path, out_dir: Path, key: bytes, monitoring: Optional[Dict[str, Any]] = None, pointer_name: str = POINTER) -> Dict[str, Any]:
    """Write the archive, the signed pointer and the operator summary. The pointer is written last.

    ``pointer_name`` is ``ACTIVE.json`` for the bundle in service and
    ``FALLBACK.json`` for the one to use when that cannot be used.
    """
    if pointer_name not in (POINTER, FALLBACK):
        raise ValueError(f"{pointer_name!r} is not a pointer the service reads")
    bundle = load_bundle(bundle_dir)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    data = pack(bundle_dir)
    digest = hashlib.sha256(data).hexdigest()
    name = f"bundle-{bundle.bundle_id.replace('+', '_')}-{digest[:12]}.tar.gz"
    (out_dir / name).write_bytes(data)
    pointer = {"bundle_id": bundle.bundle_id, "model_version": bundle.model_version, "recipe": bundle.recipe, "data_cutoff": str(bundle.data_cutoff),
               "archive": name, "archive_sha256": digest, "archive_bytes": len(data), "manifest_sha256": bundle.manifest_sha256,
               "signature": signature(key, digest, bundle.manifest_sha256, bundle.bundle_id)}
    if monitoring is not None:
        (out_dir / "monitoring.json").write_text(json.dumps(monitoring, indent=1, sort_keys=True, default=str), encoding="utf-8", newline="\n")
    tmp = out_dir / (pointer_name + ".tmp")
    tmp.write_text(json.dumps(pointer, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
    tmp.replace(out_dir / pointer_name)
    return pointer


class UntrustedBundle(RuntimeError):
    pass


def verify_pointer(pointer: Dict[str, Any], key: bytes) -> None:
    for field in ("bundle_id", "archive", "archive_sha256", "manifest_sha256", "signature"):
        if not isinstance(pointer.get(field), str) or not pointer[field]:
            raise UntrustedBundle(f"the pointer has no {field}")
    expected = signature(key, pointer["archive_sha256"], pointer["manifest_sha256"], pointer["bundle_id"])
    if not hmac.compare_digest(expected, pointer["signature"]):
        raise UntrustedBundle("the pointer's signature does not match: it was not written by the scheduled job")
    if Path(pointer["archive"]).name != pointer["archive"] or not pointer["archive"].endswith(".tar.gz"):
        raise UntrustedBundle("the pointer names an archive outside the download folder")


def pointer_digest(pointer: dict) -> str:
    """Fingerprint every field, including the signature, independent of JSON whitespace."""
    encoded = json.dumps(pointer, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def remember_publication(store: OpsStore, folder: Path, key: bytes) -> None:
    """Record only locally signed choices in the private, encrypted job state.

    The signing step checks both fresh pointers. It also reconstructs past
    signatures in memory so a key change cannot carry trust forward. Neither
    the key nor a signature is written to the receipt. A receipt says a
    pointer was signed here, not that an upload or activation succeeded.
    """
    recent = {}
    offered = {}
    try:
        for name in (POINTER, FALLBACK):
            pointer = strict_json((Path(folder) / name).read_bytes())
            if set(pointer) != POINTER_FIELDS:
                raise ValueError
            verify_pointer(pointer, key)
            digest = pointer_digest(pointer)
            offered[name] = digest
            recent[digest] = {k: v for k, v in pointer.items() if k != "signature"}
        previous = store.read_json(ROTATION, None)
        if previous is not None:
            if previous.get("version") != 1 or len(previous["recent"]) > MAX_RECEIPTS:
                raise ValueError
            for item in previous["recent"]:
                fields = item["fields"]
                if set(fields) != POINTER_FIELDS - {"signature"}:
                    raise ValueError
                proof = signature(key, fields["archive_sha256"], fields["manifest_sha256"], fields["bundle_id"])
                digest = pointer_digest({**fields, "signature": proof})
                if hmac.compare_digest(digest, item["digest"]):
                    recent.setdefault(digest, fields)
                if len(recent) == MAX_RECEIPTS:
                    break
        store.write_json(ROTATION, {"version": 1, "offered": offered,
                                   "recent": [{"digest": digest, "fields": fields} for digest, fields in recent.items()]})
    except Exception:
        raise UntrustedBundle("Cannot verify or record the private publication history.") from None


def unpack(data: bytes, pointer: Dict[str, Any], target: Path) -> Path:
    """Check an archive against its pointer and unpack it into an empty folder."""
    if len(data) > MAX_ARCHIVE_BYTES:
        raise UntrustedBundle("the archive is larger than any bundle should be")
    if hashlib.sha256(data).hexdigest() != pointer["archive_sha256"]:
        raise UntrustedBundle("the archive does not match the hash in the pointer")
    target = Path(target)
    if target.exists() and any(target.iterdir()):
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
