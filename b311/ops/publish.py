"""Hand a bundle from the scheduled job to the web service, with proof of where it came from.

The job writes three files into a folder that is then copied to wherever
the service can download from:

``bundle-<id>.tar.gz``   the bundle in service
``ACTIVE.json``          which archive is current, its hash, and a signature
``monitoring.json``      the operator summary of the same run

The service trusts an archive only if ``ACTIVE.json`` carries a valid
signature over the archive's hash and the bundle's manifest hash. The
signature is an HMAC with a key that exists in two places only: the
secret store of the job and the secret store of the service. Someone who
can write to the download location but does not have the key cannot make
the service load anything.

The archive holds text files only, and it is unpacked by name against an
allow-list, never by following paths stored inside it.
"""

from __future__ import annotations

import gzip
import hashlib
import hmac
import io
import json
import tarfile
from pathlib import Path
from typing import Any, Dict, Optional

from b311.bundle import load_bundle

ALLOWED_FILES = {"manifest.json", "state.json", "options.json", "evidence.json", "evaluation.json", "curves.json", "model.txt", "legacy.json"}
MAX_ARCHIVE_BYTES = 100 * 1024 * 1024
MAX_MEMBER_BYTES = 80 * 1024 * 1024
POINTER = "ACTIVE.json"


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
            if path.name not in ALLOWED_FILES:
                raise ValueError(f"unexpected file in bundle: {path.name}")
            data = path.read_bytes()
            info = tarfile.TarInfo(path.name)
            info.size, info.mtime, info.mode, info.uid, info.gid, info.uname, info.gname = len(data), 0, 0o644, 0, 0, "", ""
            archive.addfile(info, io.BytesIO(data))
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", fileobj=buffer, mode="wb", compresslevel=6, mtime=0) as packed:
        packed.write(plain.getvalue())
    return buffer.getvalue()


def publish(bundle_dir: Path, out_dir: Path, key: bytes, monitoring: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Write the archive, the signed pointer and the operator summary. The pointer is written last."""
    bundle = load_bundle(bundle_dir)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    data = pack(bundle_dir)
    name = f"bundle-{bundle.bundle_id.replace('+', '_')}.tar.gz"
    (out_dir / name).write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    pointer = {"bundle_id": bundle.bundle_id, "model_version": bundle.model_version, "recipe": bundle.recipe, "data_cutoff": str(bundle.data_cutoff),
               "archive": name, "archive_sha256": digest, "archive_bytes": len(data), "manifest_sha256": bundle.manifest_sha256,
               "signature": signature(key, digest, bundle.manifest_sha256, bundle.bundle_id)}
    if monitoring is not None:
        (out_dir / "monitoring.json").write_text(json.dumps(monitoring, indent=1, sort_keys=True, default=str), encoding="utf-8", newline="\n")
    tmp = out_dir / (POINTER + ".tmp")
    tmp.write_text(json.dumps(pointer, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
    tmp.replace(out_dir / POINTER)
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
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for member in archive.getmembers():
            if not member.isfile() or member.name not in ALLOWED_FILES or member.size > MAX_MEMBER_BYTES:
                raise UntrustedBundle(f"the archive holds something that is not a bundle file: {member.name!r}")
            source = archive.extractfile(member)
            (target / member.name).write_bytes(source.read())
    load_bundle(target, pointer["manifest_sha256"])
    return target
