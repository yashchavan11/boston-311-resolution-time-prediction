"""Create or verify a history-free ZIP of this exact reviewed source revision.

This is a source distribution, never a backup of a repository or a study.
No network, remote branches, release uploads or history edits are involved.
"""
from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path
import re
import stat
import subprocess
import sys
import zipfile

if __package__:
    from . import check_project as review
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import check_project as review


MAX_BYTES = 24 * 1024 * 1024
require = review.require


def git(*args):
    return subprocess.run(["git", "--no-optional-locks", "--no-replace-objects", *args],
                          cwd=review.ROOT, capture_output=True, check=True, timeout=30).stdout


def sources(revision):
    """Require the supplied immutable commit, index and captured bytes to agree."""
    require(re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", revision), "Use a complete commit ID")
    require((review.ROOT / ".git").exists() and git("rev-parse", "HEAD").decode().strip() == revision,
            "Use the current, reviewed source commit")
    tree = {}
    for row in git("ls-tree", "-r", "--full-tree", "-z", revision).rstrip(b"\0").split(b"\0"):
        prefix, path = row.decode("utf-8").split("\t", 1)
        mode, kind, oid = prefix.split()
        review.approve_path(path)
        require(mode == "100644" and kind == "blob" and path not in tree, "Unexpected tree member")
        tree[path] = oid
    data = review.check()
    require(data.keys() == tree.keys(), "Staged membership differs from the approved source")
    for name, raw in data.items():
        review.verify_blob(raw, tree[name])
    return data


def canonical(data):
    """Fixed metadata and stored bytes make whole-file comparisons independent of zlib."""
    require(data and len(data) <= 2048 and len({n.casefold() for n in data}) == len(data),
            "Empty or ambiguous file set")
    require(sum(map(len, data.values())) < MAX_BYTES, "Unexpected source volume")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED, allowZip64=False) as archive:
        for name in sorted(data):
            review.approve_path(name)
            require(name.isascii() and type(data[name]) is bytes and len(data[name]) < 512000,
                    "Unexpected filename or source size")
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            archive.writestr(info, data[name])
    raw = buffer.getvalue()
    require(len(raw) <= MAX_BYTES, "Oversized export")
    return raw


def verify(blob, expected):
    """Enforce exact container bytes as well as every single member. No extraction."""
    require(type(blob) is bytes and len(blob) <= MAX_BYTES and blob == canonical(expected),
            "ZIP differs from the reviewed source or includes unexpected metadata")
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        members = archive.infolist()
        require([m.filename for m in members] == sorted(expected) and not archive.comment, "ZIP member mismatch")
        for member in members:
            name = member.filename
            require(member.orig_filename == name and not member.is_dir() and not member.extra and not member.comment
                    and member.flag_bits == 0 and member.compress_type == zipfile.ZIP_STORED
                    and (member.external_attr >> 16) == stat.S_IFREG | 0o644,
                    "Unexpected archive entry type or metadata")
            require(member.file_size == len(expected[name]) and archive.read(member) == expected[name],
                    "ZIP member contents differ")
    return hashlib.sha256(blob).hexdigest()


def operate(mode, archive, revision):
    require(mode in ("build", "verify"), "Unsupported operation")
    target = Path(archive).absolute()
    require(target.suffix.lower() == ".zip" and not target.is_symlink()
            and target.parent.is_dir() and target.resolve() == target and not target.is_relative_to(review.ROOT),
            "Choose a regular ZIP path in an existing directory outside the checkout")
    data = sources(revision)
    if mode == "build":
        blob = canonical(data)
        verify(blob, data)
        with target.open("xb") as handle:
            handle.write(blob)
    require(target.is_file() and target.stat().st_size <= MAX_BYTES, "Unexpected ZIP size")
    digest = verify(target.read_bytes(), data)
    print(f"Verified {len(data)} members. Source ZIP SHA-256 {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("archive")
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    operate(args.mode, args.archive, args.revision)
