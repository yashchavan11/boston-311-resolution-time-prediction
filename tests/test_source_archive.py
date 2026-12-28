"""Distinguish a checked source tree, a matching index and the actual ZIP."""
import hashlib
import io
from pathlib import Path
import stat
import warnings
import zipfile

import pytest

from scripts import check_project as review
from scripts import source_archive as export


DEMO = {"README.md": b"Read me\n", "b311/example.py": b"x = 2\n"}


def make_zip(rows, *, comment=b"", symlink=False):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z, warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for name, body in rows:
            entry = zipfile.ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = ((stat.S_IFLNK if symlink else stat.S_IFREG) | 0o644) << 16
            z.writestr(entry, body)
        z.comment = comment
    return out.getvalue()


def blob(data):
    payload = b"blob " + str(len(data)).encode() + b"\0" + data
    return hashlib.sha1(payload, usedforsecurity=False).hexdigest()


def test_zip_exact_public_members_without_worktree_or_commit_metadata():
    result = export.canonical(DEMO)
    assert result == export.canonical(dict(reversed(list(DEMO.items()))))
    assert result == make_zip(sorted(DEMO.items()))
    assert export.verify(result, DEMO) == hashlib.sha256(result).hexdigest()
    with zipfile.ZipFile(io.BytesIO(result)) as z:
        assert z.namelist() == sorted(DEMO)
        assert all((e.external_attr >> 16) == (stat.S_IFREG | 0o644) for e in z.infolist())


@pytest.mark.parametrize("extra", ["notes.md", ".hidden/example.md", ".github/workflows/unexpected.yml",
                                   "b311/demo/kept-out.py", "b311/example.py", "b311/EXAMPLE.py",
                                   "b311/../b311/example.py", "b311/new-file.py", "/README.md"])
def test_zip_rejects_unlisted_and_duplicate_names(extra):
    with pytest.raises(ValueError):
        export.verify(make_zip([*sorted(DEMO.items()), (extra, b"extra")]), DEMO)


def test_zip_rejects_changed_content_metadata_and_trailing_bytes():
    rows = sorted(DEMO.items())
    for wrong in (make_zip(rows[:-1]), make_zip(rows, comment=b"comment"), make_zip(rows, symlink=True),
                  make_zip(rows)[1:], make_zip(rows) + b"extra", make_zip(rows).replace(b"x = 2", b"x = 3"),
                  make_zip([("README.md", b"updated"), rows[1]])):
        with pytest.raises(ValueError):
            export.verify(wrong, DEMO)


@pytest.mark.parametrize("extra", ["scratch.md", ".hidden/guidance.md", ".github/workflows/extra.yml",
                                   "tests/__pycache__/hidden.pyc", "b311/helper.json"])
def test_extracted_distribution_inventory_sees_the_whole_directory(tmp_path, monkeypatch, extra):
    monkeypatch.setattr(review, "ROOT", tmp_path.resolve())
    (tmp_path / "README.md").write_bytes(DEMO["README.md"])
    assert review.inventory() == {"README.md": None}
    destination = tmp_path / extra
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(b"extra")
    with pytest.raises(ValueError):
        review.inventory()


def test_three_mappings_are_pinned_and_unapproved_table_is_rejected():
    assert len(review.TABLES) == 3 and set(review.TABLES) <= review.PINS.keys()
    for filename in review.TABLES:
        raw = (review.ROOT / filename).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(raw).hexdigest() == review.PINS[filename]
    with pytest.raises(ValueError):
        review.approve_path("b311/mappings/extra.csv")


def test_index_cannot_hide_a_different_staged_version():
    raw = DEMO["README.md"]
    oid = blob(raw)
    member = f"100644 {oid} 0\tREADME.md\0".encode()
    assert review.index_entries(member) == {"README.md": oid}
    review.verify_blob(raw, oid)
    with pytest.raises(ValueError):
        review.verify_blob(b"Different local bytes", oid)
    for invalid in (member * 2, member.replace(b"100644", b"120000"), member.replace(b" 0\t", b" 2\t"),
                    member.replace(b"README.md", b"../README.md")):
        with pytest.raises(ValueError):
            review.index_entries(invalid)


def test_build_binds_exact_tree_and_never_replaces_an_archive(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    (root / ".git").mkdir()
    monkeypatch.setattr(review, "ROOT", root.resolve())
    commit = "a" * 40
    tree = "".join(f"100644 blob {blob(raw)}\t{name}\0" for name, raw in DEMO.items()).encode()
    monkeypatch.setattr(export, "git", lambda arg, *args: tree if arg == "ls-tree" else commit.encode())
    monkeypatch.setattr(review, "check", lambda: DEMO)
    target = tmp_path.resolve() / "source.zip"
    export.operate("build", target, commit)
    export.operate("verify", target, commit)
    with pytest.raises(FileExistsError):
        export.operate("build", target, commit)
    with pytest.raises(ValueError):
        export.operate("verify", target, "b" * 40)
    for changes in ({"README.md": b"Different"}, {**DEMO, "README.md": b"Edited"}, {**DEMO, "docs/extra.md": b"x"}):
        monkeypatch.setattr(review, "check", lambda: changes)
        with pytest.raises(ValueError):
            export.operate("verify", target, commit)
    assert target.read_bytes() == export.canonical(DEMO)
