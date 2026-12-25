"""An isolated reader may reclaim only immutable files from its own activations."""

import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from b311.ops.publish import FALLBACK, POINTER, publish
from b311.serving import app as service, fetch
from tests.test_publish_and_fetch import KEY, NOW, bundle_dir, world  # noqa: F401


@pytest.fixture(scope="module")
def revisions(bundle_dir, tmp_path_factory):
    """Give one invented model a series of distinct signed publication identities."""
    root = tmp_path_factory.mktemp("reader_revisions")
    folder = shutil.copytree(bundle_dir, root / "model")
    manifest_file = folder / "manifest.json"
    manifest = json.loads(manifest_file.read_bytes())
    published = root / "published"
    pointers, archives = [], {}
    for version in range(6):
        manifest["model_version"] = f"fixture-{version}"
        manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
        pointer = publish(folder, published, KEY)
        pointers.append((published / POINTER).read_bytes())
        archives[pointer["archive"]] = (published / pointer["archive"]).read_bytes()
    return pointers, archives


class Mirror:
    def __init__(self, revisions, *, active=0, fallback=None):
        self.pointers, self.archives = revisions
        self.active, self.fallback = active, fallback

    def __call__(self, name, limit):
        if name in (POINTER, FALLBACK):
            index = self.active if name == POINTER else self.fallback
            if index is None:
                raise FileNotFoundError(name)
            return self.pointers[index]
        if name not in self.archives:
            raise FileNotFoundError(name)
        return self.archives[name]


@pytest.fixture
def cache(tmp_path, monkeypatch):
    root = tmp_path / "shared"
    root.mkdir()
    monkeypatch.setattr(service, "os", SimpleNamespace(environ={"B311_BUNDLE_CACHE": str(root)}))
    return root


def _start(reader):
    app = service.create_app(bundle_source=reader, bundle_key=KEY, now=lambda: NOW,
                             start_refresher=False, warm_in_background=False)
    assert app.state.service.predictor is not None
    return app.state.service, app.state.refresher


def _switch(reader, serving, refresh, revision):
    reader.active = revision
    assert refresh.check() is True
    assert refresh.last_result["last_error"] is None
    assert serving.predictor.bundle.model_version == f"fixture-{revision}"
    return serving.predictor.bundle.folder


def _tree(folder):
    return {file.relative_to(folder): file.read_bytes() for file in folder.rglob("*") if file.is_file()}


def test_reader_keeps_two_live_slots_without_sweeping_prior_or_parallel_sessions(revisions, cache):
    unrelated = cache / "reader-old" / "bundle-unrelated"
    unrelated.mkdir(parents=True)
    (unrelated / "manifest.json").write_bytes(b"operator owned")
    other, _ = _start(Mirror(revisions))
    other_path = other.predictor.bundle.folder
    before = _tree(cache)
    reader = Mirror(revisions)
    serving, refresh = _start(reader)
    folders = [serving.predictor.bundle.folder]
    private = folders[0].parent
    assert private.parent == cache and private != other_path.parent
    for revision in (1, 2, 3, 4, 5, 0, 1):
        folders.append(_switch(reader, serving, refresh, revision))
        assert serving.previous.bundle.folder == folders[-2]
        assert set(private.iterdir()) == set(folders[-2:])
        assert refresh.check() is False and set(private.iterdir()) == set(folders[-2:])
        assert serving.load()["unchanged"] is True
    assert all((cache / name).read_bytes() == content for name, content in before.items())


def test_rollback_preserves_the_operators_choice_when_the_two_most_recent_downloads_differ(revisions, cache):
    reader = Mirror(revisions)
    serving, refresh = _start(reader)
    chosen = serving.predictor.bundle.folder
    blocked = _switch(reader, serving, refresh, 1)
    assert serving.rollback() is True
    assert refresh.check() is False and chosen.is_dir() and blocked.is_dir()
    latest = _switch(reader, serving, refresh, 2)
    assert serving.previous.bundle.folder == chosen and chosen.is_dir() and latest.is_dir()
    assert serving.rollback() is True and serving.predictor.bundle.folder == chosen
    assert refresh.check() is False and chosen.is_dir() and latest.is_dir()
    _switch(reader, serving, refresh, 3)
    assert serving.previous.bundle.folder == chosen and chosen.is_dir()


def test_loaded_fallback_remains_available_across_later_daily_publications(revisions, cache):
    reader = Mirror(revisions, active=None, fallback=0)
    serving, refresh = _start(reader)
    fallback = serving.predictor.bundle.folder
    before = _tree(fallback)
    assert refresh.last_result["on_fallback"] is not None
    for revision in range(1, 6):
        _switch(reader, serving, refresh, revision)
        assert refresh.last_result["on_fallback"] is None
        assert _tree(fallback) == before
        assert len(list(fallback.parent.iterdir())) <= 3


def _changed_metadata(monkeypatch, file, **changes):
    original = Path.lstat
    def replacement(path):
        current = original(path)
        if path != file:
            return current
        fields = {k: getattr(current, k) for k in ("st_mode", "st_dev", "st_ino", "st_nlink", "st_size", "st_mtime_ns", "st_ctime_ns")}
        fields.update(changes)
        return SimpleNamespace(**fields)
    monkeypatch.setattr(Path, "lstat", replacement)


@pytest.mark.parametrize("change", ["extra", "subfolder", "modified", "replaced", "hardlink", "reparse", "new-directory",
                                     "changed-process", "missing-protection", "unknown-protection", "locked"])
def test_any_ownership_uncertainty_leaves_the_original_files_intact(revisions, cache, tmp_path, monkeypatch, change):
    reader = Mirror(revisions)
    serving, refresh = _start(reader)
    earliest = serving.predictor.bundle.folder
    _switch(reader, serving, refresh, 1)
    manifest = earliest / "manifest.json"
    if change == "extra":
        (earliest / "operator.txt").write_bytes(b"preserve")
    elif change == "subfolder":
        (earliest / "unrecognized").mkdir()
        (earliest / "unrecognized" / "note").write_bytes(b"preserve")
    elif change == "modified":
        manifest.write_bytes(b"replacement")
    elif change == "replaced":
        copy = tmp_path / "copy"
        shutil.copyfile(manifest, copy)
        copy.replace(manifest)
    elif change == "hardlink":
        try:
            os.link(manifest, tmp_path / "other-link")
        except PermissionError:
            # The Windows app sandbox can prohibit even temporary links.
            _changed_metadata(monkeypatch, manifest, st_nlink=2)
    elif change == "reparse":
        _changed_metadata(monkeypatch, manifest, st_file_attributes=0x400)
    elif change == "new-directory":
        moved = earliest.rename(tmp_path / "moved")
        shutil.copytree(moved, earliest)
    elif change == "changed-process":
        refresh._owned[earliest].pid = -1
    elif change == "missing-protection":
        refresh.protected_folders = lambda: ()
    elif change == "unknown-protection":
        def unavailable():
            raise OSError("busy")
        refresh.protected_folders = unavailable
    else:
        original = Path.unlink
        def refuse(path, *args, **kwargs):
            if path.parent == earliest:
                raise PermissionError("in use")
            return original(path, *args, **kwargs)
        monkeypatch.setattr(Path, "unlink", refuse)
    contents = _tree(earliest)
    latest = _switch(reader, serving, refresh, 2)
    assert earliest.is_dir() and _tree(earliest) == contents
    assert latest.is_dir() and serving.previous.bundle.folder.is_dir()


def test_a_failed_activation_cannot_remove_the_loaded_or_rollback_bundle(revisions, cache):
    reader = Mirror(revisions)
    serving, refresh = _start(reader)
    _switch(reader, serving, refresh, 1)
    before = _tree(cache)
    def refuse(_folder):
        raise ValueError("fixture rejected")
    refresh.load = refuse
    reader.active = 2
    assert not refresh.check() and refresh.last_result["last_error"]
    assert _tree(cache) == before
    assert serving.rollback() and serving.predictor.bundle.folder.is_dir()


def test_an_external_addition_during_a_failed_load_is_not_removed(revisions, cache):
    reader = Mirror(revisions)
    serving, refresh = _start(reader)
    saved = []
    def refuse(folder):
        extra = folder / "not-created-by-the-reader"
        extra.write_bytes(b"operator owned")
        saved.append(extra)
        raise ValueError("fixture rejected")
    refresh.load = refuse
    reader.active = 1
    assert not refresh.check() and refresh.last_result["last_error"]
    assert saved[0].read_bytes() == b"operator owned"
    assert serving.predictor.bundle.folder.is_dir()


def test_files_changed_during_the_last_pointer_read_never_reach_the_loader(revisions, cache):
    reader = Mirror(revisions)
    serving, refresh = _start(reader)
    active = serving.predictor.bundle.folder
    reader.active = 1
    changed = []
    def interleaved(name, limit):
        if name == POINTER:
            candidates = [path for path in active.parent.iterdir() if path != active]
            if candidates:
                file = candidates[0] / "manifest.json"
                file.write_bytes(b"changed after unpack")
                changed.append(file)
        return reader(name, limit)
    refresh.reader = interleaved
    refresh.load = lambda _: pytest.fail("a changed manifest reached the loader")
    assert not refresh.check() and refresh.last_result["last_error"]
    assert serving.predictor.bundle.folder == active
    assert changed[0].read_bytes() == b"changed after unpack"


def test_replacing_the_managed_root_stops_the_download_without_reclaiming_the_replacement(revisions, cache, tmp_path):
    reader = Mirror(revisions)
    serving, refresh = _start(reader)
    root = serving.predictor.bundle.folder.parent
    moved = root.rename(tmp_path / "original")
    shutil.copytree(moved, root)
    before = _tree(root)
    reader.active = 1
    assert not refresh.check() and refresh.last_result["last_error"]
    assert _tree(root) == _tree(moved) == before


def test_a_reader_without_a_protected_folder_callback_does_not_guess_what_is_live(revisions, cache):
    reader = Mirror(revisions)
    serving = service.Service(None)
    refresh = fetch.Refresher(reader, KEY, cache, serving.load_from,
                              lambda: serving.predictor.bundle.bundle_id if serving.predictor else None)
    folders = [_switch(reader, serving, refresh, version) for version in range(4)]
    assert all(folder.is_dir() for folder in folders)
