"""A new signed release must never displace an unverified directory or read inconsistent bytes."""
import json
import shutil

import pytest

from b311.bundle import BundleError, _new_bundle, load_bundle, sha256_file
from b311.ops.pipeline import _build_and_check
from b311.ops.store import OpsStore
from b311.release import build_bundle
from tests.test_ops_pipeline import noon_utc, snapshot_on, world  # noqa: F401
from tests.test_combined_model import NOW, city  # noqa: F401


@pytest.mark.parametrize("name", ["state.json", "options.json", "evidence.json", "evaluation.json", "curves.json"])
@pytest.mark.parametrize("content", [b'{"x":1,"x":2}', b'{"x": 1e5000}', b'{"x": NaN}'])
def test_even_a_hash_matched_core_file_has_to_be_unambiguous(city, tmp_path, name, content):
    _, source = city
    copy = shutil.copytree(source, tmp_path / "copy")
    path = copy / name
    path.write_bytes(content)
    data = json.loads((copy / "manifest.json").read_bytes())
    data["files"][name].update(sha256=sha256_file(path), bytes=len(content))
    (copy / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(BundleError, match="valid JSON"):
        load_bundle(copy)


def test_length_is_verified_even_when_the_member_hash_matches(city, tmp_path):
    _, source = city
    copy = shutil.copytree(source, tmp_path / "copy")
    manifest = copy / "manifest.json"
    data = json.loads(manifest.read_bytes())
    data["files"]["options.json"]["bytes"] += 1
    manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(BundleError, match="recorded length"):
        load_bundle(copy)


def test_build_preserves_existing_output_and_an_earlier_scratch_folder(city, tmp_path):
    cases, source = city
    other = tmp_path / "output.tmp"
    other.mkdir()
    keep = other / "unrelated"
    keep.write_text("preserved")
    destination = tmp_path / "output"
    destination.mkdir()
    build_bundle(cases, destination, model_version="new", carry_from=load_bundle(source), as_of_time=NOW)
    original = load_bundle(destination)
    with pytest.raises(BundleError, match="new or empty"):
        build_bundle(cases, destination, model_version="replacement", carry_from=original, as_of_time=NOW)
    assert load_bundle(destination).manifest_sha256 == original.manifest_sha256
    assert keep.read_text() == "preserved"


def test_late_external_write_cancels_build_without_touching_the_new_file(tmp_path):
    target = tmp_path / "destination"
    with pytest.raises(BundleError):
        with _new_bundle(target) as scratch:
            (scratch / "staged").write_text("will not commit")
            target.mkdir()
            (target / "unrelated").write_text("preserved")
    assert (target / "unrelated").read_text() == "preserved"
    assert not (target / "staged").exists()
    assert not list(tmp_path.glob(".staging-build-*"))


def test_failed_build_never_promotes_partial_output(tmp_path):
    target = tmp_path / "destination"
    with pytest.raises(RuntimeError):
        with _new_bundle(target) as scratch:
            (scratch / "partial").write_text("interrupted")
            raise RuntimeError("Interrupted while building")
    assert not target.exists() and not list(tmp_path.glob(".staging-build-*"))


def test_an_interrupted_job_owns_its_staging_area_even_with_the_same_timestamp(world, tmp_path):
    now = noon_utc(0)
    store = OpsStore(tmp_path / "ops")
    old = store.path("bundles", f".staging-{now:%Y%m%dT%H%M%S}")
    old.mkdir()
    (old / "incomplete").write_text("preserve")
    kwargs = dict(model_version="test", trained=None, carry_from=None, recipe="service_curve_daily", now_utc=now)
    first, a = _build_and_check(store, snapshot_on(world, 0), **kwargs)
    second, b = _build_and_check(store, snapshot_on(world, 0), **kwargs)
    assert first == second and a.manifest_sha256 == b.manifest_sha256
    assert (old / "incomplete").read_text() == "preserve"
    assert set(store.path("bundles").iterdir()) == {old, store.path("bundles", first)}
