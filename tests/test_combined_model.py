"""The invented resident fixture and ordinary bundle must remain separate."""
import json
import shutil

import pandas as pd
import pytest

from b311 import open_method, open_screens
from b311.bundle import PREVIEW_MARKER, BundleError, load_bundle, sha256_file, write_bundle
from b311.ops.publish import pack
from b311.release import build_bundle
from b311.serving import predictor
from tests.resident_world import resident_bundle, resident_cases

NOW = pd.Timestamp("2026-12-18 13:00")
PRIVATE = "open_requests.json"
RECIPE = "curve_daily_time_slot"


@pytest.fixture(scope="module")
def city(tmp_path_factory):
    root = tmp_path_factory.mktemp("resident_model_fixture")
    cases = resident_cases(root / "source", NOW, established_graffiti=True)
    policy = {"forecasts_released": True, "released_recipe": RECIPE, "limited_services": {"Illegal Graffiti": None},
              "longest_horizon_days": 30, "horizon_notes": {"30": "Development only"}, "basis": "fixture"}
    resident_bundle(root / "preview", cases, NOW, policy=policy)
    return cases, root / "preview"


def test_preview_is_opt_in_and_excluded_from_distribution(city, tmp_path):
    cases, path = city
    preview = load_bundle(path)
    assert predictor.is_invented_bundle(preview)
    assert preview.manifest["files"][PRIVATE]["sha256"] == sha256_file(path / PRIVATE)
    assert preview.open_requests["contract"] == open_screens.VERSION == "0.4.2"
    assert "Illegal Graffiti" not in open_method.OpenMethod(preview.open_requests).types
    with pytest.raises(ValueError, match="unexpected file in bundle"):
        pack(path)
    # A refresh copies neither the opt-in nor any remaining-time data, even
    # when its input was the marked fixture and the old bundle had the file.
    next_path = tmp_path / "ordinary"
    build_bundle(cases, next_path, model_version="ordinary", carry_from=preview, as_of_time=NOW)
    ordinary = load_bundle(next_path)
    assert ordinary.open_requests is None and not predictor.is_invented_bundle(ordinary)
    assert PRIVATE not in ordinary.manifest["files"] and not (next_path / PRIVATE).exists()
    assert PREVIEW_MARKER not in ordinary.manifest["provenance"]
    assert predictor.Predictor(ordinary).predict("Pothole", at=NOW)["estimate"] is not None
    with pytest.raises(BundleError, match="invented bundle"):
        predictor.release_check(predictor.Predictor(ordinary), isolated_preview=True)


@pytest.mark.parametrize("change", [
    {"model_version": "ordinary"}, {"recipe": "service_curve_daily"}, {"provenance": {}},
    {"provenance": {"snapshot_id": "invented", "records_hash": "other"}},
    {"provenance": {"snapshot_id": "invented", PREVIEW_MARKER: True}}, {"open_requests": 1},
])
def test_build_requires_all_preview_guards_before_it_writes(city, tmp_path, change):
    original, _ = city
    args = {"model_version": "invented-city", "recipe": RECIPE, "provenance": {"snapshot_id": "invented"},
            "open_requests": True, "as_of_time": NOW, **change}
    with pytest.raises(ValueError, match="invented preview"):
        build_bundle(original, tmp_path / "bundle", **args)
    assert not list(tmp_path.iterdir())


def test_no_marker_cannot_be_fixed_by_naming_the_model_or_snapshot(city, tmp_path):
    cases, path = city
    unmarked = cases.copy()
    unmarked.attrs.clear()
    with pytest.raises(ValueError, match="invented preview"):
        resident_bundle(tmp_path / "bundle", unmarked, NOW)
    old = load_bundle(path)
    with pytest.raises(BundleError, match="invented preview"):
        write_bundle(tmp_path / "bundle", model_version="invented-city", recipe=RECIPE,
                     state=old.state, options=old.options, evidence=old.evidence, evaluation=old.evaluation,
                     provenance={"snapshot_id": "invented"}, curves=old.curves, open_requests=old.open_requests)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("column,value", [("source_file", "ordinary"), ("source_file", None), ("source_system", "legacy")])
def test_one_unmarked_row_stops_assembly_even_when_the_frame_marker_survives(city, tmp_path, column, value):
    mixed = city[0].copy()
    mixed[column] = mixed[column].astype(object)
    mixed.loc[mixed.index[0], column] = value
    assert mixed.attrs[PREVIEW_MARKER] is True
    with pytest.raises(ValueError, match="invented preview"):
        resident_bundle(tmp_path / "bundle", mixed, NOW)
    assert not list(tmp_path.iterdir())


def test_isolated_release_check_preserves_global_floor_and_all_readiness_checks(city, tmp_path, monkeypatch):
    _, path = city
    p = predictor.Predictor(load_bundle(path))
    floor = {"forecasts_released": True, "released_recipe": "blend_slot_curve_joint_gbm",
             "limited_services": ["Illegal Graffiti"], "longest_horizon_days": 30,
             "labelled_horizons": [30], "basis": "fixture"}
    location = tmp_path / "floor.json"
    location.write_text(json.dumps(floor), encoding="utf-8")
    monkeypatch.setattr(predictor, "FLOOR_FILE", location)
    with pytest.raises(BundleError, match="released"):
        predictor.release_check(p)
    assert predictor.release_check(p, isolated_preview=True)["services_checked"] > 0
    assert predictor.FLOOR_FILE == location
    with pytest.raises(BundleError, match="released"):
        predictor.release_check(p)
    with pytest.raises(BundleError, match="invented bundle"):
        predictor.release_check(p, isolated_preview=1)
    for entry in p.bundle.options["services"]:
        entry["status"] = "unsupported"
    with pytest.raises(BundleError, match="supports no service"):
        predictor.release_check(p, isolated_preview=True)


@pytest.mark.parametrize("change", [
    {"snapshot_id": "ordinary"}, {PREVIEW_MARKER: "true"}, {"training": {}}, {"build_id": "ordinary"},
])
def test_changed_provenance_cannot_enable_the_private_table(city, tmp_path, change):
    _, path = city
    folder = tmp_path / "altered"
    shutil.copytree(path, folder)
    model = load_bundle(folder)
    model.manifest["provenance"].update(change)
    assert not predictor.is_invented_bundle(model)
    (folder / "manifest.json").write_text(json.dumps(model.manifest), encoding="utf-8")
    with pytest.raises(BundleError, match="invented preview"):
        load_bundle(folder)


def test_pinned_manifest_and_verified_optional_payload_fail_at_different_boundaries(city, tmp_path):
    _, path = city
    folder = tmp_path / "modified"
    shutil.copytree(path, folder)
    original = load_bundle(folder)
    with pytest.raises(BundleError, match="pinned hash"):
        load_bundle(folder, "")
    extra = folder / PRIVATE
    extra.write_text('{"unknown":1,"unknown":2}', encoding="utf-8")
    with pytest.raises(BundleError, match="recorded hash"):
        load_bundle(folder)
    original.manifest["files"][PRIVATE] = {"sha256": sha256_file(extra), "bytes": extra.stat().st_size}
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps(original.manifest), encoding="utf-8")
    with pytest.raises(BundleError, match="pinned hash"):
        load_bundle(folder, original.manifest_sha256)
    current = load_bundle(folder)
    assert current.open_requests is None
    assert predictor.Predictor(current).predict("Pothole", at=NOW)["estimate"] is not None
    manifest.write_text('{"model_version":"ordinary",' + json.dumps(original.manifest)[1:], encoding="utf-8")
    with pytest.raises(BundleError, match="valid JSON"):
        load_bundle(folder)


def test_display_preserves_the_decision_before_api_rounding(city, monkeypatch):
    _, path = city
    p = predictor.Predictor(load_bundle(path))
    table = p.table_at(NOW).copy()
    columns = ["closed_within_1d", "typical_days", "range_low_days", "range_high_days"]
    table.loc[("Pothole", ""), columns] = [.6496, .0417, .0051, 3.4567]
    monkeypatch.setattr(p, "table_at", lambda _: table)
    full = p.predict("Pothole", at=NOW, for_display=True)["estimate"]
    rounded = p.predict("Pothole", at=NOW)["estimate"]
    assert full["closed_within"][0]["probability"] < .65 == rounded["closed_within"][0]["probability"]
    assert full["typical_days"] > 1 / 24 > rounded["typical_days"]
    assert (full["range_days"]["low"], full["range_days"]["high"]) == (.0051, 3.4567)
    assert full["closed_within"][-1]["validation"] == "Development only"
    assert p.predict("Illegal Graffiti", at=NOW, for_display=True)["estimate"] is None
