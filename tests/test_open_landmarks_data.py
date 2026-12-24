"""Only invented rows. These tests do not need any source dataset."""
import copy
import hashlib
import json

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pytest

from b311.clock import local_to_utc
from b311.closure import NOT_CLOSED, RESOLVED, TRANSFERRED
from benchmarks.open_landmarks import maturity_data as data


def invented_source():
    opened = pd.Series(pd.to_datetime([
        "2026-11-14 20:00", "2026-11-18 20:00", "2026-11-19 20:00", "2026-11-20 20:00",
        "2026-11-21 20:00", "2026-11-22 20:00", "2026-11-23 00:00", "2026-11-26 20:00",
    ])).astype("datetime64[ns]")
    closed = pd.Series(pd.to_datetime([
        "2026-11-21 12:00", "2026-11-21 12:00", "2026-11-22 23:59", "2026-11-23 00:00",
        "2026-12-21 12:00", None, "2026-11-24 12:00", "2026-11-30 11:00",
    ])).astype("datetime64[ns]")
    return pd.DataFrame({
        "source_system": pd.Categorical(["legacy"] + ["new_system"] * 7),
        "opened_at": opened, "opened_at_utc": local_to_utc(opened),
        "closed_at": closed, "closed_at_utc": local_to_utc(closed), "is_closed": closed.notna(),
        "closure_class": pd.Categorical([RESOLVED, RESOLVED, TRANSFERRED, RESOLVED, RESOLVED, NOT_CLOSED, "later", "later"]),
        "service_raw": pd.Categorical(["legacy"] + ["invented"] * 5 + ["later"] * 2),
        "neighborhood": pd.Categorical(["fictional"] * 8),
        "other": "never project me",
    })


def scan(frame):
    return data._scan(ds.dataset(pa.Table.from_pandas(frame, preserve_index=False)))


def test_filter_is_in_the_scan_and_post_cutoff_exits_are_masked_before_projection(tmp_path):
    source = invented_source()
    path = tmp_path / "mixture.parquet"
    source.to_parquet(path, index=False, row_group_size=3)
    out = data._scan(ds.dataset(path, format="parquet"))
    assert tuple(out.columns) == data.COLUMNS
    assert out["service_raw"].tolist() == ["invented"] * 5
    assert out["closure_class"].tolist() == [RESOLVED, TRANSFERRED, NOT_CLOSED, NOT_CLOSED, NOT_CLOSED]
    assert out["is_closed"].tolist() == [True, True, False, False, False]
    assert out.loc[2:, ["closed_at", "closed_at_utc"]].isna().all().all()
    assert not any(isinstance(col, pd.CategoricalDtype) for col in out.dtypes)
    changed = source.copy()
    changed.loc[3:, "closure_class"] = "later"
    changed.loc[3:, "closed_at"] = pd.Timestamp("2026-12-01")
    changed["closed_at_utc"] = local_to_utc(changed["closed_at"])
    changed["is_closed"] = changed["closed_at"].notna()
    pd.testing.assert_frame_equal(out, scan(changed))


@pytest.mark.parametrize("problem", ["column", "utc", "unmasked", "wrong_kind", "wrong_source", "unordered"])
def test_invalid_development_view_is_rejected_with_no_values(problem):
    out = scan(invented_source())
    if problem == "column":
        out["extra"] = "never echo"
    elif problem == "utc":
        out.loc[0, "opened_at_utc"] += pd.Timedelta(hours=1)
    elif problem == "unmasked":
        out.loc[0, "closed_at"] = data.END
    elif problem == "wrong_kind":
        out.loc[0, "closure_class"] = "never echo"
    elif problem == "wrong_source":
        out.loc[0, "source_system"] = "never echo"
    else:
        out = out.iloc[::-1]
    with pytest.raises(data.DevelopmentDataError) as error:
        data.validate_development(out)
    assert "never echo" not in str(error.value)


def invented_metadata():
    source = {"source_key": "new_system", "family": "new_system", "resource_id": "invented",
              "sha256": data.SOURCE_SHA, "row_count": 8}
    manifest = {"status": "complete", "resources": [source], "content_hash": data.CONTENT, "snapshot_id": data.SNAPSHOT}
    report = {"build_id": data.BUILD, "snapshot_id": data.SNAPSHOT, "snapshot_content_hash": data.CONTENT,
              "schema_version": data.SCHEMA_VERSION, "mappings_hash": data.MAPPINGS, "clock_checks_enforced": True,
              "new_system_clock": data.WALL_CLOCK, "sources": [{"source_file": "new_system", "sha256": data.SOURCE_SHA,
              "clock_profile": {"checked": True, "estimated_shift_hours": 0}, "rows_read": 8, "rows_out": 8}]}
    return manifest, report


def test_stale_or_incomplete_cache_is_rejected_before_the_scanner(tmp_path, monkeypatch):
    monkeypatch.setattr(data.ds, "dataset", lambda *_args, **_kwargs: pytest.fail("unexpected input access"))
    with pytest.raises(data.DevelopmentDataError):
        data.load_development(tmp_path)
    path = tmp_path / "snapshots" / "runs" / data.SNAPSHOT / "manifest.json"
    path.parent.mkdir(parents=True)
    path.write_text("do not echo", encoding="utf-8")
    with pytest.raises(data.DevelopmentDataError, match="fingerprint"):
        data.load_development(tmp_path)


def test_all_identity_and_clock_guards_are_required(monkeypatch):
    manifest, report = invented_metadata()
    monkeypatch.setattr(data, "content_hash", lambda *_: data.CONTENT)
    data._check_metadata(manifest, report)
    for group, name, bad in [
        ("manifest", "status", "incomplete"), ("manifest", "snapshot_id", "changed"),
        ("report", "build_id", "unverified"), ("report", "clock_checks_enforced", False),
        ("report", "new_system_clock", "utc"), ("report", "mappings_hash", "changed"),
        ("source", "sha256", "changed"), ("source", "rows_out", 7), ("clock", "checked", False),
        ("clock", "estimated_shift_hours", 4),
    ]:
        a, b = copy.deepcopy(manifest), copy.deepcopy(report)
        source = b["sources"][0]
        {"manifest": a, "report": b, "source": source, "clock": source["clock_profile"]}[group][name] = bad
        with pytest.raises(data.DevelopmentDataError):
            data._check_metadata(a, b)


def test_loader_pins_table_bytes_and_loads_only_the_invented_development_view(tmp_path, monkeypatch):
    manifest, report = invented_metadata()
    root = tmp_path
    folder = root / "normalized" / data.BUILD
    folder.mkdir(parents=True)
    manifest_dir = root / "snapshots" / "runs" / data.SNAPSHOT
    manifest_dir.mkdir(parents=True)
    for item, path, field in [(manifest, manifest_dir / "manifest.json", "MANIFEST_SHA"),
                              (report, folder / "build_report.json", "REPORT_SHA")]:
        path.write_text(json.dumps(item), encoding="utf-8")
        monkeypatch.setattr(data, field, hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(data, "content_hash", lambda *_: data.CONTENT)
    table = folder / "cases.parquet"
    invented_source().to_parquet(table, index=False)
    with pytest.raises(data.DevelopmentDataError, match="file mismatch"):
        data.load_development(root)
    monkeypatch.setattr(data, "TABLE_SHA", hashlib.sha256(table.read_bytes()).hexdigest())
    with pytest.raises(data.DevelopmentDataError, match="changed or incomplete"):
        data.load_development(root)
    monkeypatch.setattr(data, "EXPECTED_ROWS", 5)
    loaded = data.load_development(root)
    assert loaded.attrs["snapshot_id"] == data.SNAPSHOT
    assert len(loaded) == 5 and loaded["closed_at"].notna().sum() == 2
