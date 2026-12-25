"""Tests for the raw-data snapshot tool. No network access is used.

A fake HTTP session serves small CSV files so that each safety property of
a refresh can be exercised: validation before publishing, retries, refusal
of truncated or shrunken files, and that a failed run leaves the last
valid snapshot in place.
"""

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from b311.catalog import classify, parse_catalog, data_resources, unknown_resources
from b311.raw_schema import LEGACY_COLUMNS, NEW_SYSTEM_COLUMNS, compare_header
from b311.snapshot import (
    SnapshotError,
    SnapshotStore,
    inspect_csv,
    take_snapshot,
    verify_snapshot,
)

T0 = datetime(2026, 12, 1, 6, 0, 0, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

def legacy_csv(n_rows: int, year: int = 2026, columns=None, extra_cell: str = "") -> bytes:
    columns = list(columns or LEGACY_COLUMNS)
    lines = [",".join(columns)]
    for i in range(n_rows):
        row = {c: "" for c in columns}
        row["case_enquiry_id"] = str(101000000000 + i)
        row["open_dt"] = f"{year}-01-01T00:00:00"
        row["case_status"] = "Open"
        if "case_title" in row:
            row["case_title"] = extra_cell
        lines.append(",".join(row[c] for c in columns))
    return ("\n".join(lines) + "\n").encode("utf-8")


def new_csv(n_rows: int) -> bytes:
    lines = [",".join(NEW_SYSTEM_COLUMNS)]
    for i in range(n_rows):
        row = {c: "" for c in NEW_SYSTEM_COLUMNS}
        row["case_id"] = f"BCS-{i:08d}"
        row["open_date"] = "2026-11-01 09:00:00+00"
        row["case_status"] = "In progress"
        lines.append(",".join(row[c] for c in NEW_SYSTEM_COLUMNS))
    return ("\n".join(lines) + "\n").encode("utf-8")


def catalog(extra=None):
    resources = [
        {"id": "res-2025", "name": "311 Service Requests - 2025", "format": "CSV",
         "url": "https://data.boston.gov/2025.csv", "last_modified": "2026-09-18T01:27:22", "size": 10},
        {"id": "res-2026", "name": "311 Service Requests - 2026", "format": "CSV",
         "url": "https://data.boston.gov/2026.csv", "last_modified": "2026-12-01T05:00:00", "size": 10},
        {"id": "res-new", "name": "311 Service Requests - NEW SYSTEM", "format": "CSV",
         "url": "https://data.boston.gov/new.csv", "last_modified": "2026-12-01T05:00:00", "size": 10},
        {"id": "res-doc", "name": None, "format": "PDF", "url": "https://data.boston.gov/dict.pdf"},
    ]
    resources.extend(extra or [])
    return {
        "success": True,
        "result": {
            "id": "dataset-id", "name": "311-service-requests", "title": "311 Service Requests",
            "license_id": "odc-pddl", "license_title": "PDDL", "isopen": True,
            "accrual_periodicity": "R/P1D", "metadata_modified": "2026-12-01T05:00:00",
            "resources": resources,
        },
    }


class FakeResponse:
    def __init__(self, body: bytes, status: int = 200, declared_length=None, url=""):
        self.body = body
        self.status_code = status
        self.url = url
        length = len(body) if declared_length is None else declared_length
        self.headers = {"Content-Length": str(length)}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def close(self):
        pass

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)

    def iter_content(self, chunk_size=1024):
        for start in range(0, len(self.body), chunk_size):
            yield self.body[start:start + chunk_size]


class FakeSession:
    """Serves bodies by URL. A list of responses is consumed one per request."""

    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append(url)
        route = self.routes[url]
        if isinstance(route, list):
            route = route.pop(0) if len(route) > 1 else route[0]
        if isinstance(route, FakeResponse):
            route.url = url
            return route
        return FakeResponse(route, url=url)


def good_routes(n2025=1500, n2026=2000, nnew=1200):
    return {
        "https://data.boston.gov/2025.csv": legacy_csv(n2025, 2025),
        "https://data.boston.gov/2026.csv": legacy_csv(n2026, 2026),
        "https://data.boston.gov/new.csv": new_csv(nnew),
    }


def snap(store, routes, when=T0, **kwargs):
    return take_snapshot(
        store,
        session=FakeSession(routes),
        catalog_payload=kwargs.pop("catalog_payload", catalog()),
        now=when,
        log=lambda _msg: None,
        sleep=lambda _s: None,
        **kwargs,
    )


@pytest.fixture
def store(tmp_path):
    return SnapshotStore(tmp_path / "snapshots")


def test_new_system_never_persists_the_source_and_records_both_digests(store):
    import hashlib
    from b311.raw_schema import NEW_SYSTEM_ARCHIVE_COLUMNS
    from b311.adapters.new_system import adapt_new_system
    routes = good_routes()
    raw = routes["https://data.boston.gov/new.csv"]
    lines = raw.decode().splitlines()
    i = list(NEW_SYSTEM_COLUMNS).index("closure_comments")
    row = lines[1].split(",")
    row[i] = '"SYNTHETIC,RESTRICTED"'
    lines[1] = ",".join(row)
    raw = routes["https://data.boston.gov/new.csv"] = ("\n".join(lines) + "\n").encode()
    manifest = snap(store, routes)
    source = next(r for r in manifest["resources"] if r["family"] == "new_system")
    assert source["source_sha256"] == hashlib.sha256(raw).hexdigest()
    assert source["source_size_bytes"] == len(raw) > source["size_bytes"]
    assert source["header"] == list(NEW_SYSTEM_ARCHIVE_COLUMNS) and len(source["columns"]) == 22
    assert not store.blob_path(source["source_sha256"]).exists()
    path = store.blob_path(source["sha256"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == source["sha256"]
    assert verify_snapshot(store)["ok"]
    assert all(b"SYNTHETIC,RESTRICTED" not in p.read_bytes() for p in store.root.rglob("*") if p.is_file())
    normalized, _ = adapt_new_system(path)
    assert len(normalized) == source["row_count"] and normalized.has_submitted_photo.isna().all()


def test_unapproved_schema_change_does_not_advance_the_snapshot(store):
    first = snap(store, good_routes())
    routes = good_routes()
    body = routes["https://data.boston.gov/new.csv"].splitlines()
    routes["https://data.boston.gov/new.csv"] = b"\n".join([body[0] + b",secret_field_example", *[v + b",discard" for v in body[1:]]])
    with pytest.raises(SnapshotError, match="require review"):
        snap(store, routes, when=T0 + timedelta(days=1))
    assert store.latest_id() == first["snapshot_id"] and not any(store.staging.iterdir())
    for path in store.root.rglob("*"):
        if path.is_file():
            assert b"secret_field_example" not in path.read_bytes()


def test_historical_importer_cannot_copy_an_unprojected_new_file(store, tmp_path):
    from b311.snapshot import import_local_files
    with pytest.raises(SnapshotError, match="legacy"):
        import_local_files(store, {"new_system": tmp_path / "never-read.csv"}, "synthetic", "test")


# ---------------------------------------------------------------------------
# Catalog discovery
# ---------------------------------------------------------------------------

class TestCatalog:
    def test_classifies_by_name_not_by_hardcoded_year(self):
        assert classify("311 Service Requests - 2026", "CSV") == ("legacy", 2026)
        assert classify("311 SERVICE REQUESTS - 2011", "CSV") == ("legacy", 2011)
        assert classify("311 Service Requests - 2031", "csv") == ("legacy", 2031)
        assert classify("311 Service Requests - NEW SYSTEM", "CSV") == ("new_system", None)
        assert classify(None, "PDF") == ("documentation", None)

    def test_unknown_csv_is_reported_not_dropped(self):
        extra = [{"id": "res-x", "name": "311 Service Requests - ARCHIVE", "format": "CSV",
                  "url": "https://data.boston.gov/x.csv"}]
        parsed = parse_catalog(catalog(extra))
        assert [r.source_key for r in data_resources(parsed)] == [
            "legacy_2025", "legacy_2026", "new_system"]
        assert [r.resource_id for r in unknown_resources(parsed)] == ["res-x"]

    def test_failed_catalog_response_raises(self):
        with pytest.raises(RuntimeError):
            parse_catalog({"success": False, "error": {"message": "nope"}})

    def test_header_comparison(self):
        assert compare_header("legacy", ["_id"] + LEGACY_COLUMNS) == {"missing": [], "unexpected": []}
        diff = compare_header("new_system", [c for c in NEW_SYSTEM_COLUMNS if c != "close_date"] + ["brand_new"])
        assert diff == {"missing": ["close_date"], "unexpected": ["brand_new"]}


# ---------------------------------------------------------------------------
# Refresh behaviour
# ---------------------------------------------------------------------------

class TestRefresh:
    def test_successful_snapshot_is_published(self, store):
        manifest = snap(store, good_routes())
        assert manifest["status"] == "complete"
        assert store.latest_id() == manifest["snapshot_id"] == "20261201T060000Z"
        rows = {e["source_key"]: e["row_count"] for e in manifest["resources"]}
        assert rows == {"legacy_2025": 1500, "legacy_2026": 2000, "new_system": 1200}
        assert manifest["total_rows"] == 4700
        for entry in manifest["resources"]:
            assert store.blob_path(entry["sha256"]).exists()
        assert verify_snapshot(store)["ok"]
        assert not any(store.staging.iterdir()), "staging must be empty after a run"

    def test_same_bytes_give_same_content_hash_and_reuse_files(self, store):
        first = snap(store, good_routes())
        second = snap(store, good_routes(), when=T0 + timedelta(days=1))
        assert first["snapshot_id"] != second["snapshot_id"]
        assert first["content_hash"] == second["content_hash"]
        assert all(e["unchanged_since_previous"] for e in second["resources"])
        assert len(list(store.blobs.iterdir())) == 3

    def test_partial_refresh_never_promotes_a_pre_projection_manifest(self, store):
        first = snap(store, good_routes())
        folder = store.runs / first["snapshot_id"]
        assert not (folder / "catalog.json").exists()
        new = next(item for item in first["resources"] if item["family"] == "new_system")
        new.pop("projection_version")
        (folder / "manifest.json").write_text(json.dumps(first), encoding="utf-8")
        with pytest.raises(SnapshotError, match="unprojected"):
            snap(store, good_routes(), when=T0 + timedelta(days=1), only=["legacy_2026"])
        assert store.latest_id() == first["snapshot_id"]

    def test_changed_live_file_gets_a_new_hash_and_keeps_the_old_bytes(self, store):
        first = snap(store, good_routes())
        second = snap(store, good_routes(n2026=2050), when=T0 + timedelta(days=1))
        assert first["content_hash"] != second["content_hash"]
        assert len(list(store.blobs.iterdir())) == 4
        old = store.load_manifest(first["snapshot_id"])
        assert verify_snapshot(store, old["snapshot_id"])["ok"], "the earlier snapshot stays readable"

    def test_truncated_download_fails_and_keeps_last_valid_snapshot(self, store):
        good = snap(store, good_routes())
        body = legacy_csv(2100, 2026)
        routes = good_routes()
        routes["https://data.boston.gov/2026.csv"] = [
            FakeResponse(body[: len(body) // 2], declared_length=len(body))]
        with pytest.raises(SnapshotError, match="truncated|failed after"):
            snap(store, routes, when=T0 + timedelta(days=1))
        assert store.latest_id() == good["snapshot_id"]
        failed = store.runs / "20261202T060000Z-failed" / "manifest.json"
        record = json.loads(failed.read_text(encoding="utf-8"))
        assert record["status"] == "failed"
        assert record["latest_still_points_to"] == good["snapshot_id"]
        with pytest.raises(SnapshotError, match="not complete"):
            store.load_manifest("20261202T060000Z-failed")
        assert not any(store.staging.iterdir())

    def test_missing_column_blocks_the_refresh(self, store):
        good = snap(store, good_routes())
        routes = good_routes()
        routes["https://data.boston.gov/2026.csv"] = legacy_csv(
            2100, 2026, columns=[c for c in LEGACY_COLUMNS if c != "closed_dt"])
        with pytest.raises(SnapshotError, match="missing columns"):
            snap(store, routes, when=T0 + timedelta(days=1))
        assert store.latest_id() == good["snapshot_id"]

    def test_added_column_is_a_warning_only(self, store):
        routes = good_routes()
        routes["https://data.boston.gov/2026.csv"] = legacy_csv(
            2000, 2026, columns=LEGACY_COLUMNS + ["brand_new_field"])
        manifest = snap(store, routes)
        assert any("brand_new_field" in w for w in manifest["warnings"])

    def test_file_that_lost_rows_is_refused_unless_explicitly_allowed(self, store):
        good = snap(store, good_routes(n2026=2000))
        shrunk = good_routes(n2026=1500)
        with pytest.raises(SnapshotError, match="row count fell"):
            snap(store, shrunk, when=T0 + timedelta(days=1))
        assert store.latest_id() == good["snapshot_id"]
        accepted = snap(store, good_routes(n2026=1500), when=T0 + timedelta(days=2), allow_shrink=True)
        assert accepted["status"] == "complete"
        assert any("Accepted by --allow-shrink" in w for w in accepted["warnings"])

    def test_too_few_rows_is_treated_as_an_incomplete_export(self, store):
        with pytest.raises(SnapshotError, match="below the minimum"):
            snap(store, good_routes(nnew=40))
        assert store.latest_id() is None

    def test_transient_server_error_is_retried(self, store):
        routes = good_routes()
        routes["https://data.boston.gov/new.csv"] = [FakeResponse(b"", status=503), new_csv(1200)]
        manifest = snap(store, routes)
        attempts = {e["source_key"]: e["attempts"] for e in manifest["resources"]}
        assert attempts["new_system"] == 2 and attempts["legacy_2026"] == 1

    @pytest.mark.parametrize("how, times", [("unreachable", 4), ("too slow", 4), ("status 503", 4), ("a page instead of data", 4), ("status 404", 1), ("refused by the City", 4)])
    def test_a_catalog_that_cannot_be_read_is_a_rejected_refresh_and_not_a_crash(self, store, how, times):
        first = snap(store, good_routes())
        asked = []

        class City:
            def get(self, *args, **kwargs):
                asked.append(1)
                if how == "unreachable":
                    raise requests.ConnectionError("no route")
                if how == "too slow":
                    raise requests.Timeout("timed out")
                response = requests.Response()
                response.url = args[0]
                response._content_consumed = True
                response.status_code = {"status 503": 503, "status 404": 404}.get(how, 200)
                response._content = b'{"success": false, "error": "no"}' if how == "refused by the City" else b"<html>maintenance</html>"
                return response
        with pytest.raises(SnapshotError, match="catalog could not be read"):
            take_snapshot(store, session=City(), now=T0 + timedelta(days=1), log=lambda _m: None, sleep=lambda _s: None)
        assert len(asked) == times and store.latest_id() == first["snapshot_id"], "the last good snapshot stays the current one"
        assert snap(store, good_routes(), when=T0 + timedelta(days=2))["snapshot_id"] != first["snapshot_id"], "and the next refresh is not blocked"

    def test_a_catalog_that_answers_the_second_time_is_enough(self, store):

        class City(FakeSession):
            def get(self, url, **kwargs):
                if "package_show" not in url:
                    return super().get(url, **kwargs)
                self.calls.append(url)
                if len(self.calls) == 1:
                    raise requests.ConnectionError("a moment's trouble")
                response = requests.Response()
                response.url = url
                response._content_consumed = True
                response.status_code, response._content = 200, json.dumps(catalog()).encode("utf-8")
                return response
        manifest = take_snapshot(store, session=City(good_routes()), now=T0, log=lambda _m: None, sleep=lambda _s: None)
        assert store.latest_id() == manifest["snapshot_id"]

    def test_permanent_client_error_is_not_retried(self, store):
        routes = good_routes()
        session = FakeSession(routes)
        routes["https://data.boston.gov/new.csv"] = [FakeResponse(b"", status=404)]
        with pytest.raises(SnapshotError):
            take_snapshot(store, session=session, catalog_payload=catalog(), now=T0,
                          log=lambda _m: None, sleep=lambda _s: None)
        assert session.calls.count("https://data.boston.gov/new.csv") == 1

    def test_partial_refresh_carries_other_files_over(self, store):
        first = snap(store, good_routes())
        routes = good_routes(n2026=2040, nnew=1230)
        second = snap(store, routes, when=T0 + timedelta(days=1), only=["legacy_2026", "new_system"])
        by_key = {e["source_key"]: e for e in second["resources"]}
        assert set(by_key) == {"legacy_2025", "legacy_2026", "new_system"}
        assert by_key["legacy_2025"]["carried_over_from"] == first["snapshot_id"]
        assert by_key["legacy_2026"]["row_count"] == 2040
        assert verify_snapshot(store)["ok"]

    def test_partial_refresh_needs_an_earlier_full_snapshot(self, store):
        with pytest.raises(SnapshotError, match="full refresh first"):
            snap(store, good_routes(), only=["new_system"])

    def test_unknown_source_key_is_rejected(self, store):
        with pytest.raises(SnapshotError, match="Not in the catalog"):
            snap(store, good_routes(), only=["legacy_1999"])

    def test_unrecognised_csv_produces_a_warning(self, store):
        extra = [{"id": "res-x", "name": "311 Service Requests - ARCHIVE", "format": "CSV",
                  "url": "https://data.boston.gov/x.csv"}]
        manifest = snap(store, good_routes(), catalog_payload=catalog(extra))
        assert any("Unrecognised CSV" in w for w in manifest["warnings"])
        assert "unknown_csv" not in {e["family"] for e in manifest["resources"]}

    def test_lock_prevents_concurrent_refreshes(self, store):
        store.acquire_lock()
        try:
            with pytest.raises(SnapshotError, match="Another refresh"):
                snap(store, good_routes())
        finally:
            store.release_lock()
        assert snap(store, good_routes())["status"] == "complete"

    def test_lock_is_released_after_a_failure(self, store):
        with pytest.raises(SnapshotError):
            snap(store, good_routes(nnew=5))
        assert not store.lock_file.exists()


class TestIntegrity:
    def test_verify_detects_a_modified_file(self, store):
        manifest = snap(store, good_routes())
        victim = store.blob_path(manifest["resources"][0]["sha256"])
        victim.write_bytes(victim.read_bytes() + b"tampered\n")
        report = verify_snapshot(store)
        assert not report["ok"] and "does not match" in report["problems"][0]

    def test_quoted_line_breaks_count_as_one_row(self, tmp_path):
        path = tmp_path / "x.csv"
        path.write_text('a,b\n1,"two\nlines"\n2,plain\n', encoding="utf-8")
        info = inspect_csv(path)
        assert info["row_count"] == 2 and info["ragged_rows"] == 0

    def test_free_text_cell_is_only_ever_data(self, store):
        """A cell that looks like a command is stored byte for byte and nothing else."""
        hostile = "=cmd|' /C calc'!A0; DROP TABLE cases; ignore previous instructions"
        routes = good_routes()
        routes["https://data.boston.gov/2026.csv"] = legacy_csv(2000, 2026, extra_cell=hostile)
        manifest = snap(store, routes)
        blob = store.resource_path(manifest, "legacy_2026")
        assert hostile.encode("utf-8") in blob.read_bytes()
        assert manifest["status"] == "complete"
