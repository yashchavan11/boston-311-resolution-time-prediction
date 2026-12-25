"""Current-source evidence on controlled clocks, invented CSVs and fake transports only."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import json
from types import SimpleNamespace

import pandas as pd
import pytest
import requests

from b311 import catalog, snapshot
from b311.adapters.projected_snapshot import PROJECTION_VERSION
from b311.bundle import BundleError
from b311.clock import WALL_CLOCK
from b311.ops import cli, source_evidence as source
from b311.ops.store import OpsStore
from b311.raw_schema import NEW_SYSTEM_ARCHIVE_COLUMNS
from b311.schema import SCHEMA_VERSION
from tests.test_snapshot import FakeResponse, FakeSession, catalog as fake_catalog, good_routes, snap


UTC = timezone.utc
PUBLISHED = datetime(2026, 10, 21, 18, 59, 35, tzinfo=UTC)
START = PUBLISHED + timedelta(seconds=7)
RECEIVED = datetime(2026, 10, 21, 19, 1, tzinfo=UTC)
CREATED = datetime(2026, 10, 21, 19, 5, tzinfo=UTC)
EVENT = "2026-10-21 14:59:30"
NOW = CREATED + timedelta(minutes=1)


def fixture_source(*, started=START, published=PUBLISHED, retrieved=RECEIVED, event=EVENT, resource_id="res-new"):
    """A structurally realistic synthetic inventory for cross-module tests."""
    entry = {"source_key": "new_system", "family": "new_system", "resource_id": resource_id,
             "catalog_last_modified": published.replace(tzinfo=None).isoformat(), "download_host": source.HOST,
             "transfer_started_utc": (started + timedelta(seconds=1)).isoformat(), "retrieved_at_utc": retrieved.isoformat(),
             "projection_version": PROJECTION_VERSION, "schema": {"needs_review": False},
             "source_sha256": "a" * 64, "sha256": "b" * 64, "size_bytes": 2000, "source_size_bytes": 3000,
             "columns": list(NEW_SYSTEM_ARCHIVE_COLUMNS), "header": list(NEW_SYSTEM_ARCHIVE_COLUMNS)}
    inventory = {"dataset": {"dataset_name": source.DATASET, "dataset_id": "fixture-city"}, "resources": [entry],
                 "content_hash": snapshot.content_hash([entry]), "snapshot_id": started.strftime("%Y%m%dT%H%M%SZ"),
                 "status": "complete", "started_at_utc": started.isoformat(), "finished_at_utc": retrieved.isoformat()}
    report = {"new_system_clock": WALL_CLOCK, "clock_checks_enforced": True, "schema_version": SCHEMA_VERSION,
              "sources": [{"sha256": entry["sha256"]}], "mappings_hash": "e" * 64, "records_hash": "f" * 64,
              "snapshot_id": inventory["snapshot_id"], "snapshot_content_hash": inventory["content_hash"]}
    evidence = source.make(inventory, entry, report, pd.Timestamp(event))
    return inventory, {"snapshot_id": inventory["snapshot_id"], "snapshot_content_hash": inventory["content_hash"],
                       source.FIELD: evidence}


def fixture_manifest():
    _, provenance = fixture_source()
    return {"created_at_utc": CREATED.isoformat(), "data_cutoff": "2026-10-21 15:00:00", "provenance": provenance}


def test_cutoff_during_download_is_bounded_by_actual_receipt():
    manifest = fixture_manifest()
    proof = source.from_manifest(manifest, "d" * 64, now_utc=NOW)
    assert proof.published_utc == PUBLISHED and proof.retrieved_utc == RECEIVED
    assert START < proof.cutoff.replace(tzinfo=source.BOSTON).astimezone(UTC) < RECEIVED
    assert proof.resource_id not in repr(proof)


@pytest.mark.parametrize("field,wrong", [
    ("version", True), ("family", "legacy"), ("dataset_name", "unrelated"), ("dataset_id", ""),
    ("resource_id", " "), ("download_host", "different.invalid"), ("projection_version", False),
    ("clock", "utc"), ("clock_checked", 1), ("schema_version", "other"), ("columns_sha256", "9" * 64),
    ("started_at_utc", "2026-10-21T18:59:41Z"), ("catalog_published_utc", CREATED.isoformat()),
    ("retrieved_at_utc", "2026-10-21T18:59:52Z"), ("transfer_started_utc", "2026-10-21T18:59:34Z"),
    ("source_sha256", "short"), ("projected_sha256", "x" * 64), ("source_size_bytes", False),
    ("projected_size_bytes", -1), ("records_hash", "a"), ("mappings_hash", "b"),
    ("newest_event_boston_time", "2026-10-21 18:59:30"), ("extra", "unapproved"),
])
def test_bad_receipt_is_blocked(field, wrong):
    manifest = fixture_manifest()
    manifest["provenance"][source.FIELD][field] = wrong
    with pytest.raises(ValueError):
        source.from_manifest(manifest, "d" * 64, now_utc=NOW)


@pytest.mark.parametrize("key", ["example_history", "invented_resident_preview"])
def test_marked_example_never_certifies_real_data(key):
    manifest = fixture_manifest()
    manifest["provenance"][key] = True
    with pytest.raises(ValueError):
        source.from_manifest(manifest, "d" * 64, now_utc=NOW)


def test_publication_metadata_uses_utc_while_event_digits_keep_boston_time():
    assert source.utc("2026-10-21T18:59:35", catalog=True) == PUBLISHED
    assert source.utc("2026-10-21T14:59:35-04:00", catalog=True) == PUBLISHED
    with pytest.raises(ValueError):
        source.utc("2026-10-21T18:59:35")
    assert source.utc("2026-12-25T01:00:00Z").astimezone(source.BOSTON).day == 24
    assert source.utc("2026-07-25T04:00:00Z").astimezone(source.BOSTON).day == 25


@pytest.mark.parametrize("bad", ["http://data.boston.gov/raw", "https://other.invalid/file",
                                 "https://data.boston.gov.other.invalid/file", "https://data.boston.gov:8443/raw",
                                 "https://name@data.boston.gov/raw", "https://data.boston.gov/a#b",
                                 "https://data.boston.gov/\nraw", "https://data.boston.gov\\untrusted/file"])
def test_invalid_origin_is_refused_before_transport(bad):
    fake = FakeSession({})
    with pytest.raises(ValueError):
        catalog.city_get(fake, bad)
    assert fake.calls == []


def test_same_origin_redirect_is_allowed_but_cross_origin_or_partial_content_is_not():
    origin = "https://data.boston.gov"
    start, end = origin + "/test-only/start", origin + "/test-only/end"
    response = FakeResponse(b"", status=302)
    fake = FakeSession({start: response, end: b"fixture"})
    response.headers["Location"] = "/test-only/end"
    assert catalog.city_get(fake, start).url == end
    response.headers["Location"] = "//unapproved.invalid/anything"
    with pytest.raises(ValueError):
        catalog.city_get(fake, start)
    assert fake.calls == [start, end, start]
    with pytest.raises(ValueError):
        catalog.city_get(FakeSession({end: FakeResponse(b"partial", status=206)}), end)


class City(FakeSession):
    def __init__(self, before, after=None):
        routes = good_routes()
        live = before["result"]["resources"][2]["url"]
        self.live = live
        if live in routes:
            routes[live] = routes[live].replace(b"2026-11-01 09:00:00+00", b"2026-10-21 14:59:30+00")
        super().__init__(routes)
        self.catalogs = [before, after or before]

    def get(self, url, **kw):
        assert kw["allow_redirects"] is False
        if "package_show" not in url:
            return super().get(url, **kw)
        self.calls.append(url)
        response = requests.Response()
        response.status_code, response.url, response._content_consumed = 200, url, True
        response._content = json.dumps(self.catalogs.pop(0)).encode()
        return response


@pytest.fixture
def prior(tmp_path, monkeypatch):
    store = snapshot.SnapshotStore(tmp_path / "input")
    catalog = fake_catalog()
    item = catalog["result"]["resources"][2]
    item["last_modified"] = "2026-10-19T17:00:00"
    first = snap(store, good_routes(), when=START - timedelta(days=1), catalog_payload=catalog)
    # Hosted state has only previous inventories, not earlier input bytes.
    for entry in first["resources"]:
        store.blob_path(entry["sha256"]).unlink(missing_ok=True)
    item["last_modified"] = PUBLISHED.replace(tzinfo=None).isoformat()
    times = iter((START, START, START + timedelta(seconds=1), RECEIVED))
    monkeypatch.setattr(snapshot, "utc_now", lambda: next(times, CREATED))
    return store, catalog


def _capture(store, city):
    return snapshot.take_snapshot(store, only=["new_system"], verified_daily=True, session=city,
                                  sleep=lambda _: None, log=lambda _: None)


@pytest.mark.parametrize("damage", ["wrong-id", "duplicate", "foreign", "other-dataset", "future", "no-clock", "changed", "wrong-digest"])
def test_replaced_or_ambiguous_resource_cannot_advance_latest(prior, damage):
    store, before = prior
    initial = store.latest_id()
    result = before["result"]
    resource = result["resources"][2]
    after = deepcopy(before)
    if damage == "wrong-id":
        resource["id"] = "new-resource"
    if damage == "duplicate":
        result["resources"].append(resource.copy())
    if damage == "foreign":
        resource["url"] = "https://unapproved.invalid/replacement"
    if damage == "other-dataset":
        result["id"] = "unrelated"
    if damage == "future":
        resource["last_modified"] = CREATED.isoformat()
    if damage == "no-clock":
        resource["last_modified"] = None
    if damage == "changed":
        after["result"]["resources"][2]["last_modified"] = RECEIVED.isoformat()
    if damage == "wrong-digest":
        resource["hash"] = "0" * 64
    city = City(before, after)
    with pytest.raises(snapshot.SnapshotError):
        _capture(store, city)
    assert store.latest_id() == initial
    assert (city.live in city.calls) is (damage in {"changed", "wrong-digest"})


def test_a_new_legacy_year_never_changes_the_verified_daily_inputs(prior):
    store, before = prior
    prior_legacy = [r["resource_id"] for r in store.load_manifest()["resources"] if r["family"] == "legacy"]
    extra = {"name": "311 Service Requests - 2027", "id": "res-2027", "format": "CSV",
             "url": "https://data.boston.gov/test-only/unrequested"}
    before["result"]["resources"].append(extra)
    before["result"]["resources"][0]["name"] = "unlisted"
    fake = City(before)
    inventory = _capture(store, fake)
    retained = [r for r in inventory["resources"] if r["family"] == "legacy"]
    assert [r["resource_id"] for r in retained] == prior_legacy
    assert all(r["carried_over_from"] == inventory["previous_snapshot_id"] for r in retained)
    assert extra["url"] not in fake.calls and fake.calls.count(fake.live) == 1


def test_real_projector_and_normalizer_attach_a_private_verified_daily_receipt(prior, monkeypatch):
    store, before = prior
    manifest = _capture(store, City(before))
    entry = next(r for r in manifest["resources"] if r["family"] == "new_system")
    # The guard receives an invented development-only clock. Never look for a study record.
    checks = []
    monkeypatch.setattr(cli.holdout, "require_unlocked", lambda end, *args: checks.append(end))
    loaded = cli.load_snapshot(store, manifest["snapshot_id"], ["new_system"], fresh_manifest=manifest)
    assert checks and loaded.checks_verified and loaded.retrieved_at_utc == pd.Timestamp(RECEIVED).tz_localize(None)
    receipt = loaded.source_evidence
    assert receipt["newest_event_boston_time"] == EVENT and receipt["source_sha256"] == entry["source_sha256"]
    assert receipt["projected_sha256"] == hashlib.sha256(store.blob_path(entry["sha256"]).read_bytes()).hexdigest()
    assert receipt["clock"] == WALL_CLOCK and not {"raw", "url", "case_id", "row_count"} & set(receipt)
    loaded.cases.loc[0, "opened_at"] -= pd.Timedelta(minutes=1)
    monkeypatch.setattr(cli.pipeline, "build_bundle", lambda *a, **kw: pytest.fail("changed inputs reached assembly"))
    with pytest.raises(BundleError, match="source receipt"):
        cli.pipeline._build_and_check(OpsStore(store.root.parent / "ops"), loaded, model_version="fixture",
                                      trained=None, carry_from=None, recipe="service_curve_daily",
                                      now_utc=pd.Timestamp(CREATED).tz_localize(None))
    blob = store.blob_path(entry["sha256"])
    blob.write_bytes(blob.read_bytes()[::-1])
    monkeypatch.setattr(cli, "build_cases", lambda *a, **kw: pytest.fail("unverified input entered normalization"))
    with pytest.raises(snapshot.SnapshotError):
        cli.load_snapshot(store, manifest["snapshot_id"], ["new_system"], fresh_manifest=manifest)


def test_no_argument_daily_command_observes_the_catalog_twice_and_binds_the_selected_input(prior, monkeypatch):
    store, before = prior
    transport = City(before)
    observed = []
    monkeypatch.setattr(snapshot.requests, "Session", lambda: transport)
    monkeypatch.setattr(cli, "os", SimpleNamespace(environ={}))
    monkeypatch.setattr(cli, "ops_store", lambda: SimpleNamespace(paused=lambda: False))
    monkeypatch.setattr(cli, "snapshot_store", lambda: store)
    monkeypatch.setattr(cli, "salt", lambda _: b"fixture")
    monkeypatch.setattr(cli, "shown_policy", lambda _: None)
    monkeypatch.setattr(cli.holdout, "require_unlocked", lambda stamp, *_: observed.append(stamp))
    def accept(_store, current, **opts):
        assert current.source_evidence["resource_id"] == "res-new"
        assert current.source_evidence["retrieved_at_utc"] == snapshot.iso_utc(RECEIVED)
        assert current.source_evidence["started_at_utc"] == snapshot.iso_utc(START)
        assert opts["service_probe"] is None
        return {"alerts": {"open": []}}
    monkeypatch.setattr(cli.pipeline, "daily", accept)
    assert cli.main(["daily"]) == 0
    assert len(observed) == 1 and transport.catalogs == [] and len(transport.calls) == 3


@pytest.mark.parametrize("damage", ["repeated", "carried", "changed-hash", "other-receipt"])
def test_mismatched_or_carried_acquisition_fails_before_normalization(prior, monkeypatch, damage):
    store, before = prior
    manifest = _capture(store, City(before))
    path = store.runs / manifest["snapshot_id"] / "manifest.json"
    if damage == "repeated":
        manifest["resources"].append(manifest["resources"][-1].copy())
        manifest["content_hash"] = snapshot.content_hash(manifest["resources"])
    if damage == "carried":
        manifest["resources"][-1]["carried_over_from"] = "old"
    if damage == "changed-hash":
        manifest["content_hash"] = "0" * 64
    if damage == "other-receipt":
        manifest["started_at_utc"] = RECEIVED.isoformat()
    else:
        path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(cli, "build_cases", lambda *a, **kw: pytest.fail("unverified source entered normalization"))
    with pytest.raises(snapshot.SnapshotError):
        cli.load_snapshot(store, manifest["snapshot_id"], ["new_system"], fresh_manifest=manifest)


def test_an_unchanged_projection_cannot_certify_a_different_download():
    inventory, provenance = fixture_source()
    changed = inventory["resources"][0].copy()
    changed["source_sha256"] = "7" * 64
    assert snapshot.content_hash([changed]) == inventory["content_hash"]
    with pytest.raises(source.UnverifiedSource):
        source.require_resource(provenance[source.FIELD], changed)


def test_the_first_fresh_download_can_follow_a_pre_projection_inventory():
    current = catalog.parse_catalog(fake_catalog())
    old = {"dataset": {"dataset_name": current["dataset_name"], "dataset_id": current["dataset_id"]},
           "resources": [{"family": "new_system", "source_key": "new_system", "resource_id": "res-new"}]}
    assert source.continuity(current, old).resource_id == "res-new"
    old["resources"].append(old["resources"][0].copy())
    with pytest.raises(source.UnverifiedSource):
        source.continuity(current, old)
