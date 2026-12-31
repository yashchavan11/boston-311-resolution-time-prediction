"""Two publication clocks, one immutable raw projection. All inputs are invented."""
from datetime import datetime, timedelta, timezone
from io import BytesIO

import pandas as pd
import pytest

from b311 import clock, dataset, schema, snapshot
from b311.adapters import adapt_new_system
from b311.adapters.projected_snapshot import (
    PROJECTION_VERSION, UTC_PROJECTION_VERSION, ProjectionError, project_new_system,
)
from b311.bundle import BundleError, load_bundle
from b311.ops import cli, pipeline, source_evidence as evidence
from b311.ops.store import OpsStore
from b311.raw_schema import NEW_SYSTEM_ARCHIVE_COLUMNS
from tests.test_adapters import new_row
from tests.test_approved_recount import signed
from tests.test_snapshot import catalog, good_routes, snap
from tests.test_source_evidence import City, _capture, fixture_source
from tests.test_source_projection import encode


UTC = timezone.utc
PUBLISHED = evidence.UTC_EXPORT_BEGIN
NOW = PUBLISHED.replace(microsecond=0) + timedelta(minutes=15)


def openings(start="2026-12-18", days=10, offset=5, per_day=650):
    for d in range(days):
        for hour, share in enumerate(clock.REFERENCE_HOUR_SHARES):
            for i in range(round(share * per_day)):
                yield pd.Timestamp(start) + pd.Timedelta(days=d, hours=hour + offset, minutes=i % 60)


@pytest.fixture(scope="module")
def new_file():
    rows = [
        # Both ends are in different occurrences of 01:00–01:59 on the same day.
        new_row("BCS-90000001", "2026-11-01 05:55:00.123+00", "2026-11-01 06:10:00.123+00",
                target_close_date="2026-11-01 07:10:00+00"),
        new_row("BCS-90000002", "2026-03-08 06:55:00+00", "2026-03-08 07:15:00+00"),
        new_row("BCS-90000003", "2026-11-01 06:10:00+00", "2026-11-01 05:55:00+00"),
        new_row("BCS-90000004", "2026-12-31 16:50:00.123+00"),
    ]
    for i in range(22):
        rows.append(new_row(f"BCS-{80000000 + i}", f"2026-12-31 15:{i:02d}:00+00", f"2026-12-31 16:{i:02d}:00+00"))
    rows.extend(new_row(f"BCS-{n:08d}", instant.strftime("%Y-%m-%d %H:%M:%S+00"))
                for n, instant in enumerate(openings(), 10000000))
    for n, t in enumerate(openings(start="2026-08-03", days=78, offset=4, per_day=42)):
        rows.append(new_row(f"BCS-{60000000 + n}", t.strftime("%Y-%m-%d %H:%M:%S+00"),
                            (t + pd.Timedelta(hours=n % 50 + 2)).strftime("%Y-%m-%d %H:%M:%S+00")))
    return encode(rows)


def project(raw, **kwargs):
    reduced = BytesIO()
    facts = project_new_system(BytesIO(raw), reduced, **kwargs)
    return facts, reduced.getvalue()


@pytest.fixture
def fresh(tmp_path, monkeypatch, new_file):
    prior = snapshot.SnapshotStore(tmp_path / "store")
    payload = catalog()
    payload["result"]["id"] = evidence.UTC_DATASET_ID
    r = payload["result"]["resources"][2]
    r["id"] = evidence.UTC_RESOURCE_ID
    snap(prior, good_routes(), when=PUBLISHED - timedelta(days=1), catalog_payload=payload)
    r["last_modified"] = PUBLISHED.replace(tzinfo=None).isoformat()
    r["size"] = len(new_file)
    city = City(payload)
    city.routes[city.live] = new_file
    monkeypatch.setattr(snapshot, "utc_now", lambda: NOW)
    return prior, city


def test_utc_projection_does_not_change_csv_values(new_file):
    facts, output = project(new_file, daily_utc=True)
    assert facts["projection_version"] == UTC_PROJECTION_VERSION
    assert tuple(facts["columns"]) == NEW_SYSTEM_ARCHIVE_COLUMNS and len(facts["columns"]) == 22
    assert b"2026-11-01 05:55:00.123+00" in output and b"2026-11-01 06:10:00.123+00" in output
    assert facts["source_size_bytes"] == len(new_file) and facts["size_bytes"] == len(output)
    with pytest.raises(ProjectionError):
        project(new_file)  # older path cannot silently accept this change


@pytest.mark.parametrize("damaged", [
    b"2026-12-31 16:50:00.123", b"2026-12-31 16:50:00.123Z",
    b"2026-12-31 16:50:00.123-05", b"2026-12-31 26:50:00+00",
])
def test_new_daily_contract_still_rejects_invalid_time_labels(new_file, damaged):
    sink = BytesIO()
    with pytest.raises(ProjectionError):
        project_new_system([new_file.replace(b"2026-12-31 16:50:00.123+00", damaged)], sink, daily_utc=True)
    assert sink.getvalue() == b""


@pytest.mark.parametrize("wrong", [1, "utc", None])
def test_projection_clock_request_is_strict(new_file, wrong):
    with pytest.raises(ProjectionError):
        project(new_file, daily_utc=wrong)


def test_real_instants_survive_both_clock_changes(tmp_path, new_file):
    path = tmp_path / "generated.csv"
    path.write_bytes(project(new_file, daily_utc=True)[1])
    table, report = adapt_new_system(path, clock_reading=clock.DAILY_UTC)
    schema.validate(table)
    assert report["clock_reading"] == clock.DAILY_UTC
    autumn, spring, broken = [table.iloc[i] for i in range(3)]
    assert autumn.closed_at < autumn.opened_at and autumn.is_closed
    assert autumn.closed_at_utc - autumn.opened_at_utc == pd.Timedelta(minutes=15)
    assert autumn.target_at == pd.Timestamp("2026-11-01 02:10")
    assert spring.closed_at - spring.opened_at == pd.Timedelta(minutes=80)
    assert spring.closed_at_utc - spring.opened_at_utc == pd.Timedelta(minutes=20)
    assert not broken.is_closed and pd.isna(broken.closed_at_utc)
    assert broken.date_problem == "closed_before_opened"
    with pytest.raises(clock.ClockError):
        adapt_new_system(path, clock_reading=clock.DAILY_UTC, enforce_clock_checks=False)
    with pytest.raises(clock.ClockError):
        adapt_new_system(path, clock_reading=clock.TRUE_UTC)


def utc(values):
    return pd.Series(pd.to_datetime(list(values), utc=True))


def test_an_old_local_file_cannot_be_relabelled_as_utc():
    with pytest.raises(clock.ClockError):
        clock.check_daily_utc(utc(openings(offset=0)))


def test_reject_new_mixed_clock_even_when_old_history_overwhelms_it():
    earlier = list(openings("2026-11-10", days=30, per_day=2400))
    recent = list(openings("2026-12-18", offset=0))
    mixed = utc(earlier + recent)
    assert clock.check_clock_profile(mixed.dt.tz_convert(clock.BOSTON_TZ).dt.tz_localize(None), "test")["checked"]
    with pytest.raises(clock.ClockError):
        clock.check_daily_utc(mixed)


def test_small_or_undated_utc_file_provides_insufficient_evidence():
    values = utc(openings())
    for bad in (values[:20], values.dt.tz_localize(None), values.mask(values.index == 0)):
        with pytest.raises(clock.ClockError):
            clock.check_daily_utc(bad)
    assert clock.check_daily_utc(utc(openings("2026-06-02", offset=4)))["checked"]


def test_verified_utc_delivery_binds_identity_and_derived_clocks(fresh):
    prior, city = fresh
    manifest = _capture(prior, city)
    entry, = [r for r in manifest["resources"] if r["family"] == "new_system"]
    assert entry["projection_version"] == UTC_PROJECTION_VERSION
    assert not city.catalogs and city.calls.count(city.live) == 1
    source = cli._verified_daily_snapshot(prior, manifest)
    proof = source.source_evidence
    assert source.checks_verified and proof["clock"] == clock.DAILY_UTC
    assert proof["version"] == 2 and proof["projection_version"] == UTC_PROJECTION_VERSION
    assert source.data_end == pd.Timestamp("2026-12-31 11:50:00.123")
    published, received, cutoff = evidence.validate(proof, source.snapshot_id, source.content_hash)
    assert published == PUBLISHED and received == NOW
    assert cutoff == datetime(2026, 12, 31, 11, 51)
    evidence.require_resource(proof, entry)
    for key, wrong in (("clock", clock.WALL_CLOCK), ("clock", clock.TRUE_UTC), ("version", 1),
                       ("projection_version", PROJECTION_VERSION), ("projection_version", True),
                       ("catalog_published_utc", (PUBLISHED - timedelta(microseconds=1)).isoformat()),
                       ("dataset_id", "unreviewed"), ("resource_id", "res-new")):
        with pytest.raises(evidence.UnverifiedSource):
            evidence.validate(dict(proof, **{key: wrong}), source.snapshot_id, source.content_hash)
    with pytest.raises(evidence.UnverifiedSource):
        evidence.require_resource(proof, dict(entry, projection_version=PROJECTION_VERSION))
    with pytest.raises(snapshot.SnapshotError):
        cli._normalized(prior, source.snapshot_id, ["new_system"], fresh_manifest=None)


def test_clock_binding_is_chosen_before_resource_download(fresh):
    prior, city = fresh
    item = city.catalogs[0]["result"]["resources"][2]
    item["id"] = "unknown"
    with pytest.raises((snapshot.SnapshotError, evidence.UnverifiedSource)):
        _capture(prior, city)
    assert city.live not in city.calls


def test_legacy_inventory_cannot_opt_in_to_verified_utc(fresh, tmp_path):
    prior, _ = fresh
    with pytest.raises(ValueError):
        dataset.build_cases(prior, sources=["new_system"], out_root=tmp_path / "derived", new_system_clock=clock.DAILY_UTC)


def test_future_clock_is_refused_after_conversion(fresh, new_file):
    prior, city = fresh
    city.routes[city.live] = new_file.replace(b"2026-12-31 16:50:00.123+00", b"2026-12-31 22:50:00.123+00")
    manifest = _capture(prior, city)
    with pytest.raises(snapshot.SnapshotError):
        cli._verified_daily_snapshot(prior, manifest)


@pytest.mark.parametrize("key", ["resource", "dataset"])
def test_identity_must_be_official_even_with_consistent_predecessor(tmp_path, monkeypatch, key):
    store = snapshot.SnapshotStore(tmp_path / "store")
    body = catalog()
    body["result"]["id"] = "other" if key == "dataset" else evidence.UTC_DATASET_ID
    item = body["result"]["resources"][2]
    item["id"] = "other" if key == "resource" else evidence.UTC_RESOURCE_ID
    snap(store, good_routes(), when=PUBLISHED - timedelta(days=1), catalog_payload=body)
    item["last_modified"] = PUBLISHED.replace(tzinfo=None).isoformat()
    city = City(body)
    monkeypatch.setattr(snapshot, "utc_now", lambda: NOW)
    with pytest.raises((snapshot.SnapshotError, evidence.UnverifiedSource)):
        _capture(store, city)
    assert city.live not in city.calls


@pytest.mark.parametrize("mode,checks", [(clock.WALL_CLOCK, True), (clock.WALL_CLOCK, False),
                                        (clock.TRUE_UTC, False), (clock.DAILY_UTC, False)])
def test_relabelled_v2_never_reaches_cache_or_blob(fresh, tmp_path, monkeypatch, mode, checks):
    store, city = fresh
    _capture(store, city)
    monkeypatch.setattr(dataset, "build_id", lambda *args, **kwargs: pytest.fail("unverified cache path"))
    with pytest.raises(ValueError):
        dataset.build_cases(store, sources=["new_system"], new_system_clock=mode, enforce_clock_checks=checks,
                            out_root=tmp_path / "unused")


def test_premature_event_between_publication_and_download_is_rejected(fresh, new_file):
    store, city = fresh
    city.routes[city.live] = new_file.replace(b"2026-12-31 16:50:00.123+00", b"2026-12-31 17:02:00.123+00")
    manifest = _capture(store, city)
    with pytest.raises(snapshot.SnapshotError):
        cli._verified_daily_snapshot(store, manifest)


@pytest.mark.parametrize("change", ["open", "close", "both"])
def test_recent_events_cannot_revert_to_local_time_without_detection(change):
    current = pd.Series(pd.date_range(end=PUBLISHED - timedelta(minutes=1), periods=30, freq="min", tz="UTC"))
    stale = current - pd.Timedelta(hours=5)
    clock.check_publication_events(current, current, PUBLISHED)
    with pytest.raises(clock.ClockError):
        clock.check_publication_events(stale if change != "close" else current,
                                       stale if change != "open" else current, PUBLISHED)


def test_events_need_distinct_times_and_no_future_timestamp():
    current = pd.Series(pd.date_range(end=PUBLISHED, periods=20, freq="min", tz="UTC"))
    repeated = pd.Series([PUBLISHED] * 3000)
    for bad in (repeated, current + pd.Timedelta(nanoseconds=1), current.dt.tz_localize(None)):
        with pytest.raises(clock.ClockError):
            clock.check_publication_events(current, bad, PUBLISHED)


def test_original_source_evidence_remains_v1():
    inventory, provenance = fixture_source()
    proof = provenance[evidence.FIELD]
    assert (proof["version"], proof["projection_version"], proof["clock"]) == (1, 1, clock.WALL_CLOCK)
    evidence.validate(proof, inventory["snapshot_id"], inventory["content_hash"])
    evidence.require_resource(proof, inventory["resources"][0])


@pytest.mark.parametrize("event,published,ok", [
    ("2027-11-07 01:20:00", "2027-11-07T05:30:00Z", False),
    ("2027-11-07 01:20:00", "2027-11-07T06:30:00Z", False),
    ("2027-11-07 00:59:00", "2027-11-07T05:30:00Z", False),
    ("2027-03-14 01:59:30", "2027-03-14T07:10:00Z", False),
    ("2027-03-14 03:00:00", "2027-03-14T07:10:00Z", True),
    ("2026-12-31 11:57:32.329907001", "2026-12-31T16:57:32.329907Z", False),
    ("2026-12-31 11:57:32.329907", "2026-12-31T16:57:32.329907Z", True),
])
def test_unrepresentable_cutoff_and_exact_publication_boundary(event, published, ok):
    inventory, proof = fixture_source()
    received = datetime.fromisoformat(published).replace(microsecond=0) + timedelta(minutes=5)
    record = dict(proof[evidence.FIELD], clock=clock.DAILY_UTC, version=2,
                  projection_version=UTC_PROJECTION_VERSION, dataset_id=evidence.UTC_DATASET_ID,
                  resource_id=evidence.UTC_RESOURCE_ID, newest_event_boston_time=event, catalog_published_utc=published,
                  started_at_utc=received.isoformat(), transfer_started_utc=received.isoformat(),
                  retrieved_at_utc=received.isoformat())
    args = record, received.strftime("%Y%m%dT%H%M%SZ"), inventory["content_hash"]
    if ok:
        assert evidence.validate(*args)[0] == datetime.fromisoformat(published)
    else:
        with pytest.raises(evidence.UnverifiedSource):
            evidence.validate(*args)


def test_utc_staging_binds_folds_and_preserves_existing_trees(fresh, signed, tmp_path):
    prior, city = fresh
    manifest = _capture(prior, city)
    observed = cli._verified_daily_snapshot(prior, manifest)
    incumbent = load_bundle(signed[1])
    store = OpsStore(tmp_path / "runtime")
    params = dict(model_version=incumbent.model_version, trained=None, carry_from=incumbent,
                  recipe=None, now_utc=pd.Timestamp(NOW).tz_localize(None), evaluation={},
                  policy=incumbent.options["release_policy"])
    folder, current = pipeline._build_and_check(store, observed, **params)
    verified = load_bundle(store.path("bundles") / folder, current.manifest_sha256)
    assert verified.trees_text == incumbent.trees_text
    assert verified.manifest["provenance"][evidence.FIELD] == observed.source_evidence
    assert verified.evaluation == {}
    earlier = dataset.records_hash(observed.cases)
    for column, jump in (("opened_at_utc", 1), ("closed_at_utc", -1)):
        table = observed.cases
        pos, = table.index[table.case_id == "BCS-90000001"]
        initial = table.at[pos, column]
        table.at[pos, column] += pd.Timedelta(hours=jump)
        assert dataset.records_hash(table) == earlier
        assert dataset.records_hash(table, clock_reading=clock.DAILY_UTC) != observed.source_evidence["records_hash"]
        with pytest.raises(BundleError):
            pipeline._build_and_check(store, observed, **params)
        table.at[pos, column] = initial


@pytest.mark.parametrize("label", [None, clock.WALL_CLOCK, clock.TRUE_UTC])
def test_v2_rejects_missing_or_wrong_normalization_clock(fresh, monkeypatch, label):
    prior, city = fresh
    manifest = _capture(prior, city)
    original = cli.build_cases

    def changed(*args, **kwargs):
        cases, report = original(*args, **kwargs)
        report.pop("new_system_clock")
        if label is not None:
            report["new_system_clock"] = label
        return cases, report

    monkeypatch.setattr(cli, "build_cases", changed)
    with pytest.raises(snapshot.SnapshotError):
        cli._verified_daily_snapshot(prior, manifest)
