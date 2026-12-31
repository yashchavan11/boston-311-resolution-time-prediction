"""Private provenance for newly witnessed daily City publications.

Pure validation only. The existing signed bundle covers these fields.
No network, file access, ambient clock, service credentials or raw rows.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import re
from zoneinfo import ZoneInfo

from b311.adapters.projected_snapshot import PROJECTION_VERSION, UTC_PROJECTION_VERSION
from b311.asof import cutoff_to_utc
from b311.clock import DAILY_UTC, WALL_CLOCK, check_publication_events
from b311.raw_schema import NEW_SYSTEM_ARCHIVE_COLUMNS
from b311.schema import SCHEMA_VERSION

HOST = "data.boston.gov"
TRANSFER_HOSTS = frozenset((HOST, "s3.amazonaws.com"))
LEGACY_NETLOCS = TRANSFER_HOSTS | {f"{domain}:443" for domain in TRANSFER_HOSTS}
DATASET = "311-service-requests"
FIELD = "daily_source"
# The catalog timestamp identifies an export, not its individual filings.
# Restrict the new reading to the exact official resource and its new era.
UTC_DATASET_ID = "8048697b-ad64-4bfc-b090-ee00169f2323"
UTC_RESOURCE_ID = "254adca6-64ab-4c5c-9fc0-a6da622be185"
UTC_EXPORT_BEGIN = datetime.fromisoformat("2026-12-31T16:57:32.329907+00:00")
BOSTON = ZoneInfo("America/New_York")
UTC = timezone.utc
_STAMP = r"[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?"
_OFFSET = r"(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
_FIXED = {
    "version": 1, "dataset_name": DATASET, "family": "new_system",
    "projection_version": PROJECTION_VERSION, "clock": WALL_CLOCK, "clock_checked": True,
    "schema_version": SCHEMA_VERSION,
    "columns_sha256": hashlib.sha256("\n".join(NEW_SYSTEM_ARCHIVE_COLUMNS).encode("ascii")).hexdigest(),
}
_DIGESTS = ("source_sha256", "projected_sha256", "mappings_hash", "records_hash")
_CLOCKS = ("catalog_published_utc", "started_at_utc", "transfer_started_utc", "retrieved_at_utc")
_FIELDS = set(_FIXED) | set(_DIGESTS) | set(_CLOCKS) | {
    "dataset_id", "resource_id", "download_host", "source_size_bytes", "projected_size_bytes", "newest_event_boston_time",
}


class UnverifiedSource(ValueError):
    """Never repeat a supplied catalog field, file name or value in diagnostics."""


def _check(ok):
    if not ok:
        raise UnverifiedSource("The daily source evidence could not be verified.")


def utc(value, *, catalog=False) -> datetime:
    """Only a naive CKAN modification stamp has an implicit UTC offset."""
    if isinstance(value, str):
        _check(re.fullmatch(_STAMP + _OFFSET + ("?" if catalog else ""), value))
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except (ValueError, OverflowError):
            raise UnverifiedSource("Invalid publication clock.") from None
    _check(isinstance(value, datetime))
    if catalog and value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    _check(value.utcoffset() is not None and (catalog or value.utcoffset() == timedelta(0)))
    return value.astimezone(UTC)


def catalog_time(value) -> str:
    return utc(value, catalog=True).isoformat().replace("+00:00", "Z")


def _local(value) -> datetime:
    _check(isinstance(value, str) and re.fullmatch(_STAMP.replace("{1,6}", "{1,9}"), value))
    return datetime.fromisoformat(value)


def _identifier(value):
    _check(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}", value))
    return value


def _hash(value):
    _check(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value))
    return value


def clock_contract(dataset_id, resource_id, catalog_stamp):
    """Select a clock before reading a row. Never try clocks until a check passes."""
    if utc(catalog_stamp, catalog=True) < UTC_EXPORT_BEGIN:
        return _FIXED.copy()
    _check(dataset_id == UTC_DATASET_ID and resource_id == UTC_RESOURCE_ID)
    return dict(_FIXED, version=2, projection_version=UTC_PROJECTION_VERSION, clock=DAILY_UTC)


def manifest_clock(snapshot, entry):
    contract = clock_contract(snapshot["dataset"]["dataset_id"], entry["resource_id"],
                              entry["catalog_last_modified"])
    _check(type(entry["projection_version"]) is int and entry["projection_version"] == contract["projection_version"])
    return contract["clock"]


def check_events(evidence, cases):
    """Run the absolute-timestamp checks on both normalization and staging."""
    if evidence["clock"] == DAILY_UTC:
        check_publication_events(cases["opened_at_utc"], cases["closed_at_utc"],
                                 utc(evidence["catalog_published_utc"]))


def continuity(catalog, previous):
    """Require the known dataset and unique live resource from the restored predecessor."""
    dataset = previous["dataset"]
    _check(catalog["dataset_name"] == dataset["dataset_name"] == DATASET)
    _check(_identifier(catalog["dataset_id"]) == dataset["dataset_id"])
    candidates = [r for r in catalog["resources"] if r.family == "new_system"]
    prior = [r for r in previous["resources"] if r.get("family") == "new_system"]
    _check(len(candidates) == len(prior) == 1 and prior[0]["source_key"] == "new_system")
    resource = candidates[0]
    _check(_identifier(resource.resource_id) == prior[0]["resource_id"])
    _check(sum(r.resource_id == resource.resource_id for r in catalog["resources"]) == 1)
    _check(sum(r.get("resource_id") == resource.resource_id for r in previous["resources"]) == 1)
    published = utc(resource.catalog_last_modified, catalog=True)
    if prior[0].get("catalog_last_modified"):
        _check(published >= utc(prior[0]["catalog_last_modified"], catalog=True))
    return resource


def make(snapshot, entry, report, newest_event):
    """Build an exact allowlist from a fresh projected input and checked normalization."""
    _check(snapshot["status"] == "complete" and snapshot["dataset"]["dataset_name"] == DATASET)
    _check(snapshot["snapshot_id"] == report["snapshot_id"] and snapshot["content_hash"] == report["snapshot_content_hash"])
    _check(entry["source_key"] == entry["family"] == "new_system" and "carried_over_from" not in entry)
    _check(entry["download_host"] in TRANSFER_HOSTS and entry["schema"]["needs_review"] is False)
    _check(all(tuple(entry[k]) == tuple(NEW_SYSTEM_ARCHIVE_COLUMNS) for k in ("header", "columns")))
    contract = clock_contract(snapshot["dataset"]["dataset_id"], entry["resource_id"],
                              entry["catalog_last_modified"])
    _check(type(entry["projection_version"]) is int and entry["projection_version"] == contract["projection_version"])
    _check(report["new_system_clock"] == contract["clock"] and report["clock_checks_enforced"] is True)
    _check(report["schema_version"] == SCHEMA_VERSION)
    _check(len(report["sources"]) == 1 and report["sources"][0]["sha256"] == entry["sha256"])
    evidence = {
        **contract, "dataset_id": snapshot["dataset"]["dataset_id"], "resource_id": entry["resource_id"],
        "download_host": entry["download_host"],
        "catalog_published_utc": catalog_time(entry["catalog_last_modified"]), "started_at_utc": snapshot["started_at_utc"],
        "transfer_started_utc": entry["transfer_started_utc"], "retrieved_at_utc": entry["retrieved_at_utc"],
        "source_sha256": entry["source_sha256"], "source_size_bytes": entry["source_size_bytes"],
        "projected_sha256": entry["sha256"], "projected_size_bytes": entry["size_bytes"],
        "mappings_hash": report["mappings_hash"], "records_hash": report["records_hash"],
        "newest_event_boston_time": str(newest_event),
    }
    validate(evidence, snapshot["snapshot_id"], snapshot["content_hash"])
    _check(utc(evidence["retrieved_at_utc"]) <= utc(snapshot["finished_at_utc"]))
    return evidence


def validate(evidence, snapshot_id, content_hash):
    _check(type(evidence) is dict and set(evidence) == _FIELDS)
    _check(evidence["download_host"] in TRANSFER_HOSTS)
    contract = clock_contract(evidence["dataset_id"], evidence["resource_id"], evidence["catalog_published_utc"])
    _check(all(type(evidence[k]) is type(v) and evidence[k] == v for k, v in contract.items()))
    _identifier(evidence["dataset_id"])
    _identifier(evidence["resource_id"])
    _hash(content_hash)
    for key in _DIGESTS:
        _hash(evidence[key])
    _check(all(type(evidence[k]) is int and evidence[k] > 0 for k in ("source_size_bytes", "projected_size_bytes")))
    published, start, transfer, received = (utc(evidence[k]) for k in _CLOCKS)
    _check(start.strftime("%Y%m%dT%H%M%SZ") == snapshot_id)
    _check(start <= transfer <= received and published <= transfer)
    event = _local(evidence["newest_event_boston_time"])
    exclusive = event.replace(second=0, microsecond=0) + timedelta(minutes=1)
    if contract["clock"] == DAILY_UTC:
        # The release key uses a local wall minute. It cannot faithfully
        # represent either occurrence of a repeated minute, or a skipped one.
        for local in (event, exclusive):
            _check(local.replace(tzinfo=BOSTON, fold=0).utcoffset() == local.replace(tzinfo=BOSTON, fold=1).utcoffset())
        # Reject even an event between publication and receipt. The
        # exclusive minute may round up after publication but not receipt.
        _check(cutoff_to_utc(evidence["newest_event_boston_time"]) <= published)
    # Rounding the newest event up must never extend beyond observation.
    _check(cutoff_to_utc(event) < cutoff_to_utc(exclusive) <= received)
    return published, received, exclusive


@dataclass(frozen=True, slots=True, repr=False)
class SourceProof:
    """Small in-memory result of a trusted reader. Never log or serialize it."""
    manifest_sha256: str
    snapshot_id: str
    resource_id: str
    published_utc: datetime
    retrieved_utc: datetime
    created_utc: datetime
    cutoff: datetime


def from_manifest(manifest, manifest_sha256, *, now_utc) -> SourceProof:
    """Called only after verifying the exact manifest bytes against the trusted pointer."""
    provenance = manifest["provenance"]
    _check(all(provenance.get(k, False) is False for k in ("example_history", "invented_resident_preview")))
    receipt = provenance[FIELD]
    published, received, cutoff = validate(receipt, provenance["snapshot_id"], provenance["snapshot_content_hash"])
    created = utc(manifest["created_at_utc"])
    _check(received <= created <= utc(now_utc) and _local(manifest["data_cutoff"]) == cutoff)
    return SourceProof(_hash(manifest_sha256), provenance["snapshot_id"], receipt["resource_id"],
                       published, received, created, cutoff)


def require_resource(evidence, entry):
    """A repeat download can have a later receipt, but must represent the same publication."""
    _check(entry["source_key"] == entry["family"] == "new_system" and "carried_over_from" not in entry)
    _check(entry["resource_id"] == evidence["resource_id"]
           and entry["download_host"] == evidence["download_host"] and evidence["download_host"] in TRANSFER_HOSTS)
    _check(catalog_time(entry["catalog_last_modified"]) == evidence["catalog_published_utc"])
    contract = clock_contract(evidence["dataset_id"], entry["resource_id"], entry["catalog_last_modified"])
    _check(type(entry["projection_version"]) is int and type(evidence["projection_version"]) is int
           and entry["projection_version"] == evidence["projection_version"] == contract["projection_version"]
           and evidence["clock"] == contract["clock"])
    _check(entry["schema"]["needs_review"] is False and tuple(entry["columns"]) == tuple(NEW_SYSTEM_ARCHIVE_COLUMNS))
    for key, field in (("source_sha256", "source_sha256"), ("source_size_bytes", "source_size_bytes"),
                       ("sha256", "projected_sha256"), ("size_bytes", "projected_size_bytes")):
        _check(type(entry[key]) is type(evidence[field]) and entry[key] == evidence[field])
