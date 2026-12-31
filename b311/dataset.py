"""Build the normalised case table from a snapshot.

One snapshot in, one table out. The output folder is named after the
snapshot's content hash, the schema version and a hash of the mapping
tables, so the same inputs always land in the same place and a change to
any of the three produces a new, separate build.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from b311.adapters import adapt_legacy, adapt_new_system
from b311.adapters.common import MAPPINGS_DIR
from b311.adapters.projected_snapshot import UTC_PROJECTION_VERSION
from b311.clock import DAILY_UTC, WALL_CLOCK
from b311.schema import COLUMNS, SCHEMA_VERSION, validate
from b311.snapshot import DEFAULT_STORE, PROJECT_ROOT, SnapshotStore

DEFAULT_OUT = PROJECT_ROOT / "data" / "normalized"

_CATEGORY_COLUMNS = [name for name, (kind, _) in COLUMNS.items() if kind == "category"]
_COMPACT_STRINGS = [
    "service_raw", "service_group_raw", "subject_raw", "department_raw", "team_raw",
    "channel_raw", "neighborhood_raw", "neighborhood", "neighborhood_group", "zip_code",
    "ward", "police_district", "public_works_district", "city_council_district", "fire_district",
]


def mappings_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(MAPPINGS_DIR.glob("*.csv")):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def records_hash(cases: pd.DataFrame, *, clock_reading: str = WALL_CLOCK) -> str:
    """Order-independent fingerprint of the records in a normalised table."""
    view = cases[["case_key", "opened_at", "closed_at", "closure_class", "service_raw", "neighborhood_raw"]].copy()
    for column in ("closure_class", "service_raw", "neighborhood_raw", "case_key"):
        view[column] = view[column].astype("object")
    if clock_reading == DAILY_UTC:
        # Equal local labels can be different absolute instants in the
        # repeated fall hour. Bind them without changing earlier receipts.
        for column in ("opened_at_utc", "closed_at_utc"):
            values = cases[column]
            if not isinstance(values.dtype, pd.DatetimeTZDtype) or str(values.dt.tz) != "UTC":
                raise ValueError("A daily UTC event lost its time zone")
            view[column] = values.astype("datetime64[ns, UTC]")
        view["target_at"] = cases["target_at"]
        view["is_closed"] = cases["is_closed"]
    row_hashes = pd.util.hash_pandas_object(view, index=False)
    return hashlib.sha256(row_hashes.sort_values().to_numpy().tobytes()).hexdigest()


def build_id(manifest: Dict[str, Any], sources: Optional[List[str]] = None, new_system_clock: str = WALL_CLOCK) -> str:
    scope = "all" if not sources else hashlib.sha256(",".join(sorted(sources)).encode()).hexdigest()[:6]
    suffix = "" if new_system_clock == WALL_CLOCK else f"-clock_{new_system_clock}"
    return f"{manifest['content_hash'][:16]}-s{SCHEMA_VERSION}-m{mappings_hash()[:8]}-{scope}{suffix}"


def build_cases(
    store: Optional[SnapshotStore] = None,
    snapshot_id: Optional[str] = None,
    sources: Optional[List[str]] = None,
    out_root: Path = DEFAULT_OUT,
    force: bool = False,
    log=print,
    new_system_clock: str = WALL_CLOCK,
    enforce_clock_checks: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Normalise every requested source of a snapshot. Returns (cases, report).

    Historical files retain their original clock. A verified version-two
    source uses only its own UTC convention and always runs fresh checks.
    Unchecked historical sensitivity runs cannot certify a daily source.
    """
    if new_system_clock not in (WALL_CLOCK, DAILY_UTC) and enforce_clock_checks:
        raise ValueError("the alternative clock reading fails the clock checks by design; pass enforce_clock_checks=False")
    store = store or SnapshotStore(DEFAULT_STORE)
    manifest = store.load_manifest(snapshot_id)
    entries = [r for r in manifest["resources"] if r.get("family") == "new_system"
               and (not sources or r.get("source_key") in sources)]
    if new_system_clock == DAILY_UTC or any(r.get("projection_version") == UTC_PROJECTION_VERSION for r in entries):
        from b311.ops.source_evidence import manifest_clock
        if (new_system_clock != DAILY_UTC or enforce_clock_checks is not True
                or sources != ["new_system"] or len(entries) != 1
                or "carried_over_from" in entries[0] or "transfer_started_utc" not in entries[0]
                or manifest_clock(manifest, entries[0]) != DAILY_UTC):
            raise ValueError("The UTC export requires a checked, fresh single-source inventory")
    out_dir = Path(out_root) / build_id(manifest, sources, new_system_clock)
    table_path = out_dir / "cases.parquet"
    report_path = out_dir / "build_report.json"
    if new_system_clock != DAILY_UTC and table_path.exists() and report_path.exists() and not force:
        return pd.read_parquet(table_path), json.loads(report_path.read_text(encoding="utf-8"))

    frames: List[pd.DataFrame] = []
    per_source: List[Dict[str, Any]] = []
    for entry in manifest["resources"]:
        key = entry["source_key"]
        if sources and key not in sources:
            continue
        path = store.blob_path(entry["sha256"])
        if entry["family"] == "legacy":
            cases, report = adapt_legacy(path, key, enforce_clock_checks=enforce_clock_checks)
        elif entry["family"] == "new_system":
            cases, report = adapt_new_system(path, key, clock_reading=new_system_clock, enforce_clock_checks=enforce_clock_checks)
        else:
            continue
        if report["rows_out"] != entry["row_count"]:
            raise ValueError("The adapter and snapshot row counts do not agree")
        report["sha256"] = entry["sha256"]
        log(f"  normalised {key}: row count verified")
        frames.append(cases)
        per_source.append(report)

    if not frames:
        raise ValueError("no sources selected")
    table = pd.concat(frames, ignore_index=True)
    table = table.sort_values(["source_system", "opened_at", "case_id"], kind="mergesort").reset_index(drop=True)
    for column in _CATEGORY_COLUMNS + _COMPACT_STRINGS:
        table[column] = table[column].astype("category")
    summary = validate(table)

    build_report = {
        "build_id": out_dir.name,
        "snapshot_id": manifest["snapshot_id"],
        "snapshot_content_hash": manifest["content_hash"],
        "schema_version": SCHEMA_VERSION,
        "new_system_clock": new_system_clock,
        "clock_checks_enforced": enforce_clock_checks,
        "mappings_hash": mappings_hash(),
        "records_hash": records_hash(table, clock_reading=new_system_clock),
        "summary": summary,
        "sources": per_source,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = table_path.with_suffix(".parquet.tmp")
    table.to_parquet(tmp, index=False)
    tmp.replace(table_path)
    report_path.write_text(json.dumps(build_report, indent=1, default=str), encoding="utf-8")
    return table, build_report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Normalise a snapshot into the shared case schema.")
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE)
    parser.add_argument("--snapshot", help="snapshot id (default: LATEST)")
    parser.add_argument("--sources", nargs="*", help="limit to these source keys")
    parser.add_argument("--force", action="store_true", help="rebuild even if cached")
    args = parser.parse_args(argv)
    table, report = build_cases(SnapshotStore(args.store), args.snapshot, args.sources, force=args.force)
    print(f"Verified build {report['build_id']}, fingerprint {report['records_hash'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
