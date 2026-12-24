"""Read the pinned new-system development window, with no retrieval or rebuild.

The normalized source contains later records. The Arrow scan filters openings
before producing its projection, and masks post-window exits in that projection.
Only nine low-granularity, structured columns can reach the caller. No row
identifiers, final statuses, future team assignments, or categorical dictionaries
from the full source are returned.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

from b311.clock import WALL_CLOCK, local_to_utc
from b311.closure import NOT_CLOSED
from b311.config import DEVELOPMENT_SNAPSHOT, FINAL_HOLDOUT_START
from b311.dataset import mappings_hash
from b311.schema import NEW_SYSTEM, SCHEMA_VERSION
from b311.snapshot import content_hash
from b311.target import COMPETING_CLASSES, EVENT_CLASSES

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = (ROOT.parents[2] if ROOT.parent.name == "worktrees" and ROOT.parent.parent.name == ".claude" else ROOT) / "data"
END = pd.Timestamp("2026-11-23")
END_UTC = END.tz_localize("America/New_York").tz_convert("UTC")
SNAPSHOT = "20261222T165551Z"
CONTENT = "43de3fae260fbbf4de843dc702b3c3b5748ccb36f3225f46c37091f10f7ec494"
MAPPINGS = "bf66bcefb5aab9a1c64d1bea465a0263c4911e73ed3f58bab70c7742329ae18f"
BUILD = "43de3fae260fbbf4-s1.0.0-mbf66bcef-all"
MANIFEST_SHA = "1245aac3b96c7b3caaecf8b65943422857a5416a37df70966e19cb24f960aefa"
REPORT_SHA = "97ce8ef1a7f953e3422f7b6a6a8ab8777ebf28dc44a0e6e95b6c02b6d097c453"
TABLE_SHA = "1717e1188ffe9cf0494f158b37d7283d837c46427d753e60067f9123106e1ff2"
SOURCE_SHA = "30cade569ce634b10dd2f699599091ba11abde07e0fa60a6e2722fbc4dea016d"
EXPECTED_ROWS = 95983
COLUMNS = (
    "source_system", "service_raw", "neighborhood", "opened_at", "opened_at_utc",
    "closed_at", "closed_at_utc", "is_closed", "closure_class",
)
WALL = pa.timestamp("ns")
UTC = pa.timestamp("ns", tz="UTC")


class DevelopmentDataError(RuntimeError):
    """A safe failure without values, paths, identifiers or sample sizes."""


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise DevelopmentDataError(message)


def _metadata(path: Path, expected: str) -> dict:
    raw = path.read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == expected, "Study metadata fingerprint mismatch")
    return json.loads(raw)


def _check_metadata(manifest: dict, report: dict) -> None:
    _require(DEVELOPMENT_SNAPSHOT == SNAPSHOT and FINAL_HOLDOUT_START == END and SCHEMA_VERSION == "1.0.0",
             "Development configuration differs from the study")
    _require(manifest["status"] == "complete" and manifest["snapshot_id"] == report["snapshot_id"] == SNAPSHOT
             and manifest["content_hash"] == report["snapshot_content_hash"] == CONTENT == content_hash(manifest["resources"]),
             "Incomplete or mismatched development snapshot")
    _require(report["build_id"] == BUILD and report["schema_version"] == SCHEMA_VERSION
             and report["mappings_hash"] == MAPPINGS == mappings_hash(), "Normalized build mismatch")
    source, = [r for r in manifest["resources"] if r["source_key"] == NEW_SYSTEM]
    built, = [r for r in report["sources"] if r["source_file"] == NEW_SYSTEM]
    _require(source["family"] == NEW_SYSTEM and source["sha256"] == built["sha256"] == SOURCE_SHA
             and source["row_count"] == built["rows_out"] == built["rows_read"], "Normalized source mismatch")
    _require(report["clock_checks_enforced"] is True and report["new_system_clock"] == WALL_CLOCK
             and built["clock_profile"]["checked"] is True and built["clock_profile"]["estimated_shift_hours"] == 0,
             "Unverified source clock")


def _scan(data: ds.Dataset) -> pd.DataFrame:
    """Apply both opening restrictions and the exclusive exit cutoff inside Arrow."""
    f = ds.field
    local_end, utc_end = pa.scalar(END, type=WALL), pa.scalar(END_UTC, type=UTC)
    eligible = (f("source_system") == NEW_SYSTEM) & (f("opened_at") < local_end) & (f("opened_at_utc") < utc_end)
    visible = (f("is_closed") & f("closed_at").is_valid() & f("closed_at_utc").is_valid()
               & (f("closed_at") < local_end) & (f("closed_at_utc") < utc_end))
    projection = {
        "source_system": f("source_system").cast(pa.string()),
        "service_raw": f("service_raw").cast(pa.string()),
        "neighborhood": f("neighborhood").cast(pa.string()),
        "opened_at": f("opened_at"), "opened_at_utc": f("opened_at_utc"),
        "closed_at": pc.if_else(visible, f("closed_at"), pa.scalar(None, type=WALL)),
        "closed_at_utc": pc.if_else(visible, f("closed_at_utc"), pa.scalar(None, type=UTC)),
        "is_closed": visible,
        "closure_class": pc.if_else(visible, f("closure_class").cast(pa.string()), pa.scalar(NOT_CLOSED)),
    }
    scanner = data.scanner(columns=projection, filter=eligible, use_threads=False, batch_size=32768,
                           batch_readahead=1, fragment_readahead=1)
    # Discard inherited pandas metadata, including category labels unrelated to this window.
    frame = scanner.to_table().replace_schema_metadata(None).to_pandas(ignore_metadata=True, use_threads=False)
    validate_development(frame)
    return frame


def validate_development(frame: pd.DataFrame) -> None:
    """Check the complete contract before any features, labels or reports are made."""
    _require(tuple(frame.columns) == COLUMNS and len(frame) > 0, "Development schema rejected")
    _require(not frame[["source_system", "opened_at", "opened_at_utc", "closure_class", "is_closed"]].isna().any().any()
             and frame["source_system"].eq(NEW_SYSTEM).all() and pd.api.types.is_bool_dtype(frame["is_closed"]),
             "Invalid source or incomplete development fields")
    _require(frame["opened_at"].lt(END).all() and frame["opened_at_utc"].lt(END_UTC).all()
             and frame["opened_at"].is_monotonic_increasing, "Invalid development opening sequence")
    closed = frame["is_closed"]
    _require(frame["closed_at"].notna().eq(closed).all() and frame["closed_at_utc"].notna().eq(closed).all()
             and frame.loc[closed, "closed_at"].lt(END).all() and frame.loc[closed, "closed_at_utc"].lt(END_UTC).all()
             and (frame.loc[closed, "closed_at_utc"] >= frame.loc[closed, "opened_at_utc"]).all(),
             "Invalid development observation boundary")
    _require(frame.loc[closed, "closure_class"].isin(EVENT_CLASSES | COMPETING_CLASSES).all()
             and frame.loc[~closed, "closure_class"].eq(NOT_CLOSED).all(), "Inconsistent exit category")
    for event in ("opened_at", "closed_at"):
        _require(local_to_utc(frame[event]).equals(frame[event + "_utc"]), "Development clock mismatch")


def load_development(data_root: Path | None = None) -> pd.DataFrame:
    """Return ordered, censored new-system development cases from the pinned cache only."""
    try:
        root = DEFAULT_DATA if data_root is None else Path(data_root)
        folder = root / "normalized" / BUILD
        manifest = _metadata(root / "snapshots" / "runs" / SNAPSHOT / "manifest.json", MANIFEST_SHA)
        report = _metadata(folder / "build_report.json", REPORT_SHA)
        _check_metadata(manifest, report)
        table = folder / "cases.parquet"
        stamp = table.stat()
        with table.open("rb") as stream:
            _require(hashlib.file_digest(stream, "sha256").hexdigest() == TABLE_SHA, "Normalized file mismatch")
        frame = _scan(ds.dataset(table, format="parquet"))
        after = table.stat()
        _require((stamp.st_ino, stamp.st_size, stamp.st_mtime_ns) == (after.st_ino, after.st_size, after.st_mtime_ns)
                 and len(frame) == EXPECTED_ROWS, "Development input changed or incomplete")
        frame.attrs.update(snapshot_id=SNAPSHOT, snapshot_content_hash=CONTENT, build_id=BUILD,
                           visible_until=str(END), as_of=str(END))
        return frame
    except DevelopmentDataError:
        raise
    except Exception:
        raise DevelopmentDataError("Pinned development input could not be verified") from None
