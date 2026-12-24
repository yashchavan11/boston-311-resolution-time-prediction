"""Column layouts of the City's raw CSV files, as observed on 2026-12-22.

There are two layouts ("families"):

* ``legacy``      one file per calendar year, 2011 onwards, 30 columns.
* ``new_system``  a single file for the system that replaced it, 28 columns.

These lists are used to detect schema changes when a new snapshot is taken.
A missing column is an error (downstream code would silently lose a field).
An extra column is recorded as a warning, since the City adding a field
does not break anything we already read.
"""

from __future__ import annotations

from typing import Dict, List

# The datastore adds this surrogate row number. It is not part of the data.
DATASTORE_ROW_ID = "_id"

LEGACY_COLUMNS: List[str] = [
    "case_enquiry_id",
    "open_dt",
    "sla_target_dt",
    "closed_dt",
    "on_time",
    "case_status",
    "closure_reason",
    "case_title",
    "subject",
    "reason",
    "type",
    "queue",
    "department",
    "submitted_photo",
    "closed_photo",
    "location",
    "fire_district",
    "pwd_district",
    "city_council_district",
    "police_district",
    "neighborhood",
    "neighborhood_services_district",
    "ward",
    "precinct",
    "location_street_name",
    "location_zipcode",
    "latitude",
    "longitude",
    "geom_4326",
    "source",
]

NEW_SYSTEM_COLUMNS: List[str] = [
    "case_id",
    "open_date",
    "case_topic",
    "service_name",
    "assigned_department",
    "assigned_team",
    "case_status",
    "closure_reason",
    "closure_comments",
    "close_date",
    "target_close_date",
    "on_time",
    "report_source",
    "full_address",
    "street_number",
    "street_name",
    "zip_code",
    "neighborhood",
    "public_works_district",
    "city_council_district",
    "fire_district",
    "police_district",
    "ward",
    "precinct",
    "submitted_photo",
    "closed_photo",
    "longitude",
    "latitude",
]

# These names mirror the separate private collector's 22-column policy.
# Changes to the source layout must never expand the retention list.
NEW_SYSTEM_ARCHIVE_COLUMNS = (
    "case_id", "open_date", "case_topic", "service_name", "assigned_department", "assigned_team",
    "case_status", "closure_reason", "close_date", "target_close_date", "on_time", "report_source",
    "zip_code", "neighborhood", "public_works_district", "city_council_district",
    "fire_district", "police_district", "ward", "precinct", "longitude", "latitude",
)
NEW_SYSTEM_EXCLUDED_COLUMNS = (
    "closure_comments", "full_address", "street_number", "street_name", "submitted_photo", "closed_photo",
)
# Coordinates provide a presence flag only. The adapter never reads photo links,
# whether a target was met, or the precinct.
NEW_SYSTEM_ADAPTER_COLUMNS = tuple(c for c in NEW_SYSTEM_ARCHIVE_COLUMNS if c not in {"on_time", "precinct"})

EXPECTED_COLUMNS: Dict[str, List[str]] = {
    "legacy": LEGACY_COLUMNS,
    "new_system": NEW_SYSTEM_COLUMNS,
}

# Smallest plausible file. A year of legacy data has 100K-290K rows. Anything
# far below this means a truncated or empty export, not a quiet year.
MIN_ROWS: Dict[str, int] = {"legacy": 1_000, "new_system": 1_000}


def normalise_header(header: List[str]) -> List[str]:
    """Lower-case, strip and drop the datastore row id from a CSV header."""
    cleaned = [h.strip().lstrip("\ufeff").lower() for h in header]
    return [h for h in cleaned if h != DATASTORE_ROW_ID]


def compare_header(family: str, header: List[str]) -> Dict[str, List[str]]:
    """Return which expected columns are missing and which columns are new."""
    expected = EXPECTED_COLUMNS[family]
    got = normalise_header(header)
    return {
        "missing": [c for c in expected if c not in got],
        "unexpected": [c for c in got if c not in expected],
    }
