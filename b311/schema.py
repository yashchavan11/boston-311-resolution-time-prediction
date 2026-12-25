"""The shared case schema: one row per case, the same columns for both systems.

Version history
---------------
1.0.0  First version. Identity is (source_system, case_id). All times are
       Boston wall-clock (naive) with a UTC twin for arithmetic. Street
       address, coordinates, photo links and free-text fields are not
       carried: the product does not need them.

Identity
--------
Legacy case numbers are 12 digits, new-system numbers look like
``BCS-<generated digits>``. The two number spaces never overlap and no legacy case
appears in two yearly files, so ``case_key = "<source_system>:<case_id>"``
is unique. Cases are never joined across systems by address.
"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

from b311.closure import CLOSURE_CLASSES

SCHEMA_VERSION = "1.0.0"

LEGACY = "legacy"
NEW_SYSTEM = "new_system"

# column -> (dtype family, description)
COLUMNS: Dict[str, tuple] = {
    "case_key": ("string", "Unique id: '<source_system>:<case_id>'."),
    "source_system": ("category", "'legacy' or 'new_system'."),
    "source_file": ("category", "Snapshot source key, e.g. 'legacy_2026'."),
    "case_id": ("string", "Case number exactly as published."),
    "opened_at": ("datetime", "When the case was opened, Boston wall-clock time."),
    "opened_at_utc": ("datetime_utc", "The same instant in UTC."),
    "closed_at": ("datetime", "When closure was recorded, Boston wall-clock. Missing if not closed."),
    "closed_at_utc": ("datetime_utc", "The same instant in UTC."),
    "target_at": ("datetime", "The City's own target date for the case, if it set one."),
    "status_raw": ("category", "Status exactly as published."),
    "is_closed": ("bool", "True when status is Closed and a close time exists."),
    "closure_class": ("category", "Kind of closure. See b311.closure."),
    "linked_new_case_id": ("string", "New-system case number cited by a legacy closure note."),
    "service_raw": ("string", "Request type: legacy TYPE or new-system service name."),
    "service_group_raw": ("string", "Legacy REASON or new-system case topic."),
    "subject_raw": ("string", "Legacy SUBJECT. Missing for the new system."),
    "department_raw": ("string", "Department as last recorded. May reflect later re-routing."),
    "team_raw": ("string", "Legacy QUEUE or new-system assigned team. May reflect later re-routing."),
    "channel_raw": ("string", "How the case was reported, as published."),
    "channel": ("category", "online / phone / staff / other / unknown."),
    "neighborhood_raw": ("string", "Neighborhood as published."),
    "neighborhood": ("string", "Neighborhood on the new system's map. Missing when a legacy value spans several."),
    "neighborhood_group": ("string", "Coarser area defined for both systems."),
    "zip_code": ("string", "Five-digit ZIP code."),
    "ward": ("string", "Ward number."),
    "police_district": ("string", "Police district."),
    "public_works_district": ("string", "Public works district."),
    "city_council_district": ("string", "City council district."),
    "fire_district": ("string", "Fire district."),
    "has_coordinates": ("bool", "The record carries a latitude and longitude."),
    "has_submitted_photo": ("bool", "The reporter attached a photo."),
    "date_problem": ("category", "'none', 'closed_before_opened', 'closed_without_time' or 'open_with_close_time'."),
    "file_last_event_at": ("datetime", "Latest open or close time found in this case's source file."),
}

REQUIRED_NOT_NULL = ["case_key", "source_system", "source_file", "case_id", "opened_at", "opened_at_utc", "is_closed", "closure_class"]

DATE_PROBLEMS = ["none", "closed_before_opened", "closed_without_time", "open_with_close_time"]


def column_names() -> List[str]:
    return list(COLUMNS)


def validate(cases: pd.DataFrame) -> Dict[str, int]:
    """Check a normalised table against the schema. Raises on violations.

    Returns a few counts that are legal but worth reporting.
    """
    missing = [c for c in COLUMNS if c not in cases.columns]
    if missing:
        raise ValueError(f"normalised table is missing columns: {missing}")
    extra = [c for c in cases.columns if c not in COLUMNS]
    if extra:
        raise ValueError(f"normalised table has columns outside the schema: {extra}")
    for column in REQUIRED_NOT_NULL:
        nulls = int(cases[column].isna().sum())
        if nulls:
            raise ValueError(f"{nulls} rows have no {column}")
    duplicates = int(cases["case_key"].duplicated().sum())
    if duplicates:
        raise ValueError(f"{duplicates} duplicate case keys")
    bad_class = set(cases["closure_class"].astype(str).unique()) - set(CLOSURE_CLASSES)
    if bad_class:
        raise ValueError(f"unknown closure classes: {sorted(bad_class)}")
    bad_problem = set(cases["date_problem"].astype(str).unique()) - set(DATE_PROBLEMS)
    if bad_problem:
        raise ValueError(f"unknown date_problem values: {sorted(bad_problem)}")
    closed = cases["is_closed"].astype(bool)
    if int((closed & cases["closed_at"].isna()).sum()):
        raise ValueError("a row is marked closed but has no close time")
    if int((closed & (cases["closed_at_utc"] < cases["opened_at_utc"])).sum()):
        raise ValueError("a row is marked closed before it was opened")
    if int(((~closed) & (cases["closure_class"].astype(str) != "not_closed")).sum()):
        raise ValueError("an open row carries a closure class")
    return {
        "rows": int(len(cases)),
        "closed": int(closed.sum()),
        "date_problems": int((cases["date_problem"].astype(str) != "none").sum()),
    }
