"""Adapter for the new system's single file (cases from August 2025).

Field mapping (raw column -> schema column)
-------------------------------------------
case_id                    -> case_id                  ('BCS-00123456')
open_date / close_date     -> opened_at / closed_at    (Boston wall-clock; the
                              '+00' label on the raw values is ignored, see b311.clock)
target_close_date          -> target_at
case_status                -> status_raw, is_closed    (closed only when 'Closed')
closure_reason             -> closure_class            (short category)
service_name               -> service_raw
case_topic                 -> service_group_raw
assigned_department        -> department_raw
assigned_team              -> team_raw
report_source              -> channel_raw, channel
neighborhood               -> neighborhood_raw, neighborhood, neighborhood_group
zip_code, ward, police_district, public_works_district,
city_council_district, fire_district -> same-named schema columns

Not carried: closure_comments (free text), full_address, street_number and
street_name (address), latitude and longitude (coordinates), photo links
(empty in this system), precinct, on_time (computed after closure).

Statuses other than 'Closed' ('In progress', 'Needs Reallocation',
'Create', 'Submit', 'Error') all mean the case has no recorded closure.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd

from b311.adapters.common import (
    clean_text,
    closure_state,
    finish_times,
    last_event,
    map_values,
    normalise_code,
    normalise_small_int_label,
    normalise_zip,
    parse_times,
    read_raw,
)
from b311.clock import WALL_CLOCK, check_clock_profile, check_offset_labels, clock_profile, offset_labels
from b311.closure import new_system_closure_classes, unknown_new_system_reasons
from b311.raw_schema import NEW_SYSTEM_COLUMNS
from b311.schema import NEW_SYSTEM, column_names

KNOWN_STATUSES = {"Closed", "In progress", "Needs Reallocation", "Create", "Submit", "Error"}


def adapt_new_system(path: Path, source_file: str = "new_system", clock_reading: str = WALL_CLOCK,
                     enforce_clock_checks: bool = True) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Normalise the new-system file. Returns (cases, report).

    ``clock_reading`` selects how the timestamp digits are understood.
    The default, ``boston_wall_clock``, is the verified reading. ``utc`` is
    kept only so the effect of the other reading can be measured.

    With ``enforce_clock_checks`` (the default) the build stops if any
    timestamp column carries an offset label other than ``+00``, or if the
    opening hours stop looking like Boston local time. Either would mean
    the City changed its export and the clock must be verified again.
    """
    raw = read_raw(path, NEW_SYSTEM_COLUMNS)
    report: Dict[str, Any] = {"source_file": source_file, "rows_read": int(len(raw)), "clock_reading": clock_reading}

    columns = ("open_date", "close_date", "target_close_date")
    if enforce_clock_checks:
        report["offset_labels"] = {c: check_offset_labels(raw[c], "new_system", c) for c in columns}
    else:
        report["offset_labels"] = {c: {str(k): int(v) for k, v in offset_labels(raw[c]).value_counts(dropna=True).items()} for c in columns}
    times, time_report = parse_times(raw, "open_date", "close_date", "target_close_date", clock_reading)
    report.update(time_report)
    report["clock_profile"] = check_clock_profile(times["opened_at"], source_file) if enforce_clock_checks else clock_profile(times["opened_at"])

    status = clean_text(raw["case_status"])
    report["unknown_status_values"] = {
        str(k): int(v) for k, v in status[~status.isin(list(KNOWN_STATUSES))].value_counts(dropna=False).items()
    }
    is_closed, problem = closure_state(times, (status == "Closed").fillna(False))
    times = finish_times(times, is_closed)
    closure_class = new_system_closure_classes(raw["closure_reason"], is_closed)

    channel, unmapped_channel = map_values(raw["report_source"], "channel", NEW_SYSTEM, "channel")
    neighborhood, unmapped_nbhd = map_values(raw["neighborhood"], "neighborhood", NEW_SYSTEM, "neighborhood")
    group, _ = map_values(raw["neighborhood"], "neighborhood", NEW_SYSTEM, "neighborhood_group")

    case_id = clean_text(raw["case_id"])
    cases = pd.DataFrame(
        {
            "case_key": NEW_SYSTEM + ":" + case_id,
            "source_system": NEW_SYSTEM,
            "source_file": source_file,
            "case_id": case_id,
            "opened_at": times["opened_at"],
            "opened_at_utc": times["opened_at_utc"],
            "closed_at": times["closed_at"],
            "closed_at_utc": times["closed_at_utc"],
            "target_at": times["target_at"],
            "status_raw": status,
            "is_closed": is_closed,
            "closure_class": closure_class,
            "linked_new_case_id": pd.Series(pd.NA, index=raw.index, dtype="string"),
            "service_raw": clean_text(raw["service_name"]),
            "service_group_raw": clean_text(raw["case_topic"]),
            "subject_raw": pd.Series(pd.NA, index=raw.index, dtype="string"),
            "department_raw": clean_text(raw["assigned_department"]),
            "team_raw": clean_text(raw["assigned_team"]),
            "channel_raw": clean_text(raw["report_source"]),
            "channel": channel.fillna("unknown"),
            "neighborhood_raw": clean_text(raw["neighborhood"]),
            "neighborhood": neighborhood,
            "neighborhood_group": group,
            "zip_code": normalise_zip(raw["zip_code"]),
            "ward": normalise_small_int_label(raw["ward"]),
            "police_district": normalise_code(raw["police_district"]),
            "public_works_district": normalise_code(raw["public_works_district"]),
            "city_council_district": normalise_small_int_label(raw["city_council_district"]),
            "fire_district": normalise_small_int_label(raw["fire_district"]),
            "has_coordinates": raw["latitude"].notna() & raw["longitude"].notna(),
            "has_submitted_photo": raw["submitted_photo"].notna(),
            "date_problem": problem,
            "file_last_event_at": last_event(times),
        }
    )[column_names()]

    report.update(
        {
            "rows_out": int(len(cases)),
            "null_case_id": int(case_id.isna().sum()),
            "closed": int(is_closed.sum()),
            "date_problems": {str(k): int(v) for k, v in problem[problem != "none"].value_counts().items()},
            "unmapped_channel": {str(k): int(v) for k, v in unmapped_channel.items()},
            "unmapped_neighborhood": {str(k): int(v) for k, v in unmapped_nbhd.items()},
            "unknown_closure_reasons": {str(k): int(v) for k, v in unknown_new_system_reasons(raw["closure_reason"]).items()},
            "closure_class": {str(k): int(v) for k, v in closure_class.value_counts().items()},
            "file_last_event_at": str(cases["file_last_event_at"].iloc[0]) if len(cases) else None,
        }
    )
    return cases, report
