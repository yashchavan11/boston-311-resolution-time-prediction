"""Adapter for the legacy system's yearly files (2011 onwards).

Field mapping (raw column -> schema column)
-------------------------------------------
case_enquiry_id          -> case_id
open_dt / closed_dt      -> opened_at / closed_at   (Boston wall-clock)
sla_target_dt            -> target_at
case_status              -> status_raw, is_closed   ('Open' or 'Closed')
closure_reason           -> closure_class, linked_new_case_id (fixed opening only)
type                     -> service_raw
reason                   -> service_group_raw
subject                  -> subject_raw
department               -> department_raw           (trailing '_' removed)
queue                    -> team_raw
source                   -> channel_raw, channel
neighborhood             -> neighborhood_raw, neighborhood, neighborhood_group
location_zipcode, ward, police_district, pwd_district,
city_council_district, fire_district -> same-named schema columns

Not carried: case_title and the notes inside closure_reason (free text),
location and location_street_name (address), latitude, longitude and
geom_4326 (coordinates), photo links, precinct,
neighborhood_services_district, on_time (computed after closure).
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
from b311.clock import check_clock_profile, check_note_agreement, check_offset_labels, clock_profile, note_agreement
from b311.closure import legacy_closure_classes
from b311.raw_schema import LEGACY_COLUMNS
from b311.schema import LEGACY, column_names

_STATUS_VALUES = {"Open", "Closed"}


def adapt_legacy(path: Path, source_file: str, enforce_clock_checks: bool = True) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Normalise one legacy yearly file. Returns (cases, report).

    With ``enforce_clock_checks`` (the default) the build stops if the
    file's timestamps no longer look like the verified clock: an offset
    label appears, the opening hours stop looking like local time, or the
    close time stops matching the time printed in the closure note.
    """
    raw = read_raw(path, LEGACY_COLUMNS)
    report: Dict[str, Any] = {"source_file": source_file, "rows_read": int(len(raw))}

    times, time_report = parse_times(raw, "open_dt", "closed_dt", "sla_target_dt")
    report.update(time_report)
    if enforce_clock_checks:
        report["offset_labels"] = {c: check_offset_labels(raw[c], "legacy", c) for c in ("open_dt", "closed_dt", "sla_target_dt")}
        report["clock_profile"] = check_clock_profile(times["opened_at"], source_file)
        report["closure_note_agreement"] = check_note_agreement(times["closed_at"], raw["closure_reason"], source_file)
    else:
        report["clock_profile"] = clock_profile(times["opened_at"])
        report["closure_note_agreement"] = note_agreement(times["closed_at"], raw["closure_reason"])

    status = clean_text(raw["case_status"])
    report["unknown_status_values"] = {
        str(k): int(v) for k, v in status[~status.isin(list(_STATUS_VALUES))].value_counts(dropna=False).items()
    }
    is_closed, problem = closure_state(times, (status == "Closed").fillna(False))
    times = finish_times(times, is_closed)
    closure = legacy_closure_classes(raw["closure_reason"], is_closed)

    channel, unmapped_channel = map_values(raw["source"], "channel", LEGACY, "channel")
    neighborhood, unmapped_nbhd = map_values(raw["neighborhood"], "neighborhood", LEGACY, "neighborhood")
    group, _ = map_values(raw["neighborhood"], "neighborhood", LEGACY, "neighborhood_group")

    case_id = clean_text(raw["case_enquiry_id"])
    cases = pd.DataFrame(
        {
            "case_key": LEGACY + ":" + case_id,
            "source_system": LEGACY,
            "source_file": source_file,
            "case_id": case_id,
            "opened_at": times["opened_at"],
            "opened_at_utc": times["opened_at_utc"],
            "closed_at": times["closed_at"],
            "closed_at_utc": times["closed_at_utc"],
            "target_at": times["target_at"],
            "status_raw": status,
            "is_closed": is_closed,
            "closure_class": closure["closure_class"],
            "linked_new_case_id": closure["linked_new_case_id"],
            "service_raw": clean_text(raw["type"]),
            "service_group_raw": clean_text(raw["reason"]),
            "subject_raw": clean_text(raw["subject"]),
            "department_raw": clean_text(raw["department"]).str.rstrip("_"),
            "team_raw": clean_text(raw["queue"]),
            "channel_raw": clean_text(raw["source"]),
            "channel": channel.fillna("unknown"),
            "neighborhood_raw": clean_text(raw["neighborhood"]),
            "neighborhood": neighborhood,
            "neighborhood_group": group,
            "zip_code": normalise_zip(raw["location_zipcode"]),
            "ward": normalise_small_int_label(raw["ward"]),
            "police_district": normalise_code(raw["police_district"]),
            "public_works_district": normalise_code(raw["pwd_district"]),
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
            "closure_class": {str(k): int(v) for k, v in closure["closure_class"].value_counts().items()},
            "linked_new_case_ids": int(closure["linked_new_case_id"].notna().sum()),
            "file_last_event_at": str(cases["file_last_event_at"].iloc[0]) if len(cases) else None,
        }
    )
    return cases, report
