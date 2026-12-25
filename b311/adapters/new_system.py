"""Adapter for the new system's single file (cases from August 2025).

Field mapping (raw column -> schema column)
-------------------------------------------
case_id                    -> case_id                  ('BCS-<generated digits>')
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

The approved projection excludes free text, street addresses, photo links,
precinct and on_time. Coordinates produce only a presence flag. The photo
flag stays unknown because the adapter never reads the corresponding field.

Statuses other than 'Closed' ('In progress', 'Needs Reallocation',
'Create', 'Submit', 'Error') all mean the case has no recorded closure.
"""

from __future__ import annotations

import math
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
from b311.adapters.projected_snapshot import KNOWN_STATUSES
from b311.clock import TRUE_UTC, WALL_CLOCK, ClockError, check_clock_profile, check_offset_labels, clock_profile, offset_labels
from b311.closure import new_system_closure_classes
from b311.raw_schema import NEW_SYSTEM_ADAPTER_COLUMNS
from b311.schema import NEW_SYSTEM, column_names


def _diagnostics(cases, times, raw_offsets, profile, problem, unmapped_channel, unmapped_nbhd):
    """Limit the report to classified, non-identifying facts and safe counts."""
    total = len(cases)
    withheld = []

    def safe(value, denominator):
        return denominator >= 11 and (value == 0 or value >= 11) and (denominator == value or denominator - value >= 11)

    def count(name, n):
        if safe(n, total):
            return int(n)
        withheld.append(name)
        return None

    def unmapped(name, frequencies):
        value = count(name, int(frequencies.sum()))
        return {"unmapped": value} if value else {}

    def breakdown(name, values):
        # Omit the whole partition if its total and siblings could reveal a hidden cell.
        if not safe(sum(values.values()), total) or any(not safe(n, total) for n in values.values()):
            withheld.append(name)
            return {}
        return {str(k): int(v) for k, v in values.items()}

    diagnostics = {
        "rows_read": count("rows_read", total),
        "rows_out": count("rows_out", total),
        "null_case_id": count("null_case_id", cases["case_id"].isna().sum()),
        "closed": count("closed", cases["is_closed"].sum()),
        "unknown_status_values": {},
        "unknown_closure_reasons": {},
        "unmapped_channel": unmapped("unmapped_channel", unmapped_channel),
        "unmapped_neighborhood": unmapped("unmapped_neighborhood", unmapped_nbhd),
        "date_problems": breakdown("date_problems", problem[problem != "none"].value_counts().to_dict()),
        "closure_class": breakdown("closure_class", cases["closure_class"].value_counts().to_dict()),
        "file_last_event_at": str(cases["file_last_event_at"].iloc[0]) if total >= 11 else None,
    }
    for name in ("unparseable_open", "unparseable_close", "unparseable_target", "missing_open"):
        diagnostics[name] = count(name, times[name])
    offsets = {}
    for name, values in raw_offsets.items():
        if set(values) <= {"+00"}:
            offsets[name] = breakdown("offset_labels." + name, values)
        else:
            offsets[name] = {}
            withheld.append("offset_labels." + name)
    # A nonempty close time and a valid closure are overlapping counts.
    if "date_problems" in withheld or "closed" in withheld or "unparseable_close" in withheld:
        offsets["close_date"] = {}
    diagnostics["offset_labels"] = offsets
    hours = cases["opened_at"].dropna().dt.hour.value_counts()
    safe_profile = {"checked": bool(profile.get("checked", False)), "rows": count("clock_profile.rows", profile["rows"])}
    if len(hours) and all(safe(int(n), profile["rows"]) for n in hours):
        for name in ("estimated_shift_hours", "busiest_hour", "overnight_share", "fit_at_estimated_shift", "fit_at_no_shift"):
            if name in profile and profile[name] is not None and math.isfinite(profile[name]):
                safe_profile[name] = profile[name]
    else:
        withheld.append("clock_profile")
    diagnostics.update(clock_profile=safe_profile, withheld_fields=sorted(set(withheld)))
    return diagnostics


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
    if clock_reading not in (WALL_CLOCK, TRUE_UTC):
        raise ValueError("Unrecognized clock interpretation.")
    if enforce_clock_checks and clock_reading != WALL_CLOCK:
        raise ClockError("The alternate clock requires an explicit sensitivity analysis.")
    raw = read_raw(path, NEW_SYSTEM_ADAPTER_COLUMNS)
    report: Dict[str, Any] = {"source_file": NEW_SYSTEM, "clock_reading": clock_reading}

    columns = ("open_date", "close_date", "target_close_date")
    offsets = {}
    for name in columns:
        try:
            offsets[name] = (check_offset_labels(raw[name], NEW_SYSTEM, name) if enforce_clock_checks
                             else offset_labels(raw[name]).value_counts(dropna=True).to_dict())
        except ClockError:
            raise ClockError(f"new_system.{name}: the City changed its timestamp format. Review the clock before use.") from None
    times, time_report = parse_times(raw, "open_date", "close_date", "target_close_date", clock_reading)
    if enforce_clock_checks and any(time_report.values()):
        raise ClockError("The new-system timestamps are missing or malformed. Review before use.")
    try:
        profile = check_clock_profile(times["opened_at"], NEW_SYSTEM) if enforce_clock_checks else clock_profile(times["opened_at"])
    except ClockError:
        raise ClockError("The new-system opening times suggest a different clock. Review the export before use.") from None

    status = clean_text(raw["case_status"])
    is_closed, problem = closure_state(times, (status == "Closed").fillna(False))
    times = finish_times(times, is_closed)
    closure_class = new_system_closure_classes(raw["closure_reason"], is_closed)

    channel, unmapped_channel = map_values(raw["report_source"], "channel", NEW_SYSTEM, "channel")
    neighborhood, unmapped_nbhd = map_values(raw["neighborhood"], "neighborhood", NEW_SYSTEM, "neighborhood")
    group, _ = map_values(raw["neighborhood"], "neighborhood", NEW_SYSTEM, "neighborhood_group")

    case_id = clean_text(raw["case_id"])
    if case_id.isna().any() or case_id.duplicated().any():
        raise ValueError("The new-system file contains a missing or repeated case identifier.")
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
            "has_submitted_photo": pd.Series(pd.NA, index=raw.index, dtype="boolean"),
            "date_problem": problem,
            "file_last_event_at": last_event(times),
        }
    )[column_names()]

    report.update(_diagnostics(cases, time_report, offsets, profile, problem, unmapped_channel, unmapped_nbhd))
    return cases, report
