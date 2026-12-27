"""Interpret verified export timestamps and detect source clock changes.

In this export family, the local clock digits agree with Boston service
activity even when the text also carries a UTC-looking suffix. Older
editions could shift those digits by four hours in summer or five in
winter. The interpretation is specific to these verified inputs.

For an invented example, a local filing at noon on a January day is
17:00 UTC. Keeping a local calendar helps model opening hours. Measuring
elapsed time in UTC prevents a daylight-saving boundary from adding or
losing an hour. For a repeated fall hour the first occurrence is used.
Without an explicit offset, an event in that hour remains ambiguous.

The comparison of overlapping source systems and the seasonal timing of
nighttime reports supported the local interpretation. It can stop being
correct if the publisher changes format. Validate each source's expected
suffix, the full hourly arrival profile and the overnight share before
using it. The alternative UTC interpretation supports sensitivity checks.
See docs/model-card.md for the timing assumptions and limitations.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

BOSTON_TZ = "America/New_York"

WALL_CLOCK = "boston_wall_clock"   # digits are Boston time; any offset label is ignored (verified reading)
TRUE_UTC = "utc"                   # digits are UTC and are converted to Boston time (alternative, for sensitivity analysis)

# The offset labels each source family carried when its clock was verified.
EXPECTED_OFFSET_LABELS = {"legacy": frozenset(), "new_system": frozenset({"+00"})}

# The reference profile summarizes filing volume across Boston hours.
# This guard compares shapes across clock shifts. Checking a single
# busiest hour can miss a time-zone error when the peaks are broad.
REFERENCE_HOUR_SHARES = (
    0.0095, 0.0060, 0.0045, 0.0035, 0.0035, 0.0085, 0.0250, 0.0550, 0.0810, 0.0795, 0.0735, 0.0700,
    0.0705, 0.0655, 0.0630, 0.0625, 0.0650, 0.0615, 0.0560, 0.0430, 0.0335, 0.0270, 0.0200, 0.0140,
)
MAX_PROFILE_SHIFT_HOURS = 2
MAX_OVERNIGHT_SHARE = 0.12      # second line of defence: verified files have 1.3% to 5.1% before 6 am
MIN_ROWS_FOR_PROFILE = 5000
MIN_NOTE_AGREEMENT = 0.99
MIN_NOTES_FOR_CHECK = 1000


class ClockError(ValueError):
    """A file's timestamps no longer look like the clock this code was verified against."""

_OFFSET_SUFFIX = r"\s*(?:Z|[+-]\d{2}(?::?\d{2})?)$"


def parse_wall_clock(values: pd.Series) -> Tuple[pd.Series, int]:
    """Parse raw timestamp strings into naive Boston wall-clock datetimes.

    Returns the parsed series and the number of non-empty values that could
    not be parsed (those become ``NaT`` and must be counted by the caller).
    """
    text = values.astype("string").str.strip()
    text = text.where(text.str.len() > 0)
    stripped = text.str.replace(_OFFSET_SUFFIX, "", regex=True)
    parsed = pd.to_datetime(stripped, format="ISO8601", errors="coerce")
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_localize(None)
    parsed = parsed.astype("datetime64[ns]")
    unparseable = int((text.notna() & parsed.isna()).sum())
    return parsed, unparseable


def offset_labels(values: pd.Series) -> pd.Series:
    """The offset label of each raw value (``'+00'``, ``'Z'``) or ``<NA>``."""
    text = values.astype("string").str.strip()
    return text.str.extract(r"(Z|[+-]\d{2}(?::?\d{2})?)$")[0]


def local_to_utc(local: pd.Series) -> pd.Series:
    """Convert naive Boston wall-clock times to timezone-aware UTC."""
    ambiguous = np.ones(len(local), dtype=bool)  # first occurrence (daylight time)
    aware = local.dt.tz_localize(BOSTON_TZ, ambiguous=ambiguous, nonexistent="shift_forward")
    return aware.dt.tz_convert("UTC")


def utc_to_local(moment: pd.Timestamp) -> pd.Timestamp:
    """Boston wall-clock time (naive) for one UTC instant."""
    stamp = pd.Timestamp(moment)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    return stamp.tz_convert(BOSTON_TZ).tz_localize(None)


def elapsed_days(start_utc: pd.Series, end_utc: pd.Series) -> pd.Series:
    """Elapsed time in days between two UTC series (``NaN`` where either is missing)."""
    return (end_utc - start_utc).dt.total_seconds() / 86400.0


def utc_digits_to_local(values: pd.Series) -> Tuple[pd.Series, pd.Series, int]:
    """Alternative reading: the digits are UTC. Returns (Boston wall-clock, UTC instant, unparseable)."""
    digits, unparseable = parse_wall_clock(values)
    as_utc = digits.dt.tz_localize("UTC")
    local = as_utc.dt.tz_convert(BOSTON_TZ).dt.tz_localize(None).astype("datetime64[ns]")
    return local, as_utc, unparseable


def check_offset_labels(values: pd.Series, family: str, column: str) -> Dict[str, int]:
    """Stop if a timestamp column carries offset labels other than the verified ones."""
    labels = offset_labels(values)
    present = values.astype("string").str.strip()
    present = present[present.notna() & (present.str.len() > 0)]
    counts = {str(k): int(v) for k, v in labels[present.index].value_counts(dropna=True).items()}
    unlabelled = int(labels[present.index].isna().sum())
    expected = EXPECTED_OFFSET_LABELS[family]
    seen = set(counts)
    if expected and unlabelled:
        raise ClockError(f"{family}.{column}: {unlabelled} timestamps have no offset label; expected {sorted(expected)} on every value. "
                         "The City changed its timestamp format. Re-verify the clock before using this file.")
    if seen - expected:
        raise ClockError(f"{family}.{column}: unexpected offset labels {sorted(seen - expected)} (expected {sorted(expected) or 'none'}). "
                         "The City changed its timestamp format. Re-verify the clock before using this file.")
    return counts


def clock_profile(opened_local: pd.Series) -> Dict[str, Any]:
    """Hour-of-day profile of opening times read as local, and the shift that best explains it.

    ``estimated_shift_hours`` is how far the file's hourly pattern has to be
    slid to match the verified reference: 0 for a file on Boston time, about
    +4 or +5 if the digits are UTC, about -4 or -5 if local times were
    wrongly converted from UTC (the fault in the March 2026 files).
    """
    hours = opened_local.dropna().dt.hour
    if len(hours) == 0:
        return {"rows": 0, "overnight_share": None, "busiest_hour": None, "estimated_shift_hours": None}
    share = hours.value_counts(normalize=True).reindex(range(24), fill_value=0.0).to_numpy()
    reference = np.asarray(REFERENCE_HOUR_SHARES)
    fits = {shift: float(np.corrcoef(share, np.roll(reference, shift))[0, 1]) for shift in range(-11, 13)}
    best = max(fits, key=fits.get)
    return {"rows": int(len(hours)), "overnight_share": round(float(share[:6].sum()), 4), "busiest_hour": int(share.argmax()),
            "estimated_shift_hours": int(best), "fit_at_estimated_shift": round(fits[best], 4), "fit_at_no_shift": round(fits[0], 4)}


def check_clock_profile(opened_local: pd.Series, label: str) -> Dict[str, Any]:
    """Stop if a file's opening times do not look like Boston local time."""
    profile = clock_profile(opened_local)
    if profile["rows"] < MIN_ROWS_FOR_PROFILE:
        profile["checked"] = False
        return profile
    profile["checked"] = True
    shift = profile["estimated_shift_hours"]
    if abs(shift) > MAX_PROFILE_SHIFT_HOURS or profile["overnight_share"] > MAX_OVERNIGHT_SHARE:
        raise ClockError(
            f"{label}: the opening hours look shifted by about {shift:+d} hours from Boston time "
            f"({profile['overnight_share']:.0%} of requests before 6 am, busiest hour {profile['busiest_hour']}:00). "
            "The timestamps appear to be on a different clock. Re-verify before using this file.")
    return profile


_NOTE_TIME = (r"Closed date : (?:\w{3} \w{3} \d{2} (\d{2}):(\d{2}):(\d{2}) \w{3} \d{4}"
              r"|\d{4}-\d{2}-\d{2} (\d{2}):(\d{2}):(\d{2}))")


def note_agreement(closed_local: pd.Series, closure_note: pd.Series) -> Dict[str, Any]:
    """In legacy files the closure note prints the close time. Compare it with the close field, to the second."""
    parts = closure_note.astype("string").str.extract(_NOTE_TIME)
    hour = pd.to_numeric(parts[0].fillna(parts[3]), errors="coerce")
    minute = pd.to_numeric(parts[1].fillna(parts[4]), errors="coerce")
    second = pd.to_numeric(parts[2].fillna(parts[5]), errors="coerce")
    have = hour.notna() & closed_local.notna()
    if int(have.sum()) == 0:
        return {"notes_with_time": 0, "agreement": None}
    same = (closed_local[have].dt.hour == hour[have]) & (closed_local[have].dt.minute == minute[have]) & (closed_local[have].dt.second == second[have])
    return {"notes_with_time": int(have.sum()), "agreement": round(float(same.mean()), 6)}


def check_note_agreement(closed_local: pd.Series, closure_note: pd.Series, label: str) -> Dict[str, Any]:
    result = note_agreement(closed_local, closure_note)
    result["checked"] = result["notes_with_time"] >= MIN_NOTES_FOR_CHECK
    if result["checked"] and result["agreement"] < MIN_NOTE_AGREEMENT:
        raise ClockError(f"{label}: the close time equals the time printed in the closure note for only {result['agreement']:.1%} of cases "
                         f"(at least {MIN_NOTE_AGREEMENT:.0%} expected). The file's clock has changed. Re-verify before using it.")
    return result
