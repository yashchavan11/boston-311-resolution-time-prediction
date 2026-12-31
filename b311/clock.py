"""Timestamp handling depends on the source publication.

Historical snapshots keep their original interpretation. The verified filing
path can also read the later UTC export after checking its identity and both
the full and recent opening-time distributions. Only an operations receipt
can certify this version. A failed check stops the build.

What the data showed (audit of snapshot 20261222T165551Z)
---------------------------------------------------------
* The old legacy files omit a zone. Evidence from independent closure
  notes supported reading the local wall digits as written.
* The historical new-system export used a +00 label even though its digits
  aligned with Boston local time. Under that reading requests peak at
  08:00 and 3% arrive overnight, the same as the legacy system. After
  conversion from UTC to Boston time, the peak would fall at 04:00 with 26% of
  requests before 6 am. This finding applies to the earlier exports.
* The City's own files have carried this mistake before: the 2015-2024
  files as downloaded in March 2026 were 4 hours (summer) or 5 hours
  (winter) early, exactly what applying a UTC-to-Eastern conversion to
  local times produces. The files re-issued in September 2026 are correct.

Rule for historical sources
---------------------------
Read the wall-clock digits, drop any offset label, and treat the result as
``America/New_York`` local time. Durations are computed on the UTC timeline
so that a case spanning a daylight-saving change is measured correctly.

Known limit: when clocks go back, 01:00-01:59 happens twice and a bare
wall-clock time cannot say which. Such times are read as the first
occurrence, so an event in that one hour per year can be off by one hour.

Independent evidence for the new system (added after review)
------------------------------------------------------------
The City's data dictionary for the new system shows ``+00`` in its
examples and says nothing about a time zone, so the reading above is not
documented by the City. Two checks that do not rely on hour-of-day
profiles support it:

* 1,332 legacy cases were closed with a note citing the new-system case
  that replaced them. Legacy times are verified Boston time. The new
  case's opening time *as written* falls within 10 minutes of the legacy
  closing time in 92% of pairs (median 2.6 minutes before it) and never
  after it. Read as UTC, the new case would have been opened four hours
  earlier, in 37% of pairs before the legacy case it replaced existed.
* Street light outages are reported when it is dark. As written, online
  reports surge at 17:00 in November to January and at 20:00-21:00 in May
  to July, following sunset in Boston. Read as UTC, the winter surge
  would fall at noon.

Guards against a silent change
------------------------------
Using an older rule after a clock change can shift every time by four or
five hours. Three checks protect the original sources:

* the offset label on each timestamp column must be exactly the one this
  code was verified against (none for legacy, ``+00`` for the new system);
* the opening times of a file must look like local time. The file's
  hour-of-day profile is slid against a verified reference profile and the
  best-fitting shift must be within two hours, with no more than 12% of
  requests before 6 am (``check_clock_profile``). A first version of this
  check looked only at the overnight share and the busiest hour, and let a
  four-hour shift through. Every verified file is estimated at a shift of
  0, every March 2026 copy at -4;
* in legacy files, the close time must equal the time printed in the
  closure note (``check_note_agreement``).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

BOSTON_TZ = "America/New_York"

WALL_CLOCK = "boston_wall_clock"   # digits are Boston time; any offset label is ignored (verified reading)
TRUE_UTC = "utc"                   # historical sensitivity analysis only
DAILY_UTC = "daily_utc_v2"         # a separately bound acquisition contract

# The offset labels each source family carried when its clock was verified.
EXPECTED_OFFSET_LABELS = {"legacy": frozenset(), "new_system": frozenset({"+00"})}

# The profile check. Share of requests opened in each hour of the day (0-23), averaged over the two
# files that were live when the clock was verified (legacy 2026 and the new system, snapshot
# 20261222T165551Z). A file's own hourly shares are slid against this reference hour by hour, and
# the slide that fits best is the estimated shift of its clock.
#
# Verified files (2011-2026, both systems) fit best at a shift of 0 or 1 hour. The March 2026
# files, known to be 4-5 hours early, fit best at -4. A file is refused when the estimated
# shift is 3 hours or more, in either direction. Three is chosen because the errors that can
# actually happen (local time taken for UTC, or the reverse) are 4 or 5 hours, while real
# reporting habits moved the busiest hour by at most 2 hours over 15 years.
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


def check_daily_utc(opened_utc: pd.Series) -> Dict[str, Any]:
    """Check both the original UTC digits and the derived Boston calendar.

    The catalog selects a single interpretation before download. Refuse a
    reversion or an ambiguous mix. Recheck the recent complete Boston days
    so older history cannot hide a sustained change in new openings.
    """
    if (not isinstance(opened_utc.dtype, pd.DatetimeTZDtype)
            or str(opened_utc.dt.tz) != "UTC" or opened_utc.isna().any()):
        raise ClockError("The daily UTC source requires explicit, complete instants.")
    boston = opened_utc.dt.tz_convert(BOSTON_TZ).dt.tz_localize(None)
    if len(boston) < MIN_ROWS_FOR_PROFILE:
        raise ClockError("Insufficient opening times for the daily UTC convention.")
    until = boston.max().normalize()
    recent = (boston >= until - pd.Timedelta(days=14)) & (boston < until)

    def checked(original, local):
        if len(original) < MIN_ROWS_FOR_PROFILE:
            raise ClockError("Insufficient evidence for the daily UTC convention.")
        # Boston runs four or five hours behind UTC. Retain the original
        # profile guard on the resulting local times as a separate test.
        if clock_profile(original.dt.tz_localize(None))["estimated_shift_hours"] not in (4, 5):
            raise ClockError("Unexpected hour profile for the daily UTC export.")
        return check_clock_profile(local, "new_system")

    profile = checked(opened_utc, boston)
    checked(opened_utc.loc[recent], boston.loc[recent])
    return profile


def check_publication_events(opened_utc: pd.Series, closed_utc: pd.Series, publication) -> None:
    """Require recent independent time evidence for openings and closures.

    A file containing a long corrected history can still revert for just its
    newest rows. For each field, require a group of distinct instants that
    would lie in the future if its UTC digits were still Boston wall time.
    A late release or quiet source can leave the clock ambiguous. Refuse it.
    Target dates are plans and have no place in this observation check.
    """
    instant = pd.Timestamp(publication)
    if instant.tzinfo is None or instant.utcoffset() != pd.Timedelta(0):
        raise ClockError("The daily observation requires a UTC publication timestamp.")
    for field in (opened_utc, closed_utc):
        if not isinstance(field.dtype, pd.DatetimeTZDtype) or str(field.dt.tz) != "UTC":
            raise ClockError("A checked event column lost its absolute clock.")
        visible = field.dropna()
        if visible.empty or visible.max() > instant:
            raise ClockError("A daily event is missing or later than the catalog publication.")
        recent = visible.loc[visible >= instant - pd.Timedelta(hours=5)].drop_duplicates()
        # Use the earlier fold for the alternative interpretation. An
        # impossible local hour cannot provide affirmative evidence.
        alternative = recent.dt.tz_localize(None).dt.tz_localize(
            BOSTON_TZ, ambiguous=True, nonexistent="NaT").dt.tz_convert("UTC")
        if int((alternative > instant).sum()) < 11:
            raise ClockError("Insufficient recent evidence for an event clock.")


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
