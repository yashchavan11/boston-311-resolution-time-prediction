"""Timestamps: one clock for every source file.

What the data showed (audit of snapshot 20261222T165551Z)
---------------------------------------------------------
* Legacy files write ``2025-01-02 09:50:33.593`` with no zone. The closure
  note of the same case reads "... 10:37:03 EST 2025" for a ``closed_dt`` of
  ``10:37:03``, so the digits are Boston wall-clock time.
* The new-system file writes ``2025-08-27 21:04:23.356+00``. The ``+00``
  says UTC, but that label is wrong: read as written, requests peak at
  08:00 and 3% arrive overnight, the same as the legacy system. Converted
  from UTC to Boston time, the peak would fall at 04:00 with 26% of
  requests before 6 am. So the digits are already Boston wall-clock time.
* The City's own files have carried this mistake before: the 2015-2024
  files as downloaded in March 2026 were 4 hours (summer) or 5 hours
  (winter) early, exactly what applying a UTC-to-Eastern conversion to
  local times produces. The files re-issued in September 2026 are correct.

Rule
----
Read the wall-clock digits, drop any offset label, and treat the result as
``America/New_York`` local time. Durations are computed on the UTC timeline
so that a case spanning a daylight-saving change is measured correctly.

Known limit: when clocks go back, 01:00-01:59 happens twice and a bare
wall-clock time cannot say which. Such times are read as the first
occurrence, so an event in that one hour per year can be off by one hour.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

BOSTON_TZ = "America/New_York"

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
