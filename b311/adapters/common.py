"""Helpers shared by both source adapters."""

from __future__ import annotations

from functools import lru_cache
from itertools import islice
from pathlib import Path
from io import BytesIO
from typing import Dict, Sequence, Tuple

import pandas as pd

from b311.clock import TRUE_UTC, WALL_CLOCK, local_to_utc, parse_wall_clock, utc_digits_to_local
from b311.raw_schema import LEGACY_COLUMNS, NEW_SYSTEM_ADAPTER_COLUMNS

MAPPINGS_DIR = Path(__file__).resolve().parent.parent / "mappings"

UNKNOWN = "unknown"


@lru_cache(maxsize=None)
def load_mapping(name: str) -> pd.DataFrame:
    """Load a mapping table. Mapping tables are small, versioned CSV files."""
    if name not in {"channel", "neighborhood", "service_legacy_to_new"}:
        raise ValueError("Unrecognized local mapping")
    return pd.read_csv(MAPPINGS_DIR / f"{name}.csv", dtype=str, keep_default_na=False)


def read_raw(payload: bytes, columns: Sequence[str]) -> pd.DataFrame:
    """Read one known adapter layout. New-system input is projected before pandas sees it."""
    if type(payload) is not bytes:
        raise TypeError("The local fixture adapter accepts only in-memory CSV bytes")
    if tuple(columns) == NEW_SYSTEM_ADAPTER_COLUMNS:
        from b311.adapters.projected_snapshot import ProjectionError, adapter_rows
        try:
            batches = []
            with BytesIO(payload) as source:
                rows = adapter_rows(source)
                while batch := list(islice(rows, 16_384)):
                    frame = pd.DataFrame.from_records(batch, columns=columns)
                    batches.append(frame.mask(frame == ""))
            if not batches:
                raise ProjectionError("The new-system file has no records.")
            return pd.concat(batches, ignore_index=True)
        except ProjectionError:
            raise
        except Exception:
            raise ProjectionError("The approved new-system projection could not be read.") from None
    if tuple(columns) != tuple(LEGACY_COLUMNS):
        raise ValueError("New-system reads require the approved adapter projection.")
    frame = pd.read_csv(
        BytesIO(payload),
        dtype=str,
        keep_default_na=False,
        na_values=[""],
        encoding="utf-8-sig",
        usecols=lambda c: c.strip().lower() in columns,
    )
    frame.columns = [c.strip().lower() for c in frame.columns]
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError("The invented legacy fixture lacks required columns")
    return frame


def clean_text(values: pd.Series) -> pd.Series:
    """Trim whitespace and turn empty strings into missing values."""
    text = values.astype("string").str.strip()
    return text.where(text.str.len() > 0)


def map_values(raw: pd.Series, mapping_name: str, source_system: str, target: str) -> Tuple[pd.Series, pd.Series]:
    """Translate raw labels with a mapping table.

    Returns the mapped series and the counts of raw labels that have no
    entry in the table (reported by the audit, never silently dropped).
    """
    table = load_mapping(mapping_name)
    table = table[table["source_system"] == source_system]
    lookup = {k: (v if v != "" else pd.NA) for k, v in zip(table["raw"], table[target])}
    cleaned = clean_text(raw)
    mapped = cleaned.map(lookup).astype("string")
    unmapped = cleaned[cleaned.notna() & ~cleaned.isin(list(lookup))].value_counts()
    return mapped, unmapped


def normalise_zip(values: pd.Series) -> pd.Series:
    """Five-digit ZIP as text: '2124', '2124.0' and '02124' all become '02124'."""
    text = clean_text(values).str.replace(r"\.0+$", "", regex=True)
    digits = text.where(text.str.fullmatch(r"\d{4,5}", na=False))
    return digits.str.zfill(5)


def normalise_small_int_label(values: pd.Series) -> pd.Series:
    """'Ward 21', '21', '05' and '5.0' all become '21' / '5'."""
    text = clean_text(values).str.replace(r"\.0+$", "", regex=True)
    number = text.str.extract(r"(\d{1,3})\s*$")[0]
    trimmed = number.str.replace(r"^0+(?=\d)", "", regex=True)
    return trimmed.where(number.notna(), text).where(text.notna())


def normalise_code(values: pd.Series) -> pd.Series:
    """District codes: trim, upper-case, drop a leading zero ('07' -> '7')."""
    text = clean_text(values).str.upper().str.replace(r"\.0+$", "", regex=True)
    return text.str.replace(r"^0+(?=\w)", "", regex=True)


def parse_times(frame: pd.DataFrame, open_col: str, close_col: str, target_col: str,
                clock_reading: str = WALL_CLOCK) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Parse the three timestamp columns and report anything unparseable.

    ``clock_reading`` is ``boston_wall_clock`` (the verified reading: digits
    are Boston time) or ``utc`` (the alternative used only for the
    sensitivity analysis: digits are UTC and are converted to Boston time).
    """
    if clock_reading == TRUE_UTC:
        opened, _, bad_open = utc_digits_to_local(frame[open_col])
        closed, _, bad_close = utc_digits_to_local(frame[close_col])
        target, _, bad_target = utc_digits_to_local(frame[target_col])
    elif clock_reading == WALL_CLOCK:
        opened, bad_open = parse_wall_clock(frame[open_col])
        closed, bad_close = parse_wall_clock(frame[close_col])
        target, bad_target = parse_wall_clock(frame[target_col])
    else:
        raise ValueError(f"unknown clock reading {clock_reading!r}")
    times = pd.DataFrame({"opened_at": opened, "closed_at": closed, "target_at": target}, index=frame.index)
    report = {
        "unparseable_open": bad_open,
        "unparseable_close": bad_close,
        "unparseable_target": bad_target,
        "missing_open": int(frame[open_col].isna().sum()),
    }
    return times, report


def closure_state(times: pd.DataFrame, status_closed: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """Decide which rows count as closed and label inconsistent records.

    A row is closed only when its status says so *and* it has a close time
    that is not earlier than its open time. The three inconsistent
    patterns are labelled and treated as not closed.
    """
    has_close = times["closed_at"].notna()
    before = has_close & (times["closed_at"] < times["opened_at"])
    problem = pd.Series("none", index=times.index, dtype="object")
    problem[status_closed & ~has_close] = "closed_without_time"
    problem[~status_closed & has_close] = "open_with_close_time"
    problem[status_closed & before] = "closed_before_opened"
    is_closed = status_closed & has_close & ~before
    return is_closed, problem


def finish_times(times: pd.DataFrame, is_closed: pd.Series) -> pd.DataFrame:
    """Blank the close time of rows that do not count as closed and add UTC twins."""
    out = times.copy()
    out["closed_at"] = out["closed_at"].where(is_closed)
    out["opened_at_utc"] = local_to_utc(out["opened_at"])
    out["closed_at_utc"] = local_to_utc(out["closed_at"])
    return out


def last_event(times: pd.DataFrame) -> pd.Timestamp:
    """Latest open or close time in a file: the point up to which it was recording."""
    return pd.Series([times["opened_at"].max(), times["closed_at"].max()]).max()
