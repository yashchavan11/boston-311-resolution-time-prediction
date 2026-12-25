"""Outcome-blind observations of a request across daily publications.

A change lies between two observed data cutoffs. Neither that interval nor
the publication time tells us when a consumer had access. Use validated
receipt time for availability, retaining missed observations as uncertainty.

This research module cannot unlock winter or lifecycle outcomes from a local
folder. A real evaluation would still not authorize reading all daily outcomes.
The private archive and the registered evaluator remain separate and unchanged.
See docs/product/lifecycle_safety.md before interpreting earlier planning notes.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
import re
import stat
from typing import Optional, Sequence
from types import MappingProxyType

import numpy as np
import pandas as pd

TRACKED = MappingProxyType({"service_name": "service", "assigned_department": "department",
                            "assigned_team": "team", "target_close_date": "target"})
OUTCOMES = ("case_status", "close_date", "closure_reason", "on_time")
FIRST_COPY, EVALUATED_ON = pd.Timestamp("2026-12-22"), pd.Timestamp("2027-03-02")
THE_ONE_RUN = "the one run of the protocol"
FIELDS = tuple(TRACKED.values())
ZONE = "America/New_York"
DAY = pd.Timedelta(days=1)


class OutcomesAreLocked(RuntimeError):
    """The non-outcome projection has no authority to read outcomes."""


@dataclass(frozen=True)
class Copy:
    """One change projection. Only in-memory examples may use a single common clock."""

    published: pd.Timestamp
    cases: pd.DataFrame = field(repr=False)
    retrieved_at: Optional[pd.Timestamp] = None
    data_through: Optional[pd.Timestamp] = None

    @property
    def available(self):
        return self.published if self.retrieved_at is None else self.retrieved_at

    @property
    def observed(self):
        return self.published if self.data_through is None else self.data_through


def registered_evaluation_is_done(evaluation: Optional[Path]) -> None:
    """Refuse before inspecting a supplied folder, even after the earliest date."""
    raise OutcomesAreLocked("Lifecycle outcomes require independently verified winter completion "
                            "and separate permission for a cohort-scoped private projection.")


def _utc(value) -> pd.Timestamp:
    if not isinstance(value, pd.Timestamp) or pd.isna(value):
        raise ValueError("Missing or invalid lifecycle clock")
    try:
        stamp = value.tz_localize(ZONE, ambiguous="raise", nonexistent="raise") if value.tzinfo is None else value
        return stamp.tz_convert("UTC")
    except Exception:
        raise ValueError("The lifecycle clock requires an unambiguous instant") from None


def _clocks(copy):
    if (copy.retrieved_at is None) != (copy.data_through is None):
        raise ValueError("Both observation and receipt clocks are required")
    observed, published, received = (_utc(x) for x in (copy.observed, copy.published, copy.available))
    if not observed <= published <= received:
        raise ValueError("The lifecycle clocks are out of order")
    return observed, published, received


def _fields(fields):
    if (not isinstance(fields, (list, tuple)) or not fields
            or any(not isinstance(f, str) or f not in FIELDS for f in fields) or len(fields) != len(set(fields))):
        raise ValueError("Only reviewed non-outcome fields can be compared")
    return tuple(fields)


def _validate(copy, fields):
    frame = copy.cases
    if (not isinstance(frame, pd.DataFrame) or frame.empty or frame.index.name != "case_id"
            or not frame.index.is_unique or not frame.columns.is_unique or not set(fields) <= set(frame)
            or not set(frame) <= set(FIELDS)
            or any(not isinstance(key, str) or not key or key != key.strip() for key in frame.index)
            or any(not isinstance(value, str) or value != value.strip() for col in frame for value in frame[col])):
        raise ValueError("Lifecycle projection is empty, ambiguous or contains unsupported fields")


def read_copy(path: Path, published: pd.Timestamp, outcomes: bool = False, evaluation: Optional[Path] = None, *,
              retrieved_at: Optional[pd.Timestamp] = None, data_through: Optional[pd.Timestamp] = None) -> Copy:
    """Read an already minimized local change projection, never a raw or outcome-bearing export.

    The five-column projection uses invented keys or opaque linkage tokens
    produced upstream under separate authority. This is not an archive adapter.
    """
    if outcomes is not False or evaluation is not None:
        registered_evaluation_is_done(evaluation)
    if any(not isinstance(t, pd.Timestamp) or t.tzinfo is None for t in (published, retrieved_at, data_through)):
        raise ValueError("File-backed projections need three timezone-aware clocks")
    _clocks(Copy(published, pd.DataFrame(), retrieved_at, data_through))
    if not isinstance(path, Path) or str(path).startswith(("//", "\\\\")) or path.suffix.lower() != ".csv":
        raise ValueError("Use only the local change projection")
    try:
        if any(p.is_symlink() or getattr(p.lstat(), "st_file_attributes", 0) & 0x400
               for p in (path, *path.absolute().parents)):
            raise ValueError
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = csv.reader(f, strict=True)
            expected = ["case_id", *TRACKED]
            if next(rows, None) != expected:
                raise ValueError
            records = []
            for row in rows:
                if (len(row) != len(expected) or not re.fullmatch(r"(?:invented-[a-zA-Z0-9_-]{1,96}|[a-f0-9]{64})", row[0])
                        or any(len(value) > 256 or not value.isprintable() for value in row[1:])):
                    raise ValueError
                records.append([value.strip() for value in row])
        table = pd.DataFrame(records, columns=["case_id", *FIELDS], dtype="object").set_index("case_id")
        result = Copy(published, table, retrieved_at, data_through)
        _validate(result, FIELDS)
        return result
    except (OSError, ValueError, csv.Error, UnicodeError):
        raise ValueError("Invalid change-only projection. No records returned.") from None


def _in_order(copies: Sequence[Copy], fields=FIELDS) -> list[Copy]:
    ordered = sorted(copies, key=lambda copy: _utc(copy.available))
    prior = None
    for copy in ordered:
        clocks = _clocks(copy)
        if prior is not None and any(a >= b for a, b in zip(prior, clocks)):
            raise ValueError("Repeated or backward-moving lifecycle clock")
        _validate(copy, fields)
        prior = clocks
    return ordered


def changes(copies: Sequence[Copy], fields: Sequence[str] = FIELDS) -> pd.DataFrame:
    """Differences of observed values, with a separate time for first availability.

    A missing label is not a confirmed revision. Keep the last nonblank
    observation, widening the possible interval until another value arrives.
    """
    fields = _fields(fields)
    last, seen, present, found = {}, set(), set(), []
    previous = None
    for copy in _in_order(copies, fields):
        end = copy.observed
        here = set(copy.cases.index)
        def add(key, kind, old, new, after):
            found.append((key, kind, old, new, after, end, copy.available))
        if previous is not None:
            for key in sorted(present - here):
                add(key, "in the file", "yes", "no", previous)
            for key in sorted((here - present) & seen):
                add(key, "in the file", "no", "yes", previous)
        for row in copy.cases.loc[:, list(fields)].itertuples(name=None):
            key = row[0]
            for kind, value in zip(fields, row[1:]):
                if not value:
                    continue
                earlier = last.get((key, kind))
                if earlier and earlier[0] != value:
                    add(key, kind, earlier[0], value, earlier[1])
                last[key, kind] = (value, end)
        seen.update(here)
        present, previous = here, end
    return pd.DataFrame(found, columns=["case_id", "field", "old", "new", "after", "by", "known_at"])


def _available(copies, at, fields):
    now = _utc(at)
    # Ignore the contents and publication order of invisible future copies.
    known = _in_order([copy for copy in copies if _utc(copy.available) <= now], fields)
    if not known:
        raise ValueError("No copy was available at that moment")
    return known


def as_known(copies: Sequence[Copy], at: pd.Timestamp, fields: Sequence[str] = FIELDS) -> pd.DataFrame:
    """Observed changes by validated receipt. Retain missing opportunities explicitly."""
    fields = _fields(fields)
    known = _available(copies, at, fields)
    first, latest = {}, {}
    for copy in known:
        for key in copy.cases.index:
            first.setdefault(key, _utc(copy.available))
            latest[key] = _utc(copy.observed)
    now = _utc(at)
    out = pd.DataFrame(index=pd.Index(first, name="case_id"))
    out["in_latest_copy"] = out.index.isin(known[-1].cases.index)
    out["days_watched"] = [(now - first[key]) / DAY for key in out.index]
    out["days_since_observation"] = [(now - latest[key]) / DAY for key in out.index]
    log = changes(known, fields)
    for kind in (*fields, "in the file"):
        name = kind.replace(" ", "_")
        counter, recent = {}, {}
        for entry in log[log["field"] == kind].itertuples(index=False):
            counter[entry.case_id] = counter.get(entry.case_id, 0) + 1
            recent[entry.case_id] = (_utc(entry.by), _utc(entry.after))
        out[f"{name}_changes"] = [counter.get(key, 0) for key in out.index]
        for j, bound in enumerate(("at_least", "at_most")):
            out[f"days_since_{name}_change_{bound}"] = [
                (now - recent[key][j]) / DAY if key in recent else np.nan for key in out.index]
    return out


def requests_needed(share: float, difference: float, power_z: float = 0.84, sure_z: float = 1.96) -> int:
    """Illustrative independent two-rate calculation only. It cannot power a paired Brier comparison."""
    other = share + difference
    return int(np.ceil((sure_z * np.sqrt(share * (1 - share)) + power_z * np.sqrt(other * (1 - other))) ** 2 / difference ** 2))


def daily_range(count: int) -> tuple:
    """A 95% range for the daily rate behind one day's count."""
    from scipy.stats import chi2
    return (0.0 if count == 0 else float(chi2.ppf(0.025, 2 * count) / 2), float(chi2.ppf(0.975, 2 * (count + 1)) / 2))


def main() -> int:
    # The historical planning note and aggregate tables are immutable. A
    # date or a changed local file cannot authorize another release.
    print("Lifecycle outcomes are locked. No input, result or study log was opened.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
