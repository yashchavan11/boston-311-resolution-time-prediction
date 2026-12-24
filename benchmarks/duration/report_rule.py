"""Every field of every published table of the duration benchmark, classified, and the small-group rule applied from that classification.

Where this comes from
---------------------
The rule and the code that applies it (everything above "The classification" below) are copied unchanged from
``benchmarks/request_signals/report_fields.py`` on the branch research/request-signals, commit 2e47850. That is where
the rule was written down after Yash strengthened it on 23 December 2026, and where its tests were first written.
A copy is used here, and not an import, because this branch does not hold that research. If the rule changes there,
this copy has to be brought into line by hand. The classification at the bottom is this branch's own.

The tables of this benchmark were first published before the rule was strengthened. ``score.py`` produced them
again through it on 24 December 2026, and no longer prints them.

The rule
--------
Nothing is published or printed that describes fewer than 11 requests (``SMALL``). In full:

1. A count of requests from 1 to 10 is not written. Zero is: it describes nobody.
2. A value computed from a group of fewer than 11 requests is not written: a share, a mean, a score, a difference.
3. A share k of n is not written when k is from 1 to 10, and not when n - k is from 1 to 10. So 1 of 66 is held
   back, and so is 65 of 66, because it says the same thing about the one. 0 of 66 and 66 of 66 are written.
4. A percentile is written only with 11 requests on each side of it. A largest or smallest value never is.
5. Nothing held back may be worked out from what is written beside it: a count from a total minus its other
   parts, a part from a share, a share from its complement.

Why a classification
--------------------
A checker that guesses which columns are counts can be escaped by a new column with a new name. Here nothing is
guessed. Every column of every table has an entry below saying what it is. A table without an entry, or a column
without one, cannot be written by ``common.write`` and fails the scan of published tables. So a new count column
has to be declared before it can exist, and declaring it is what puts it under the rule.

What a field can be
-------------------
key        names the row: a service, a model, a week
setting    a number or text that was chosen, not measured on requests: a horizon, a price, a date
other      a count or measurement of something that is not a request: days, folds, tokens, milliseconds
count      a number of requests. May be part of another count (``part_of``): then the difference is a count too
share      k of n requests. ``of`` is n, a column or "a-b" or "a+b". ``k`` is its numerator's column where the table
           has one, and otherwise k is share times n. ``weights`` is given for a weighted share: the largest ratio
           between two weights. The plain numerator is then only known to lie in a range, and the share is written
           only if the whole range is safe. ``through`` names another share of the same row whose numerator is this
           share's group (described requests are a share of found requests, which are a share of the cases): the
           group is then a range too. ``part`` says the group is some unknown part of ``of``: nothing can then be
           shown to be safe, and the value is held back.
stat       a value computed from the ``of`` requests: a score, a mean, a difference, an interval
quantile   a percentile at level ``q`` of the ``of`` requests
follows    a value that gives other columns away, and is blanked whenever one of them is

``certified`` on a share, stat or quantile says in words why it is safe when its group size is not a column of the
table. The scan lists every certified field, so the reasons can be read and challenged.
"""
from __future__ import annotations

import fnmatch
import math
from dataclasses import dataclass, field as dataclass_field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

SMALL = 11
UNDER = f"under {SMALL}"
WITHHELD = "withheld"
MARKERS = (UNDER, WITHHELD)


@dataclass(frozen=True)
class Field:
    kind: str
    of: Optional[str] = None
    k: Optional[str] = None
    weights: Optional[float] = None
    q: Optional[float] = None
    part_of: Optional[str] = None
    follows: Optional[str] = None
    certified: Optional[str] = None
    pct: bool = False
    through: Optional[str] = None
    part: bool = False


KEY, SETTING, OTHER = Field("key"), Field("setting"), Field("other")
COUNT = Field("count")


def count(part_of: Optional[str] = None) -> Field:
    return Field("count", part_of=part_of)


def share(of: Optional[str] = None, k: Optional[str] = None, weights: Optional[float] = None, certified: Optional[str] = None, pct: bool = False,
          through: Optional[str] = None, part: bool = False) -> Field:
    if of is None and through is None and not certified:
        raise ValueError("a share needs the count it is a share of, or a reason why it is safe without one")
    return Field("share", of=of, k=k, weights=weights, certified=certified, pct=pct, through=through, part=part)


def stat(of: Optional[str] = None, certified: Optional[str] = None, through: Optional[str] = None) -> Field:
    if of is None and through is None and not certified:
        raise ValueError("a statistic needs the count of requests it was computed from, or a reason why it is safe without one")
    return Field("stat", of=of, certified=certified, through=through)


def quantile(q: float, of: Optional[str] = None, certified: Optional[str] = None, through: Optional[str] = None) -> Field:
    if of is None and through is None and not certified:
        raise ValueError("a percentile needs the count of requests it was computed from, or a reason why it is safe without one")
    return Field("quantile", of=of, q=q, certified=certified, through=through)


def follows(*columns: str) -> Field:
    return Field("follows", follows=",".join(columns))


@dataclass(frozen=True)
class Table:
    """One published table: its fields, and which of its counts add up to a total that is published too.

    ``rows_split``   (count column, columns naming the group): within a group, the rows split a total that a reader
                     can know. If exactly one row's count is held back, a second one is held back with it.
    ``columns_split`` (total column, part columns): in a row, the parts add up to the total. If exactly one part is
                     held back while the total is shown, a second part is held back with it.
    """

    fields: Dict[str, Field]
    rows_split: Tuple[Tuple[str, Tuple[str, ...]], ...] = ()
    columns_split: Tuple[Tuple[str, Tuple[str, ...]], ...] = ()

    def field_of(self, column: str) -> Optional[Field]:
        if column in self.fields:
            return self.fields[column]
        for pattern, value in self.fields.items():
            if any(ch in pattern for ch in "*?[") and fnmatch.fnmatchcase(column, pattern):
                return value
        return None


@dataclass
class Breach:
    table: str
    column: str
    rule: str
    cells: int


# ---------------------------------------------------------------------------
# The rule for single numbers
# ---------------------------------------------------------------------------

def count_is_safe(value: float, small: int = SMALL) -> bool:
    """A count may be written unless it is from 1 to 10."""
    return not (1 <= value < small)


def share_is_safe(k: float, n: float, small: int = SMALL) -> bool:
    """k of n may be written if n is at least 11 and neither k nor n - k is from 1 to 10."""
    return bool(n >= small and count_is_safe(k, small) and count_is_safe(n - k, small))


def numerator_range(weighted_share: float, n: float, ratio: float) -> Tuple[float, float]:
    """The smallest and largest plain numerator a weighted share of n rows can come from, when no weight is more than ``ratio`` times another."""
    s = min(max(float(weighted_share), 0.0), 1.0)
    if s <= 0.0:
        return 0.0, 0.0
    if s >= 1.0:
        return float(n), float(n)
    low = n * s / (s + (1.0 - s) * ratio)
    high = n * s * ratio / (s * ratio + (1.0 - s))
    return low, high


def weighted_share_is_safe(weighted_share: float, n: float, ratio: float, small: int = SMALL) -> bool:
    """A weighted share may be written only if every plain numerator it could come from is safe, and every complement."""
    return share_range_is_safe(weighted_share, n, n, ratio, small)


def part_range(share_value: float, n_low: float, n_high: float, ratio: Optional[float]) -> Tuple[float, float]:
    """The fewest and the most requests a share can stand for, when its group has between ``n_low`` and ``n_high`` requests."""
    s = min(max(float(share_value), 0.0), 1.0)
    if ratio is None:
        if n_low == n_high:
            k = float(round(s * n_low))
            return k, k
        return s * n_low, s * n_high
    return numerator_range(s, n_low, ratio)[0], numerator_range(s, n_high, ratio)[1]


def range_is_safe(low: float, high: float, small: int = SMALL) -> bool:
    """A count known only to lie between two numbers is safe if it is certainly nobody, or certainly at least 11."""
    return bool(high < 0.5 or math.floor(low + 1e-9) >= small)


def share_range_is_safe(share_value: float, n_low: float, n_high: float, ratio: Optional[float], small: int = SMALL) -> bool:
    """A share may be written if its group is certainly 11 or more, and neither its numerator nor its complement can be from 1 to 10."""
    if not n_low >= small:
        return False
    s = min(max(float(share_value), 0.0), 1.0)
    return range_is_safe(*part_range(s, n_low, n_high, ratio), small) and range_is_safe(*part_range(1.0 - s, n_low, n_high, ratio), small)


def quantile_is_safe(n: float, q: float, small: int = SMALL) -> bool:
    slack = 1e-9
    return bool(n * q >= small - slack and n * (1.0 - q) >= small - slack)


# ---------------------------------------------------------------------------
# Applying the rule to a table
# ---------------------------------------------------------------------------

def _numbers(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype="float64")


def _shown(series: pd.Series) -> np.ndarray:
    """Cells that say something: not empty, and not a marker."""
    text = series.astype("object")
    empty = text.isna() | text.astype(str).str.strip().isin(["", "nan", "None"])
    marker = text.astype(str).isin(MARKERS)
    return (~empty & ~marker).to_numpy()


def _marked(series: pd.Series) -> np.ndarray:
    return series.astype(str).isin(MARKERS).to_numpy()


def _amount(frame: pd.DataFrame, expression: str) -> Tuple[np.ndarray, np.ndarray]:
    """The value of "a", "a-b" or "a+b" per row, and where it cannot be known because one of its columns is held back or empty."""
    sign, total, unknown = 1.0, np.zeros(len(frame)), np.zeros(len(frame), dtype=bool)
    token = ""
    for ch in expression + "+":
        if ch in "+-":
            name = token.strip()
            if name not in frame.columns:
                raise KeyError(f"{name!r} is named in {expression!r} and is not a column of the table")
            values = _numbers(frame[name])
            unknown |= np.isnan(values)
            total = total + sign * np.nan_to_num(values)
            sign, token = (1.0 if ch == "+" else -1.0), ""
        else:
            token += ch
    return total, unknown


def _helper_missing(frame: pd.DataFrame, f: Field) -> bool:
    """A field checked through a helper column (its name starts with an underscore) that the published file no longer has.

    Helper columns exist only while a table is being written: the rule is applied with them, and they are dropped
    from the file. A published file is therefore read without them, and the field was settled when it was written.
    """
    names = []
    for expression in (f.of, f.k, f.part_of):
        if expression:
            names += [token.strip() for token in expression.replace("-", "+").split("+")]
    return any(name.startswith("_") and name not in frame.columns for name in names)


def _group(spec: Table, frame: pd.DataFrame, f: Field, depth: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The fewest and the most requests a field's value was computed from, per row, and where that cannot be known."""
    if depth > 4:
        raise RuntimeError("fields refer to each other in a circle")
    if f.through is not None:
        inner = spec.field_of(f.through)
        if inner is None or inner.kind != "share":
            raise KeyError(f"{f.through!r} is named as the share a group comes through and is not a share of the table")
        low, high, unknown = _numerator(spec, frame, f.through, inner, depth + 1)
        return low, high, unknown | ~_shown(frame[f.through])
    n, unknown = _amount(frame, f.of)
    return (np.zeros(len(frame)) if f.part else n), n, unknown


def _numerator(spec: Table, frame: pd.DataFrame, column: str, f: Field, depth: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The fewest and the most requests a share's numerator can be, per row."""
    if f.k is not None:
        k = _numbers(frame[f.k])
        return np.nan_to_num(k), np.nan_to_num(k), np.isnan(k)
    low, high, unknown = _group(spec, frame, f, depth)
    s = _numbers(frame[column]) / (100.0 if f.pct else 1.0)
    pairs = [part_range(a, b, c, f.weights) for a, b, c in zip(np.nan_to_num(s), low, high)]
    return np.array([p[0] for p in pairs], dtype=float), np.array([p[1] for p in pairs], dtype=float), unknown | np.isnan(s)


def must_hide(spec: Table, frame: pd.DataFrame) -> Dict[str, np.ndarray]:
    """For each classified column, the cells that the rule does not allow, given what the table shows now."""
    hide: Dict[str, np.ndarray] = {}
    for column in frame.columns:
        f = spec.field_of(column)
        if f is None or f.kind in ("key", "setting", "other") or _helper_missing(frame, f):
            continue
        shown = _shown(frame[column])
        values = _numbers(frame[column])
        bad = np.zeros(len(frame), dtype=bool)
        if f.kind == "count":
            bad |= (values >= 1) & (values < SMALL)
            if f.part_of:
                whole, unknown = _amount(frame, f.part_of)
                rest = whole - values
                bad |= ~unknown & (rest >= 1) & (rest < SMALL)
        elif f.kind in ("share", "stat", "quantile") and (f.of is not None or f.through is not None):
            low, high, unknown = _group(spec, frame, f)
            bad |= unknown | (low < SMALL)
            if f.kind == "quantile":
                bad |= np.array([not quantile_is_safe(a, f.q) for a in low], dtype=bool)
            elif f.kind == "share":
                s = values / 100.0 if f.pct else values
                if f.k is not None:
                    k = _numbers(frame[f.k])
                    bad |= np.isnan(k) | np.array([not share_is_safe(a, b) for a, b in zip(np.nan_to_num(k), low)], dtype=bool)
                else:
                    bad |= np.array([not share_range_is_safe(a, b, c, f.weights) for a, b, c in zip(np.nan_to_num(s), low, high)], dtype=bool)
        elif f.kind == "follows":
            for other in f.follows.split(","):
                bad |= ~_shown(frame[other])
        hide[column] = bad & shown
    return hide


def _blank(frame: pd.DataFrame, column: str, cells: np.ndarray, marker=np.nan) -> None:
    if cells.any():
        frame[column] = frame[column].astype("object")
        frame.loc[cells, column] = marker


def apply(spec: Table, frame: pd.DataFrame) -> pd.DataFrame:
    """The table with everything the rule does not allow held back. Counts get a marker, values are left empty."""
    unknown = [str(column) for column in frame.columns if spec.field_of(str(column)) is None]
    if unknown:
        raise KeyError("columns without a classification: " + ", ".join(unknown) + ". Say what each one is in report_fields.py before the table is written.")
    out = frame.copy()
    for _ in range(12):
        changed = False
        hide = must_hide(spec, out)
        for column, cells in hide.items():
            if not cells.any():
                continue
            changed = True
            f = spec.field_of(column)
            if f.kind == "count":
                values = _numbers(out[column])
                small = cells & (values >= 1) & (values < SMALL)
                _blank(out, column, small, UNDER)
                _blank(out, column, cells & ~small, WITHHELD)
            else:
                _blank(out, column, cells)
        for column, within in spec.rows_split:
            changed |= _hold_back_a_second_row(out, column, list(within))
        for total, parts in spec.columns_split:
            changed |= _hold_back_a_second_part(out, total, list(parts))
        if not changed:
            return out
    raise RuntimeError("the rule did not settle on this table")


def _hold_back_a_second_row(frame: pd.DataFrame, column: str, within: List[str]) -> bool:
    """Where exactly one row of a group has its count held back, hold back the smallest count still shown in that group."""
    marked = pd.Series(_marked(frame[column]), index=frame.index)
    groups = [frame.index] if not within else [part.index for _, part in frame.groupby(within, sort=False, observed=True, dropna=False)]
    changed = False
    for index in groups:
        if int(marked[index].sum()) != 1 or len(index) < 2:
            continue
        values = pd.to_numeric(frame.loc[index, column], errors="coerce")
        candidates = values[values > 0]                               # a zero gives nothing away and hides nothing
        if candidates.empty:
            continue
        frame[column] = frame[column].astype("object")
        frame.loc[candidates.idxmin(), column] = WITHHELD
        changed = True
    return changed


def _hold_back_a_second_part(frame: pd.DataFrame, total: str, parts: List[str]) -> bool:
    """Where a row shows its total and exactly one part is held back, hold back the smallest other part."""
    changed = False
    total_shown = _shown(frame[total])
    marked = np.column_stack([_marked(frame[p]) for p in parts])
    numbers = np.column_stack([_numbers(frame[p]) for p in parts])
    for i in np.flatnonzero(total_shown & (marked.sum(axis=1) == 1)):
        candidates = [(numbers[i, j], parts[j]) for j in range(len(parts)) if not marked[i, j] and numbers[i, j] > 0]
        if not candidates:
            continue
        _, name = min(candidates)
        frame[name] = frame[name].astype("object")
        frame.loc[frame.index[i], name] = WITHHELD
        changed = True
    return changed


def check(name: str, frame: pd.DataFrame, registry: Optional[Dict[str, Table]] = None) -> List[Breach]:
    """What a table shows that the rule does not allow, and anything in it that has no classification."""
    registry = REGISTRY if registry is None else registry
    spec = registry.get(name)
    if spec is None:
        return [Breach(name, "", "the table is not classified", int(frame.size))]
    found = [Breach(name, str(column), "the column is not classified", int(len(frame))) for column in frame.columns if spec.field_of(str(column)) is None]
    if found:
        return found
    rules = {"count": "a count from 1 to 10, or one whose complement is", "share": "a share whose group, numerator or complement is under 11",
             "stat": "a value computed from fewer than 11 requests", "quantile": "a percentile without 11 requests on each side",
             "follows": "a value that gives away one that is held back"}
    for column, cells in must_hide(spec, frame).items():
        if cells.any():
            found.append(Breach(name, column, rules[spec.field_of(column).kind], int(cells.sum())))
    settled = frame.copy()
    for column, within in spec.rows_split:
        if _hold_back_a_second_row(settled, column, list(within)):
            found.append(Breach(name, column, "a single held-back count that the other rows give away", 1))
    for total, parts in spec.columns_split:
        if _hold_back_a_second_part(settled, total, list(parts)):
            found.append(Breach(name, total, "a single held-back part that the total and the other parts give away", 1))
    return found


def certified_fields(registry: Optional[Dict[str, Table]] = None) -> pd.DataFrame:
    """Every field that is declared safe by a reason and not by a count in its own row."""
    registry = REGISTRY if registry is None else registry
    rows = [{"table": name, "column": column, "kind": f.kind, "why_it_is_safe": f.certified}
            for name, spec in sorted(registry.items()) for column, f in spec.fields.items() if f.certified]
    return pd.DataFrame(rows, columns=["table", "column", "kind", "why_it_is_safe"])


def flatten(obj, prefix: str = "") -> Dict[str, object]:
    """A JSON summary as one row: every value under its dotted path, so that it can be classified and checked like a table."""
    out: Dict[str, object] = {}
    if isinstance(obj, dict):
        for key, value in obj.items():
            out.update(flatten(value, f"{prefix}{key}."))
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            out.update(flatten(value, f"{prefix}{i}."))
    else:
        out[prefix[:-1]] = obj
    return out


def json_frame(obj) -> pd.DataFrame:
    return pd.DataFrame([flatten(obj)]).astype("object")


def apply_json(spec: Table, obj):
    """A JSON summary with everything the rule does not allow replaced: a count by its marker, a value by null."""
    before = json_frame(obj)
    after = apply(spec, before)
    changed = {}
    was_shown = {column: bool(_shown(before[column])[0]) for column in before.columns}
    for column in before.columns:
        new = after[column].iloc[0]
        if not was_shown[column]:
            continue                                                  # what was empty stays exactly as it was written
        if str(new) in MARKERS:
            changed[column] = str(new)
        elif new is None or (isinstance(new, float) and np.isnan(new)):
            changed[column] = None

    def rebuild(node, prefix: str):
        if isinstance(node, dict):
            return {key: rebuild(value, f"{prefix}{key}.") for key, value in node.items()}
        if isinstance(node, (list, tuple)):
            return [rebuild(value, f"{prefix}{i}.") for i, value in enumerate(node)]
        return changed.get(prefix[:-1], node) if prefix[:-1] in changed else node

    return rebuild(obj, "")


# ---------------------------------------------------------------------------
# The classification
# ---------------------------------------------------------------------------

MANY = "every row is computed on the 57,721 requests scored at the 7-day cap, the 42,751 at the 30-day cap, or the answered ones among them"
NAMES: Dict[str, Field] = {"cap_days": SETTING, "horizon_days": SETTING, "model": KEY, "label": KEY, "kind": KEY, "population": KEY, "fold": KEY, "service": KEY, "group": KEY,
                           "reading": KEY, "metric": KEY, "reference": KEY}


def _table(fields: Dict[str, Field], **more) -> Table:
    return Table({**NAMES, **fields}, **more)


REGISTRY: Dict[str, Table] = {
    "headline.csv": _table({"cases": COUNT, "median_ae_middle": quantile(0.5, "cases"), "p90_abs_error_middle": quantile(0.9, "cases"),
                            "within_1d_middle": share("cases"), "within_3d_middle": share("cases"), "coverage": share("cases"), "coverage_minus_claim": follows("coverage"),
                            "share_upper_end_at_cap": share("cases"),
                            "coverage_when_closed_in_time": stat(certified="a share of the scored requests of the row that were closed in time: thousands of requests, "
                                                                           "counted in by_outcome.csv, and no such share is within 5 points of 0 or of 1"),
                            "coverage_when_not_closed": stat(certified="a share of the scored requests of the row that were not closed in time: thousands of requests, "
                                                                       "counted in by_outcome.csv, and no such share is within 5 points of 0 or of 1"),
                            "*": stat("cases")}),
    "paired_differences.csv": _table({"cases": COUNT, "calendar_weeks": OTHER, "*": stat("cases")}),
    "yes_no_by_horizon.csv": _table({"cases": COUNT, "observed_share": share("cases"), "share_answered_yes": share("cases"), "share_of_answers_wrong": share("cases"),
                                     "*": stat("cases")}),
    "primary_metric.csv": _table({"cases": COUNT, "*": stat("cases")}),
    "by_fold.csv": _table({"cases": COUNT, "share_not_closed_in_time": share("cases"), "*": stat("cases")}),
    # The five outcomes split the scored requests of a cap, whose number is published in cohorts.csv: where one count is held back, a second is too.
    "by_outcome.csv": _table({"cases": COUNT, "share_of_cases": follows("cases"), "*": stat("cases")}, rows_split=(("cases", ("cap_days", "model")),)),
    "by_service.csv": _table({"cases": COUNT, "share_not_closed_in_time": share("cases"), "*": stat("cases")}),
    "by_status.csv": _table({"status_on_the_day": KEY, "scored": COUNT, "share": follows("scored")}, rows_split=(("scored", ("cap_days",)),)),
    "closed_cases_only.csv": _table({"cases": COUNT, "share_of_all_requests": follows("cases"), "median_ae": quantile(0.5, "cases"), "forecast_used": KEY, "warning": KEY,
                                     "*": stat("cases")}),
    "cohorts.csv": _table({"requests_in_test_windows": COUNT, "scored": count(part_of="requests_in_test_windows"), "too_recent_to_score": count(part_of="requests_in_test_windows"),
                           "closed_in_time": count(part_of="scored"), "handed_off": count(part_of="scored"), "still_open_after_cap": count(part_of="scored"),
                           "mean_capped_days": stat("scored"), "median_capped_days": quantile(0.5, "scored"),
                           # the first and the last opening day of a population are the ends of the eight test windows, each a day with hundreds of requests
                           "first_opening_day": SETTING, "last_opening_day": SETTING, "calendar_weeks": OTHER},
                          columns_split=(("scored", ("closed_in_time", "handed_off", "still_open_after_cap")),)),
    "fits.csv": _table({"seconds": OTHER, "train_rows": COUNT, "rows_offered": COUNT, "free_memory_gb": OTHER, "at_utc": KEY, "commit": KEY, "calibration_rows_cap30": COUNT,
                        "coverage_before_adjustment_cap30": share("calibration_rows_cap30"),
                        "coverage_before_adjustment_cap7": stat(certified="a share of the same several thousand calibration rows as the column beside it, at the 7-day cap; "
                                                                          "no such share is within 10 points of 0 or of 1")}),
    # The largest difference between two computations of the same forecast measures the arithmetic, not a request: it is zero here.
    "repeat_check.csv": _table({"requests": COUNT, "largest_difference": OTHER, "share_of_values_identical": OTHER}),
    "stored_forecast_check.csv": _table({"requests_compared": COUNT, "requests_in_this_run": COUNT, "largest_difference": OTHER, "share_of_curve_points_differing_by_over_0.001": OTHER}),
    "summary.json": Table({"what": KEY, "not_comparable_with": KEY, "tag": KEY, "snapshot_id": KEY, "snapshot_content_hash": KEY, "build_id": KEY, "development_end": SETTING,
                           "latest_opening_day_scored": SETTING, "reserved_period_rows_read": COUNT, "folds.*": KEY, "requests_in_test_windows": COUNT,
                           "models_scored.*": KEY, "models_incomplete.*": KEY, "scored_by_code.*": KEY, "fitted_by_code.*": KEY,
                           "headline.*.cases": COUNT, "headline.*": stat(certified=MANY)}),
}


def write(table: pd.DataFrame, folder, name: str) -> pd.DataFrame:
    """Write a report table under its classification, and return it as written. A table or a column that is not classified cannot be written."""
    from pathlib import Path
    key = f"{name}.csv"
    spec = REGISTRY.get(key)
    if spec is None:
        raise KeyError(f"{key} is not classified: say what each of its columns is in report_rule.py before it is written")
    out = apply(spec, table)
    left = check(key, out, {key: spec})
    if left:
        raise ValueError(f"{key}: the rule could not be met for {[(b.column, b.rule) for b in left]}")
    out = out.drop(columns=[c for c in out.columns if str(c).startswith("_")])
    Path(folder).mkdir(parents=True, exist_ok=True)
    out.to_csv(Path(folder) / f"{name}.csv", index=False, lineterminator="\n")
    return out


def write_json(summary: Dict, folder, name: str) -> Dict:
    """Write a JSON summary under its classification, read as one row of dotted paths. Returns it as written."""
    import json
    from pathlib import Path
    key = f"{name}.json"
    spec = REGISTRY[key]
    out = apply_json(spec, summary)
    left = check(key, json_frame(out), {key: spec})
    if left:
        raise ValueError(f"{key}: the rule could not be met for {[(b.column, b.rule) for b in left]}")
    Path(folder).mkdir(parents=True, exist_ok=True)
    (Path(folder) / f"{name}.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    return out


def scan(reports) -> List[Breach]:
    """Everything the published tables and the summary under ``reports`` show that the rule does not allow. Names and numbers of cells, never a value."""
    import json
    from pathlib import Path
    reports = Path(reports)
    found: List[Breach] = []
    for path in sorted(reports.glob("*.csv")):
        found += check(path.name, pd.read_csv(path, dtype="object"))
    for path in sorted(reports.glob("*.json")):
        found += check(path.name, json_frame(json.loads(path.read_text(encoding="utf-8"))))
    return found
