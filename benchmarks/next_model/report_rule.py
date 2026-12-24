"""Every field of every published next-model table, classified, and the small-group rule applied from that classification.

Where this comes from
---------------------
The rule and the code that applies it (everything above "The classification" below) are copied unchanged from
``benchmarks/request_signals/report_fields.py`` on the branch research/request-signals, commit 2e47850. That is where
the rule was written down after Yash strengthened it on 23 December 2026, and where its tests were first written.
A copy is used here, and not an import, because this branch does not hold that research. If the rule changes there,
this copy has to be brought into line by hand. The classification at the bottom is this branch's own.

The tables of this branch were first published before the rule was strengthened. They were produced again
through it on 24 December 2026. ``common.write`` is the only way a table leaves a script, ``common.record_run`` the
only way a ledger line does, and the studies no longer print their working tables (``common.quiet``).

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

MANY = "every row is computed on a study population of thousands of requests"

# Columns that mean the same thing wherever they appear in this research. A table's own entries come after these and win.
NAMES: Dict[str, Field] = {
    "population": KEY, "model": KEY, "fold": KEY, "name": KEY, "compared_with": KEY, "variant": KEY, "type": KEY, "service": KEY, "group": KEY, "grouping": KEY,
    "split": KEY, "method": KEY, "experiment": KEY, "request_type": KEY, "request_types": KEY, "input_removed": KEY, "removed": KEY, "removed_from": KEY,
    "time_slot": KEY, "week": KEY, "year": KEY, "months_of_history": KEY, "history_starts": SETTING, "horizon_days": SETTING, "days": SETTING, "hours": SETTING,
    "level": SETTING, "days_of_history_visible": SETTING,
}


def _table(fields: Dict[str, Field], **more) -> Table:
    return Table({**NAMES, **fields}, **more)


def _scores(count_column: str = "cases", **fields: Field) -> Table:
    """Rows named by their keys, one count of requests, and every other column a value computed from those requests."""
    return _table({count_column: COUNT, **fields, "*": stat(count_column)})


def _closing(count_column: str = "cases", **fields: Field) -> Table:
    """The same, with the share of those requests that closed."""
    return _table({count_column: COUNT, "share_closed": share(count_column), **fields, "*": stat(count_column)})


def _made_new(**keys: Field) -> Table:
    """A service made to look new: its real requests, the average number of cases it was allowed to see, and scores on the real requests."""
    return _table({**keys, "requests": COUNT, "visible_cases": COUNT, "requests_30d": COUNT, "brier_30d": stat("requests_30d"),
                   "share_of_full_history_gain_30d": stat("requests_30d"), "*_30d": stat("requests_30d"), "*_30d_pct": stat("requests_30d"), "*": stat("requests")})


# Shares of the requests old enough for each answer. The helper columns hold how many those are. They are checked against and never published, so
# the number of requests that were still too recent, which is the rest of the row's count, cannot be worked out from the file.
_PARKING_DAYS = {
    "requests": COUNT, "_n_4h": COUNT, "_n_1d": COUNT, "_n_3d": COUNT, "_n_7d": COUNT,
    "closed_4h": share("_n_4h"), "closed_1d": share("_n_1d"), "closed_3d": share("_n_3d"), "closed_7d": share("_n_7d"), "handed_off_7d": share("_n_7d"),
    "answered": share("requests"), "reference_1d": stat("_n_1d"), "released_1d": stat("_n_1d"), "reference_7d": stat("_n_7d"), "released_7d": stat("_n_7d"),
    # the average forecast minus its gap is the closing share, so a gap is written only where the share is
    "released_minus_closed_1d": follows("closed_1d"), "released_minus_closed_7d": follows("closed_7d"),
}

REGISTRY: Dict[str, Table] = {
    # ---- model comparisons: a count of requests and scores computed on them ------------------------------------------------
    "combined_candidate/by_fold.csv": _scores(),
    "combined_candidate/by_horizon.csv": _scores(),
    "combined_candidate/calibration.csv": _scores(),
    "combined_candidate/ladder.csv": _scores(),
    "combined_candidate/criteria.csv": _table({"*": stat(certified="each figure is computed on the 57,721 development requests with all three answers known, or on the "
                                                                   "45,827 of them the product answered; the counts are in ladder.csv")}),
    "counting_candidates/by_fold.csv": _scores(),
    "counting_candidates/scores.csv": _scores(),
    "counting_candidates/by_horizon.csv": _closing(mean_forecast_minus_share_closed=follows("share_closed")),
    "counting_candidates/illegal_parking.csv": _closing("requests"),
    "counting_candidates/illegal_parking_by_day.csv": _closing("requests", filed_on=KEY),
    # The largest difference between a curve rebuilt here and the stored one is 2 to the power of -25: the rounding of a number stored in
    # single precision. It measures the arithmetic and says nothing about a request, so it is classified as such and not as a request's value.
    "counting_candidates/rebuild_check.csv": _table({"rebuilt": KEY, "stored": KEY, "requests": COUNT, "largest_difference": OTHER, "mean_difference": stat("requests")}),
    "counting_candidates/service_weeks.csv": _table({"service_weeks": OTHER, "*": stat(certified="computed over the weeks of a service that hold 100 or more requests, "
                                                                                                 "175 such weeks; no single week is shown")}),
    "drift_tracking/by_history_length.csv": _scores(),
    "drift_tracking/by_type.csv": _scores(best_variant=KEY),
    "drift_tracking/by_year.csv": _scores(),
    "drift_tracking/overall.csv": _closing(calendar_weeks=OTHER),
    "drift_tracking/parking_weeks.csv": _table({"cases": COUNT, "closed_1d": share("cases"), "closed_7d": share("cases"), "*": stat("cases")}),
    "drift_tracking/stability.csv": _table({"weeks": OTHER, "*": stat(certified="computed over the weeks of a request type that hold 100 or more cases, for types with "
                                                                                "150 or more such weeks; no single week is shown")}),
    "drift_tracking/weekly_gap.csv": _table({"type_weeks": OTHER, "*": stat(certified="computed over more than 3,000 weeks of request types, each week holding 100 or more "
                                                                                      "cases; no single week is shown")}),
    "filing_inputs/by_horizon.csv": _scores(),
    "filing_inputs/scores.csv": _scores(),
    # A service's channels split its requests, and the service's total is published elsewhere: where one channel's count is held back, a second is too.
    "filing_inputs/shares.csv": _table({"channel": KEY, "requests": COUNT, "_service_requests": COUNT, "share_of_service": share("_service_requests", k="requests"),
                                        "_n_1d": COUNT, "_n_7d": COUNT, "_n_30d": COUNT,
                                        "closed_1d": share("_n_1d"), "closed_7d": share("_n_7d"), "closed_30d": share("_n_30d")},
                                       rows_split=(("requests", ("service",)),)),
    "horizon_gain/closing_share_by_slot.csv": _table({"cases": COUNT, "all": share("cases"),
                                                      "*": stat(certified="the closing share of one of three time slots of a population of 37,203 or more requests: every slot "
                                                                          "holds more than 7,000, and no share is within 8 points of 0 or of 1")}),
    "horizon_gain/filing_time_gap.csv": _scores("cases_in_large_cells", services=OTHER),
    "horizon_gain/gain_along_the_curve.csv": _closing(outcome_variance=follows("share_closed")),
    "horizon_gain/gain_by_fold.csv": _scores(),
    "horizon_gain/gain_by_horizon.csv": _scores(),
    "horizon_gain/gain_by_service.csv": _table({"cases": COUNT, "closed_1d": share("cases"), "closed_3d": share("cases"), "closed_7d": share("cases"), "*": stat("cases")}),
    "horizon_gain/gain_by_time_slot.csv": _closing(share_of_cases=stat(certified="the part of a population of 45,827 or more requests that was filed in one of three time "
                                                                                 "slots; its numerator is the count in the same row")),
    "horizon_gain/headroom.csv": _closing(outcome_variance=follows("share_closed")),
    "horizon_gain/input_groups_by_horizon.csv": _scores(),
    "horizon_gain/murphy.csv": _scores(),
    "horizon_gain/recalibration_ceiling.csv": _table({"*": stat(certified=MANY)}),
    "input_ablation/cost_along_the_curve.csv": _closing(),
    "input_ablation/cost_by_horizon.csv": _closing(),
    "little_history/by_own_cases.csv": _table({"own_cases_seen": KEY, "requests": COUNT, "services": OTHER, "answered": share("requests"), "requests_30d": COUNT,
                                               "*_30d": stat("requests_30d"), "*": stat("requests")}),
    "little_history/legacy_made_young.csv": _made_new(),
    "little_history/legacy_made_young_by_type.csv": _made_new(),
    "little_history/made_young.csv": _made_new(),
    "little_history/made_young_by_service.csv": _made_new(),
    "little_history/made_rare.csv": _made_new(),
    "little_history/made_rare_by_service.csv": _made_new(),
    "little_history/mature_services.csv": _table({"cases_in_development": COUNT, "scored_requests": COUNT, "usual_team": KEY,
                                                  "_team_cases": COUNT, "_own_cases": count(part_of="_team_cases"), "share_of_its_usual_team": share("_team_cases", k="_own_cases"),
                                                  "closed_within_7d": share("scored_requests"), "_n_30d": COUNT, "closed_within_30d": share("_n_30d")}),
    "little_history/speed_carry_over.csv": _table({"system": KEY, "speed_measured_in": KEY, "applied_to": KEY, "services": OTHER,
                                                   "*": stat(certified="a slope and a correlation across 18 or more services, each with 10 or more closures expected in "
                                                                       "both stretches of the curve; no single service is shown")}),
    "little_history/team_start.csv": _scores(),
    "little_history/team_start_by_horizon.csv": _scores(),
    "little_history/teams.csv": _table({"services": KEY, "number_of_services": OTHER, "groups": OTHER,
                                        "*": stat(certified="computed across 44 or more services from the closing shares of every development request old enough for "
                                                            "the horizon; no single service is shown")}),
    "seasons/new_system_first_year.csv": _table({"months_in_new_system": OTHER, "legacy_pattern": KEY, "first_month": KEY, "last_month": KEY,
                                                 "*": stat(certified="computed across 10 or more months of a service, each month holding 50 or more requests; no single "
                                                                     "month's share is shown")}),
    "seasons/seasonal_pattern.csv": _table({"month": SETTING, "years": OTHER,
                                            "against_the_year": stat(certified="a mean over 4 to 7 years of how far a request type's closing share in one calendar month "
                                                                               "lies from its share for the whole year; every type has 7,811 or more requests")}),
    "seasons/seasonal_start.csv": _scores("requests"),
    "seasons/seasonal_types.csv": _table({"requests": COUNT, "years": OTHER, "mean_closed_7d": share("requests"), "slowest_month": KEY, "fastest_month": KEY, "repeats": KEY,
                                          "*": stat("requests")}),
    "slow_services/by_service.csv": _closing("requests", released_minus_closed=follows("share_closed")),
    # what could be explained is share closed times share not closed, and a skill is 1 minus a score over that: each gives the share back
    "slow_services/forecast_quality.csv": _table({"requests": COUNT, "share_closed": share("requests"), "what_could_be_explained": follows("share_closed"),
                                                  "*_skill": follows("share_closed"), "*_forecast_minus_closed": follows("share_closed"), "*": stat("requests")}),
    "slow_services/inputs.csv": _scores("requests"),
    "slow_services/services.csv": _table({"requests_7d": COUNT, "closed_7d": share("requests_7d"), "requests_30d": COUNT, "closed_30d": share("requests_30d"),
                                          "requests_60d": COUNT, "closed_60d": share("requests_60d"), "requests_90d": COUNT, "closed_90d": share("requests_90d"), "slow": KEY}),
    "slow_services/what_separates.csv": _closing("requests", spread_left_after_service=follows("share_closed"), groups=OTHER),
    "tree_inputs/by_horizon.csv": _closing(),
    "tree_inputs/calibration.csv": _scores(),
    "tree_inputs/scores.csv": _scores(),
    # ---- Illegal Parking: closing shares by week, day, weekday and hour ---------------------------------------------------------
    "illegal_parking/by_week.csv": _table(dict(_PARKING_DAYS)),
    "illegal_parking/by_day.csv": _table({"day": KEY, "weekday": KEY, "holiday": KEY, **_PARKING_DAYS}),
    "illegal_parking/by_weekday.csv": _table({"weekday": KEY, **{k: v for k, v in _PARKING_DAYS.items() if k not in ("_n_3d", "closed_3d", "handed_off_7d", "answered",
                                                                                                              "released_minus_closed_1d", "released_minus_closed_7d")}}),
    "illegal_parking/by_hour.csv": _table({"part_of_week": KEY, "hours": KEY, **{k: v for k, v in _PARKING_DAYS.items() if k not in ("_n_3d", "closed_3d", "handed_off_7d",
                                                                                                                                   "answered", "released_minus_closed_1d",
                                                                                                                                   "released_minus_closed_7d")}}),
    "illegal_parking/legacy_by_year.csv": _table({"requests": COUNT, "closed_1d": share("requests"), "closed_7d": share("requests"), "closed_30d": share("requests"),
                                                  "any_closure_7d": share("requests"), "never_closed": share("requests")}),
    "illegal_parking/legacy_weeks.csv": _table({"weeks": OTHER, "*": stat(certified="computed over the 52 or 53 weeks of a year, each week holding 200 or more requests; "
                                                                                    "no single week is shown, and no lowest or highest week")}),
    "illegal_parking/other_services.csv": _table({"rank_by_weekly_spread": OTHER, "weeks": OTHER, "days": OTHER,
                                                  "*": stat(certified="computed over 4 or more weeks of 100 or more requests and 20 or more days of 30 or more requests "
                                                                      "of a service; no single week or day is shown")}),
    "illegal_parking/persistence.csv": _table({"what": KEY, "value": stat(certified="computed over 39 days of Illegal Parking, each with more than 100 requests; no single "
                                                                                    "day is shown")}),
    "illegal_parking/three_week_windows.csv": _table({"window_starts": KEY, "requests": COUNT, "closed_7d": share("requests"), "released_7d": stat("requests"),
                                                      "reference_7d": stat("requests"), "released_gap": follows("closed_7d"), "reference_gap": follows("closed_7d")}),
    "illegal_parking/three_week_windows_by_service.csv": _table({"windows_checked": OTHER, "requests_per_window": OTHER, "windows_over_10_points_released": OTHER,
                                                                 "windows_over_10_points_reference": OTHER,
                                                                 "mean_abs_gap_released": stat(certified="a mean over a service's windows, each of 200 or more requests; the script "
                                                                                                         "leaves it empty for a service with a window whose closing share is held "
                                                                                                         "back, since the mean and the other windows would give that share away")}),
    # One row per fact, so the rows cannot be classified one by one. The script checks every share and percentile of this table against the rule
    # itself before it writes the table (illegal_parking.timing_is_safe), and stops if one fails.
    "illegal_parking/timing.csv": _table({"what": KEY, "value": stat(certified="each row rests on hundreds of requests: counts of 764 or more, shares with 62 or more requests "
                                                                               "on each side, percentiles with 791 or more; the script checks this before it writes")}),
    "illegal_parking/windows_by_length.csv": _table({"window_days": SETTING, "*": OTHER}),
}


# ---------------------------------------------------------------------------
# The ledger: one line per run, classified by the experiment that wrote it
# ---------------------------------------------------------------------------

LARGE = "a score, a share or a difference on a study population of thousands of requests"
RUN = {"experiment": KEY, "recorded_at_utc": KEY, "code": KEY, "code.*": KEY, "data.*": KEY, "features_hash": KEY, "seconds": OTHER, "settings.*": SETTING}
LEDGER: Dict[str, Table] = {
    "horizon_gain": Table({**RUN, "results.requests_in_7_day_cohort": COUNT, "results.*": stat(certified=LARGE)}),
    "counting_candidates": Table({**RUN, "results.requests": COUNT, "results.largest_difference_from_stored_counting_models": OTHER, "results.*": stat(certified=LARGE)}),
    "drift_tracking": Table({**RUN, "results.requests_forecast": COUNT, "results.*": stat(certified=LARGE)}),
    "input_ablation": Table({**RUN, "results.*": stat(certified=LARGE)}),
    # the weekly closing shares of Illegal Parking are in by_week.csv, where each is checked against its count; a week's share is written here only if it is written there
    "illegal_parking": Table({**RUN, "results.requests": COUNT, "results.rank_by_weekly_spread": OTHER, "results.three_week_windows.*": OTHER,
                              "results.*": stat(certified="the same numbers as in by_week.csv and persistence.csv, where each is checked; the script copies a week's "
                                                          "figure here only from the table as written")}),
    "slow_services": Table({**RUN, "results.slow_services.*": KEY, "results.*": stat(certified=LARGE)}),
    "filing_inputs": Table({**RUN, "results.*": stat(certified=LARGE)}),
    "seasons": Table({**RUN, "results.request_types_with_a_pattern": OTHER, "results.types_whose_pattern_repeats": OTHER, "results.seasonal_types.*": KEY,
                      "results.*": stat(certified=LARGE)}),
    "tree_inputs": Table({**RUN, "results.*": stat(certified=LARGE)}),
    "little_history": Table({**RUN, "results.largest_difference_from_stored_slot_curve": OTHER, "results.*": stat(certified=LARGE)}),
    "little_history_legacy": Table({**RUN, "results.requests": COUNT, "results.*": stat(certified=LARGE)}),
    "combined_candidate": Table({**RUN, "results.requests": COUNT, "results.folds_better.*": OTHER, "results.largest_difference_from_stored_counting_half": OTHER,
                                 "results.*": stat(certified=LARGE)}),
}


def scan(reports: "Path") -> List[Breach]:
    """Everything the published tables and the ledger under ``reports`` show that the rule does not allow. Names and numbers of cells, never a value."""
    import json
    from pathlib import Path
    reports = Path(reports)
    found: List[Breach] = []
    for path in sorted(reports.rglob("*.csv")):
        found += check(path.relative_to(reports).as_posix(), pd.read_csv(path, dtype="object"))
    ledger = reports / "ledger.jsonl"
    if ledger.exists():
        for number, line in enumerate(ledger.read_text(encoding="utf-8").splitlines(), 1):
            entry = json.loads(line)
            found += check(f"ledger line {number} ({entry.get('experiment')})", json_frame(entry), {f"ledger line {number} ({entry.get('experiment')})": LEDGER.get(entry.get("experiment"))})
    return found
