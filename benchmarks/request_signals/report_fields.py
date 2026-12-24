"""Every field of every published table, classified, and the small-group rule applied from that classification.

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
DESIGN = 16.0 / 5.6                      # the largest design weight of the 14-day sample over the smallest
COMPARISON = {"requests": COUNT, "without": stat("requests"), "difference_pct": stat("requests"), "ci_low_pct": stat("requests"), "ci_high_pct": stat("requests")}
FIELD_AUDIT_GROUP = {
    "city_file_cases": COUNT,
    "found_in_open311": share("city_file_cases", weights=DESIGN),
    # The requests found are not a column: they are the weighted share above of the row's cases, so their number is known only as a
    # range. Each value below is a weighted share of the found, and the described are in turn a share of the found.
    "with_description": share(through="found_in_open311", weights=DESIGN), "with_photo_at_filing": share(through="found_in_open311", weights=DESIGN),
    "with_description_or_photo": share(through="found_in_open311", weights=DESIGN), "with_any_photo_now": share(through="found_in_open311", weights=DESIGN),
    "likely_english_of_described": share(through="with_description", weights=DESIGN),
    "median_words": quantile(0.5, through="with_description"),
}
BOUNDS = {}
for _reading in ("pessimistic", "point", "calibrated", "optimistic"):
    # The closing share of both sources together and the gap give the closing share of the missing requests back by arithmetic,
    # so they are written only where that share is.
    BOUNDS[f"closed_share_missing_{_reading}"] = share("requests_missing_from_file", weights=DESIGN)
    for _name in (f"closed_share_both_{_reading}", f"gap_points_{_reading}", f"gap_low_{_reading}", f"gap_high_{_reading}"):
        BOUNDS[_name] = follows(f"closed_share_missing_{_reading}")


def _table(fields: Dict[str, Field], **more) -> Table:
    return Table(dict(fields), **more)


REGISTRY: Dict[str, Table] = {
    # ---- no requests in them at all -----------------------------------------------------------------------------------
    # Prices, token estimates and counts of invented sentences. No request of any resident is behind any of these numbers.
    "api_labeling/cost_per_thousand_photos.csv": _table({"prices_as_of": SETTING, "provider": KEY, "model": KEY, "pixels": KEY, "tier": KEY, "batch": KEY,
                                                         "visual_tokens_each": OTHER, "input_dollars_per_1000": OTHER, "counting_rule_listed_for_this_model": KEY}),
    "api_labeling/cost_per_thousand_sentences.csv": _table({"prices_as_of": SETTING, "provider": KEY, "model": KEY, "sentence_characters": SETTING, "case": KEY, "batch": KEY,
                                                            "prefix_cached": KEY, "instruction_tokens": OTHER, "sentence_tokens": OTHER, "output_tokens": OTHER,
                                                            "dollars_per_1000": OTHER, "sentences_for_100_dollars": OTHER}),
    # ---- seasons: legacy requests of earlier winters, two counting forecasts ---------------------------------------------------------------------
    "seasons/by_month.csv": _table({"service": KEY, "month_opened": SETTING, "requests_watched_7_days": COUNT, "closed_within_7_days": share("requests_watched_7_days"),
                                    "requests_watched_30_days": COUNT, "closed_within_30_days": share("requests_watched_30_days")}),
    "seasons/scores.csv": _table({"service": KEY, "opened": KEY, "rows": COUNT, "closed_within_7_days": share("rows"), "tested": KEY, "passes": KEY,
                                  "*": stat("rows")}),
    "seasons/by_winter.csv": _table({"service": KEY, "period": KEY, "rows": COUNT, "closed_within_7_days": share("rows"), "*": stat("rows")}),
    "seasons/start_of_window.csv": _table({"service": KEY, "weeks_into_the_window": KEY, "rows": COUNT, "closed_within_7_days": share("rows"), "*": stat("rows")}),
    "api_labeling/instruction_sizes.csv": _table({"service": KEY, "instruction_characters": OTHER, "schema_characters": OTHER, "tokens_*": OTHER, "fields": OTHER}),
    "api_labeling/cost_by_volume.csv": _table({"prices_as_of": SETTING, "provider": KEY, "model": KEY, "batch": KEY, "reports": SETTING, "dollars_*": OTHER,
                                               "batch_files_needed": OTHER}),
    "api_labeling/ten_dollar_pilot.csv": _table({"prices_as_of": SETTING, "provider": KEY, "model": KEY, "batch": KEY, "budget_dollars": SETTING, "sentences_*": OTHER}),
    "feature_availability.csv": _table({"*": KEY}),
    "source_inventory.csv": _table({"*": KEY}),
    "suppression_audit/found_before_repair.csv": _table({"found_on": KEY, "table": KEY, "check": KEY, "cells": OTHER}),
    "suppression_audit/found_under_the_stronger_rule.csv": _table({"found_on": KEY, "table": KEY, "column": KEY, "rule": KEY, "cells": OTHER}),
    "suppression_audit/certified_fields.csv": _table({"*": KEY}),
    # ---- model comparisons: a count of requests and scores computed on them ------------------------------------------------
    "baselines/by_service.csv": _table({"service": KEY, "requests": COUNT, "primary_*": stat("requests"), "8h_*": stat("requests")}),
    "baselines/scores.csv": _table({"population": KEY, "horizon": KEY, "model": KEY, "requests": COUNT, "score": stat("requests"), "vs_reference_pct": stat("requests"),
                                    "ci_low_pct": stat("requests"), "ci_high_pct": stat("requests"), "folds_better": OTHER}),
    # The share of recent requests has its numerator nowhere in the row, so it is not checked here: the script holds it back for a service
    # with fewer than 11 recent requests (see baselines.current_mix_weights), and the weight follows it.
    "baselines/current_mix.csv": _table({"service": KEY, "share_of_recent_requests": share(certified="held back by the script where the service has fewer than 11 recent requests; "
                                                                                                   "the recent requests of all services are in the thousands"),
                                         "scored_requests": COUNT, "used": KEY, "weight": follows("share_of_recent_requests"), "scored_requests_8_hours": COUNT}),
    "department_state/load_split.csv": _table({"split": KEY, "question": KEY, "population": KEY, **COMPARISON}),
    "department_state/redundancy.csv": _table({"new_input": KEY, "requests_checked": COUNT, "missing_share": share("requests_checked"),
                                               "explained_by_the_existing_39": stat("requests_checked"), "explained_by_all_51_inputs": stat("requests_checked")}),
    "department_state/units.csv": _table({"department": KEY, "team": KEY, "services": OTHER, "requests": COUNT,
                                          "share_of_cases_handled_by_the_usual_team": share("requests")}),
    "districts/by_department.csv": _table({"unit": KEY, "question": KEY, "department": KEY, **COMPARISON}),
    "districts/splits.csv": _table({"unit": KEY, "question": KEY, "against": KEY, "population": KEY, **COMPARISON}),
    "districts/units.csv": _table({"unit": KEY, "values": OTHER, "cases_in_the_smallest": COUNT,
                                   "share_of_cases_without_one": share(certified="a share of all development cases of the new system, over 100,000; the smallest share shown is over 100 cases")}),
    "operations/splits.csv": _table({"split": KEY, "question": KEY, "population": KEY, **COMPARISON}),
    "operations/splits_by_service.csv": _table({"split": KEY, "question": KEY, "service": KEY, **COMPARISON}),
    "weather/splits.csv": _table({"split": KEY, "question": KEY, "population": KEY, **COMPARISON}),
    "weather/splits_by_service.csv": _table({"split": KEY, "question": KEY, "service": KEY, **COMPARISON}),
    "weather/days.csv": _table({"split": KEY, "class": KEY, "development_days": OTHER, "requests": COUNT}),
    "paired_experiments.csv": _table({"study": KEY, "challenger": KEY, "compared_with": KEY, "question": KEY, "requests_scored_on": KEY, "requests": COUNT,
                                      "difference_pct": stat("requests"), "ci_low_pct": stat("requests"), "ci_high_pct": stat("requests"), "evidence": KEY,
                                      "interval_excludes_zero": KEY}),
    "place_in_blend/scores.csv": _table({"counting_half": KEY, "question": KEY, "population": KEY, "requests": COUNT, "released_blend": stat("requests"),
                                         "difference_pct": stat("requests"), "ci_low_pct": stat("requests"), "ci_high_pct": stat("requests")}),
    "tree_challenger/by_service.csv": _table({"model": KEY, "against": KEY, "question": KEY, "service": KEY, "requests": COUNT, "difference_pct": stat("requests"),
                                              "ci_low_pct": stat("requests"), "ci_high_pct": stat("requests")}),
    "tree_challenger/scores.csv": _table({"model": KEY, "against": KEY, "question": KEY, "population": KEY, "requests": COUNT, "score": stat("requests"),
                                          "against_score": stat("requests"), "difference_pct": stat("requests"), "ci_low_pct": stat("requests"), "ci_high_pct": stat("requests")}),
    "tree_challenger/two_by_two.csv": _table({"question": KEY, "population": KEY, "model": KEY, "score": stat(certified=MANY), "vs_counting_without_pct": stat(certified=MANY),
                                              "ci_low_pct": stat(certified=MANY), "ci_high_pct": stat(certified=MANY)}),
    "reconciliation/ladder.csv": _table({"model": KEY, "requests": COUNT, "primary_metric": stat("requests"), "vs_*_folds_better": OTHER, "vs_*": stat("requests")}),
    "reconciliation/matching_checks.csv": _table({"check": KEY, "passed": KEY,
                                                  "value": stat(certified="each value is a total of tens of thousands of requests, a date, or a score on such a total")}),
    "reconciliation/mix_adjustment.csv": _table({"service": KEY, "reserved_answered_requests": COUNT, "development_requests_used": COUNT, "development_answered_requests": COUNT,
                                                 "reference": stat("development_requests_used"), "slot_and_neighborhood": stat("development_requests_used"),
                                                 "blend": stat("development_requests_used"),
                                                 "share_of_reserved_answered": follows("reserved_answered_requests"),
                                                 "share_of_development_answered": follows("development_answered_requests")}),
    "reconciliation/paired_by_fold.csv": _table({"fold": KEY, "requests": COUNT, "*": stat("requests")}),
    "reconciliation/paired_by_horizon.csv": _table({"requests_group": KEY, "horizon": SETTING, "cohort": KEY, "requests": COUNT, "weeks": OTHER, "*": stat("requests")}),
    "reconciliation/paired_by_service.csv": _table({"service": KEY, "answered_requests": COUNT, "*": stat("answered_requests")}),
    # ---- horizons -----------------------------------------------------------------------------------------------------------------
    "horizons/daily_file_first_sight.csv": _table({"requests_group": KEY, "requests": COUNT, "median_hours_to_first_sight": quantile(0.5, "requests"),
                                                   "p10_hours": quantile(0.1, "requests"), "p90_hours": quantile(0.9, "requests"),
                                                   "first_seen_more_than_8_hours_after_filing": share("requests"),
                                                   "already_closed_or_handed_off_at_first_sight": share("requests")}),
    "horizons/eight_hours_or_end_of_day.csv": _table({"requests_group": KEY, "requests": COUNT, "closed_within_8_elapsed_hours": share("requests"),
                                                      "closed_by_the_end_of_the_filing_day": share("requests"), "the_two_answers_differ": share("requests")}),
    # The current-mix rows are weighted by service. The share closed is then not k of n for a whole k, and the plain check is used as an approximation:
    # every row has thousands of requests and the shares are far from 0 and 1.
    "horizons/first_hours.csv": _table({"hours": SETTING, "population": KEY, "model": KEY, "requests": COUNT, "share_closed": share("requests"), "score": stat("requests"),
                                        "vs_reference_pct": stat("requests"), "ci_low_pct": stat("requests"), "ci_high_pct": stat("requests")}),
    "horizons/first_hours_service.csv": _table({"service": KEY, "requests": COUNT, "closed_within_8_hours": share("requests"), "*": stat("requests")}),
    "horizons/pooling.csv": _table({"question": KEY, "services": KEY, "requests": COUNT, "service_count": OTHER, "*": stat("requests")}),
    "horizons/still_open.csv": _table({"still_open_after_days": SETTING, "closed_by_day": SETTING, "forecast": KEY, "requests": COUNT, "share_closed": share("requests"),
                                       "average_forecast": stat("requests"), "score": stat("requests"), "fell_back_for_a_tiny_denominator": count(part_of="requests"),
                                       "vs_service_curve_as_of_filing_pct": stat("requests"), "ci_low_pct": stat("requests"), "ci_high_pct": stat("requests")}),
    "horizons/still_open_by_service.csv": _table({"service": KEY, "still_open_after_5_days": COUNT, "closed_by_day_7": share("still_open_after_5_days"),
                                                  "*": stat("still_open_after_5_days")}),
    # ---- still open (the dynamic study) -----------------------------------------------------------------------------------------------
    "still_open/cohorts.csv": _table({"still_open_after_days": SETTING, "requests": COUNT, "closed_within_next_*_days": share("requests"),
                                      "what_a_new_request_is_told_for_7_days": stat("requests")}),
    "still_open/scores.csv": _table({"still_open_after": KEY, "forecast": KEY, "rows": COUNT, "score": stat("rows"), "vs_comparator_pct": stat("rows"),
                                     "ci_low_pct": stat("rows"), "ci_high_pct": stat("rows")}),
    "still_open/by_horizon.csv": _table({"next_days": SETTING, "forecast": KEY, "rows": COUNT, "score": stat("rows"), "vs_comparator_pct": stat("rows"),
                                         "ci_low_pct": stat("rows"), "ci_high_pct": stat("rows")}),
    "still_open/calibration.csv": _table({"still_open_after": KEY, "next_days": SETTING, "forecast": KEY, "rows": COUNT, "share_closed": share("rows"),
                                          "average_forecast": stat("rows")}),
    "still_open/by_service.csv": _table({"service": KEY, "rows": COUNT, "closed_within_next_7_days": share("rows"), "*": stat("rows")}),
    "still_open/by_channel.csv": _table({"channel": KEY, "forecast": KEY, "rows": COUNT, "closed_within_next_7_days": share("rows"), "*": stat("rows")}),
    "still_open/other_horizons.csv": _table({"still_open_after_days": SETTING, "next_days": SETTING, "rows": COUNT, "share_closed": share("rows"), "*": stat("rows")}),
    "still_open/remaining_time.csv": _table({"service": KEY, "still_open_after_days": SETTING, "rows": COUNT, "share_closed_within_*": share("rows"),
                                             "median_more_days": quantile(0.5, "rows"), "_with_forecast_middle": count(part_of="rows"),
                                             "share_with_a_forecast_middle_within_30_days": share("rows", k="_with_forecast_middle"),
                                             "_closed_by_the_forecast_middle": count(part_of="_with_forecast_middle"),
                                             "share_closed_by_the_forecast_middle": share("_with_forecast_middle", k="_closed_by_the_forecast_middle"),
                                             "typical_forecast_middle_more_days": stat("_with_forecast_middle"),
                                             "_with_rescaled_middle": count(part_of="rows"),
                                             "share_with_a_rescaled_middle_within_30_days": share("rows", k="_with_rescaled_middle"),
                                             "_closed_by_the_rescaled_middle": count(part_of="_with_rescaled_middle"),
                                             "share_closed_by_the_rescaled_middle": share("_with_rescaled_middle", k="_closed_by_the_rescaled_middle"),
                                             "typical_rescaled_middle_more_days": stat("_with_rescaled_middle")}),
    "still_open/inputs.csv": _table({"inputs": KEY, "next_days": SETTING, "group": KEY, "share_of_what_the_trees_learn": OTHER}),
    "still_open/delayed.csv": _table({"how_unusual_the_wait_is": KEY, "rows": COUNT, "closed_within_next_7_days": share("rows"), "*": stat("rows")}),
    "still_open/support.csv": _table({"earlier_requests_still_open_this_long": KEY, "rows": COUNT, "closed_within_next_7_days": share("rows"), "*": stat("rows")}),
    # ---- what an open request can be told (the study behind the contract) -------------------------------------------------------------
    "open_answer/scores.csv": _table({"question": KEY, "grouped_by": KEY, "group": KEY, "forecast": KEY, "rows": COUNT, "share_closed": share("rows"),
                                      "*": stat("rows")}),
    "open_answer/reliability.csv": _table({"next_days": SETTING, "forecast": KEY, "forecast_from": SETTING, "forecast_under": SETTING, "rows": COUNT,
                                           "share_closed": share("rows"), "average_forecast": stat("rows")}),
    "open_answer/delay_by_history.csv": _table({"how_unusual_the_wait_is": KEY, "earlier_requests_still_open_this_long": KEY, "rows": COUNT,
                                                "closed_within_next_7_days": share("rows"), "*": stat("rows")}),
    "open_answer/increments.csv": _table({"closed_after_days": SETTING, "and_by_day": SETTING, "requests": COUNT, "share_closed_in_the_step": share("requests"),
                                          "*": stat("requests")}),
    "open_answer/rehearsal_cohorts.csv": _table({"still_open_after_days": SETTING, "closed_by_day": SETTING, "requests": COUNT, "share_closed": share("requests"),
                                                 "*": stat("requests")}),
    "open_answer/shown.csv": _table({"forecast": KEY, "rules": KEY, "line": KEY, "moments": COUNT, "rows": count(part_of="moments"),
                                     "share_of_moments": share("moments", k="rows"), "closed_within_next_7_days": share("rows"),
                                     "forecast_for_7_days": stat("rows"), "score": stat("rows"), "_watched_30_days": count(part_of="rows"),
                                     "closed_within_next_30_days": share("_watched_30_days")}),
    "open_answer/ratios_by_fold.csv": _table({"fold_begins": KEY, "next_days": SETTING, "rows": COUNT, "share_closed": share("rows"), "*": stat("rows")}),
    "open_answer/by_period.csv": _table({"service": KEY, "asked": KEY, "rows": COUNT, "closed_within_next_7_days": share("rows"), "*": stat("rows")}),
    "open_answer/chance_words.csv": _table({"rules": KEY, "next_days": SETTING, "worded_as_in_ten": SETTING, "rows": COUNT, "share_closed": share("rows"),
                                            "average_forecast": stat("rows")}),
    # The wordings of one forecast, rule set, wait and measure add up to "every number shown", which is a row of the same table.
    "open_answer/days_shown.csv": _table({"forecast": KEY, "rules": KEY, "wait": KEY, "stated": KEY, "measure": KEY, "rows": COUNT, "share": share("rows")},
                                         rows_split=(("rows", ("forecast", "rules", "wait", "measure")),)),
    "open_answer/wait_statement.csv": _table({"days_after_filing": SETTING, "stated": KEY, "requests": COUNT, "share_closed_by_then": share("requests"),
                                              "average_stated_share": stat("requests")}),
    # ---- the sentences of the contract, scored as shown --------------------------------------------------------------------------------
    # Within a group of waits the sentences, the screens and the two-week periods each add up to a total that another of these tables gives.
    "open_wording/first_test.csv": _table({"open_for": KEY, "sentence": KEY, "rows": COUNT, "share_closed": share("rows"), "ci_low": stat("rows"), "ci_high": stat("rows"),
                                           "average_chance": stat("rows"), "verdict": KEY}, rows_split=(("rows", ("open_for",)),)),
    "open_wording/under_a_day.csv": _table({"open_for": KEY, "ratio": KEY, "rows": COUNT, "contract_sentences_*": OTHER, "sentences_judged_with_every_tenth": OTHER,
                                            "that_do_not_hold_with_every_tenth": OTHER, "issue_types": OTHER, "average_distance_by_issue_type": stat("rows"),
                                            "as_the_rule_is_written": KEY, "as_the_first_code_read_it": KEY}),
    "open_wording/recently_off.csv": _table({"open_for": KEY, "estimate": KEY, "all_estimates": COUNT, "rows": count(part_of="all_estimates"),
                                             "share_of_estimates": share("all_estimates", k="rows"), "share_closed": share("rows"), "average_chance": stat("rows"),
                                             "distance_by_issue_type_and_period": stat("rows"), "the_rule": KEY}, rows_split=(("rows", ("open_for",)),)),
    "open_wording/limit_by_half.csv": _table({"asked_in": KEY, "chance": KEY, "rows": COUNT, "share_closed": share("rows"), "average_chance": stat("rows")},
                                             rows_split=(("rows", ("chance",)),)),
    "open_wording/sentences.csv": _table({"open_for": KEY, "sentence": KEY, "rows": COUNT, "share_closed": share("rows"), "ci_low": stat("rows"), "ci_high": stat("rows"), "verdict": KEY},
                                         rows_split=(("rows", ("open_for",)),)),
    "open_wording/months.csv": _table({"open_for": KEY, "sentence": KEY, "rows": COUNT, "share_closed": share("rows"), "ci_low": stat("rows"), "ci_high": stat("rows"), "verdict": KEY,
                                       "the_line": KEY}, rows_split=(("rows", ("open_for",)),)),
    "open_wording/screens.csv": _table({"open_for": KEY, "screen": KEY, "moments": COUNT, "rows": count(part_of="moments"), "share_of_moments": share("moments", k="rows"),
                                        "closed_within_next_7_days": share("rows")}, rows_split=(("rows", ("open_for",)),)),
    "open_wording/primary_answers.csv": _table({"open_for": KEY, "primary_answer": KEY, "rows": COUNT, "share_right": share("rows"), "share_right_or_within_5_points": share("rows"),
                                                "average_share_still_open_stated": stat("rows"), "average_share_still_open_that_held": stat("rows")},
                                               rows_split=(("rows", ("open_for",)),)),
    "open_wording/short_history.csv": _table({"open_for": KEY, "issue_type_on_record_for": KEY, "service": KEY, "rows": COUNT, "share_closed": share("rows"),
                                              "primary_answer_right": share("rows"), "*": stat("rows")}),
    "open_wording/closed_by_now.csv": _table({"open_for": KEY, "rows": COUNT, "share_with_the_same_words": share("rows"), "share_within_one_tenth": share("rows")}),
    "open_wording/by_period.csv": _table({"open_for": KEY, "two_weeks_from": KEY, "rows": COUNT, "share_closed": share("rows"), "*": stat("rows")}, rows_split=(("rows", ("open_for",)),)),
    "open_wording/by_type.csv": _table({"open_for": KEY, "service": KEY, "rows": COUNT, "share_closed": share("rows"), "*": stat("rows")}),
    "open_wording/cost_of_words.csv": _table({"open_for": KEY, "what_is_shown": KEY, "rows": COUNT, "*": stat("rows")}),
    "open_wording/next_wait.csv": _table({"first_seen_at": KEY, "pairs": COUNT, "no_estimate_at_the_next_wait": count(part_of="pairs"),
                                          "share_with_no_estimate_at_the_next_wait": share("pairs", k="no_estimate_at_the_next_wait"), "the_same_sentence": count(part_of="pairs"),
                                          "share_with_the_same_sentence": share("pairs", k="the_same_sentence"), "one_tenth_apart": count(part_of="pairs"),
                                          "share_one_tenth_apart": share("pairs", k="one_tenth_apart"), "two_or_more_tenths_apart": count(part_of="pairs"),
                                          "share_two_or_more_tenths_apart": share("pairs", k="two_or_more_tenths_apart")},
                                         columns_split=(("pairs", ("no_estimate_at_the_next_wait", "the_same_sentence", "one_tenth_apart", "two_or_more_tenths_apart")),)),
    "open_answer/stability.csv": _table({"forecast": KEY, "pairs": COUNT, "_number_first": count(part_of="pairs"),
                                         "share_with_a_number_at_the_earlier_age": share("pairs", k="_number_first"),
                                         "_number_then_none": count(part_of="_number_first"),
                                         "share_of_those_with_no_number_at_the_later_age": share("_number_first", k="_number_then_none"),
                                         "_number_twice": count(part_of="_number_first"), "_slipped": count(part_of="_number_twice"),
                                         "share_whose_stated_end_moved_later": share("_number_twice", k="_slipped"),
                                         "_came_forward": count(part_of="_number_twice"),
                                         "share_whose_stated_end_moved_earlier": share("_number_twice", k="_came_forward"),
                                         "typical_move_of_the_stated_end_days": quantile(0.5, "_number_twice")}),
    # ---- operations -------------------------------------------------------------------------------------------------------------------
    "operations/graffiti_by_team.csv": _table({"team": KEY, "requests": COUNT, "closed_within_7_days": share("requests"), "closed_within_30_days": share("requests"),
                                               "share_noted_of_all": share("requests"), "inside_open_space": share("requests")}),
    # Closures within 30 days are a share of the week's requests old enough to be watched that long, which is at most the week's requests: the
    # check on the week's requests is the cautious one. The share noted is a share of the week's closures, bounded the same way.
    "operations/graffiti_by_week.csv": _table({"opening_week": KEY, "requests": COUNT, "closed_within_1_day": share("requests"), "closed_within_7_days": share("requests"),
                                               "closed_within_30_days": share("requests"), "share_of_closures_noted": share("requests"),
                                               "handled_by_property_management": share("requests")}),
    "operations/graffiti_legacy.csv": _table({"month_opened": KEY, "requests": COUNT, "closed_within_*_days": share("requests")}),
    "operations/place_and_team.csv": _table({"service": KEY, "cases": COUNT, "cases_inside": count(part_of="cases"), "share_inside_open_space": share("cases", k="cases_inside"),
                                             "parks_team_if_inside": share("cases_inside"), "closed_1_day_inside": share("cases_inside"), "closed_7_days_inside": share("cases_inside"),
                                             "parks_team_if_outside": share("cases-cases_inside"), "closed_1_day_outside": share("cases-cases_inside"),
                                             "closed_7_days_outside": share("cases-cases_inside")}),
    # ---- the 14-day sample: shares weighted by the sample design ----------------------------------------------------------------------------
    "field_audit/by_channel.csv": _table({"channel_raw": KEY, **FIELD_AUDIT_GROUP}),
    "field_audit/by_month.csv": _table({"month": KEY, **FIELD_AUDIT_GROUP}),
    "field_audit/by_outcome.csv": _table({"outcome_seen_by_end_of_development": KEY, **FIELD_AUDIT_GROUP}),
    "field_audit/by_period_and_channel.csv": _table({"period": KEY, "channel_raw": KEY, **FIELD_AUDIT_GROUP}),
    "field_audit/by_service.csv": _table({"service_raw": KEY, **FIELD_AUDIT_GROUP}, rows_split=(("city_file_cases", ()),)),
    "field_audit/by_service_and_channel.csv": _table({"service_raw": KEY, "channel_raw": KEY, **FIELD_AUDIT_GROUP}, rows_split=(("city_file_cases", ("service_raw",)),)),
    "field_audit/clock_check.csv": _table({"reading": KEY, "requests": COUNT, "within_1_second": share("requests"), "within_1_minute": share("requests"),
                                           "median_gap_seconds": quantile(0.5, "requests")}),
    "field_audit/collection.csv": _table({"day": KEY, "period": KEY, "weekday": KEY, "calls": OTHER, "open311_requests": COUNT, "city_file_cases": COUNT,
                                          "duplicates_across_pages": COUNT, "outside_window": COUNT, "ended_by": KEY}),
    "field_audit/description_words_by_service.csv": _table({"service_raw": KEY, "descriptions": COUNT, "10%": quantile(0.1, "descriptions"), "50%": quantile(0.5, "descriptions"),
                                                            "90%": quantile(0.9, "descriptions")}),
    "field_audit/first_photo_seconds_after_request.csv": _table({"channel": KEY, "requests_with_a_photo": COUNT,
                                                                 **{level: quantile(float(level), "requests_with_a_photo") for level in ("0.01", "0.05", "0.25", "0.5", "0.75", "0.95", "0.99")}}),
    "field_audit/identifiers_redacted.csv": _table({"identifier": KEY, "descriptions_with_one": COUNT, "share_of_descriptions": follows("descriptions_with_one")}),
    "field_audit/language.csv": _table({"language": KEY, "descriptions": COUNT, "share": follows("descriptions")}, rows_split=(("descriptions", ()),)),
    "field_audit/photo_timing.csv": _table({"channel": KEY, "bucket": KEY, "photos": COUNT, "share_of_channel": follows("photos")}, rows_split=(("photos", ("channel",)),)),
    "field_audit/service_label_differences.csv": _table({"city_file_service_22_december": KEY, "open311_service_when_read": KEY, "requests": COUNT}),
    # ---- missing requests ---------------------------------------------------------------------------------------------------------------------
    "missing_requests/case_numbers.csv": _table({"day": KEY, "weekday": KEY, "numbers_spanned": OTHER, "in_either_source": count(part_of="numbers_spanned"),
                                                 "in_neither": count(part_of="numbers_spanned"), "share_in_neither": share("numbers_spanned", k="in_neither")}),
    "missing_requests/closing_share_bounds.csv": _table({"service": KEY, "horizon_days": SETTING, "requests_in_file": COUNT, "requests_missing_from_file": COUNT,
                                                         "share_missing": share("requests_in_file+requests_missing_from_file", k="requests_missing_from_file"),
                                                         "closed_share_file": share("requests_in_file", weights=DESIGN), **BOUNDS}),
    "missing_requests/file_only.csv": _table({"service": KEY, "phone_requests_in_file": COUNT, "not_in_open311": count(part_of="phone_requests_in_file"),
                                              "share_not_in_open311": share("phone_requests_in_file", k="not_in_open311"),
                                              "closed_*_not_in_open311": share("not_in_open311", weights=DESIGN),
                                              "closed_*_in_open311": share("phone_requests_in_file-not_in_open311", weights=DESIGN)}),
    # The first column is named "requests" and holds the name of the group (filed in the app, phoned in), not a number.
    "missing_requests/neither_floor.csv": _table({"requests": KEY, "in_both": COUNT, "file_only": COUNT, "open311_only": COUNT,
                                                  "in_neither_if_independent": stat("in_both"), "as_share_of_all": stat("in_both")}),
    # The traits are counted on the 314 requests that only Open311 has and the 7,734 both have. Neither total is a column, so the plain
    # numerators are bounded from those totals, written here as the reason.
    "missing_requests/open311_only_traits.csv": _table({"trait": KEY, "open311_only_with_trait": COUNT,
                                                        "share_among_open311_only": follows("open311_only_with_trait"),
                                                        "missing_from_file_if_trait": follows("open311_only_with_trait"),
                                                        "share_among_in_both": share(certified="a weighted share of the 7,734 requests in both sources; held back by the script where its "
                                                                                               "numerator or complement could be under 11"),
                                                        "missing_from_file_if_not": share(certified="one minus a share of the requests without the trait, whose numerator is the 314 "
                                                                                                    "Open311-only requests less those with the trait; held back by the script where that is under 11")}),
    "missing_requests/open311_only_traits_by_service.csv": _table({"service": KEY, "open311_only": COUNT, "in_both": COUNT,
                                                                   "*_open311_only": share("open311_only", weights=DESIGN), "*_in_both": share("in_both", weights=DESIGN)}),
    "missing_requests/open_or_closed.csv": _table({"service": KEY, "open311_requests": COUNT, "open_today": count(part_of="open311_requests"),
                                                   "closed_today": count(part_of="open311_requests"),
                                                   "missing_from_file_if_open_today": share("open_today", weights=DESIGN),
                                                   "missing_from_file_if_closed_today": share("closed_today", weights=DESIGN),
                                                   # The difference and the two shares below are arithmetic on the same four numbers of requests
                                                   # (open or closed today, missing or present), so they are written only where both shares above are.
                                                   "difference_*": follows("missing_from_file_if_open_today", "missing_from_file_if_closed_today"),
                                                   "share_open_today_among_*": follows("missing_from_file_if_open_today", "missing_from_file_if_closed_today")}),
    "missing_requests/overlap.csv": _table({"service": KEY, "focus": KEY, "in_both": COUNT, "file_only": COUNT, "open311_only": COUNT,
                                            "share_of_file_not_in_open311": share("in_both+file_only", k="file_only"),
                                            "share_of_open311_not_in_file": share("in_both+open311_only", k="open311_only")}),
    # The two readings agree except where one says closed and the other does not, so any two of these shares give the third.
    "missing_requests/reading_check.csv": _table({"service": KEY, "horizon_days": SETTING, "requests_in_both": COUNT,
                                                  "closed_per_file": share("requests_in_both", weights=DESIGN), "closed_per_optimistic_reading": share("requests_in_both", weights=DESIGN),
                                                  "file_closed_but_point_says_no": share("requests_in_both", weights=DESIGN),
                                                  "point_says_closed_but_file_does_not": share("requests_in_both", weights=DESIGN),
                                                  "closed_per_point_reading": follows("file_closed_but_point_says_no", "point_says_closed_but_file_does_not"),
                                                  "agreement_of_point_reading": follows("file_closed_but_point_says_no", "point_says_closed_but_file_does_not"),
                                                  "of_those_a_hand_off_in_the_file": follows("point_says_closed_but_file_does_not"),
                                                  # Each is a share of the requests in one state today, and how many those are is not in the table.
                                                  "file_closed_if_*": share("requests_in_both", weights=DESIGN, part=True)}),
    "missing_requests/what_if_neither.csv": _table({"service": KEY, "horizon_days": SETTING, "unseen_share_of_all_requests": SETTING,
                                                    "closed_share_file": stat(certified="the same share as in closing_share_bounds.csv, which is checked there against its counts"),
                                                    "closed_share_both_calibrated": stat(certified="the same share as in closing_share_bounds.csv, which is checked there against its counts"),
                                                    "if_unseen_*": stat(certified="arithmetic on the two shares beside it and an assumed share of unseen requests")}),
    # ---- the day-to-day comparison of the City's file -----------------------------------------------------------------------------------------------
    "city_file_changes/fields_changed.csv": _table({"field": KEY, "cases": KEY, "n": COUNT, "changed": count(part_of="n"), "share_changed": share("n", k="changed"),
                                                    "of_which_was_empty_before": count(part_of="changed")}),
    "city_file_changes/presence.csv": _table({"what": KEY, "cases": COUNT}),
    "city_file_changes/service_changes.csv": _table({"from": KEY, "to": KEY, "cases": COUNT}),
    "city_file_changes/team_changes_of_open_cases.csv": _table({"service": KEY, "from": KEY, "to": KEY, "cases": COUNT}),
    "city_file_changes/late_arrivals_by_service.csv": _table({"service": KEY, "cases": COUNT}),
    "city_file_changes/late_arrivals.csv": _table({"*": COUNT}),
    "city_file_changes/by_day.csv": _table({"copy_published": KEY, "compared_with": KEY, "cases_in_both": COUNT, "*": count(part_of="cases_in_both")}),
    # ---- JSON summaries, each read as one row of dotted paths -----------------------------------------------------------------------------------------
    "api_labeling/mock_run.json": _table({"*": OTHER}),                       # invented sentences sent to a stand-in: no request of any resident is in it
    "prototype/measurements.json": _table({"*": OTHER}),
    "text_model/measurements.json": _table({"*": OTHER}),
    "baselines/selection.json": _table({"rule": KEY, "*.horizon": KEY, "*.best_model": KEY, "*.tied_models.*": KEY, "*.locked": KEY, "*.tied_within_pct": SETTING,
                                        "*.n_cases": COUNT, "*.n_blocks": OTHER, "*": stat(certified="scores and differences on the supportable or current-mix population, about 52,000 requests")}),
    "reconciliation/summary.json": _table({"*.note": KEY, "*.requests": COUNT, "*.folds_better": OTHER, "*.weeks": OTHER,
                                           "*": stat(certified="scores, differences and shares on the answered development requests (45,827) or the reserved answered requests (11,905); "
                                                               "the smallest share is over 250 requests")}),
    "field_audit/summary.json": _table({"calls_used": OTHER, "sampled_days": OTHER, "photo_titles_seen.*": KEY, "unexpected_response_keys.*": KEY,
                                        "city_cases_found_in_open311": COUNT, "city_file_cases_on_sampled_days": COUNT, "described_requests": COUNT,
                                        "open311_ids_with_unexpected_format": COUNT, "open311_requests_not_in_city_file": COUNT, "open311_requests_on_sampled_days": COUNT,
                                        "photos_after_filing": COUNT, "photos_seen": COUNT, "responses_with_structured_answers": COUNT,
                                        "clock_utc_reading_within_1s": share("city_cases_found_in_open311"), "clock_wall_reading_within_1s": share("city_cases_found_in_open311"),
                                        "descriptions_shared_by_5_or_more_requests": share("described_requests"), "descriptions_unique": share("described_requests"),
                                        "join_rate_unweighted": share("city_file_cases_on_sampled_days", k="city_cases_found_in_open311"),
                                        "join_rate_weighted": share("city_file_cases_on_sampled_days", weights=DESIGN),
                                        "photos_after_filing_within_5_min_of_closure": share("photos_after_filing"), "photos_at_filing_share": share("photos_seen"),
                                        "responses_with_a_status_note": share("open311_requests_on_sampled_days"), "service_label_agreement": share("city_cases_found_in_open311")}),
    "missing_requests/summary.json": _table({"sampled_days": OTHER, "file_requests": COUNT, "open311_requests": COUNT, "in_both": COUNT, "open311_only": COUNT, "file_only": COUNT,
                                             "gap_points_7_days_*": stat(certified="each gap is published with its counts in closing_share_bounds.csv and is checked there"),
                                             "share_of_case_numbers_in_neither_source": stat(certified="a share of about 14,000 case numbers on the sampled days, near one half"),
                                             "requests_in_neither_source_if_independent": stat(certified="an estimate from the three overlap counts, not a count of requests seen")}),
    "city_file_changes/summary.json": _table({"*": KEY}),
}


# ---------------------------------------------------------------------------
# The prospective evaluation and its rehearsal write the same tables
# ---------------------------------------------------------------------------

def _closing(requests: str = "requests") -> Dict[str, Field]:
    """A share closed with its numerator as a helper column, the average forecast, and the gap between the two, which gives the share away."""
    return {"_closed": count(part_of=requests), "share_closed": share(requests, k="_closed"), "average_forecast": stat(requests), "gap": follows("share_closed")}


EVALUATION: Dict[str, Table] = {
    "coverage.csv": _table({"week": KEY, "requests": COUNT, "_supportable": count(part_of="requests"), "_answered": count(part_of="requests"), "_no_file": count(part_of="requests"),
                            "share_supportable": share("requests", k="_supportable"), "share_answered": share("requests", k="_answered"),
                            "share_filed_after_96_hours_without_a_file": share("requests", k="_no_file")}),
    "scores.csv": _table({"population": KEY, "question": KEY, "role": KEY, "recipe": KEY, "requests": COUNT, "score": stat("requests")}),
    "scores_by_service.csv": _table({"service": KEY, "question": KEY, "recipe": KEY, "requests": COUNT, "score": stat("requests")}),
    "tests.csv": _table({"test": KEY, "challenger": KEY, "comparator": KEY, "question": KEY, "population": KEY, "service": KEY, "decides": KEY, "status": KEY, "passes": KEY,
                         "requests": COUNT, "weeks": OTHER, "holm_rank": OTHER, "interval_coverage_after_correction": SETTING, "share_of_resamples_not_better": OTHER,
                         "strongest_simple_method": KEY, "challenger_against_it_pct": stat("requests"),
                         "comparator_score": stat("requests"), "challenger_score": stat("requests"), "difference": stat("requests"), "difference_pct": stat("requests"),
                         "ci_low_pct": stat("requests"), "ci_high_pct": stat("requests"), "corrected_low_pct": stat("requests"), "corrected_high_pct": stat("requests")}),
    "differences_by_population.csv": _table({"test": KEY, "population": KEY, "is_the_tested_population": KEY, "requests": COUNT, "comparator_score": stat("requests"),
                                             "challenger_score": stat("requests"), "difference_pct": stat("requests"), "ci_low_pct": stat("requests"), "ci_high_pct": stat("requests")}),
    "calibration.csv": _table({"population": KEY, "recipe": KEY, "horizon": KEY, "requests": COUNT, **_closing(), "band_gap": stat("requests"), "within_tolerance": follows("share_closed")}),
    "calibration_by_service.csv": _table({"recipe": KEY, "service": KEY, "requests": COUNT, **_closing(), "within_tolerance": follows("share_closed")}),
    "still_open.csv": _table({"still_open_after_days": SETTING, "closed_by_day": SETTING, "requests": COUNT, **_closing(), "tolerance_applies": KEY,
                              "within_tolerance": follows("share_closed")}),
    "subgroups.csv": _table({"test": KEY, "group_kind": KEY, "group": KEY, "requests": COUNT, "difference_pct": stat("requests"), "ci_low_pct": stat("requests"),
                             "ci_high_pct": stat("requests"), "worse_by_more_than_5_pct": follows("difference_pct")}),
    "eight_hours.csv": _table({"fact": KEY, "requests": COUNT, "_count": count(part_of="requests"), "share": share("requests", k="_count")}),
    "answers_that_change.csv": _table({"test": KEY, "requests": COUNT, "_moved": count(part_of="requests"), "share_moved_10_points": share("requests", k="_moved"),
                                       "challenger_confident_forecasts": count(part_of="requests"), "comparator_confident_forecasts": count(part_of="requests"),
                                       "_challenger_confident_wrong": count(part_of="challenger_confident_forecasts"),
                                       "_comparator_confident_wrong": count(part_of="comparator_confident_forecasts"),
                                       "challenger_share_confident_wrong": share("challenger_confident_forecasts", k="_challenger_confident_wrong"),
                                       "comparator_share_confident_wrong": share("comparator_confident_forecasts", k="_comparator_confident_wrong")}),
    "capped_time.csv": _table({"recipe": KEY, "requests": COUNT, "mean_absolute_error_days_capped_at_7": stat("requests"), "bias_days": stat("requests")}),
    "cost.csv": _table({"step": KEY, "amount": OTHER, "unit": KEY}),
    "days.csv": _table({"day": KEY, "city_published": KEY, "same_day_copy": KEY, "schema": KEY, "checks_that_day": OTHER, "requests_filed": COUNT}),
    "copies_against_the_final_file.csv": _table({"field": KEY, "cases_compared": COUNT, "cases_that_differ": count(part_of="cases_compared")}),
    "thresholds.csv": _table({"outcome": KEY, "rule": KEY, "met": KEY, "basis": KEY}),
    "summary.json": _table({"mode": KEY, "window.*": KEY, "requests_in_the_window": COUNT, "supportable_with_all_three_answers": count(part_of="requests_in_the_window"),
                            "enough_requests_for_the_tests": KEY, "weeks": OTHER, "tests_passed.*": KEY, "tolerances_hold.*": KEY, "thresholds.*": KEY, "promotion": KEY,
                            "validity.same_day_copies": OTHER, "validity.days_in_the_window": OTHER, "validity.copies_in_the_store": OTHER, "validity.same_day_copies_needed": SETTING,
                            "validity.largest_channel_change_allowed": SETTING, "validity.pairs_of_daily_copies_compared": OTHER,
                            "validity.days_the_city_did_not_publish": OTHER, "validity.days_without_a_check": OTHER, "validity.days_with_added_columns": OTHER,
                            "validity.largest_share_of_open_cases_whose_channel_changed": stat(certified="written by data.channel_changes only where its numerator and the rest of "
                                                                                                        "its denominator are each zero or at least 11 cases; otherwise a sentence stands there"),
                            "validity.requests_filed_after_96_hours_without_a_file": count(part_of="requests_in_the_window"),
                            "validity.requests_on_an_older_file_than_scheduled": count(part_of="requests_in_the_window"),
                            "validity.requests_whose_place_differs_under_the_later_layer": count(part_of="requests_in_the_window"),
                            "validity.*": KEY}),
}
for _prefix in ("prospective", "prospective_rehearsal"):
    for _name, _spec in EVALUATION.items():
        REGISTRY[f"{_prefix}/{_name}"] = _spec


# ---------------------------------------------------------------------------
# The ledger: one line per run, classified by the experiment that wrote it
# ---------------------------------------------------------------------------

LARGE = "a score or a difference on a study population of thousands of requests"
RUN = {"experiment": KEY, "recorded_at_utc": KEY, "code": KEY, "code.*": KEY, "code_files_not_in_the_commit.*": KEY, "data.*": KEY, "features_hash": KEY, "seconds": OTHER,
       "settings.*": SETTING}
LEDGER: Dict[str, Table] = {
    "reconcile": _table({**RUN, "results.*": stat(certified=LARGE)}),
    "baselines": _table({**RUN, "results.locked_*": KEY, "results.*": stat(certified=LARGE)}),
    "operations": _table({**RUN, "results.*": stat(certified=LARGE)}),
    "horizons": _table({**RUN, "results.*": stat(certified=LARGE)}),
    "place_in_blend": _table({**RUN, "results.*": stat(certified=LARGE)}),
    "weather": _table({**RUN, "results.*": stat(certified=LARGE)}),
    "tree_challenger": _table({**RUN, "results.share_of_gain_from_new_inputs.*": OTHER, "results.*": stat(certified=LARGE)}),
    "department_state": _table({**RUN, "results.*": stat(certified=LARGE)}),
    "districts": _table({**RUN, "results.*": stat(certified=LARGE)}),
    "still_open": _table({**RUN, "results.comparator": KEY, "results.scored_rows": COUNT, "results.*": stat("results.scored_rows")}),
    "open_answer": _table({**RUN, "results.scored_rows": COUNT, "results.*": stat("results.scored_rows")}),
    "open_method_check": _table({**RUN, "results.moments_compared": COUNT, "results.share_with_the_same_rule": stat("results.moments_compared"), "results.other_sentences": COUNT,
                                 "results.*": OTHER}),
    "open_wording": _table({**RUN, "results.scored_rows": COUNT, "results.sentences_judged": OTHER, "results.sentences_that_do_not_hold": OTHER, "results.*": KEY}),
    "field_audit": _table({**RUN, "results.calls_used": OTHER, "results.city_file_cases_on_sampled_days": COUNT, "results.open311_requests_on_sampled_days": COUNT,
                           "results.open311_requests_not_in_city_file": COUNT,
                           "results.join_rate_weighted": share("results.city_file_cases_on_sampled_days", weights=DESIGN),
                           "results.clock_wall_reading_within_1s": share("results.city_file_cases_on_sampled_days")}),
    "text_pilot": _table({**RUN, "results.requests": COUNT, "results.described": count(part_of="results.requests")}),
    "missing_requests": _table({**RUN, "results.gap_points_7_days_calibrated.*": stat(certified="the same numbers as in closing_share_bounds.csv, where each is checked against its "
                                                                                              "counts; the repair blanks one here whenever it is blanked there")}),
    "city_file_changes": _table({**RUN, "results.*": KEY}),
    "seasons": _table({**RUN, "results.scored_requests": COUNT, "results.legacy_requests_left_out.*": COUNT, "results.exploratory_services_that_pass": OTHER,
                       "results.*": stat("results.scored_requests")}),
    "prospective_rehearsal": _table({**RUN, "results.requests_in_the_window": COUNT, "results.*": KEY}),
    "prospective": _table({**RUN, "results.requests_in_the_window": COUNT, "results.*": KEY}),
}
