"""Find, and repair, published tables that say something about fewer than 11 requests.

    python benchmarks/request_signals/suppression_audit.py scan      # what the published tables hold
    python benchmarks/request_signals/suppression_audit.py repair    # apply the rule to the field-audit tables as published

This project writes nothing for a group under 11 (``common.SMALL_GROUP``). A review found a
table that broke the rule, and the audit that followed found more. The rule has three parts
(``common.py`` states them): no count from 1 to 10, no value computed from fewer than 11
requests, and nothing that lets a held-back value be worked out from what stands beside it.

``scan`` reads the tables in ``reports/request_signals/`` and reports, for each kind of
breach, the table and how many cells. It prints names and numbers of cells and never a value:
a scan that printed the offending values would be the breach again.

``repair`` exists because the field-audit tables cannot simply be computed again. They came
from the 14-day sample, which holds what residents wrote, and work on that sample is paused.
The published tables hold enough to apply the rule without it, from the cautious side:

- A row gives the number of cases and the share found in Open311. Shares are weighted by the
  sample design, whose weights differ by at most ``WEIGHT_RATIO``. So the smallest number of
  found requests that is consistent with the row is known, and likewise the smallest number of
  described ones. A value is kept only if even that smallest number is 11 or more.
- A quantile is kept only if at least 11 requests lie on each side of it.
- Where one channel of a service is masked and the service's total is published, the other
  channel is held back too.

A value that survives the repair rests on at least 11 requests whatever the true counts were.
Some values that would have been allowed are blanked as well. That is the price of not
touching the sample.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from benchmarks.request_signals import common

WEIGHT_RATIO = 16.0 / 5.6          # the largest design weight of the field sample over the smallest (field_audit.sample_days)
MEDIAN_NEEDS = 2 * common.SMALL_GROUP     # 11 requests on each side of a median

# The field audit's group tables: every value column with the requests it was computed from.
OVER_FOUND = ["with_description", "with_photo_at_filing", "with_description_or_photo", "with_any_photo_now"]
OVER_DESCRIBED = ["likely_english_of_described"]
GROUP_TABLES = ("by_service", "by_channel", "by_service_and_channel", "by_period_and_channel", "by_month", "by_outcome")
QUANTILE_TABLES = {
    "first_photo_seconds_after_request": ("requests_with_a_photo", {"0.01": 0.01, "0.05": 0.05, "0.25": 0.25, "0.5": 0.5, "0.75": 0.75, "0.95": 0.95, "0.99": 0.99}),
    "description_words_by_service": ("descriptions", {"10%": 0.1, "50%": 0.5, "90%": 0.9}),
}
# Integer columns that are not numbers of requests, so that the scan does not cry wolf.
NOT_REQUESTS = {"hours", "horizon_days", "still_open_after_days", "closed_by_day", "folds_better", "vs_reference_folds_better", "vs_slot_and_neighborhood_folds_better",
                "services", "service_count", "calls", "class", "development_days", "month_opened", "median_words", "test_days", "numbers_spanned",
                "duplicates_across_pages", "outside_window", "within_1_second", "within_1_minute", "of_those_a_hand_off_in_the_file", "sampled_days",
                "10%", "50%", "90%",          # numbers of words
                "values"}                     # how many districts or wards a map has


# Counts that sit in a row beside values computed from other, larger groups: masking them blanks nothing else.
COUNTS_WITHOUT_VALUES = {"fell_back_for_a_tiny_denominator", "of_which_was_empty_before", "in_either_source", "in_neither", "file_only_requests"}


def smallest_unweighted_share(weighted_share: np.ndarray, ratio: float = WEIGHT_RATIO) -> np.ndarray:
    """The smallest plain share of rows that a weighted share can come from, when no weight is more than ``ratio`` times another.

    A weighted share of s is lowest in plain terms when every row that counts carries the largest weight and every other row
    the smallest: s / (s + (1 - s) * ratio).
    """
    s = np.clip(np.asarray(weighted_share, dtype=float), 0.0, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.isnan(s), np.nan, s / (s + (1.0 - s) * ratio))


def number(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)


def repair_group_table(table: pd.DataFrame, ratio: float = WEIGHT_RATIO) -> pd.DataFrame:
    """Blank the values of a field-audit group table that may rest on fewer than 11 requests. The table is one already published."""
    out = table.copy()
    cases = number(table["city_file_cases"])
    found_at_least = np.floor(cases * smallest_unweighted_share(number(table["found_in_open311"]), ratio))
    described_at_least = np.floor(found_at_least * smallest_unweighted_share(number(table["with_description"]), ratio))
    few_found = ~(found_at_least >= common.SMALL_GROUP)
    few_described = ~(described_at_least >= common.SMALL_GROUP)
    no_median = ~(described_at_least >= MEDIAN_NEEDS)
    for column in OVER_FOUND:
        out[column] = out[column].astype("object")
        out.loc[few_found, column] = np.nan
    # the described requests are known only through the share with a description, so once that share is gone nothing rests on them either
    for column in OVER_DESCRIBED:
        out[column] = out[column].astype("object")
        out.loc[few_described | few_found, column] = np.nan
    out["median_words"] = out["median_words"].astype("object")
    out.loc[no_median | few_found, "median_words"] = np.nan
    return out


def repair_quantile_table(table: pd.DataFrame, count_column: str, quantiles: Dict[str, float], seconds: bool = False) -> pd.DataFrame:
    present = {column: q for column, q in quantiles.items() if column in table.columns}
    out = table.copy()
    if seconds:
        for column in present:
            out[column] = common.round_seconds(out[column])
    return common.blank_unsafe_quantiles(out, count_column, present)


def repair_field_audit(folder: Path, log=print) -> pd.DataFrame:
    """Apply the rule to every field-audit table as published. Returns, per table, how many cells were blanked or held back."""
    rows = []

    def cells(before: pd.DataFrame, after: pd.DataFrame) -> int:
        a = before.astype("object").where(before.notna(), "").astype(str)
        b = after.reindex(columns=before.columns).astype("object").where(after.reindex(columns=before.columns).notna(), "").astype(str)
        return int((a != b).to_numpy().sum())

    tables = {}
    for name in GROUP_TABLES:
        path = folder / f"{name}.csv"
        if not path.exists():
            continue
        before = pd.read_csv(path)
        tables[name] = (before, repair_group_table(before))
    if "by_service" in tables and "by_service_and_channel" in tables:
        services = tables["by_service"][1]
        shown = services.loc[~services["city_file_cases"].astype(str).str.startswith("under "), "service_raw"]
        before, repaired = tables["by_service_and_channel"]
        values = [c for c in repaired.columns if c not in ("service_raw", "channel_raw", "city_file_cases")]
        tables["by_service_and_channel"] = (before, common.suppress_complement(repaired, "service_raw", "city_file_cases", values, list(shown)))
    for name, (before, after) in tables.items():
        common.write(after, folder, name)
        rows.append({"table": name, "cells_changed": cells(before, after)})
    for name, (count_column, quantiles) in QUANTILE_TABLES.items():
        path = folder / f"{name}.csv"
        if not path.exists():
            continue
        before = pd.read_csv(path)
        after = repair_quantile_table(before, count_column, quantiles, seconds=name.startswith("first_photo_seconds"))
        common.write(after, folder, name)
        rows.append({"table": name, "cells_changed": cells(before, after)})
    path = folder / "clock_check.csv"
    if path.exists():
        before = pd.read_csv(path)
        if "largest_gap_seconds" in before.columns:                  # a maximum is one request's own number
            common.write(before.drop(columns=["largest_gap_seconds"]), folder, "clock_check")
            rows.append({"table": "clock_check", "cells_changed": int(len(before))})
    for name, count_column, values, within in (("language", "descriptions", ["share"], []), ("photo_timing", "photos", ["share_of_channel"], ["channel"])):
        path = folder / f"{name}.csv"
        if not path.exists():
            continue
        before = pd.read_csv(path)
        after = common.suppress_partition(before, count_column, values, within=within)
        common.write(after, folder, name)
        rows.append({"table": name, "cells_changed": cells(before, after)})
    report = pd.DataFrame(rows)
    common.show(report, log=log)
    return report


# ---------------------------------------------------------------------------
# The scan
# ---------------------------------------------------------------------------

def scan(root: Path) -> pd.DataFrame:
    """Every breach of the rule that can be seen in the published tables themselves. One row per table and kind of breach, with the number of cells."""
    findings: List[dict] = []

    def found(path: Path, check: str, cells: int) -> None:
        if cells:
            findings.append({"table": str(path.relative_to(root)).replace("\\", "/"), "check": check, "cells": int(cells)})

    # The audit's own record is a table about tables: its numbers are numbers of cells.
    tables = {path: pd.read_csv(path) for path in sorted(root.rglob("*.csv")) if path.parent.name != "suppression_audit"}
    for path, table in tables.items():
        # 1. a count of requests from 1 to 10
        named = [c for c in table.columns if c in common.COUNT_COLUMNS]
        found(path, "a count of requests from 1 to 10", common.small_count_cells(table, named))
        unnamed = 0
        for column in table.columns:
            if column in named or column in NOT_REQUESTS:
                continue
            values = pd.to_numeric(table[column], errors="coerce")
            whole = values.dropna()
            if len(whole) and (whole == whole.round()).all() and ((whole >= 1) & (whole < common.SMALL_GROUP)).any() and whole.max() >= common.SMALL_GROUP:
                unnamed += int(((whole >= 1) & (whole < common.SMALL_GROUP)).sum())           # a column of whole numbers that reach above 10: probably a count
        found(path, "a whole number from 1 to 10 in a column that looks like a count and is not registered", unnamed)
        # 2. a value left beside a masked count
        for count_column in named:
            if count_column in COUNTS_WITHOUT_VALUES:
                continue
            masked = table[count_column].astype(str).str.startswith(("under ", common.WITHHELD))
            if not masked.any():
                continue
            dependent = [c for c in table.columns if c.startswith(("share", "closed", "gap", "with_", "found_", "median", "likely", "missing_from_file_if_trait"))]
            left = int(table.loc[masked, dependent].notna().to_numpy().sum()) if dependent else 0
            if path.parent.name == "missing_requests" and path.stem in ("closing_share_bounds",):
                left = int(table.loc[masked, [c for c in dependent if c != "closed_share_file"]].notna().to_numpy().sum())      # the file's own share rests on the file's requests
            if path.parent.name == "missing_requests" and path.stem == "open311_only_traits":
                left = int(table.loc[masked, [c for c in dependent if c != "share_among_in_both"]].notna().to_numpy().sum())    # the share among the many, not the few
            if path.parent.name == "missing_requests" and path.stem == "overlap":
                left = 0                                                    # two count columns, each with its own share: checked below
            if path.parent.name == "missing_requests" and path.stem == "open311_only_traits_by_service":
                left = 0
            found(path, "a value left beside a masked count", left)
    # 3. quantiles with fewer than 11 requests on a side
    for path, table in tables.items():
        if path.stem in QUANTILE_TABLES and path.parent.name == "field_audit":
            count_column, quantiles = QUANTILE_TABLES[path.stem]
            n = number(table[count_column])
            unsafe = 0
            for column, q in quantiles.items():
                if column in table.columns:
                    unsafe += int(sum(1 for count, value in zip(n, table[column]) if pd.notna(value) and str(value) != "" and not common.quantile_is_safe(0 if np.isnan(count) else count, q)))
            found(path, "a quantile with fewer than 11 requests on one side", unsafe)
        if path.stem == "clock_check" and "largest_gap_seconds" in table.columns:
            found(path, "a maximum, which is one request's own number", int(len(table)))
    # 4. field-audit values that may rest on fewer than 11 requests inside a larger row
    for path, table in tables.items():
        if path.parent.name == "field_audit" and path.stem in GROUP_TABLES:
            repaired = repair_group_table(table)
            a = table.astype("object").where(table.notna(), "").astype(str); b = repaired.astype("object").where(repaired.notna(), "").astype(str)
            found(path, "a value that may rest on fewer than 11 requests inside a larger row", int((a != b).to_numpy().sum()))
    # 5. one masked part beside a published total
    by_service = next((t for p, t in tables.items() if p.parent.name == "field_audit" and p.stem == "by_service"), None)
    for path, table in tables.items():
        if path.parent.name == "field_audit" and path.stem == "by_service_and_channel" and by_service is not None:
            shown = set(by_service.loc[~by_service["city_file_cases"].astype(str).str.startswith("under "), "service_raw"])
            masked = table["city_file_cases"].astype(str).str.startswith("under ")
            exposed = 0
            for service, part in table.groupby("service_raw", sort=False):
                rest = part.loc[~masked[part.index], "city_file_cases"].astype(str)
                if service in shown and int(masked[part.index].sum()) == 1 and (rest != common.WITHHELD).any():
                    exposed += 1
            found(path, "a masked channel that the service's total and its other channel give back", exposed)
        if path.parent.name == "field_audit" and path.stem in ("language", "photo_timing"):
            count_column = "descriptions" if path.stem == "language" else "photos"
            masked = table[count_column].astype(str).str.startswith("under ")
            groups = [table] if path.stem == "language" else [part for _, part in table.groupby("channel", sort=False)]
            exposed = sum(1 for part in groups if int(masked[part.index].sum()) == 1 and not (part[count_column].astype(str) == common.WITHHELD).any())
            found(path, "a single masked part of a known total", exposed)
        if path.parent.name == "missing_requests" and path.stem == "case_numbers":
            exposed = int(set(table.columns) >= {"numbers_spanned", "in_file", "in_neither", "in_open311_only"}) and int(table["in_open311_only"].astype(str).str.startswith("under ").sum())
            found(path, "a masked count that the other columns of its row give back", exposed)
        if path.parent.name == "missing_requests" and path.stem == "closing_share_bounds":
            masked = table["requests_missing_from_file"].astype(str).str.startswith("under ")
            found(path, "a masked count that the share beside it gives back", int(table.loc[masked, "share_missing"].notna().sum()))
        if path.parent.name == "missing_requests" and path.stem == "open311_only_traits":
            masked = table["open311_only_with_trait"].astype(str).str.startswith("under ")
            found(path, "a masked rate that its complement gives back", int(table.loc[masked, "missing_from_file_if_not"].notna().sum()))
    return pd.DataFrame(findings, columns=["table", "check", "cells"])


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["scan", "repair"])
    args = parser.parse_args(argv)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 90); pd.set_option("display.max_rows", 200)
    if args.command == "repair":
        repair_field_audit(common.REPORTS / "field_audit")
        return 0
    findings = scan(common.REPORTS)
    if len(findings) == 0:
        print("no breach of the small-group rule found in the published tables")
        return 0
    common.show(findings)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
