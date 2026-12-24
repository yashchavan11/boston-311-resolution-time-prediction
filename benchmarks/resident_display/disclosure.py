"""Joint disclosure controls for the filing replay. All thresholds operate on requests."""
from __future__ import annotations

import csv
import io
import math

import numpy as np

from .reference import EXTRA, require

MINIMUM = 11
MIN_PHRASE = 200
DURATIONS = ("Improper Trash Storage", "Missed Waste Pick-up", "Needle Pickup", "Sticker Request", "Trash Placed Out Early")
PHRASES = ("very few", "about 1 in 10", "about 2 in 10", "about 3 in 10", "about 4 in 10",
           "about half", "about 6 in 10", "about 7 in 10", "about 8 in 10", "about 9 in 10", "almost all")
POPS = ("all_mature", "initial_support", "after_restriction", "last_28_days_after_restriction")
POLICIES = ("five", "six")
METRICS = ("within_factor_two", "late_after_three_times", "capped_mae_days", "worded_brier")
DIRECTION = ("incumbent", "baseline", "mixed", "tied")
# Count columns, exact binary splits, bounded measurements and categorical
# design fields are explicitly separate. Unknown rows and columns cannot pass.
TABLES = {
    "coverage": {"population": POPS, "policy": POLICIES, "eligible": "count",
                 "duration": "count", "frequency": "count", "no_number": "count"},
    "duration": {"category": ("five", "six", *DURATIONS, EXTRA), "scored": "count",
                 "by_stated": "binary", "within_factor_two": "binary", "late_after_three_times": "binary"},
    "under_hour": {"category": ("five",), "scored": "count", "strictly_under_hour": "binary"},
    "phrases": {"days": (1, 3, 7), "phrase": PHRASES, "scored": "count", "lower": "bound", "upper": "bound",
                "word_value": "bound", "observed": "binary", "observed_minus_word": "gap", "same_words": ("yes", "no")},
    "phrase_coverage": {"category": ("five",), "eligible": "count", "judged": "count"},
    "paired": {"metric": METRICS, "baseline": ("service", "slot"), "scored": "count",
               "incumbent": "mean", "comparator": "mean", "difference": "signed", "relative_loss_pct": "signed",
               "week_low": "signed", "week_high": "signed", "fortnight_low": "signed", "fortnight_high": "signed",
               "fold_direction": DIRECTION},
}


def valid_count(n):
    return type(n) is int and (n == 0 or n >= MINIMUM)


def split(k, n):
    return n >= MINIMUM and valid_count(int(k)) and valid_count(int(n - k))


def _refine(classes, flag, *, existing=False):
    """Any subtraction on a family of released memberships leaves whole atoms.

    Prior tables can have small intersections of their own. This program can
    neither disclose those nor split one further, even if each new total is large.
    """
    require(isinstance(flag, np.ndarray) and flag.dtype == bool and flag.shape == classes.shape,
            "Invalid disclosure mask")
    sizes = np.bincount(classes)
    yes = np.bincount(classes[flag], minlength=len(sizes))
    no = sizes - yes
    if not existing and np.any((yes > 0) & (no > 0) & ((yes < MINIMUM) | (no < MINIMUM))):
        return None
    # Relabel densely after each split. No limit on the number of public tables.
    used = np.ravel(np.column_stack((no > 0, yes > 0)))
    return (np.cumsum(used, dtype=np.int64) - 1)[2 * classes + flag]


class Disclosure:
    """Protect historical cohort denominators and D1's full set of countable facts."""

    def __init__(self, n, prior=()):
        self.members = np.zeros(n, dtype=np.int64)
        self.facts = self.members.copy()
        self.tables = {name: [] for name in TABLES}
        for mask in prior:
            self.members = _refine(self.members, mask, existing=True)

    def add(self, name, row, group, *, partitions=(), outcomes=()):
        """Try a whole row atomically. A withheld row contributes no field to any table."""
        require(name in TABLES and set(row) == set(TABLES[name]), "Unclassified report fields")
        require(group.dtype == bool and group.shape == self.members.shape, "Unknown cohort")
        n = int(group.sum())
        require(row.get("scored", row.get("eligible")) == n, "Mismatched denominator")
        if n < MINIMUM or (name == "phrases" and n < MIN_PHRASE):
            return False
        members, facts = self.members, self.facts
        for mask in (group, *partitions):
            require(mask.dtype == bool and mask.shape == group.shape and not np.any(mask & ~group),
                    "Mismatched membership split")
            if not split(mask.sum(), n):
                return False
            members = _refine(members, mask)
            facts = _refine(facts, mask)
            if members is None or facts is None:
                return False
        for answer in outcomes:
            require(answer.dtype == bool and answer.shape == group.shape, "Unclassified outcome split")
            part = group & answer
            if not split(part.sum(), n):
                return False
            facts = _refine(facts, part)
            if facts is None:
                return False
        # A reported binary rate needs its *actual* outcome split, not merely a large denominator.
        binary = [k for k, kind in TABLES[name].items() if kind == "binary"]
        require(len(outcomes) >= len(binary), "Missing binary disclosure checks")
        for key, answer in zip(binary, outcomes):
            require(abs(row[key] - (answer & group).sum() / n) < 1e-12, "Inconsistent reported rate")
        if name in ("coverage", "phrase_coverage"):
            count_keys = ["duration", "frequency", "no_number"] if name == "coverage" else ["judged"]
            require(len(partitions) == len(count_keys) and
                    all(row[k] == int(m.sum()) for k, m in zip(count_keys, partitions)), "Incorrect released partition")
            if name == "coverage":
                require(np.array_equal(sum(partitions), group.astype(int)), "Overlapping answer groups")
        validate_row(name, row)
        self.tables[name].append(dict(row))
        self.members, self.facts = members, facts
        return True


def validate_row(name, row):
    require(name in TABLES and set(row) == set(TABLES[name]), "Unclassified report fields")
    n = row.get("scored", row.get("eligible"))
    require(type(n) is int and n >= (MIN_PHRASE if name == "phrases" else MINIMUM), "Unsafe denominator")
    for key, kind in TABLES[name].items():
        v = row[key]
        if isinstance(kind, tuple):
            require(v in kind and type(v) is type(kind[0]), "Unknown category")
        elif kind == "count":
            require(valid_count(v) and v <= n and split(v, n), "Unsafe count")
        else:
            require(type(v) in (float, int) and math.isfinite(v), "Missing or invalid score")
            if kind == "binary":
                k = round(v * n)
                require(0 <= v <= 1 and abs(k - v * n) < 1e-7 and split(k, n), "Unsafe percentage")
            elif kind == "bound":
                require(0 <= v <= 1, "Invalid probability")
            elif kind == "gap":
                require(-1 <= v <= 1, "Invalid calibration gap")
            elif kind == "mean":
                require(0 <= v <= (7 if row["metric"] == "capped_mae_days" else 1), "Invalid mean")
            else:
                require(kind == "signed", "Unknown measure")
    if name == "coverage":
        require(sum(row[k] for k in ("duration", "frequency", "no_number")) == n, "Invalid coverage")
    if name == "phrases":
        require(row["lower"] <= row["word_value"] <= row["upper"]
                and abs(row["observed"] - row["word_value"] - row["observed_minus_word"]) < 1e-10,
                "Invalid frequency measurement")
    if name == "paired":
        require(abs(row["incumbent"] - row["comparator"] - row["difference"]) < 1e-10,
                "Invalid paired difference")
        for key in ("incumbent", "comparator"):
            if row["metric"] in ("within_factor_two", "late_after_three_times"):
                require(split(round(row[key] * n), n), "Unsafe paired rate")
        for key in ("week", "fortnight"):
            require(row[key + "_low"] <= row["difference"] <= row[key + "_high"], "Invalid interval")


def serialize(report):
    require(set(report.tables) == set(TABLES), "Unregistered output")
    payloads = {}
    for name, spec in TABLES.items():
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(spec), lineterminator="\n")
        writer.writeheader()
        for row in report.tables[name]:
            validate_row(name, row)
            writer.writerow({k: format(v, ".8f") if type(v) is float else v for k, v in row.items()})
        payloads[name + ".csv"] = buf.getvalue().encode("utf-8")
    return payloads
