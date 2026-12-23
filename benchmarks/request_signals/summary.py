"""One table of every paired comparison of the request-signals research, gathered from the report folders.

    python benchmarks/request_signals/summary.py

Writes reports/request_signals/paired_experiments.csv: one row per comparison, with what was compared
with what, on which requests, the relative difference and its interval, and whether the row is a
development result or a pilot on the 14-day sample. It computes nothing: every number is read from a
table that its own script wrote and the ledger records.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd

from benchmarks.request_signals import common

R = common.REPORTS
COLUMNS = ["study", "challenger", "compared_with", "question", "requests_scored_on", "requests", "difference_pct", "ci_low_pct", "ci_high_pct", "evidence"]
DEV = "development requests, week-block interval"
PILOT = "pilot on 14 sampled days, day-block interval"


def rows_of() -> list:
    out = []

    def add(study, challenger, compared_with, question, population, requests, diff, low, high, evidence=DEV):
        out.append(dict(zip(COLUMNS, [study, challenger, compared_with, question, population, int(requests), diff, low, high, evidence])))

    path = R / "reconciliation" / "summary.json"
    if path.exists():
        s = json.loads(path.read_text())["development_answered"]
        for key, (a, b) in {"blend_vs_reference": ("released blend", "reference"), "blend_vs_slot_and_neighborhood": ("released blend", "slot and neighborhood curve"),
                            "slot_and_neighborhood_vs_reference": ("slot and neighborhood curve", "reference")}.items():
            add("reconciliation", a, b, "primary", "answered", s["requests"], s[key]["difference_pct"], s[key]["ci_low_pct"], s[key]["ci_high_pct"])
    path = R / "baselines" / "scores.csv"
    if path.exists():
        t = pd.read_csv(path)
        t = t[t["horizon"].isin(["primary", "8 hours"]) & t["population"].isin(["current mix", "supportable", "answered"]) & t["vs_reference_pct"].notna()]
        for r in t.itertuples():
            add("baselines", r.model, "reference", r.horizon, r.population, r.requests, r.vs_reference_pct, r.ci_low_pct, r.ci_high_pct)
        sel = json.loads((R / "baselines" / "selection.json").read_text())
        for key, label in (("primary", "primary"), ("eight_hours", "8 hours")):
            for name, pop, who in (("blend_against_locked_current_mix", "current mix", "released blend"), ("blend_against_locked_supportable", "supportable", "released blend"),
                                   ("trees_against_locked_current_mix", "current mix", "trees")):
                v = sel[key][name]
                add("baselines", who, f"locked simple comparator ({sel[key]['locked']})", label, pop, v["n_cases"], v["difference_pct"], v["ci_low_pct"], v["ci_high_pct"])
    path = R / "operations" / "splits.csv"
    if path.exists():
        for r in pd.read_csv(path).itertuples():
            add("operations", f"locked curve split by {r.split}", "locked simple comparator", r.question, r.population, r.requests, r.difference_pct, r.ci_low_pct, r.ci_high_pct)
        t = pd.read_csv(R / "operations" / "splits_by_service.csv")
        t = t[(t["question"] == "primary") & t["split"].isin(["place", "channel", "repeat (needs a live feed)", "team (oracle, not known at filing)"])]
        for r in t.itertuples():
            add("operations, by service", f"locked curve split by {r.split}", "locked simple comparator", "primary", r.service, r.requests, r.difference_pct, r.ci_low_pct, r.ci_high_pct)
    path = R / "weather" / "splits.csv"
    if path.exists():
        for r in pd.read_csv(path).itertuples():
            add("weather", f"locked curve split by {r.split}", "locked simple comparator", r.question, r.population, r.requests, r.difference_pct, r.ci_low_pct, r.ci_high_pct)
    path = R / "place_in_blend" / "scores.csv"
    if path.exists():
        for r in pd.read_csv(path).itertuples():
            add("place in the released design", f"blend with counting half by {r.counting_half}", "released blend", r.question, r.population, r.requests, r.difference_pct, r.ci_low_pct, r.ci_high_pct)
    path = R / "tree_challenger" / "scores.csv"
    if path.exists():
        for r in pd.read_csv(path).itertuples():
            add("tree challenger", r.model, r.against, r.question, r.population, r.requests, r.difference_pct, r.ci_low_pct, r.ci_high_pct)
    path = R / "horizons" / "first_hours.csv"
    if path.exists():
        t = pd.read_csv(path)
        for r in t[t["vs_reference_pct"].notna()].itertuples():
            add("first hours", r.model, "reference", f"{r.hours} hours", r.population, r.requests, r.vs_reference_pct, r.ci_low_pct, r.ci_high_pct)
        t = pd.read_csv(R / "horizons" / "still_open.csv")
        for r in t[t["vs_service_curve_as_of_filing_pct"].notna()].itertuples():
            add("still open", r.forecast, "given still open: service curve as of filing", f"still open after {r.still_open_after_days:g} days, closed by day {r.closed_by_day:g}",
                "supportable, still open at that age", r.requests, r.vs_service_curve_as_of_filing_pct, r.ci_low_pct, r.ci_high_pct)
    path = R / "text_pilot" / "gains.csv"
    if path.exists():
        t = pd.read_csv(path)
        for r in t.itertuples():
            for step in ("channel", "presence", "keywords", "words"):
                value = getattr(r, f"{step}_pct", None)
                if value is None or pd.isna(value):
                    continue
                add("description pilot", f"locked forecast plus {step} ({r.content}; {r.split})", "locked forecast, recalibrated", r.horizon, r.requests_group, r.requests,
                    value, getattr(r, f"{step}_low_pct"), getattr(r, f"{step}_high_pct"), PILOT)
    return out


def main() -> int:
    table = pd.DataFrame(rows_of(), columns=COLUMNS)
    for column in ("difference_pct", "ci_low_pct", "ci_high_pct"):
        table[column] = table[column].astype("float64").round(3)
    table["interval_excludes_zero"] = (table["ci_low_pct"] > 0) | (table["ci_high_pct"] < 0)
    common.write(table, R, "paired_experiments")
    print(f"{len(table)} comparisons from {table['study'].nunique()} studies; {int(table['interval_excludes_zero'].sum())} have an interval that excludes zero")
    print(table.groupby("study").size().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
