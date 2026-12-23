"""Which legacy records can be used for training, year by year, and why the others cannot.

Counts only. No model is fitted here and no outcome of the reserved period
is read: the development table is cut at its start before anything else.

Writes to reports/history_ablation/:

eligibility_by_year.csv
    Legacy cases by opening year, the first reason each excluded case is
    left out, what the existing safeguards leave, and what the two
    recording checks of this study leave.
history_windows.csv
    Usable legacy cases in each history window of the study.
recording_by_year.csv
    How closures were recorded in each year: closures whose kind cannot be
    read, cases closed in the minute they were opened, closure notes that
    carry a time (the evidence behind the clock check).
recording_checks_by_type_year.csv, recording_checks_by_type.csv
    The verdict of the two recording checks for every request type and
    year before 2023, and its summary per request type.
unmatched_types.csv
    The largest request types that the mapping leaves out, whatever the window.

Run:  python benchmarks/history_ablation/eligibility.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.asof import as_of
from b311.experiments import make_folds
from benchmarks.history_ablation.study import (
    EARLIEST, FIRST_TRAINING_CUTOFF, INSTANT_SECONDS, RELEASE_START, REPORTS, build_study_data, eligibility_by_year, legacy_rows,
)

WINDOWS = (
    ("from_2023", "2023-01-01", False, "the release configuration"),
    ("from_2020", "2020-01-01", False, ""),
    ("from_2015", "2015-01-01", False, ""),
    ("all_years", str(EARLIEST.date()), False, "every year the files hold (July 2011 on), existing safeguards only"),
    ("all_reliable", str(EARLIEST.date()), True, "every year, minus request-type years that fail a recording check"),
)


def main() -> int:
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
    data, account, verdicts, dev = build_study_data()
    full = data.full
    REPORTS.mkdir(parents=True, exist_ok=True)
    legacy = dev.cases[dev.cases["source_system"] == "legacy"]
    passes = pd.Series(True, index=account.index)
    by_key = pd.Series(full.meta["passes_recording_checks"].to_numpy(), index=full.history.cases["case_key"].astype("object").to_numpy())
    eligible = account["reason"] == "eligible"
    passes[eligible] = by_key.reindex(account.loc[eligible, "case_key"]).to_numpy()

    by_year = eligibility_by_year(account, dev.inconsistent_dates, passes)
    total = by_year.drop(columns=["year", "share_eligible_pct", "share_reliable_pct"]).sum()
    total_row = {"year": "all", **total.to_dict(), "share_eligible_pct": round(100 * total["eligible"] / total["legacy_cases"], 1),
                 "share_reliable_pct": round(100 * total["reliable"] / total["legacy_cases"], 1)}
    by_year = pd.concat([by_year.astype({"year": "object"}), pd.DataFrame([total_row])], ignore_index=True)
    by_year.to_csv(REPORTS / "eligibility_by_year.csv", index=False)
    print("LEGACY CASES BY OPENING YEAR AND FIRST REASON FOR EXCLUSION"); print(by_year.to_string(index=False))

    folds = make_folds()
    rows = []
    for name, start, reliable, note in WINDOWS:
        first, _ = legacy_rows(full, folds[0].train_cutoff, pd.Timestamp(start), reliable)
        last, _ = legacy_rows(full, folds[-1].train_cutoff, pd.Timestamp(start), reliable)
        rows.append({"window": name, "legacy_cases_opened_from": start, "recording_checks_applied": reliable,
                     "training_cases_first_fold": int(len(first)), "training_cases_last_fold": int(len(last)),
                     "share_of_all_legacy_cases_pct": round(100.0 * len(last) / len(account), 1), "note": note})
    windows = pd.DataFrame(rows)
    windows.to_csv(REPORTS / "history_windows.csv", index=False)
    print("\nHISTORY WINDOWS (legacy training cases at the first and at the last training date)"); print(windows.to_string(index=False))
    released = int((account.loc[eligible, "opened_at"] >= RELEASE_START).sum())
    print(f"\nlegacy cases: {len(account):,}; usable from January 2023 under the existing safeguards: {released:,}")

    # How closures were recorded, year by year (mapped cases the existing safeguards accept, as visible at the first training date).
    then = as_of(legacy, FIRST_TRAINING_CUTOFF)
    usable = account.index[eligible & (account["opened_at"] < FIRST_TRAINING_CUTOFF)]
    view = then.loc[usable]
    closed = view["is_closed"].astype(bool).to_numpy()
    seconds = (view["closed_at_utc"] - view["opened_at_utc"]).dt.total_seconds().to_numpy()
    frame = pd.DataFrame({"year": account.loc[usable, "year"].to_numpy(), "cases": 1, "closures": closed.astype(int),
                          "unreadable": (closed & (view["closure_class"].astype(str).to_numpy() == "unclassified")).astype(int),
                          "instant": (closed & (seconds <= INSTANT_SECONDS)).astype(int),
                          "inconsistent_dates": dev.inconsistent_dates.reindex(usable).fillna(False).to_numpy(dtype=int)})
    recording = frame.groupby("year").sum().reset_index()
    recording["closures_with_unreadable_kind_pct"] = (100.0 * recording["unreadable"] / recording["closures"]).round(1)
    recording["closed_within_a_minute_pct"] = (100.0 * recording["instant"] / recording["cases"]).round(1)
    notes = {}
    for source in dev.build["sources"]:
        if str(source["source_file"]).startswith("legacy_"):
            agreement = source.get("closure_note_agreement", {})
            notes[int(str(source["source_file"]).split("_")[1])] = (int(agreement.get("notes_with_time", 0)), int(source["closed"]), agreement.get("agreement"))
    recording["file_closures_with_a_time_in_the_note_pct"] = [round(100.0 * notes[y][0] / max(notes[y][1], 1), 1) if y in notes else np.nan for y in recording["year"]]
    recording["note_time_equals_close_time_pct"] = [round(100.0 * notes[y][2], 2) if y in notes and notes[y][2] is not None else np.nan for y in recording["year"]]
    recording.rename(columns={"cases": "usable_cases"}).to_csv(REPORTS / "recording_by_year.csv", index=False)
    print("\nHOW CLOSURES WERE RECORDED, BY OPENING YEAR"); print(recording.to_string(index=False))

    verdicts = verdicts.sort_values(["legacy_type", "year"]).reset_index(drop=True)
    out = verdicts.assign(unreadable_share=verdicts["unreadable_share"].round(4), instant_share=verdicts["instant_share"].round(4)).drop(columns=["era"])
    out.to_csv(REPORTS / "recording_checks_by_type_year.csv", index=False)
    summary = verdicts.groupby("legacy_type").apply(lambda g: pd.Series({
        "cases_before_2023": int(g["cases"].sum()), "cases_kept": int(g.loc[g["passes"], "cases"].sum()), "cases_left_out": int(g.loc[~g["passes"], "cases"].sum()),
        "years_kept": " ".join(str(y) for y in g.loc[g["passes"], "year"]), "years_left_out": " ".join(str(y) for y in g.loc[~g["passes"], "year"]),
        "fails_on": " and ".join(k for k, hit in (("unreadable closure kind", g["fails_unreadable"].any()), ("instant closures", g["fails_instant"].any())) if hit)}),
        include_groups=False).reset_index().sort_values("cases_left_out", ascending=False)
    summary.to_csv(REPORTS / "recording_checks_by_type.csv", index=False)
    print("\nRECORDING CHECKS, REQUEST TYPES WITH YEARS LEFT OUT"); print(summary[summary["cases_left_out"] > 0].to_string(index=False))
    print(f"  type-years judged: {len(verdicts):,}; left out: {int((~verdicts['passes']).sum()):,}; cases left out: {int(verdicts.loc[~verdicts['passes'], 'cases'].sum()):,} "
          f"of {int(verdicts['cases'].sum()):,} usable cases opened before 2023")

    unmatched = account[account["reason"].isin(["no_counterpart", "low_confidence_match"])]
    era = pd.cut(unmatched["year"], [2010, 2014, 2020, 2022, 2026], labels=["2011_2014", "2015_2020", "2021_2022", "2023_2026"])
    table = pd.crosstab([unmatched["legacy_type"], unmatched["reason"]], era).reset_index()
    table["cases"] = table[["2011_2014", "2015_2020", "2021_2022", "2023_2026"]].sum(axis=1)
    table = table.sort_values("cases", ascending=False).head(40)
    table.to_csv(REPORTS / "unmatched_types.csv", index=False)
    print("\nLARGEST REQUEST TYPES LEFT OUT BY THE MAPPING"); print(table.head(20).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
