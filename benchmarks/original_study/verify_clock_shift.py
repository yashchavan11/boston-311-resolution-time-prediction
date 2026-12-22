"""Exact comparison of timestamps between the March 2026 files and the City's re-issued files.

No rounding. For every case present in both versions of a yearly file,
and for each of the three timestamp columns, the script computes two
exact differences in seconds:

raw        re-issued value minus March value
corrected  re-issued value minus the March value after undoing the wrong
           UTC-to-Eastern conversion (see rebuild_from_raw.py)

and sorts every case into exactly one class:

identical        corrected difference is exactly 0
sub_second       0 < corrected < 1 second. The March files hold whole
                 seconds and the re-issued files hold fractions, so the
                 March value is the re-issued one with its fraction cut off
dst_hour         corrected is 3600 or -3600 seconds plus a fraction: the
                 timestamp lies in the hour a clock change skips or repeats,
                 where one wall-clock time cannot be recovered exactly
other            anything else: the City changed the timestamp itself

It also reports whether the raw difference is 4 hours or 5 hours (plus a
fraction below one second) and whether that agrees with daylight-saving
time on the case's own date.

Run:  python benchmarks/original_study/verify_clock_shift.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.clock import parse_wall_clock
from b311.config import DEVELOPMENT_SNAPSHOT, ORIGINAL_STUDY_SNAPSHOT
from b311.snapshot import SnapshotStore

REPORT = ROOT / "reports" / "original_study"
COLUMNS = {"open_dt": "opened", "closed_dt": "closed", "sla_target_dt": "target"}


def undo_wrong_utc_conversion(stamps: pd.Series) -> pd.Series:
    ambiguous = np.ones(len(stamps), dtype=bool)
    aware = stamps.dt.tz_localize("America/New_York", ambiguous=ambiguous, nonexistent="shift_forward")
    return aware.dt.tz_convert("UTC").dt.tz_localize(None)


def classify(corrected_seconds: np.ndarray) -> np.ndarray:
    out = np.full(len(corrected_seconds), "other", dtype=object)
    out[corrected_seconds == 0] = "identical"
    out[(corrected_seconds > 0) & (corrected_seconds < 1)] = "sub_second"
    out[((corrected_seconds >= 3600) & (corrected_seconds < 3601)) | ((corrected_seconds > -3600) & (corrected_seconds <= -3599))] = "dst_hour"
    return out


def main() -> int:
    store = SnapshotStore()
    old_manifest = store.load_manifest(ORIGINAL_STUDY_SNAPSHOT)
    new_manifest = store.load_manifest(DEVELOPMENT_SNAPSHOT)
    rows, other_rows = [], []
    for entry in old_manifest["resources"]:
        key = entry["source_key"]
        use = ["case_enquiry_id"] + list(COLUMNS)
        old = pd.read_csv(store.blob_path(entry["sha256"]), dtype=str, keep_default_na=False, na_values=[""], usecols=use, encoding="utf-8-sig").set_index("case_enquiry_id")
        new = pd.read_csv(store.resource_path(new_manifest, key), dtype=str, keep_default_na=False, na_values=[""], usecols=use, encoding="utf-8-sig").set_index("case_enquiry_id")
        common = old.index.intersection(new.index)
        for column, label in COLUMNS.items():
            a, _ = parse_wall_clock(old.loc[common, column]); b, _ = parse_wall_clock(new.loc[common, column])
            both = a.notna() & b.notna()
            a, b = a[both], b[both]
            raw = (b - a).dt.total_seconds().to_numpy()
            corrected = (b - undo_wrong_utc_conversion(a)).dt.total_seconds().to_numpy()
            kind = classify(corrected)
            four = (raw >= 14400) & (raw < 14401); five = (raw >= 18000) & (raw < 18001)
            # Was the case's own date in daylight time? Then the wrong conversion subtracted 4 hours, else 5.
            aware = b.dt.tz_localize("America/New_York", ambiguous=np.ones(len(b), dtype=bool), nonexistent="shift_forward")
            offset = (aware.dt.tz_localize(None) - aware.dt.tz_convert("UTC").dt.tz_localize(None)).dt.total_seconds()
            summer = (offset == -14400).to_numpy()
            rows.append({
                "source_file": key, "column": label, "cases_in_both_versions": int(len(common)), "both_values_present": int(both.sum()),
                "one_side_missing": int((~both).sum()),
                "raw_exactly_4h_plus_fraction": int(four.sum()), "raw_exactly_5h_plus_fraction": int(five.sum()),
                "raw_neither": int((~four & ~five).sum()),
                "four_hours_on_summer_dates_pct": round(100 * float((four & summer).sum()) / max(int(four.sum()), 1), 4),
                "five_hours_on_winter_dates_pct": round(100 * float((five & ~summer).sum()) / max(int(five.sum()), 1), 4),
                "identical": int((kind == "identical").sum()), "sub_second": int((kind == "sub_second").sum()),
                "dst_hour": int((kind == "dst_hour").sum()), "other": int((kind == "other").sum()),
                "explained_pct": round(100 * float((kind != "other").mean()), 4),
                "largest_fraction_seconds": round(float(corrected[kind == "sub_second"].max()), 6) if (kind == "sub_second").any() else None,
                "march_values_with_fraction": int((a.dt.microsecond != 0).sum()),
            })
            if (kind == "other").any():
                gaps = corrected[kind == "other"]
                other_rows.append({
                    "source_file": key, "column": label, "cases": int(len(gaps)),
                    "within_1_minute": int((np.abs(gaps) < 60).sum()), "within_1_hour": int((np.abs(gaps) < 3600).sum()),
                    "over_1_day": int((np.abs(gaps) >= 86400).sum()),
                    "median_abs_seconds": round(float(np.median(np.abs(gaps))), 1), "max_abs_days": round(float(np.abs(gaps).max() / 86400), 1),
                    "re_issued_later_pct": round(100 * float((gaps > 0).mean()), 1),
                })
        print(f"{key} done", flush=True)
    table = pd.DataFrame(rows); others = pd.DataFrame(other_rows)
    REPORT.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORT / "clock_shift_exact.csv", index=False)
    others.to_csv(REPORT / "clock_shift_unexplained.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    for label in COLUMNS.values():
        part = table[table["column"] == label]
        print(f"\n{label.upper()}")
        print(part[["source_file", "both_values_present", "raw_exactly_4h_plus_fraction", "raw_exactly_5h_plus_fraction", "raw_neither",
                    "four_hours_on_summer_dates_pct", "five_hours_on_winter_dates_pct", "identical", "sub_second", "dst_hour", "other", "explained_pct"]].to_string(index=False))
    total = table.groupby("column")[["both_values_present", "identical", "sub_second", "dst_hour", "other"]].sum()
    total["explained_pct"] = (100 * (1 - total["other"] / total["both_values_present"])).round(4)
    print("\nTOTALS"); print(total.to_string())
    print("\nUNEXPLAINED"); print(others.to_string(index=False))
    summary = {col: {k: int(v) if k != "explained_pct" else float(v) for k, v in row.items()} for col, row in total.iterrows()}
    (REPORT / "clock_shift_exact_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
