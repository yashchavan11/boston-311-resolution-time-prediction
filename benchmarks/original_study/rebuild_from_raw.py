"""Rebuild the original study's processed data from its raw files, in a separate folder.

Uses the study's own code (src/preprocessing.py, src/features.py) without
modification, on the raw files it used (data/raw/, downloaded March 2026,
also preserved as snapshot 20260311T000000Z-local-import). Output goes to
outputs/original_study/processed/, so nothing the study saved is touched.

It then checks the rebuild against what the study saved:
  * the filtering counts in the README,
  * the split sizes,
  * every feature column, value by value.

Run:  python benchmarks/original_study/rebuild_from_raw.py
      python benchmarks/original_study/rebuild_from_raw.py --fix-clock

With --fix-clock the only change is to the three timestamp columns before
anything else runs. The March 2026 files carry Boston times that were
wrongly converted as if they were UTC, so they sit 4 hours (summer) or 5
hours (winter) early. Undoing that conversion restores the true local
time. The corrected build is written to a second folder and is checked
against the City's re-issued files, not against the study's saved features.
"""
import argparse
import io
import json
import sys
import time
import warnings
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from src.data_loader import load_all_years
from src.features import (
    add_interaction_features, add_sla_baseline_features, add_velocity_deviation,
    finalize_feature_columns_v4, run_feature_engineering,
)
from src.preprocessing import (
    add_log_target, compute_target, fill_missing_values, filter_valid_cases, parse_dates, temporal_split,
)
from src.utils import DATA_PROCESSED, load_config, set_seed

OUT = ROOT / "outputs" / "original_study" / "processed"
OUT_CLOCKFIX = ROOT / "outputs" / "original_study" / "processed_clockfix"
REPORT = ROOT / "reports" / "original_study"


def undo_wrong_utc_conversion(stamps: pd.Series) -> pd.Series:
    """Recover true Boston wall-clock time from the March 2026 files.

    The export took a local time, treated it as UTC and converted it to
    Eastern time. Reading the stored value as Eastern time and converting
    it back to UTC reverses exactly that, including the summer/winter switch.
    """
    ambiguous = np.ones(len(stamps), dtype=bool)
    aware = stamps.dt.tz_localize("America/New_York", ambiguous=ambiguous, nonexistent="shift_forward")
    return aware.dt.tz_convert("UTC").dt.tz_localize(None)


def check_clock_fix(raw: pd.DataFrame) -> dict:
    """Compare corrected open times with the City's re-issued 2019 and 2024 files."""
    from b311.clock import parse_wall_clock
    from b311.snapshot import SnapshotStore
    store = SnapshotStore(); manifest = store.load_manifest()
    out = {}
    for year in (2019, 2024):
        current = pd.read_csv(store.resource_path(manifest, f"legacy_{year}"), dtype=str, usecols=["case_enquiry_id", "open_dt"])
        current["open_now"], _ = parse_wall_clock(current["open_dt"])
        mine = raw.loc[raw["source_year"] == year, ["CASE_ENQUIRY_ID", "OPEN_DT"]].assign(case_enquiry_id=lambda d: d["CASE_ENQUIRY_ID"].astype(str))
        both = mine.merge(current, on="case_enquiry_id")
        gap = (both["OPEN_DT"] - both["open_now"]).dt.total_seconds().abs()
        out[str(year)] = {"cases_compared": int(len(both)), "within_1_second_pct": round(float((gap < 1).mean() * 100), 3),
                          "max_gap_seconds": round(float(gap.max()), 1)}
    return out
README_FILTER = {"initial": 2550536, "after_closed_only": 2348040, "after_drop_missing_dates": 2348038,
                 "after_remove_negative": 2347246, "after_cap_max": 2217370, "after_remove_admin": 1823856}
README_SPLIT = {"train": 1190355, "val": 224371, "test": 409130}


def filter_counts(df: pd.DataFrame, max_days: float) -> dict:
    """The same five steps as src.preprocessing.filter_valid_cases, counted one by one."""
    counts = {"initial": len(df)}
    df = df[df["CASE_STATUS"] == "Closed"]; counts["after_closed_only"] = len(df)
    df = df.dropna(subset=["OPEN_DT", "CLOSED_DT"]); counts["after_drop_missing_dates"] = len(df)
    df = df[df["resolution_days"] >= 0]; counts["after_remove_negative"] = len(df)
    df = df[df["resolution_days"] <= max_days]; counts["after_cap_max"] = len(df)
    admin = df["CLOSURE_REASON"].str.contains("Administratively Closed|Case Noted", case=False, na=False)
    counts["after_remove_admin"] = int((~admin).sum())
    kept = df[~admin]
    text = kept["CLOSURE_REASON"].fillna("")
    body = text.str.replace(r"^Case Closed(?:\. Closed date : (?:\w{3} \w{3} \d{2} \d{2}:\d{2}:\d{2} \w{3} \d{4}|\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)?))?\s*", "", regex=True)
    counts["kept_closures_starting_with_bare_Noted"] = int(body.str.match(r"Noted\b").sum())
    counts["kept_bare_Noted_in_test_years"] = int((body.str.match(r"Noted\b") & kept["OPEN_DT"].dt.year.isin([2023, 2024])).sum())
    counts["removed_as_admin"] = int(admin.sum())
    counts["literal_Administratively_Closed_matches"] = int(df["CLOSURE_REASON"].str.contains("Administratively Closed", case=False, na=False).sum())
    return counts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fix-clock", action="store_true", help="undo the 4-5 hour error in the March 2026 timestamps first")
    args = parser.parse_args(argv)
    out_dir = OUT_CLOCKFIX if args.fix_clock else OUT
    config = load_config(); set_seed(config["random_seed"])
    out_dir.mkdir(parents=True, exist_ok=True); REPORT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = io.StringIO()
    clock_check = None
    with redirect_stdout(log):
        raw = load_all_years(list(range(2015, 2025)))
        raw = parse_dates(raw)
    if args.fix_clock:
        for column in ("OPEN_DT", "CLOSED_DT", "TARGET_DT"):
            raw[column] = undo_wrong_utc_conversion(raw[column])
        clock_check = check_clock_fix(raw)
        print("clock fix checked against the re-issued files:", clock_check, flush=True)
    raw = compute_target(raw)
    print(f"raw rows {len(raw):,}  ({time.time() - t0:.0f}s)", flush=True)
    counts = filter_counts(raw, config["data"]["max_resolution_days"])
    with redirect_stdout(log):
        clean = filter_valid_cases(raw, max_resolution_days=config["data"]["max_resolution_days"], min_resolution_days=0)
        clean = add_log_target(clean)
        train, val, test = temporal_split(clean, config["data"]["train_years"], config["data"]["val_years"], config["data"]["test_years"])
        train, stats = fill_missing_values(train); val, _ = fill_missing_values(val, fill_stats=stats); test, _ = fill_missing_values(test, fill_stats=stats)
    del raw, clean
    split = {"train": len(train), "val": len(val), "test": len(test)}
    print("filter counts", counts, flush=True); print("split", split, flush=True)

    with redirect_stdout(log):
        train, val, test, artifacts = run_feature_engineering(train, val, test, config)
        train, val, test = add_interaction_features(train, val, test)
        train, val, test = add_sla_baseline_features(train, val, test)
        train, val, test = add_velocity_deviation(train, val, test)
        feature_cols = finalize_feature_columns_v4(train, val, test, artifacts["feature_columns"])
    print(f"features built: {len(feature_cols)}  ({time.time() - t0:.0f}s)", flush=True)
    meta = ["resolution_days", "resolution_days_log", "OPEN_DT", "CLOSED_DT", "TYPE", "REASON", "Department", "neighborhood", "Source", "CASE_ENQUIRY_ID"]
    keep = list(dict.fromkeys(feature_cols + [c for c in meta if c in train.columns]))
    for name, frame in (("train", train), ("val", val), ("test", test)):
        frame[keep].to_parquet(out_dir / f"{name}_features.parquet", index=False)
    (out_dir / "feature_columns_v4.json").write_text(json.dumps(feature_cols, indent=1), encoding="utf-8")
    if args.fix_clock:
        hours = test["hour"].value_counts(normalize=True).sort_index() * 100
        result = {
            "clock_fix_check": clock_check, "filter_counts": counts, "split": split,
            "test_peak_hour": int(hours.idxmax()), "test_share_hour_0_to_5_pct": round(float(hours.loc[0:5].sum()), 1),
            "test_business_hours_pct": round(float(test["is_business_hours"].mean() * 100), 1),
            "seconds": round(time.time() - t0, 1),
        }
        (REPORT / "rebuild_clockfix.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        print({k: v for k, v in result.items() if k not in ("filter_counts",)}, flush=True)
        return 0

    saved_cols = json.loads((DATA_PROCESSED / "feature_columns_v4.json").read_text())
    comparison = {"feature_list_identical": saved_cols == feature_cols, "splits": {}}
    for name, frame in (("train", train), ("val", val), ("test", test)):
        saved = pd.read_parquet(DATA_PROCESSED / f"{name}_features.parquet")
        entry = {"rows_rebuilt": len(frame), "rows_saved": len(saved)}
        if len(saved) == len(frame):
            diffs = {}
            for col in saved_cols:
                a = saved[col].to_numpy(dtype="float64"); b = frame[col].to_numpy(dtype="float64")
                same = np.isclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True)
                if not same.all():
                    diffs[col] = {"share_equal": float(same.mean()), "max_abs_diff": float(np.nanmax(np.abs(a - b)))}
            entry["columns_with_any_difference"] = len(diffs)
            entry["differences"] = dict(sorted(diffs.items(), key=lambda kv: kv[1]["share_equal"])[:15])
            entry["target_identical"] = bool(np.allclose(saved["resolution_days"].to_numpy(), frame["resolution_days"].to_numpy(), equal_nan=True))
        comparison["splits"][name] = entry
        print(name, {k: v for k, v in entry.items() if k != "differences"}, flush=True)

    result = {
        "filter_counts_rebuilt": counts, "filter_counts_readme": README_FILTER,
        "filter_counts_match_readme": all(counts[k] == v for k, v in README_FILTER.items()),
        "split_rebuilt": split, "split_readme": README_SPLIT, "split_matches_readme": split == README_SPLIT,
        "comparison_with_saved_features": comparison, "seconds": round(time.time() - t0, 1),
    }
    (REPORT / "rebuild_from_raw.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("filter counts match README:", result["filter_counts_match_readme"], "| splits match:", result["split_matches_readme"],
          "| feature list identical:", comparison["feature_list_identical"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
