"""Step 1 of the A-F ablations: build the study's feature tables for three inputs.

march            the March 2026 files as the study used them (timestamps 4-5 hours early)
march_clockfix   the same files with only the timestamps corrected
december         the City's re-issued files (snapshot 20261222T165551Z), clock already correct

For each input the study's own code (src/preprocessing.py, src/features.py)
is run unchanged, with a chosen population rule:

original     the study's rule: closed, 0-90 days, not matching "Administratively Closed|Case Noted"
no_noted     also drops closures written as "Noted" (the same outcome recorded by another route)
all_closed   no administrative filter at all: every closed case of 0-90 days
event        the product's event definition: closures that are not hand-offs, duplicates, invalid or automated

Saved per build (outputs/original_study/af/<input>__<population>/):
  train.parquet, val.parquet, test.parquet   the 99 original features, the target, ids, times, raw categories
  all_cases.parquet                          every case of the input, filtered or not (for backlog and workload)
  build.json                                 counts

With --everyone the study's code is run once more with the same training
and validation sets and with *every* case of the input in the place of the
test set, closed or not. Statistics are fitted on the training set only, so
they are identical to the regular build; the only difference is that the
cases the population rule removed also get their inputs. That is what a
deployed model needs: when a request arrives, nobody knows yet whether it
will be among the cases the rule keeps. Saved as everyone.parquet.

Run:  python benchmarks/original_study/af_build.py --input march --population original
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from b311.closure import AUTOMATED, DUPLICATE, INVALID, NOTED, REFERRED, TRANSFERRED, legacy_closure_classes
from b311.config import DEVELOPMENT_SNAPSHOT
from b311.snapshot import SnapshotStore
from src.data_loader import load_all_years
from src.features import (
    add_interaction_features, add_sla_baseline_features, add_velocity_deviation, finalize_feature_columns_v4, run_feature_engineering,
)
from src.preprocessing import add_log_target, compute_target, fill_missing_values, parse_dates, temporal_split
from src.utils import load_config, set_seed

OUT = ROOT / "outputs" / "original_study" / "af"
YEARS = list(range(2015, 2025))
ADMIN_PATTERN = "Administratively Closed|Case Noted"
POPULATIONS = ("original", "no_noted", "all_closed", "event")


def undo_wrong_utc_conversion(stamps: pd.Series) -> pd.Series:
    ambiguous = np.ones(len(stamps), dtype=bool)
    aware = stamps.dt.tz_localize("America/New_York", ambiguous=ambiguous, nonexistent="shift_forward")
    return aware.dt.tz_convert("UTC").dt.tz_localize(None)


def load_raw(which: str) -> pd.DataFrame:
    if which in ("march", "march_clockfix"):
        with redirect_stdout(io.StringIO()):
            raw = load_all_years(YEARS)
            raw = parse_dates(raw)
        if which == "march_clockfix":
            for column in ("OPEN_DT", "CLOSED_DT", "TARGET_DT"):
                raw[column] = undo_wrong_utc_conversion(raw[column])
    elif which == "december":
        store = SnapshotStore(); manifest = store.load_manifest(DEVELOPMENT_SNAPSHOT)
        frames = []
        for year in YEARS:
            frame = pd.read_csv(store.resource_path(manifest, f"legacy_{year}"), low_memory=False)
            frame["source_year"] = year
            frames.append(frame)
        raw = parse_dates(pd.concat(frames, ignore_index=True))
    else:
        raise ValueError(which)
    return compute_target(raw)


def select_population(raw: pd.DataFrame, population: str, max_days: float) -> pd.DataFrame:
    """The study's filter steps 1-4, then the chosen administrative rule."""
    df = raw[raw["CASE_STATUS"] == "Closed"]
    df = df.dropna(subset=["OPEN_DT", "CLOSED_DT"])
    df = df[(df["resolution_days"] >= 0) & (df["resolution_days"] <= max_days)].copy()
    text = df["CLOSURE_REASON"]
    original_admin = text.str.contains(ADMIN_PATTERN, case=False, na=False)
    kind = legacy_closure_classes(text, pd.Series(True, index=df.index))["closure_class"]
    if population == "original":
        keep = ~original_admin
    elif population == "no_noted":
        keep = ~original_admin & (kind != NOTED)
    elif population == "all_closed":
        keep = pd.Series(True, index=df.index)
    elif population == "event":
        keep = ~kind.isin([TRANSFERRED, DUPLICATE, INVALID, REFERRED, AUTOMATED])
    else:
        raise ValueError(population)
    return df[keep.to_numpy()]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, choices=["march", "march_clockfix", "december"])
    parser.add_argument("--population", default="original", choices=POPULATIONS)
    parser.add_argument("--everyone", action="store_true", help="also compute the inputs of every case, in or out of the population")
    args = parser.parse_args(argv)
    config = load_config(); set_seed(config["random_seed"])
    out = OUT / f"{args.input}__{args.population}"; out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    raw = load_raw(args.input)
    cat_cols = [c for c in config["features"]["categorical_cols"] if c in raw.columns]

    everything = raw.dropna(subset=["OPEN_DT"])[["CASE_ENQUIRY_ID", "OPEN_DT", "CLOSED_DT", "CASE_STATUS", "CLOSURE_REASON", "TYPE", "neighborhood", "Department", "resolution_days"]].copy()
    everything["closure_class"] = legacy_closure_classes(everything["CLOSURE_REASON"], (everything["CASE_STATUS"] == "Closed") & everything["CLOSED_DT"].notna())["closure_class"].to_numpy()
    for column in ("TYPE", "neighborhood", "Department"):
        everything[column] = everything[column].fillna("Unknown")      # the study's own fill for missing categories
    everything.drop(columns=["CLOSURE_REASON"]).to_parquet(out / "all_cases.parquet", index=False)

    clean = add_log_target(select_population(raw, args.population, config["data"]["max_resolution_days"]))
    everyone_raw = raw.dropna(subset=["OPEN_DT"]).copy() if args.everyone else None
    del raw

    def engineer(test_frame):
        """The study's steps, unchanged, from the split onwards. ``test_frame`` replaces the test set when given."""
        with redirect_stdout(io.StringIO()):
            train, val, test = temporal_split(clean.copy(), config["data"]["train_years"], config["data"]["val_years"], config["data"]["test_years"])
            if test_frame is not None:
                test = test_frame
            train, stats = fill_missing_values(train); val, _ = fill_missing_values(val, fill_stats=stats); test, _ = fill_missing_values(test, fill_stats=stats)
            train, val, test, artifacts = run_feature_engineering(train, val, test, config)
            train, val, test = add_interaction_features(train, val, test)
            train, val, test = add_sla_baseline_features(train, val, test)
            train, val, test = add_velocity_deviation(train, val, test)
            features = finalize_feature_columns_v4(train, val, test, artifacts["feature_columns"])
        return train, val, test, features

    def save(frame, features, path):
        keep = list(dict.fromkeys(features + ["resolution_days", "resolution_days_log", "OPEN_DT", "CLOSED_DT", "CASE_ENQUIRY_ID"] + cat_cols))
        part = frame[keep].copy()
        for column in cat_cols:
            part[column] = part[column].astype(str)
        part.to_parquet(path, index=False)

    summary_path = out / "build.json"
    if not args.everyone or not summary_path.exists():
        train, val, test, features = engineer(None)
        for name, frame in (("train", train), ("val", val), ("test", test)):
            save(frame, features, out / f"{name}.parquet")
        summary = {"input": args.input, "population": args.population, "features": features, "categorical_columns": cat_cols,
                   "rows": {"train": len(train), "val": len(val), "test": len(test)}, "all_cases": int(len(everything)), "seconds": round(time.time() - started, 1)}
        summary_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
        print({k: v for k, v in summary.items() if k not in ("features",)}, flush=True)
        del train, val, test
    if args.everyone:
        summary = json.loads(summary_path.read_text())
        # Open cases have no duration. The target columns of this frame are never read by anything fitted: every
        # statistic comes from the training set. They are kept only so the frame has the columns the code expects.
        everyone_frame = add_log_target(everyone_raw)
        _, _, scored, features = engineer(everyone_frame)
        if features != summary["features"]:
            raise RuntimeError("the everyone pass produced a different feature list than the regular build")
        save(scored, features, out / "everyone.parquet")
        summary["everyone_rows"] = int(len(scored)); summary["everyone_seconds"] = round(time.time() - started, 1)
        summary_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
        print({"everyone_rows": len(scored), "seconds": summary["everyone_seconds"]}, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
