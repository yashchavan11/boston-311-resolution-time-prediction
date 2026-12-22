"""Controlled experiments on new-system development data.

Eight rolling folds (training cutoffs two weeks apart, 3 August to
9 November 2026, each followed by a 14-day test window). Every model sees
exactly the same test cases. One thing changes at a time.

Run:  python benchmarks/new_system/run_experiments.py [--folds N] [--tag NAME]

Outputs
  reports/experiments/<tag>/   score tables (committed)
  outputs/experiments/<tag>/   per-case forecasts (kept outside Git)
  reports/experiments/ledger.jsonl   one line per model: data, code, settings, cost, result
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.config import DEVELOPMENT_SNAPSHOT, FINAL_HOLDOUT_START
from b311.dataset import build_cases
from b311.experiments import (
    OUTPUTS, PRIMARY_HORIZONS, REPORTS, compare, make_folds, prepare, primary_metric, record, run_models,
    run_refreshed_daily, score, segment_scores,
)
from b311.features import CALENDAR_FEATURES, feature_names
from b311.models import ColumnSubset, DurationRegressor, EmpiricalCurve, HazardGBM, HorizonCalibrator, HorizonGBM
from b311.snapshot import SnapshotStore

ALL = feature_names()
NO_STATE = ["service", "neighborhood"] + [c for c in CALENDAR_FEATURES if c != "state_age_hours"]
NO_SERVICE_CATEGORY = [c for c in ALL if c != "service"]
NO_NEIGHBORHOOD = [c for c in ALL if c != "neighborhood" and not c.startswith("nbhd_")]
NO_CALENDAR = [c for c in ALL if c not in CALENDAR_FEATURES]

FACTORIES = {
    "overall_curve": lambda: EmpiricalCurve(group_column=None),
    "service_curve": lambda: EmpiricalCurve(group_column="service"),
    "hazard_gbm": lambda: HazardGBM(n_rounds=400, seed=42),
    "hazard_gbm_seed43": lambda: HazardGBM(n_rounds=400, seed=43),
    "hazard_gbm_seed44": lambda: HazardGBM(n_rounds=400, seed=44),
    "hazard_gbm_90d": lambda: HazardGBM(n_rounds=400, seed=42),
    "hazard_gbm_no_state": lambda: ColumnSubset(HazardGBM(n_rounds=400, seed=42), NO_STATE),
    "hazard_gbm_no_service_category": lambda: ColumnSubset(HazardGBM(n_rounds=400, seed=42), NO_SERVICE_CATEGORY),
    "hazard_gbm_no_neighborhood": lambda: ColumnSubset(HazardGBM(n_rounds=400, seed=42), NO_NEIGHBORHOOD),
    "hazard_gbm_no_calendar": lambda: ColumnSubset(HazardGBM(n_rounds=400, seed=42), NO_CALENDAR),
    "horizon_gbm": lambda: HorizonGBM(n_rounds=300, seed=42),
    "duration_regressor": lambda: DurationRegressor(iterations=600, seed=42),
}
WINDOWS = {"hazard_gbm_90d": 90}
WHAT = {
    "overall_curve": "one closing curve for every request, by counting",
    "service_curve": "one closing curve per service, by counting, fixed at the fold cutoff",
    "service_curve_daily": "the same, recomputed at every daily data refresh",
    "service_curve_daily_90d": "recomputed daily from the last 90 days only",
    "hazard_gbm": "time-to-event boosted trees, all features, all history",
    "hazard_gbm_seed43": "same with another random seed", "hazard_gbm_seed44": "same with another random seed",
    "hazard_gbm_90d": "trained on the last 90 days only",
    "hazard_gbm_no_state": "without any system-state feature",
    "hazard_gbm_no_service_category": "without the service name (state numbers still describe the service)",
    "hazard_gbm_no_neighborhood": "without neighborhood",
    "hazard_gbm_no_calendar": "without time-of-day and calendar features",
    "horizon_gbm": "one yes/no model per horizon, matured cases only",
    "duration_regressor": "the original study's approach: regression on closed cases only",
    "hazard_gbm_calibrated": "hazard_gbm with a per-horizon monotone correction learned on earlier folds",
}


def calibrate_on_earlier_folds(prep, predictions, model="hazard_gbm", min_earlier_folds=2):
    """For each fold, learn the correction from all earlier folds' forecasts, then apply it."""
    pred = predictions[predictions["model"] == model].reset_index(drop=True)
    folds = sorted(pred["fold"].unique())
    pieces = []
    for i, fold in enumerate(folds):
        if i < min_earlier_folds:
            continue
        past = pred[pred["fold"].isin(folds[:i])].reset_index(drop=True)
        # Only answers already known at this fold's cutoff may teach the correction.
        cutoff = pd.Timestamp(fold)
        outcomes_then = prep.outcomes.iloc[past["row"].to_numpy()].reset_index(drop=True)
        opened = prep.cases["opened_at"].iloc[past["row"].to_numpy()].reset_index(drop=True)
        labels_then = prep.labels.iloc[past["row"].to_numpy()].reset_index(drop=True).copy()
        for h in (1, 3, 7, 14, 30):
            too_recent = (opened + pd.Timedelta(days=h)) > cutoff
            labels_then.loc[too_recent.to_numpy(), f"closed_within_{h}d"] = np.nan
        calibrator = HorizonCalibrator().fit(past, labels_then)
        now = pred[pred["fold"] == fold].reset_index(drop=True)
        fixed = calibrator.transform(now)
        fixed["model"] = f"{model}_calibrated"; fixed["median_days"] = np.nan
        pieces.append(fixed.drop(columns=["cif"], errors="ignore"))
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=0, help="use only the last N folds (0 = all eight)")
    parser.add_argument("--tag", default="e1_model_families")
    parser.add_argument("--only", nargs="*", help="run only these models")
    args = parser.parse_args(argv)
    pd.set_option("display.width", 240); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)

    started = time.time()
    store = SnapshotStore(); manifest = store.load_manifest(DEVELOPMENT_SNAPSHOT)
    cases, build = build_cases(store, DEVELOPMENT_SNAPSHOT, log=lambda _m: None)
    prep = prepare(cases)
    assert prep.cases["opened_at"].max() < FINAL_HOLDOUT_START
    folds = make_folds()
    if args.folds:
        folds = folds[-args.folds:]
    factories = {k: v for k, v in FACTORIES.items() if not args.only or k in args.only}
    print(f"development cases {len(prep.cases):,}; folds {[f.name for f in folds]}; models {list(factories)}", flush=True)

    pieces = [run_models(prep, folds, factories, WINDOWS)]
    if not args.only or "service_curve_daily" in args.only:
        pieces.append(run_refreshed_daily(prep, folds, lambda: EmpiricalCurve(group_column="service"), "service_curve_daily"))
        pieces.append(run_refreshed_daily(prep, folds, lambda: EmpiricalCurve(group_column="service"), "service_curve_daily_90d", train_window_days=90))
    predictions = pd.concat(pieces, ignore_index=True)
    if "hazard_gbm" in factories:
        calibrated = calibrate_on_earlier_folds(prep, predictions)
        if len(calibrated):
            predictions = pd.concat([predictions, calibrated], ignore_index=True)

    out_dir = OUTPUTS / args.tag; out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = REPORTS / args.tag; rep_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(out_dir / "predictions.parquet", index=False)

    scores = score(prep, predictions)
    primary = primary_metric(prep, predictions)
    cost = predictions.groupby("model", sort=False).agg(fit_seconds=("fit_seconds", lambda s: float(s.groupby(predictions.loc[s.index, "fold"]).first().sum())),
                                                           test_cases=("row", "size")).reset_index()
    primary = primary.merge(cost, on="model", how="left")
    comparisons = []
    for reference in ("service_curve_daily", "hazard_gbm"):
        if reference not in set(predictions["model"]):
            continue
        for model in primary["model"]:
            if model != reference:
                comparisons.append(compare(prep, predictions, model, reference))
    comparisons = pd.DataFrame(comparisons)

    scores["by_horizon"].to_csv(rep_dir / "scores_by_horizon.csv", index=False)
    scores["by_fold"].to_csv(rep_dir / "scores_by_fold.csv", index=False)
    scores["durations"].to_csv(rep_dir / "duration_and_range_scores.csv", index=False)
    primary.to_csv(rep_dir / "primary_metric.csv", index=False)
    comparisons.to_csv(rep_dir / "paired_comparisons.csv", index=False)
    for model in ("hazard_gbm", "service_curve_daily"):
        if model in set(predictions["model"]):
            for by in ("service_raw", "neighborhood", "month"):
                segment_scores(prep, predictions, model, by).to_csv(rep_dir / f"segments_{model}_by_{by.replace('_raw', '')}.csv", index=False)

    print("\nPRIMARY METRIC: mean Brier score over the 1-, 3- and 7-day questions (lower is better)")
    print(primary.sort_values("primary_brier").round(5).to_string(index=False))
    print("\nPAIRED COMPARISONS (difference in primary metric; negative = better than the reference)")
    if len(comparisons):
        print(comparisons[["model", "reference", "difference", "ci_low", "ci_high", "relative_change_pct", "n_cases", "n_blocks"]].round(5).to_string(index=False))
    print("\nBY HORIZON")
    print(scores["by_horizon"].round(4).to_string(index=False))
    print("\nDURATIONS AND RANGES")
    cols = ["model", "kind", "cases", "mae", "median_ae", "rmse", "bias", "p90_abs_error", "within_1d", "within_3d", "within_7d", "coverage", "promised_coverage", "mean_width_days", "share_of_all_cases"]
    print(scores["durations"][[c for c in cols if c in scores["durations"].columns]].round(3).to_string(index=False))

    data = {"snapshot_id": manifest["snapshot_id"], "snapshot_content_hash": manifest["content_hash"],
            "build_id": build["build_id"], "records_hash": build["records_hash"],
            "development_end": str(FINAL_HOLDOUT_START), "development_cases": int(len(prep.cases))}
    for row in primary.itertuples(index=False):
        entry = {"experiment": args.tag, "model": row.model, "what": WHAT.get(row.model, ""), "data": data,
                 "folds": [f.name for f in folds], "test_window_days": 14, "seed": 44 if row.model.endswith("44") else 43 if row.model.endswith("43") else 42,
                 "train_window_days": 90 if row.model.endswith("90d") else None,
                 "primary_metric": "mean Brier over 1, 3, 7 days", "primary_brier": row.primary_brier, "cases_scored": row.cases,
                 "fit_seconds_all_folds": row.fit_seconds}
        if len(comparisons):
            vs = comparisons[(comparisons["model"] == row.model) & (comparisons["reference"] == "service_curve_daily")]
            if len(vs):
                entry["vs_service_curve_daily"] = {k: float(vs.iloc[0][k]) for k in ("difference", "ci_low", "ci_high", "relative_change_pct")}
        record(entry)
    print(f"\nwritten to {rep_dir}; total {time.time() - started:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
