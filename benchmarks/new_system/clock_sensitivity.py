"""Sensitivity analysis: how much do results depend on how the new system's timestamps are read?

Verified reading   the digits are Boston wall-clock time; the "+00" label is ignored
Alternative        the digits are UTC, as the label says, and are converted to Boston time

The whole development pipeline is run twice, once per reading: the same
raw file, the same folds (training cutoffs at Boston midnight two weeks
apart), the same models. Forecasts are then compared case by case on the
cases that are test cases under both readings.

Durations barely differ between the readings (both ends of a case move
together). What changes is everything tied to the time of day: the hour
and weekday of a request, which day a late-evening request belongs to,
and where each daily data cutoff falls.

Holdout protection: under the alternative reading every time is four or
five hours earlier, so the development period ends at 19:00 on 22 November
in that reading. That is the same instant as the verified holdout start,
so the same cases and the same closures are visible in both runs.

Run:  python benchmarks/new_system/clock_sensitivity.py
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.clock import TRUE_UTC, WALL_CLOCK
from b311.config import DEVELOPMENT_SNAPSHOT, FINAL_HOLDOUT_START
from b311.dataset import build_cases
from b311.evaluate import per_case_brier
from b311.experiments import REPORTS, make_folds, prepare, primary_metric, record, run_models, run_refreshed_daily, week_blocks
from b311.models import EmpiricalCurve, HazardGBM, StratifiedCurve
from b311.stats import paired_block_bootstrap

TAG = "clock_sensitivity"
MODELS = ("service_curve_daily", "curve_daily_time_slot", "hazard_gbm")


def run(reading: str):
    cases, _ = build_cases(snapshot_id=DEVELOPMENT_SNAPSHOT, sources=["new_system"], new_system_clock=reading,
                           enforce_clock_checks=(reading == WALL_CLOCK), log=lambda _m: None)
    # The same instant in both readings: Boston midnight of the holdout start. In late November Boston is UTC-5,
    # so a time that is midnight in the verified reading is 19:00 the evening before in the alternative one.
    development_end = FINAL_HOLDOUT_START if reading == WALL_CLOCK else FINAL_HOLDOUT_START - pd.Timedelta(hours=5)
    prep = prepare(cases, development_end=development_end)
    folds = make_folds(development_end=development_end)
    pieces = [
        run_refreshed_daily(prep, folds, lambda: EmpiricalCurve(group_column="service"), "service_curve_daily", log=lambda _m: None),
        run_refreshed_daily(prep, folds, lambda: StratifiedCurve(split="time_slot"), "curve_daily_time_slot", log=lambda _m: None),
        run_models(prep, folds, {"hazard_gbm": lambda: HazardGBM(n_rounds=400, seed=42)}, log=lambda _m: None),
    ]
    pred = pd.concat(pieces, ignore_index=True)
    pred["case_id"] = prep.cases["case_id"].astype(str).to_numpy()[pred["row"].to_numpy()]
    return prep, pred


def main() -> int:
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    started = time.time()
    prep_a, pred_a = run(WALL_CLOCK)
    print(f"verified reading done: {len(prep_a.cases):,} development cases ({time.time() - started:.0f}s)", flush=True)
    prep_b, pred_b = run(TRUE_UTC)
    print(f"alternative reading done: {len(prep_b.cases):,} development cases ({time.time() - started:.0f}s)", flush=True)

    same_cases = set(prep_a.cases["case_id"].astype(str)) == set(prep_b.cases["case_id"].astype(str))
    a_events = int((prep_a.outcomes["state"] == 1).sum()); b_events = int((prep_b.outcomes["state"] == 1).sum())
    hours_a = prep_a.cases["opened_at"].dt.hour.value_counts(normalize=True).sort_index()
    hours_b = prep_b.cases["opened_at"].dt.hour.value_counts(normalize=True).sort_index()
    day_changed = float((prep_a.cases.set_index("case_id")["opened_at"].dt.date
                         != prep_b.cases.set_index("case_id")["opened_at"].reindex(prep_a.cases["case_id"]).dt.date.to_numpy()).mean())
    rows, per_model = [], {}
    for model in MODELS:
        a = pred_a[pred_a["model"] == model].set_index("case_id"); b = pred_b[pred_b["model"] == model].set_index("case_id")
        common = a.index.intersection(b.index)
        a, b = a.loc[common], b.loc[common]
        labels = prep_a.labels.iloc[a["row"].to_numpy()].reset_index(drop=True)   # outcomes do not depend on the reading
        la = per_case_brier(a.reset_index(drop=True), labels, (1, 3, 7)); lb = per_case_brier(b.reset_index(drop=True), labels, (1, 3, 7))
        known = ~np.isnan(la) & ~np.isnan(lb)
        blocks = week_blocks(prep_a.cases["opened_at"].iloc[a["row"].to_numpy()].reset_index(drop=True))[known]
        boot = paired_block_bootstrap(lb[known], la[known], blocks)
        gap7 = np.abs(a["closed_within_7d"].to_numpy() - b["closed_within_7d"].to_numpy())
        gap1 = np.abs(a["closed_within_1d"].to_numpy() - b["closed_within_1d"].to_numpy())
        rows.append({
            "model": model, "cases_scored": int(known.sum()),
            "primary_brier_verified_reading": float(la[known].mean()), "primary_brier_utc_reading": float(lb[known].mean()),
            "utc_minus_verified": boot["difference"], "ci_low": boot["ci_low"], "ci_high": boot["ci_high"],
            "relative_change_pct": 100 * boot["difference"] / float(la[known].mean()),
            "mean_abs_change_in_1d_forecast": float(gap1.mean()), "mean_abs_change_in_7d_forecast": float(gap7.mean()),
            "share_of_7d_forecasts_moving_over_5_points": float((gap7 > 0.05).mean()),
            "p99_abs_change_in_7d_forecast": float(np.percentile(gap7, 99)),
        })
    table = pd.DataFrame(rows)
    rep = REPORTS / TAG; rep.mkdir(parents=True, exist_ok=True)
    table.to_csv(rep / "by_model.csv", index=False)
    summary = {
        "snapshot_id": DEVELOPMENT_SNAPSHOT,
        "same_cases_in_both_readings": bool(same_cases),
        "closures_visible": {"verified": a_events, "utc": b_events},
        "share_of_cases_whose_calendar_day_changes": round(day_changed, 4),
        "share_opened_before_6am": {"verified": round(float(hours_a[hours_a.index < 6].sum()), 4), "utc": round(float(hours_b[hours_b.index < 6].sum()), 4)},
        "busiest_hour": {"verified": int(hours_a.idxmax()), "utc": int(hours_b.idxmax())},
        "label_agreement": {
            f"closed_within_{h}d": float((prep_a.labels[f"closed_within_{h}d"].fillna(-1).to_numpy()
                                          == prep_b.labels.set_index(prep_b.cases["case_id"].astype(str).to_numpy()).reindex(prep_a.cases["case_id"].astype(str))[f"closed_within_{h}d"].fillna(-1).to_numpy()).mean())
            for h in (1, 3, 7, 14, 30)},
    }
    (rep / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print(table.round(5).to_string(index=False))
    for row in table.itertuples(index=False):
        record({"experiment": TAG, "model": row.model, "data": {"snapshot_id": DEVELOPMENT_SNAPSHOT, "development_end": str(FINAL_HOLDOUT_START)},
                "primary_metric": "mean Brier over 1, 3, 7 days", "primary_brier": row.primary_brier_verified_reading,
                "primary_brier_under_utc_reading": row.primary_brier_utc_reading, "cases_scored": row.cases_scored,
                "utc_minus_verified": {"difference": row.utc_minus_verified, "ci_low": row.ci_low, "ci_high": row.ci_high}})
    print(f"total {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
