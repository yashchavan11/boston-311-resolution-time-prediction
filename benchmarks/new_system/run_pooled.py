"""Does legacy history help? New-system-only training versus new plus mapped legacy.

Both versions are scored on exactly the same new-system test cases, fold
by fold. The legacy rows are prepared by b311.pooled: mapped request types
only, observation stopped when recording became unreliable, transfers
never counted as closures, a flag marking the source system.

Run:  python benchmarks/new_system/run_pooled.py
"""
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
    OUTPUTS, REPORTS, compare, fold_data, make_folds, prepare, primary_metric, record, score, week_blocks,
)
from b311.evaluate import per_case_brier
from b311.models import EmpiricalCurve, HazardGBM
from b311.pooled import LEGACY_FLAG, legacy_training_rows, prepare_legacy
from b311.snapshot import SnapshotStore
from b311.stats import paired_block_bootstrap
from b311.target import horizon_columns, median_days

TAG = "e2_pooled_legacy"


def main() -> int:
    pd.set_option("display.width", 240); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
    started = time.time()
    store = SnapshotStore(); manifest = store.load_manifest(DEVELOPMENT_SNAPSHOT)
    cases, build = build_cases(store, DEVELOPMENT_SNAPSHOT, log=lambda _m: None)
    prep = prepare(cases)
    history = prepare_legacy(cases, prep.cases, FINAL_HOLDOUT_START)
    print(f"new-system development cases {len(prep.cases):,}; usable legacy cases {len(history.cases):,}; left out {history.excluded}", flush=True)
    by_service = history.cases["service_raw"].value_counts()
    print("legacy cases by mapped service (top 12):", by_service.head(12).to_dict(), flush=True)

    folds = make_folds()
    variants = {
        "service_curve": (lambda: EmpiricalCurve(group_column="service"), False),
        "service_curve_pooled": (lambda: EmpiricalCurve(group_column="service"), True),
        "hazard_gbm_flag": (lambda: HazardGBM(n_rounds=400, seed=42), False),
        "hazard_gbm_pooled": (lambda: HazardGBM(n_rounds=400, seed=42), True),
        "hazard_gbm_pooled_1y": (lambda: HazardGBM(n_rounds=400, seed=42), "365"),
    }
    pieces = []
    for fold in folds:
        train_x, train_y, test_index = fold_data(prep, fold)
        train_x = train_x.assign(**{LEGACY_FLAG: 0.0})
        test_x = prep.features.iloc[test_index].reset_index(drop=True).assign(**{LEGACY_FLAG: 0.0})
        for name, (factory, pooled) in variants.items():
            t0 = time.time()
            x, y = train_x, train_y
            n_legacy = 0
            if pooled:
                window = int(pooled) if isinstance(pooled, str) else None
                lx, ly = legacy_training_rows(history, fold.train_cutoff, window)
                n_legacy = len(lx)
                x = pd.concat([train_x, lx[train_x.columns]], ignore_index=True)
                y = pd.concat([train_y, ly], ignore_index=True)
            model = factory().fit(x, y)
            cif = model.predict_cif(test_x)
            out = pd.DataFrame({"model": name, "fold": fold.name, "row": test_index})
            out = pd.concat([out, horizon_columns(cif)], axis=1)
            out["median_days"] = median_days(cif); out["cif"] = list(cif.astype("float32"))
            out["fit_seconds"] = time.time() - t0; out["train_rows"] = len(x); out["legacy_rows"] = n_legacy
            pieces.append(out)
            print(f"  {fold.name}  {name:24s} new {len(train_x):>7,}  legacy {n_legacy:>8,}  {time.time() - t0:5.1f}s", flush=True)
    predictions = pd.concat(pieces, ignore_index=True)
    out_dir = OUTPUTS / TAG; out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = REPORTS / TAG; rep_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(out_dir / "predictions.parquet", index=False)

    primary = primary_metric(prep, predictions)
    comparisons = pd.DataFrame([
        compare(prep, predictions, "service_curve_pooled", "service_curve"),
        compare(prep, predictions, "hazard_gbm_pooled", "hazard_gbm_flag"),
        compare(prep, predictions, "hazard_gbm_pooled_1y", "hazard_gbm_flag"),
    ])
    # Where does pooling help? Split test cases by how much new-system history their service had at the time.
    history_days = prep.features["svc_history_days"].to_numpy()
    rows = []
    a = predictions[predictions["model"] == "hazard_gbm_pooled"].set_index("row")
    b = predictions[predictions["model"] == "hazard_gbm_flag"].set_index("row")
    labels = prep.labels
    for label, lo, hi in (("under 30 days of new-system history", 0, 30), ("30 to 90 days", 30, 90), ("over 90 days", 90, 1e9)):
        idx = a.index[(np.nan_to_num(history_days[a.index], nan=0.0) >= lo) & (np.nan_to_num(history_days[a.index], nan=0.0) < hi)]
        la = per_case_brier(a.loc[idx].reset_index(drop=True), labels.iloc[idx].reset_index(drop=True), (1, 3, 7))
        lb = per_case_brier(b.loc[idx].reset_index(drop=True), labels.iloc[idx].reset_index(drop=True), (1, 3, 7))
        known = ~np.isnan(la) & ~np.isnan(lb)
        if known.sum() < 100:
            continue
        blocks = week_blocks(prep.cases["opened_at"].iloc[idx].reset_index(drop=True))[known]
        boot = paired_block_bootstrap(la[known], lb[known], blocks)
        rows.append({"segment": label, "cases": int(known.sum()), "new_only_brier": float(lb[known].mean()), "pooled_brier": float(la[known].mean()),
                     "difference": boot["difference"], "ci_low": boot["ci_low"], "ci_high": boot["ci_high"]})
    by_history = pd.DataFrame(rows)

    primary.to_csv(rep_dir / "primary_metric.csv", index=False)
    comparisons.to_csv(rep_dir / "paired_comparisons.csv", index=False)
    by_history.to_csv(rep_dir / "pooling_by_service_history.csv", index=False)
    score(prep, predictions)["by_horizon"].to_csv(rep_dir / "scores_by_horizon.csv", index=False)
    print("\nPRIMARY METRIC"); print(primary.round(5).to_string(index=False))
    print("\nPOOLED VERSUS NEW-SYSTEM ONLY (negative = pooling helps)")
    print(comparisons[["model", "reference", "difference", "ci_low", "ci_high", "relative_change_pct", "n_cases", "n_blocks"]].round(5).to_string(index=False))
    print("\nBY NEW-SYSTEM HISTORY OF THE SERVICE"); print(by_history.round(5).to_string(index=False))

    data = {"snapshot_id": manifest["snapshot_id"], "snapshot_content_hash": manifest["content_hash"], "build_id": build["build_id"],
            "development_end": str(FINAL_HOLDOUT_START), "usable_legacy_cases": int(len(history.cases)), "legacy_left_out": history.excluded}
    for row in primary.itertuples(index=False):
        entry = {"experiment": TAG, "model": row.model, "data": data, "folds": [f.name for f in folds], "seed": 42,
                 "primary_metric": "mean Brier over 1, 3, 7 days", "primary_brier": row.primary_brier, "cases_scored": row.cases}
        vs = comparisons[comparisons["model"] == row.model]
        if len(vs):
            entry["vs_new_system_only"] = {k: float(vs.iloc[0][k]) for k in ("difference", "ci_low", "ci_high", "relative_change_pct")}
        record(entry)
    print(f"\ntotal {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
