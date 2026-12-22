"""What did each questionable feature group, and the clock error, contribute to 2.669?

Every run uses the study's own model settings (CatBoost, MAE loss,
scripts/09 Experiment 1) and is scored on the same test cases: those
present in both the original build and the clock-corrected build.

Runs
----
published        the 99 features as published (three seeds, to see run-to-run noise)
no_velocity      without the 10 velocity features
no_backlog       without the backlog features
no_workload      without the two lagged volume counts
creation_only    without velocity, backlog and workload
clock_fixed      the same pipeline rebuilt on corrected timestamps (three seeds)
clock_fixed_creation_only

Differences are reported with a 95% interval from a paired bootstrap over
calendar weeks (see b311.stats).

Requires: python benchmarks/original_study/rebuild_from_raw.py   (both variants)
Run:      python benchmarks/original_study/ablations.py
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.stats import error_share_by_bucket, paired_block_bootstrap, week_blocks
from src.utils import detect_catboost_device

BASE = ROOT / "outputs" / "original_study"
REPORT = ROOT / "reports" / "original_study"

VELOCITY = ["velocity_TYPE_7d", "velocity_TYPE_14d", "velocity_TYPE_30d", "velocity_Department_7d",
            "velocity_Department_14d", "velocity_Department_30d", "velocity_x_backlog", "velocity_x_monday",
            "velocity_deviation", "velocity_ratio"]
BACKLOG = ["open_cases_in_district", "open_cases_in_dept", "backlog_ratio", "velocity_x_backlog"]
WORKLOAD = ["requests_prev_day", "requests_prev_week"]
BUCKET_EDGES = [0, 0.042, 0.5, 1, 3, 7, 14, 30, 90]
BUCKET_LABELS = ["<1h", "1h-12h", "12h-1d", "1-3d", "3-7d", "1-2w", "2w-1m", "1-3m"]


def load(build: str):
    folder = BASE / build
    frames = {name: pd.read_parquet(folder / f"{name}_features.parquet") for name in ("train", "val", "test")}
    features = json.loads((folder / "feature_columns_v4.json").read_text())
    return frames, features


def fit_predict(frames, features, seed, device):
    from catboost import CatBoostRegressor
    model = CatBoostRegressor(
        iterations=1000, depth=8, learning_rate=0.05, l2_leaf_reg=3.0, random_seed=seed, verbose=0,
        loss_function="MAE", eval_metric="MAE", early_stopping_rounds=50, task_type=device)
    model.fit(frames["train"][features].fillna(0), frames["train"]["resolution_days_log"],
              eval_set=(frames["val"][features].fillna(0), frames["val"]["resolution_days_log"]))
    pred_log = model.predict(frames["test"][features].fillna(0))
    return np.clip(np.expm1(np.clip(pred_log, None, 20)), 0, None)


def main() -> int:
    REPORT.mkdir(parents=True, exist_ok=True)
    device = detect_catboost_device()
    original, features = load("processed")
    fixed, features_fixed = load("processed_clockfix")
    assert features == features_fixed

    common = np.intersect1d(original["test"]["CASE_ENQUIRY_ID"].to_numpy(), fixed["test"]["CASE_ENQUIRY_ID"].to_numpy())
    orig_test = original["test"].set_index("CASE_ENQUIRY_ID")
    fixed_test = fixed["test"].set_index("CASE_ENQUIRY_ID")
    actual = orig_test.loc[common, "resolution_days"].to_numpy()
    blocks = week_blocks(fixed_test.loc[common, "OPEN_DT"])
    print(f"device {device}; test cases in both builds: {len(common):,} "
          f"(original {len(orig_test):,}, clock-fixed {len(fixed_test):,}); weeks {len(set(blocks))}", flush=True)

    def without(names):
        return [f for f in features if f not in names]

    plan = [
        ("published", original, features, [42, 43, 44]),
        ("no_velocity", original, without(VELOCITY), [42]),
        ("no_backlog", original, without(BACKLOG), [42]),
        ("no_workload", original, without(WORKLOAD), [42]),
        ("creation_only", original, without(VELOCITY + BACKLOG + WORKLOAD), [42]),
        ("clock_fixed", fixed, features, [42, 43, 44]),
        ("clock_fixed_creation_only", fixed, without(VELOCITY + BACKLOG + WORKLOAD), [42]),
    ]
    abs_err = {}
    rows = []
    for name, frames, feats, seeds in plan:
        index = frames["test"]["CASE_ENQUIRY_ID"].to_numpy()
        for seed in seeds:
            started = time.time()
            pred = pd.Series(fit_predict(frames, feats, seed, device), index=index).loc[common].to_numpy()
            err = np.abs(pred - actual)
            abs_err[(name, seed)] = err
            rows.append({"run": name, "seed": seed, "features": len(feats), "mae_days": float(err.mean()),
                         "median_ae_days": float(np.median(err)), "rmse_days": float(np.sqrt(np.mean((pred - actual) ** 2))),
                         "bias_days": float(np.mean(pred - actual)),
                         "within_1d_pct": float((err <= 1).mean() * 100), "within_7d_pct": float((err <= 7).mean() * 100),
                         "train_seconds": round(time.time() - started, 1)})
            print(json.dumps(rows[-1]), flush=True)
            if name == "published" and seed == 42:
                buckets = error_share_by_bucket(actual, err, BUCKET_EDGES, BUCKET_LABELS)
                buckets.to_csv(REPORT / "error_by_bucket_catboost_mae.csv", index=False)

    runs = pd.DataFrame(rows)
    runs.to_csv(REPORT / "ablation_runs.csv", index=False)
    reference = abs_err[("published", 42)]
    comparisons = []
    for (name, seed), err in abs_err.items():
        if (name, seed) == ("published", 42):
            continue
        boot = paired_block_bootstrap(err, reference, blocks, n_resamples=2000, seed=1)
        comparisons.append({"run": name, "seed": seed, "mae_minus_published_days": boot["difference"],
                            "ci_low": boot["ci_low"], "ci_high": boot["ci_high"], "n_cases": boot["n_cases"], "n_week_blocks": boot["n_blocks"]})
    comp = pd.DataFrame(comparisons)
    comp.to_csv(REPORT / "ablation_differences.csv", index=False)
    seed_spread = runs[runs["run"] == "published"]["mae_days"]
    summary = {
        "device": device, "test_cases_scored": int(len(common)),
        "published_mae_three_seeds": [round(float(v), 4) for v in seed_spread],
        "seed_to_seed_range_days": round(float(seed_spread.max() - seed_spread.min()), 4),
        "note": "Negative difference means lower error than the published feature set with seed 42.",
    }
    (REPORT / "ablation_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    pd.set_option("display.width", 200)
    print("\n", runs.groupby("run", sort=False)[["mae_days", "median_ae_days", "rmse_days", "bias_days"]].mean().round(4).to_string())
    print("\n", comp.round(4).to_string(index=False))
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
