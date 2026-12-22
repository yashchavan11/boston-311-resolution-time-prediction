"""Reproduce the published headline result of the 2015-2024 study.

The README and results/improvement_comparison.csv report CatBoost with MAE
loss at 2.669 days mean absolute error on the 2023-2024 test set. This
script retrains that model with the exact settings of
scripts/09_improvement_experiments.py (Experiment 1), on the feature files
the study saved, and writes what it gets next to the published numbers.

Nothing in data/processed/, models/ or results/ is modified. The summary goes
to reports/original_study/ and per-case forecasts to outputs/original_study/.

Run:  python benchmarks/original_study/reproduce_headline.py
"""
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.evaluation import regression_metrics
from src.models import load_feature_data
from src.utils import detect_catboost_device, set_seed

OUT = ROOT / "reports" / "original_study"
PUBLISHED = {"mae_days": 2.669102405541417, "median_ae_days": 0.2041557924481508,
             "rmse_days": 8.665295102263784, "r2_days": 0.3419853881085906}
SEED = 42


def main() -> int:
    import catboost
    from catboost import CatBoostRegressor
    from sklearn.dummy import DummyRegressor

    set_seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    train, val, test, feature_cols = load_feature_data()
    print(f"train {train.shape}  val {val.shape}  test {test.shape}  features {len(feature_cols)}", flush=True)

    X_train = train[feature_cols].fillna(0); y_train = train["resolution_days_log"]
    X_val = val[feature_cols].fillna(0); y_val = val["resolution_days_log"]
    X_test = test[feature_cols].fillna(0); y_test = test["resolution_days_log"]

    mean_model = DummyRegressor(strategy="mean").fit(X_train, y_train)
    mean_metrics = regression_metrics(y_test, mean_model.predict(X_test), log_transformed=True)

    runs = []
    devices = ["CPU"] + (["GPU"] if detect_catboost_device() == "GPU" else [])
    for device in devices:
        params = {
            "iterations": 1000, "depth": 8, "learning_rate": 0.05, "l2_leaf_reg": 3.0,
            "random_seed": SEED, "verbose": 0, "loss_function": "MAE", "eval_metric": "MAE",
            "early_stopping_rounds": 50, "task_type": device,
        }
        started = time.time()
        model = CatBoostRegressor(**params)
        model.fit(X_train, y_train, eval_set=(X_val, y_val))
        pred_log = model.predict(X_test)
        metrics = regression_metrics(y_test, pred_log, log_transformed=True)
        row = {
            "device": device,
            "train_seconds": round(time.time() - started, 1),
            "best_iteration": int(model.get_best_iteration() or 0),
            **{k: float(metrics[k]) for k in ("mae_days", "median_ae_days", "rmse_days", "r2_days")},
        }
        row["gap_vs_published_mae_days"] = row["mae_days"] - PUBLISHED["mae_days"]
        row["improvement_over_mean_pct"] = 100 * (mean_metrics["mae_days"] - row["mae_days"]) / mean_metrics["mae_days"]
        runs.append(row)
        print(json.dumps(row), flush=True)
        if device == devices[-1]:
            pred_days = np.clip(np.expm1(np.clip(pred_log, None, 20)), 0, None)
            true_days = np.expm1(y_test.to_numpy())
            kept = ROOT / "outputs" / "original_study"
            kept.mkdir(parents=True, exist_ok=True)
            np.save(kept / "catboost_mae_test_predictions.npy", np.column_stack([true_days, pred_days]).astype("float32"))

    result = {
        "what": "CatBoost, MAE loss, settings of scripts/09_improvement_experiments.py Experiment 1",
        "inputs": "data/processed/*_features.parquet as saved by the study (built from the March 2026 raw files)",
        "published": PUBLISHED,
        "mean_baseline_mae_days": float(mean_metrics["mae_days"]),
        "test_rows": int(len(test)),
        "runs": runs,
        "environment": {
            "python": platform.python_version(), "catboost": catboost.__version__,
            "pandas": pd.__version__, "numpy": np.__version__, "platform": platform.platform(),
        },
    }
    (OUT / "headline_reproduction.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"written {OUT / 'headline_reproduction.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
