"""Small run before the full experiments: two folds, three estimators. Checks timings and plumbing."""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd

from b311.config import DEVELOPMENT_SNAPSHOT
from b311.dataset import build_cases
from b311.experiments import compare, make_folds, prepare, primary_metric, run_models, score
from b311.models import EmpiricalCurve, HazardGBM

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)

t0 = time.time()
cases, report = build_cases(snapshot_id=DEVELOPMENT_SNAPSHOT, log=lambda _m: None)
prep = prepare(cases)
print(f"development cases {len(prep.cases):,}; features {prep.features.shape[1]}; prepared in {time.time() - t0:.1f}s")
print("label counts known:", prep.labels.notna().sum().to_dict())

folds = [f for f in make_folds() if f.name in ("2026-09-14", "2026-10-12")]
factories = {
    "overall_curve": lambda: EmpiricalCurve(group_column=None),
    "service_curve": lambda: EmpiricalCurve(group_column="service"),
    "hazard_gbm_small": lambda: HazardGBM(n_rounds=100),
}
pred = run_models(prep, folds, factories)
scores = score(prep, pred)
print(scores["by_horizon"].round(4).to_string(index=False))
print(primary_metric(prep, pred).round(5).to_string(index=False))
print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in compare(prep, pred, "hazard_gbm_small", "service_curve").items()})
print(scores["durations"][["model", "kind", "cases", "mae", "median_ae", "bias", "coverage", "promised_coverage", "mean_width_days"]].round(3).to_string(index=False))
print(f"total {time.time() - t0:.1f}s")
