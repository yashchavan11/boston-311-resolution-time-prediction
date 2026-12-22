"""Evidence for the support rule: how wrong is a forecast when the service has little history?

For every development test case, the counting model refreshed daily
(``service_curve_daily`` in e1_model_families) made a forecast. This script
groups those forecasts by the support their service had on that day and
compares the average forecast with what happened.

Support for a horizon of h days = the service's cases opened in the last 56
days that had already been watched for h days (b311.features.support_table).
It is known when the request arrives and does not depend on any outcome.

Two tables:

support_vs_calibration.csv   by support band and horizon: forecast, observed share, gap
young_services.csv           services with 100+ cases of support but almost none a month old

The thresholds in b311/config.py (100 for a normal answer, 30 as the floor,
30 month-old cases) were read off these tables. They were chosen on
development folds only.

Requires: benchmarks/new_system/run_experiments.py (saved predictions).
Run:  python benchmarks/new_system/support_evidence.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.config import DEVELOPMENT_SNAPSHOT, FINAL_HOLDOUT_START, HORIZON_DAYS, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, SUPPORT_MONTH_OLD_CASES
from b311.dataset import build_cases
from b311.experiments import OUTPUTS, REPORTS, prepare
from b311.features import daily_cutoffs, information_cutoff, support_table

MODEL = "service_curve_daily"
BANDS = [(0, SUPPORT_MIN_CASES, f"under {SUPPORT_MIN_CASES}"), (SUPPORT_MIN_CASES, SUPPORT_FULL_CASES, f"{SUPPORT_MIN_CASES} to {SUPPORT_FULL_CASES - 1}"),
         (SUPPORT_FULL_CASES, 300, f"{SUPPORT_FULL_CASES} to 299"), (300, np.inf, "300 or more")]


def main() -> int:
    pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
    cases, _ = build_cases(snapshot_id=DEVELOPMENT_SNAPSHOT, sources=["new_system"], log=lambda _m: None)
    prep = prepare(cases)
    pred = pd.read_parquet(OUTPUTS / "e1_model_families" / "predictions.parquet")
    pred = pred[pred["model"] == MODEL].drop(columns=["cif"]).reset_index(drop=True)
    rows = pred["row"].to_numpy()
    dev = prep.cases
    service = dev["service_raw"].astype("object").fillna("unknown").iloc[rows].to_numpy()
    opened = dev["opened_at"].iloc[rows].reset_index(drop=True)

    cutoffs = daily_cutoffs(dev["opened_at"].min(), FINAL_HOLDOUT_START)
    support = support_table(dev.assign(service_raw=dev["service_raw"].astype("object").fillna("unknown")), cutoffs)
    cutoff = information_cutoff(opened)
    at_request = support.reindex(pd.MultiIndex.from_arrays([cutoff, service])).fillna(0.0).reset_index(drop=True)
    labels = prep.labels.iloc[rows].reset_index(drop=True)

    out = []
    for h in HORIZON_DAYS:
        h = int(h)
        y = labels[f"closed_within_{h}d"].to_numpy(); p = pred[f"closed_within_{h}d"].to_numpy(); n = at_request[f"n_{h}d"].to_numpy()
        known = ~np.isnan(y)
        for low, high, name in BANDS:
            mask = known & (n >= low) & (n < high)
            if not mask.any():
                continue
            frame = pd.DataFrame({"service": service[mask], "y": y[mask], "p": p[mask]})
            per_service = frame.groupby("service").agg(cases=("y", "size"), observed=("y", "mean"), forecast=("p", "mean"))
            big = per_service[per_service["cases"] >= 50]
            out.append({"horizon_days": h, "support": name, "cases": int(mask.sum()), "services": int(len(per_service)),
                        "mean_forecast": float(p[mask].mean()), "observed_share": float(y[mask].mean()),
                        "gap": float(p[mask].mean() - y[mask].mean()), "brier": float(np.mean((p[mask] - y[mask]) ** 2)),
                        "services_with_50_cases": int(len(big)),
                        "typical_service_gap": float(np.average(np.abs(big["forecast"] - big["observed"]), weights=big["cases"])) if len(big) else np.nan,
                        "largest_service_gap": float(np.abs(big["forecast"] - big["observed"]).max()) if len(big) else np.nan})
    table = pd.DataFrame(out)
    rep = REPORTS / "coverage"; rep.mkdir(parents=True, exist_ok=True)
    table.to_csv(rep / "support_vs_calibration.csv", index=False)
    print("A. Forecast against outcome, by the support the service had when the request arrived")
    print("   gap = mean forecast minus observed share over the whole band; typical service gap = the same per service, averaged by cases")
    print(table.round(3).to_string(index=False))

    # Services that are busy but new: plenty of support for the 7-day question, almost nothing a month old.
    y = labels["closed_within_7d"].to_numpy(); p = pred["closed_within_7d"].to_numpy(); known = ~np.isnan(y)
    busy = known & (at_request["n_7d"].to_numpy() >= SUPPORT_FULL_CASES)
    month_old = at_request["n_30d"].to_numpy() >= SUPPORT_MONTH_OLD_CASES
    young_rows = []
    for label, mask in ((f"support 100+, at least {SUPPORT_MONTH_OLD_CASES} cases a month old", busy & month_old),
                        (f"support 100+, fewer than {SUPPORT_MONTH_OLD_CASES} cases a month old", busy & ~month_old)):
        frame = pd.DataFrame({"service": service[mask], "y": y[mask], "p": p[mask]})
        per_service = frame.groupby("service").agg(cases=("y", "size"), observed=("y", "mean"), forecast=("p", "mean"))
        per_service["gap"] = per_service["forecast"] - per_service["observed"]
        big = per_service[per_service["cases"] >= 50]
        young_rows.append({"group": label, "service": "(all)", "cases": int(mask.sum()), "observed_share": float(y[mask].mean()) if mask.any() else np.nan,
                           "mean_forecast": float(p[mask].mean()) if mask.any() else np.nan, "gap": float(p[mask].mean() - y[mask].mean()) if mask.any() else np.nan,
                           "typical_service_gap": float(np.average(big["gap"].abs(), weights=big["cases"])) if len(big) else np.nan})
        if "fewer" in label:
            for name, row in per_service.sort_values("cases", ascending=False).iterrows():
                if row["cases"] >= 50:
                    young_rows.append({"group": label, "service": name, "cases": int(row["cases"]), "observed_share": float(row["observed"]),
                                       "mean_forecast": float(row["forecast"]), "gap": float(row["gap"])})
    young = pd.DataFrame(young_rows)
    young.to_csv(rep / "young_services.csv", index=False)
    print("\nB. The 7-day question for services with 100 or more cases of support, with and without month-old cases")
    print(young.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
