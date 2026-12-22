"""Where the release thresholds come from: the same checks, applied to each development fold.

docs/product/evaluation_plan.md sets pass/fail criteria for the final
evaluation. A threshold picked out of the air is either trivially passed
or fails for reasons that have nothing to do with the model. This script
applies every criterion to each of the eight development folds, one fold
at a time (a fold's 14-day test window is about half the size of the
reserved period), so that each threshold can be compared with what the
reference model actually did on data it had not seen.

Only development data is read.

Requires: run_experiments.py and run_strategies.py (saved forecasts).
Run:  python benchmarks/new_system/threshold_evidence.py [--model NAME]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.config import DEVELOPMENT_SNAPSHOT, FINAL_HOLDOUT_START, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, SUPPORT_MONTH_OLD_CASES
from b311.dataset import build_cases
from b311.evaluate import ece, interval_scores, per_case_brier
from b311.experiments import OUTPUTS, REPORTS, prepare
from b311.features import daily_cutoffs, information_cutoff, support_status, support_table

REFERENCE = "service_curve_daily"
SERVICE_MIN_CASES = 200


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=REFERENCE)
    args = parser.parse_args(argv)
    pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40)
    cases, _ = build_cases(snapshot_id=DEVELOPMENT_SNAPSHOT, sources=["new_system"], log=lambda _m: None)
    prep = prepare(cases)
    dev = prep.cases
    service = dev["service_raw"].astype("object").fillna("unknown")
    support = support_table(dev.assign(service_raw=service), daily_cutoffs(dev["opened_at"].min(), FINAL_HOLDOUT_START))
    at_request = support.reindex(pd.MultiIndex.from_arrays([information_cutoff(dev["opened_at"]), service])).fillna(0.0)
    at_request.index = dev.index
    status = support_status(at_request, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, month_old_cases=SUPPORT_MONTH_OLD_CASES).to_numpy()

    strategies = pd.read_parquet(OUTPUTS / "e4_strategies" / "predictions.parquet")
    model = strategies[strategies["model"] == args.model].set_index("row")
    reference = strategies[strategies["model"] == REFERENCE].set_index("row")
    no_skill = pd.read_parquet(OUTPUTS / "e1_model_families" / "predictions.parquet")
    no_skill = no_skill[no_skill["model"] == "overall_curve"].set_index("row")

    rows = []
    for fold, part in model.groupby("fold", sort=True):
        idx = part.index.to_numpy()
        labels = prep.labels.iloc[idx].reset_index(drop=True); outcomes = prep.outcomes.iloc[idx].reset_index(drop=True)
        pred = part.reset_index(drop=True)
        supported = status[idx] == "supported"
        loss = per_case_brier(pred, labels, (1, 3, 7)); known = ~np.isnan(loss)
        answered = supported & known
        base = per_case_brier(no_skill.reindex(idx).reset_index(drop=True), labels, (1, 3, 7))
        ref = per_case_brier(reference.reindex(idx).reset_index(drop=True), labels, (1, 3, 7))
        row = {"fold": fold, "requests": int(len(idx)), "supported_pct": round(100 * float(supported.mean()), 1), "answered_with_known_7d": int(answered.sum()),
               "primary_all": float(loss[known].mean()), "primary_answered": float(loss[answered].mean()),
               "R1_pct_below_no_skill": round(100 * (1 - float(loss[answered].mean()) / float(base[answered].mean())), 1),
               "R2_pct_vs_reference": round(100 * (float(loss[answered].mean()) / float(ref[answered].mean()) - 1), 2)}
        worst_gap, worst_ece = 0.0, 0.0
        for h in (1, 3, 7):
            y = labels[f"closed_within_{h}d"].to_numpy(); p = pred[f"closed_within_{h}d"].to_numpy(); m = supported & ~np.isnan(y)
            gap = float(p[m].mean() - y[m].mean()); row[f"R3_gap_{h}d"] = round(gap, 4)
            worst_gap = max(worst_gap, abs(gap)); worst_ece = max(worst_ece, float(ece(p[m], y[m])))
        row["R3_largest_gap"] = round(worst_gap, 4); row["R3_largest_calibration_gap"] = round(worst_ece, 4)
        y14 = labels["closed_within_14d"].to_numpy(); p14 = pred["closed_within_14d"].to_numpy(); m14 = supported & ~np.isnan(y14)
        row["gap_14d"] = round(float(p14[m14].mean() - y14[m14].mean()), 4) if m14.any() else np.nan
        cif = np.vstack(pred["cif"].to_numpy())
        ranges = interval_scores(cif[supported], outcomes[supported].reset_index(drop=True), 7.0)
        row["R4_range_coverage_minus_promised"] = round(float(ranges["coverage"] - ranges["promised_coverage"]), 4)
        y7 = labels["closed_within_7d"].to_numpy(); p7 = pred["closed_within_7d"].to_numpy(); m7 = supported & ~np.isnan(y7)
        frame = pd.DataFrame({"service": service.iloc[idx].to_numpy()[m7], "y": y7[m7], "p": p7[m7]})
        per = frame.groupby("service").agg(cases=("y", "size"), observed=("y", "mean"), forecast=("p", "mean"))
        big = per[per["cases"] >= SERVICE_MIN_CASES]
        gaps = (big["forecast"] - big["observed"]).abs()
        row["R5_services_checked"] = int(len(big)); row["R5_largest_service_gap"] = round(float(gaps.max()), 4) if len(big) else np.nan
        row["R5_services_over_0.10"] = int((gaps > 0.10).sum())
        row["R5_share_of_answered_in_those_pct"] = round(100 * float(big.loc[gaps > 0.10, "cases"].sum()) / max(int(m7.sum()), 1), 1)
        rows.append(row)
    table = pd.DataFrame(rows)
    out = REPORTS / "e4_strategies" / f"release_criteria_on_development_folds_{args.model}.csv"
    table.to_csv(out, index=False)
    print(f"model: {args.model}")
    print(table.to_string(index=False))
    print("\nworst fold for each criterion:")
    print({"R1 least gain over no-skill (%)": float(table["R1_pct_below_no_skill"].min()), "R3 largest gap": float(table["R3_largest_gap"].max()),
           "R3 largest calibration gap": float(table["R3_largest_calibration_gap"].max()),
           "R4 largest range error": float(table["R4_range_coverage_minus_promised"].abs().max()),
           "R5 largest service gap": float(table["R5_largest_service_gap"].max()), "14-day largest gap": float(table["gap_14d"].abs().max())})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
