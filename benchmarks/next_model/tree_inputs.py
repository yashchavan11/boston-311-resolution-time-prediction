"""Do the released model's trees need the state of the system?

The trained half of the released model reads 51 inputs. Thirty-nine of
them describe the published state of the 311 system: open cases, recent
arrivals and closures, recent closing shares, by service, by neighborhood
and overall. Round 1 of the product experiments found that these inputs
add nothing measurable to trees trained on new-system cases, and
slow_services.py finds that those trees are better without them on slow
services at 14 and 30 days.

The released trees are a different model: they are trained on both
systems. So the question is asked of them directly. They are refitted
without the state inputs, with the release settings otherwise (same rows,
same 400 rounds, same seed), and scored on the same development requests.

Why it matters beyond accuracy: without the state inputs, the service
would need no state table at all. The counting half does not read one.

Variants
--------
trees_without_state        issue type, neighborhood and the clock (and which system a row came from)
trees_with_age_only        the same, plus two numbers that say how much history the service has (days since its first case,
                           cases old enough for a 7-day answer). They come from opening times alone.
blend_<variant>            the average of a variant and the stored time-slot curve, to compare with the released model

Tables in reports/next_model/tree_inputs/
-----------------------------------------
scores.csv        the product's primary metric by population: each variant against the stored trees, each blend against the released model
by_horizon.csv    the same at each horizon from 1 to 90 days
calibration.csv   calibration gap and slope of each variant at 1, 7 and 30 days

Forecasts go to outputs/next_model/tree_inputs/ (outside Git).

Run:  python benchmarks/next_model/tree_inputs.py [--threads 12]
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.config import FINAL_HOLDOUT_START
from b311.evaluate import calibration_slope_intercept, ece
from b311.experiments import fold_data, make_folds
from b311.features import CALENDAR_FEATURES
from b311.models import HazardGBM
from b311.pooled import LEGACY_FLAG, legacy_training_rows, prepare_legacy
from b311.target import BIN_EDGES_DAYS, CLOSED
from benchmarks.next_model.common import (
    OUTPUTS, REFERENCE, RELEASED, REPORTS, SLOT_CURVE, TREES, assert_development_only, load_development, load_new_system, paired, record_run, request_status,
    stored_forecasts, write,
)

FOLDER = REPORTS / "tree_inputs"
CLOCK = [c for c in CALENDAR_FEATURES if c != "state_age_hours"]          # the age of the published state is a state input, not a clock input
VARIANTS = {
    "trees_without_state": ["service", "neighborhood"] + CLOCK,
    "trees_with_age_only": ["service", "neighborhood"] + CLOCK + ["svc_history_days", "svc_n_7d"],
}
PRIMARY = (1, 3, 7)
HORIZONS = (1, 3, 7, 14, 30, 60, 90)
EDGE = {h: list(BIN_EDGES_DAYS).index(float(h)) for h in HORIZONS}
SLOW = ["Illegal Graffiti", "Planting Request", "Pruning Request", "Sidewalk Repair", "Street Light Other", "Street Light Outage", "Utility Contractor Complaints"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=400, help="400 is the release setting; fewer is for a trial run only")
    args = parser.parse_args(argv)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
    started = time.time()
    trial = args.rounds != 400
    out_dir = OUTPUTS / ("tree_inputs_trial" if trial else "tree_inputs"); out_dir.mkdir(parents=True, exist_ok=True)
    dev = load_development(log=lambda m: print(m, flush=True))
    prep = load_new_system(dev, log=lambda m: None)
    status_all = request_status(prep)
    folds = make_folds()

    history = None
    curves = {}
    for name, columns in VARIANTS.items():
        path = out_dir / f"{name}.parquet"
        if path.exists():
            curves[name] = pd.read_parquet(path)
            continue
        if history is None:
            history = prepare_legacy(dev, prep.cases, FINAL_HOLDOUT_START)
            assert_development_only(history.cases, "the legacy table")
        pieces = []
        for fold in folds:
            fit_started = time.time()
            train_x, train_y, test_index = fold_data(prep, fold)
            legacy_x, legacy_y = legacy_training_rows(history, fold.train_cutoff)
            both_x = pd.concat([train_x[columns].assign(**{LEGACY_FLAG: 0.0}), legacy_x[columns + [LEGACY_FLAG]]], ignore_index=True)
            both_y = pd.concat([train_y, legacy_y], ignore_index=True)
            model = HazardGBM(n_rounds=args.rounds, seed=42, params={"num_threads": args.threads}).fit(both_x, both_y)
            test_x = prep.features.iloc[test_index][columns].reset_index(drop=True).assign(**{LEGACY_FLAG: 0.0})
            cif = model.predict_cif(test_x)
            pieces.append(pd.DataFrame({"row": test_index, "fold": fold.name, "cif": list(cif.astype("float32"))}))
            print(f"  {fold.name}  {name:24s} {len(columns) + 1} inputs  train {len(both_x):>7,}  {time.time() - fit_started:5.1f}s", flush=True)
        curves[name] = pd.concat(pieces, ignore_index=True)
        curves[name].to_parquet(path, index=False)
    del dev

    stored = stored_forecasts("e4_strategies", [REFERENCE, SLOT_CURVE, TREES, RELEASED], with_curves=True)
    rows = stored[REFERENCE].index.to_numpy()
    forecasts = {"reference": np.vstack(stored[REFERENCE]["cif"].to_numpy()).astype("float64"), "stored_trees": np.vstack(stored[TREES]["cif"].to_numpy()).astype("float64"),
                 "released": np.vstack(stored[RELEASED]["cif"].to_numpy()).astype("float64")}
    slot = np.vstack(stored[SLOT_CURVE]["cif"].to_numpy()).astype("float64")
    for name, table in curves.items():
        forecasts[name] = np.vstack(table.set_index("row").loc[rows, "cif"].to_numpy()).astype("float64")
        forecasts[f"blend_{name[6:]}"] = (forecasts[name] + slot) / 2.0
    against = {"trees_without_state": "stored_trees", "trees_with_age_only": "stored_trees", "blend_without_state": "released", "blend_with_age_only": "released"}

    opened = prep.cases["opened_at"].iloc[rows].reset_index(drop=True)
    assert opened.max() < FINAL_HOLDOUT_START
    outcomes = prep.outcomes.iloc[rows].reset_index(drop=True)
    time_days = outcomes["time_days"].to_numpy(); closed = outcomes["state"].to_numpy() == CLOSED; follow = outcomes["follow_up_days"].to_numpy()
    y = {h: np.where(follow >= h, (closed & (time_days <= h)).astype("float64"), np.nan) for h in HORIZONS}
    status = status_all[rows]
    age = np.nan_to_num(prep.features["svc_history_days"].to_numpy()[rows], nan=0.0)
    service = prep.cases["service_raw"].astype("object").fillna("unknown").to_numpy()[rows]
    cohort7 = ~np.isnan(y[1]) & ~np.isnan(y[3]) & ~np.isnan(y[7])
    populations = {"all requests": np.ones(len(rows), dtype=bool), "answered requests": status == "supported", "requests not answered": status != "supported",
                   "service under 30 days old": age < 30, "service over 90 days old": age >= 90, "slow services": np.isin(service, SLOW)}
    gap = {(name, h): (cif[:, EDGE[h]] - y[h]) ** 2 for name, cif in forecasts.items() for h in HORIZONS}
    primary = {name: (gap[(name, 1)] + gap[(name, 3)] + gap[(name, 7)]) / 3.0 for name in forecasts}

    out = []
    for population, mask in populations.items():
        use = cohort7 & mask
        for name in forecasts:
            row = {"population": population, "model": name, "cases": int(use.sum()), "primary_brier": float(primary[name][use].mean())}
            if name in against:
                d = paired(primary[name][use], primary[against[name]][use], opened[use])
                row.update(compared_with=against[name], difference=d["difference"], ci_low=d["ci_low"], ci_high=d["ci_high"],
                           difference_pct=100.0 * d["difference"] / float(primary[against[name]][use].mean()))
            out.append(row)
    scores = pd.DataFrame(out)
    out = []
    for population, mask in populations.items():
        for h in HORIZONS:
            use = mask & ~np.isnan(y[h]) & (cohort7 if h in PRIMARY else True)
            if use.sum() < 300:
                continue
            for name in forecasts:
                row = {"population": population, "horizon_days": h, "model": name, "cases": int(use.sum()), "share_closed": float(y[h][use].mean()),
                       "brier": float(gap[(name, h)][use].mean()), "forecast_minus_closed": float(forecasts[name][use, EDGE[h]].mean() - y[h][use].mean())}
                if name in against:
                    d = paired(gap[(name, h)][use], gap[(against[name], h)][use], opened[use])
                    row.update(compared_with=against[name], difference=d["difference"], ci_low=d["ci_low"], ci_high=d["ci_high"],
                               difference_pct=100.0 * d["difference"] / float(gap[(against[name], h)][use].mean()))
                out.append(row)
    by_horizon = pd.DataFrame(out)
    out = []
    for name in forecasts:
        for h in (1, 7, 30):
            use = ~np.isnan(y[h]) & (cohort7 if h in PRIMARY else True)
            p = forecasts[name][use, EDGE[h]]
            out.append({"model": name, "horizon_days": h, "cases": int(use.sum()), "calibration_gap": ece(p, y[h][use]), "calibration_slope": calibration_slope_intercept(p, y[h][use])["slope"]})
    calibration = pd.DataFrame(out)

    print("\nPRIMARY METRIC: change against the model named in the last column (percent; negative = better)")
    shown = scores[scores["model"].isin(against)]
    print(shown.pivot_table(index="model", columns="population", values="difference_pct", sort=False).round(2).to_string())
    print(shown[shown["population"].isin(["all requests", "answered requests"])][["population", "model", "compared_with", "cases", "primary_brier", "difference", "ci_low", "ci_high"]].round(5).to_string(index=False))
    print("\nBY HORIZON: change in Brier score (percent; negative = better)")
    print(by_horizon[by_horizon["model"].isin(against)].pivot_table(index=["population", "model"], columns="horizon_days", values="difference_pct", sort=False).round(2).to_string())
    print("\nCALIBRATION"); print(calibration.pivot_table(index="model", columns="horizon_days", values=["calibration_gap", "calibration_slope"], sort=False).round(3).to_string())
    if not trial:
        write(scores, FOLDER, "scores"); write(by_horizon, FOLDER, "by_horizon"); write(calibration, FOLDER, "calibration")
        pick = lambda name, population: round(float(scores[(scores["model"] == name) & (scores["population"] == population)]["difference_pct"].iloc[0]), 3)
        record_run("tree_inputs", prep.snapshot, {"model": "HazardGBM on new-system and mapped legacy rows, 400 rounds, seed 42", "threads": args.threads,
                                                  "variants": {name: len(columns) + 1 for name, columns in VARIANTS.items()}, "stored_trees_inputs": 52},
                   {"change_pct": {name: {population: pick(name, population) for population in populations} for name in against},
                    "interval_all_requests": {name: [round(float(scores[(scores["model"] == name) & (scores["population"] == "all requests")][c].iloc[0]), 6) for c in ("ci_low", "ci_high")]
                                              for name in against}},
                   time.time() - started)
    print(f"\n{'TRIAL RUN, nothing written to reports' if trial else f'tables in {FOLDER}'}; {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
