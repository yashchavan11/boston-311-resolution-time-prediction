"""What is the clock worth at each horizon, and which part of the clock?

Round 1 of the product experiments removed "hour, weekday, holiday and
season" from the survival trees as one group and found it the most valuable
input after the service. That group mixes two different things.

Time of filing    hour, weekday, weekend, holiday, minute of the day, and
                  the age of the published state (which is a function of the
                  hour: the state is always as of 08:30).
Place in the year month and day of the year. With four months of data this
                  is no season. It is a calendar position: it lets the trees
                  tell this month's cases from last spring's, which is a way
                  of trusting recent cases more.

This script refits the round-1 trees (new-system cases only, the same
settings and seed) without each part, on the same eight development folds,
and scores every point of the closing curve from one hour to thirty days.

A second question came out of the first answer. Trees without the time of
filing are about 10% worse at 7 days. A counting curve gains under 1% from
the time slot at 7 days (horizon_gain.py). Both cannot be the worth of
knowing when a request was filed. One reading: trees that cannot see the
clock lean harder on their 39 state inputs, which change every morning and
can be fitted to the luck of single days. So the time of filing is also
removed from trees that have no state inputs. If the cost at 7 days
shrinks there, the 10% was mostly the state inputs doing harm.

Tables in reports/next_model/input_ablation/
--------------------------------------------
cost_by_horizon.csv        what removing each part costs at the reported horizons, with week-block intervals
cost_along_the_curve.csv   the same from one hour to thirty days

Forecasts go to outputs/next_model/input_ablation/ (outside Git).

Run:  python benchmarks/next_model/input_ablation.py [--threads 8]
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
from b311.experiments import fold_data, make_folds
from b311.features import feature_names
from b311.models import ColumnSubset, HazardGBM
from b311.target import BIN_EDGES_DAYS, CLOSED
from benchmarks.next_model.common import OUTPUTS, REPORTS, load_new_system, paired, record_run, request_status, write

FOLDER = REPORTS / "input_ablation"
TIME_OF_FILING = ["hour", "day_of_week", "is_weekend", "is_holiday", "minute_of_day_sin", "minute_of_day_cos", "state_age_hours"]
PLACE_IN_YEAR = ["month", "day_of_year_sin", "day_of_year_cos"]
ALL = feature_names()
WHAT_AND_WHEN = ["service", "neighborhood"] + [c for c in TIME_OF_FILING if c != "state_age_hours"] + PLACE_IN_YEAR      # no state inputs
VARIANTS = {
    "every input": ALL,
    "without the time of filing": [c for c in ALL if c not in TIME_OF_FILING],
    "without the place in the year": [c for c in ALL if c not in PLACE_IN_YEAR],
    "without either": [c for c in ALL if c not in TIME_OF_FILING + PLACE_IN_YEAR],
    "without the state": WHAT_AND_WHEN,
    "without the state or the time of filing": [c for c in WHAT_AND_WHEN if c not in TIME_OF_FILING],
}
# What each variant is compared with, and how the comparison is named in the tables.
COMPARED_WITH = {
    "without the time of filing": ("every input", "the time of filing"),
    "without the place in the year": ("every input", "the place in the year"),
    "without either": ("every input", "either"),
    "without the state": ("every input", "the state"),
    "without the state or the time of filing": ("without the state", "the time of filing, from trees with no state inputs"),
}
HORIZONS = (1, 3, 7, 14, 30)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=400, help="400 is the round-1 setting; fewer is for a trial run only")
    args = parser.parse_args(argv)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
    trial = args.rounds != 400
    started = time.time()
    out_dir = OUTPUTS / ("input_ablation_trial" if trial else "input_ablation"); out_dir.mkdir(parents=True, exist_ok=True)
    prep = load_new_system(log=lambda m: print(m, flush=True))
    status = request_status(prep)
    folds = make_folds()

    curves = {}
    for name, columns in VARIANTS.items():
        path = out_dir / f"{name.replace(' ', '_')}.parquet"
        if path.exists():
            curves[name] = pd.read_parquet(path)
            continue
        pieces = []
        for fold in folds:
            started = time.time()
            train_x, train_y, test_index = fold_data(prep, fold)
            model = ColumnSubset(HazardGBM(n_rounds=args.rounds, seed=42, params={"num_threads": args.threads}), columns).fit(train_x, train_y)
            cif = model.predict_cif(prep.features.iloc[test_index].reset_index(drop=True))
            pieces.append(pd.DataFrame({"row": test_index, "fold": fold.name, "cif": list(cif.astype("float32"))}))
            print(f"  {fold.name}  {name:32s} {len(columns)} inputs  {time.time() - started:5.1f}s", flush=True)
        curves[name] = pd.concat(pieces, ignore_index=True)
        curves[name].to_parquet(path, index=False)

    rows = curves["every input"]["row"].to_numpy()
    opened = prep.cases["opened_at"].iloc[rows].reset_index(drop=True)
    assert opened.max() < FINAL_HOLDOUT_START
    outcomes = prep.outcomes.iloc[rows].reset_index(drop=True)
    time_days = outcomes["time_days"].to_numpy(); closed = outcomes["state"].to_numpy() == CLOSED; follow = outcomes["follow_up_days"].to_numpy()
    cif = {name: np.vstack(table.set_index("row").loc[rows, "cif"].to_numpy()).astype("float64") for name, table in curves.items()}
    populations = {"all requests": np.ones(len(rows), dtype=bool), "answered requests": status[rows] == "supported"}
    edges = list(BIN_EDGES_DAYS)

    def table(points, cohort_of):
        out = []
        for population, mask in populations.items():
            for e in points:
                j = edges.index(float(e))
                use = mask & cohort_of(e)
                done = (closed & (time_days <= e))[use].astype("float64")
                for name, (base, label) in COMPARED_WITH.items():
                    before = (cif[base][use, j] - done) ** 2
                    d = paired((cif[name][use, j] - done) ** 2, before, opened[use])
                    out.append({"population": population, "days": float(e), "hours": float(e) * 24.0, "removed": label, "removed_from": base, "cases": int(use.sum()),
                                "share_closed": float(done.mean()), "brier_before_removing": float(before.mean()), "cost_of_removing": d["difference"],
                                "ci_low": d["ci_low"], "ci_high": d["ci_high"], "cost_pct": 100.0 * d["difference"] / float(before.mean())})
        return pd.DataFrame(out)

    seven = follow >= 7.0
    by_horizon = table(HORIZONS, lambda e: (follow >= e) & (seven if e <= 7 else True))
    along = table([e for e in edges if e <= 30.0], lambda e: follow >= 30.0)
    if not trial:
        write(by_horizon, FOLDER, "cost_by_horizon"); write(along, FOLDER, "cost_along_the_curve")
        cost = by_horizon[by_horizon["population"] == "all requests"].pivot_table(index="removed", columns="days", values="cost_pct")
        record_run("input_ablation", prep.snapshot, {"model": "HazardGBM on new-system cases, 400 rounds, seed 42", "threads": args.threads, "folds": [f.name for f in folds],
                                                     "time_of_filing": TIME_OF_FILING, "place_in_year": PLACE_IN_YEAR},
                   {"cost_of_removing_pct_all_requests": {removed: {f"{int(d)}d": round(float(v), 2) for d, v in cost.loc[removed].items()} for removed in cost.index}},
                   time.time() - started)
    print("\nCOST OF REMOVING A GROUP OF INPUTS, BY HORIZON (percent of the Brier score before removing it; positive = the inputs were worth that much)")
    print(by_horizon.pivot_table(index=["population", "removed"], columns="days", values="cost_pct", sort=False).round(2).to_string())
    print("\nALONG THE CURVE (requests watched for 30 days)")
    print(along.pivot_table(index=["population", "removed"], columns="hours", values="cost_pct", sort=False).round(1).to_string())
    print("\nabsolute cost at the reported horizons, with intervals")
    print(by_horizon[["population", "removed", "days", "cases", "cost_of_removing", "ci_low", "ci_high"]].round(4).to_string(index=False))
    print(f"\n{'TRIAL RUN, nothing written to reports' if trial else f'tables in {FOLDER}'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
