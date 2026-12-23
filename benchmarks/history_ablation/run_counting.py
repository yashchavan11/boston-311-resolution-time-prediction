"""Counting models on each history window: legacy history as a starting point, not as training rows.

The release model averages two parts. Its counting part (closing curves by
service and time of filing, recounted from every publication of the City's
data) uses no legacy history at all. This script measures what legacy
history is worth to a counting model when it is used the one way a
counting model can use it: as the curve a service starts from before it
has cases of its own.

For a history window, the legacy closing curve of each mapped service is
counted from the window's cases as known at the fold's training date,
shifted by the average change seen in services with enough history in both
systems (b311.models.translate_curves), and used as the service's prior.
A service's own new-system cases then outweigh it: with 20 cases of its
own a service is half prior and half data.

Models (all refitted at every daily publication, as in service)
---------------------------------------------------------------
service_curve                  one curve per service: the project's reference model
slot_curve                     service and time slot, no legacy history: the counting part of the release model
slot_curve_prior_from_2023     the same on priors from legacy cases since 2023 (the release window)
slot_curve_prior_from_2020     ... since 2020
slot_curve_prior_from_2015     ... since 2015
slot_curve_prior_all_years     ... every year the files hold
slot_curve_prior_all_reliable  ... every year, minus request-type years that fail a recording check
slot_curve_prior_decay_2y      ... the same cases, weighted by age (the weight halves every two years)
slot_curve_prior_older_only    ... reliable cases opened before 2023 only: what the older years know on their own

Run:  python benchmarks/history_ablation/run_counting.py
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.experiments import make_folds, run_refreshed_daily
from b311.models import EmpiricalCurve, PriorCurve, StratifiedCurve, bin_counts, translate_curves
from benchmarks.history_ablation.study import EARLIEST, OUTPUTS, RELEASE_START, age_weights, legacy_rows, load_study_data, process_memory_gb

PRIORS = {  # name: (start, reliable only, half-life in days, end)
    "slot_curve_prior_from_2023": ("2023-01-01", False, None, None),
    "slot_curve_prior_from_2020": ("2020-01-01", False, None, None),
    "slot_curve_prior_from_2015": ("2015-01-01", False, None, None),
    "slot_curve_prior_all_years": (str(EARLIEST.date()), False, None, None),
    "slot_curve_prior_all_reliable": (str(EARLIEST.date()), True, None, None),
    "slot_curve_prior_decay_2y": (str(EARLIEST.date()), True, 730.0, None),
    "slot_curve_prior_older_only": (str(EARLIEST.date()), True, None, RELEASE_START),
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--folds", nargs="*", default=None)
    parser.add_argument("--tag", default="counting")
    args = parser.parse_args(argv)
    data = load_study_data()
    prep, full = data.prep, data.full
    folds = [f for f in make_folds() if args.folds is None or f.name in args.folds]
    services = full.history.features["service"].astype("object").to_numpy()
    opened = full.history.cases["opened_at"]
    folder = OUTPUTS / args.tag; folder.mkdir(parents=True, exist_ok=True)
    wanted = lambda name: args.only is None or name in args.only

    plain = {"service_curve": lambda: EmpiricalCurve(group_column="service"), "slot_curve": lambda: StratifiedCurve(split="time_slot")}
    for name, factory in plain.items():
        if wanted(name) and not (folder / f"{name}.parquet").exists():
            run_refreshed_daily(prep, folds, factory, name, log=lambda m: print(m, flush=True)).to_parquet(folder / f"{name}.parquet", index=False)

    for name, (start, reliable, half_life, end) in PRIORS.items():
        if not wanted(name) or (folder / f"{name}.parquet").exists():
            continue
        curves, seconds, cases = {}, {}, {}

        def legacy_curve(fold):
            if fold.name not in curves:
                started = time.time()
                positions, outcomes = legacy_rows(full, fold.train_cutoff, pd.Timestamp(start), reliable, end=end)
                weights = age_weights(opened.iloc[positions], fold.train_cutoff, half_life) if half_life else None
                curves[fold.name] = EmpiricalCurve(group_column="service").fit(pd.DataFrame({"service": services[positions]}), outcomes, weights)
                seconds[fold.name] = time.time() - started; cases[fold.name] = len(positions)
            return curves[fold.name]

        def fit(fold, cutoff, x, y):
            legacy = legacy_curve(fold)
            closed, competing, _ = translate_curves(bin_counts(y, x["service"].astype("object").to_numpy()), legacy.hazards_closed, legacy.hazards_competing)
            return StratifiedCurve(split="time_slot", base=PriorCurve(closed, competing)).fit(x, y)

        out = run_refreshed_daily(prep, folds, None, name, fit_at=fit, log=lambda m: print(m, flush=True))
        out["legacy_cases"] = out["fold"].map(cases); out["legacy_curve_seconds"] = out["fold"].map(seconds)
        out.to_parquet(folder / f"{name}.parquet", index=False)
        print(f"  {name}: legacy cases {cases}, seconds to count the legacy curves {dict((k, round(v, 1)) for k, v in seconds.items())}, "
              f"memory {process_memory_gb()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
