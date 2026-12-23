"""Duration benchmark, step 1: every contender forecasts the same requests.

The requests are the test windows of the eight rolling development folds:
every new-system case opened from 3 August to 22 November 2026, 63,012 in
all. For each fold a model is fitted on what was known on the fold's
Monday and then forecasts the next 14 days. Each forecast may use only
what the City had published before that request arrived.

All contenders get the same requests, the same training date, the same
inputs (issue type, neighborhood, clock, published state of the system)
and the same pool of training rows (new-system cases, plus mapped legacy
cases with an input that says which system a row came from, as prepared by
b311.pooled). What differs is the method.

The four contenders asked for
-----------------------------
service_curve_daily          The statistical baseline: one closing curve per service, by counting,
                             recounted at every daily publication. The reference of every product experiment.
blend_slot_curve_joint_gbm   The selected survival ensemble: the average of the time-slot closing curve
                             (recounted daily) and boosted survival trees fitted on both systems (fitted
                             once per fold). Run through the release code, unchanged.
original_catboost            The original study's regression, adapted to today's inputs: CatBoost with the
                             published settings, absolute error on log days, cases closed within 90 days only.
regression_capped            The strong regression baseline: LightGBM on the time to closure capped at 7 and
                             at 30 days, learned from every case old enough, with a conformalized range.

Rows that explain the four
--------------------------
curve_daily_time_slot, gbm_joint_flag   the two halves of the ensemble
service_curve_frozen                    the baseline counted once per fold, like the trained models
original_catboost_new_only              the original method on new-system cases only (the design of round 1)
original_lightgbm                       the original method with LightGBM: separates the method from the library
original_lightgbm_matured               ... learning only from cases opened at least 90 days before the training
                                        date, so that "closed within 90 days" is known for all of them
regression_capped_new_only              the strong regression baseline without legacy rows

Forecasts are written per model and fold to outputs/duration_benchmark/<tag>/ (outside Git). score.py turns
them into the tables of reports/duration_benchmark/.

Run:  python benchmarks/duration/run.py            # everything
      python benchmarks/duration/run.py --quick    # one fold, few rounds: checks the plumbing, never a result
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.experiments import git_revision, make_folds, run_refreshed_daily
from b311.models import EmpiricalCurve, HazardGBM, StratifiedCurve
from benchmarks.duration.data import OUTPUTS, fold_inputs, load, machine_load
from benchmarks.duration.models import CappedTimeRegressor, ClosedCaseRegressor

CAPS = (7.0, 30.0)
CURVES_DAILY = {
    "service_curve_daily": lambda: EmpiricalCurve(group_column="service"),
    "curve_daily_time_slot": lambda: StratifiedCurve(split="time_slot"),
}
BLEND = ("blend_slot_curve_joint_gbm", "curve_daily_time_slot", "gbm_joint_flag")
NUMBER_MODELS = {  # name: (settings, learns from legacy rows too)
    "original_catboost": (dict(library="catboost"), True),
    "original_catboost_new_only": (dict(library="catboost"), False),
    "original_lightgbm": (dict(library="lightgbm"), True),
    "original_lightgbm_matured": (dict(library="lightgbm", matured_days=90.0), True),
}
CAPPED_MODELS = {"regression_capped": True, "regression_capped_new_only": False}
ALL_MODELS = list(CURVES_DAILY) + ["service_curve_frozen", "gbm_joint_flag", BLEND[0]] + list(NUMBER_MODELS) + list(CAPPED_MODELS)
QUICK_FOLD = "2026-09-28"       # its requests are old enough for the 30-day cap


def lower_priority() -> None:
    """Run below normal priority, so that other work on the same machine is served first. Does nothing off Windows."""
    if sys.platform == "win32":
        import ctypes
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x00004000)      # BELOW_NORMAL_PRIORITY_CLASS


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tag", default=None, help="output folder under outputs/duration_benchmark (default: full, or quick with --quick)")
    parser.add_argument("--folds", nargs="*", default=None, help="only these folds, by training date")
    parser.add_argument("--only", nargs="*", default=None, help="only these models")
    parser.add_argument("--threads", type=int, default=8, help="processor threads for the regression models (the PC is shared)")
    parser.add_argument("--quick", action="store_true", help="one fold and few rounds: a check of the plumbing, never a result")
    parser.add_argument("--force", action="store_true", help="refit even where a forecast file exists")
    parser.add_argument("--low-priority", action="store_true", help="give way to other work on a shared machine (Windows)")
    args = parser.parse_args(argv)
    if args.low_priority:
        lower_priority()

    tag = args.tag or ("quick" if args.quick else "full")
    if args.quick and tag == "full":
        raise SystemExit("a quick run may not write to the full results")
    folder = OUTPUTS / tag; folder.mkdir(parents=True, exist_ok=True)
    wanted = [m for m in ALL_MODELS if args.only is None or m in args.only]
    unknown = sorted(set(args.only or []) - set(ALL_MODELS))
    if unknown:
        raise SystemExit(f"unknown models: {unknown}")
    rounds = dict(trees=50, catboost=50, lightgbm=50) if args.quick else dict(trees=400, catboost=None, lightgbm=None)

    data = load(log=lambda m: print(m, flush=True))
    prep = data.prep
    folds = make_folds()
    if args.quick and args.folds is None:
        args.folds = [QUICK_FOLD]
    folds = [f for f in folds if args.folds is None or f.name in args.folds]
    print(f"tag {tag}; folds {[f.name for f in folds]}; models {wanted}; machine {machine_load()}", flush=True)
    code = git_revision()
    log_path = folder / "fits.jsonl"

    def piece(model, fold):
        return folder / f"{model}__{fold.name}.parquet"

    def todo(model, fold):
        return model in wanted and (args.force or not piece(model, fold).exists())

    def save(model, fold, frame, seconds, **facts):
        frame.to_parquet(piece(model, fold), index=False)
        entry = {"model": model, "fold": fold.name, "requests": int(len(frame)), "seconds": round(seconds, 1), **facts, "machine": machine_load(),
                 "code": code, "snapshot_id": data.manifest["snapshot_id"], "quick": bool(args.quick), "at_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")}
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, default=str) + "\n")
        print(f"  {fold.name}  {model:30s} {len(frame):>6,} requests  {seconds:6.1f}s  {facts}", flush=True)

    quiet = lambda _message: None
    for fold in folds:
        inputs = None

        # Counting models recounted at every daily publication, through the experiment code as it is.
        for name, factory in CURVES_DAILY.items():
            if todo(name, fold):
                started = time.time()
                out = run_refreshed_daily(prep, [fold], factory, name, log=quiet)
                save(name, fold, out[["row", "cif"]], time.time() - started, refreshed="daily")

        need_fit = [m for m in wanted if m not in CURVES_DAILY and m != BLEND[0] and todo(m, fold)]
        if need_fit:
            inputs = fold_inputs(data, fold)
            if len(inputs.test_index) == 0:
                continue

        if todo("service_curve_frozen", fold):
            started = time.time()
            model = EmpiricalCurve(group_column="service").fit(inputs.new_x, inputs.new_y)
            cif = model.predict_cif(inputs.test_x)
            save("service_curve_frozen", fold, pd.DataFrame({"row": inputs.test_index, "cif": list(cif.astype("float32"))}), time.time() - started,
                 train_rows=int(len(inputs.new_x)))

        if todo("gbm_joint_flag", fold):
            started = time.time()
            # The release recipe: b311.recipes.fit_trees and benchmarks/new_system/run_strategies.py call exactly this.
            model = HazardGBM(n_rounds=rounds["trees"], seed=42).fit(inputs.both_x, inputs.both_y)
            cif = model.predict_cif(inputs.test_x_flagged)
            save("gbm_joint_flag", fold, pd.DataFrame({"row": inputs.test_index, "cif": list(cif.astype("float32"))}), time.time() - started,
                 train_rows=int(len(inputs.both_x)), rounds=rounds["trees"])

        name, part_a, part_b = BLEND
        if name in wanted and piece(part_a, fold).exists() and piece(part_b, fold).exists() and (args.force or not piece(name, fold).exists()):
            a = pd.read_parquet(piece(part_a, fold)).set_index("row").sort_index()
            b = pd.read_parquet(piece(part_b, fold)).set_index("row").sort_index()
            if not a.index.equals(b.index):
                raise RuntimeError("the two halves of the ensemble forecast different requests")
            cif = (np.vstack(a["cif"].to_numpy()).astype("float64") + np.vstack(b["cif"].to_numpy()).astype("float64")) / 2.0
            save(name, fold, pd.DataFrame({"row": a.index.to_numpy(), "cif": list(cif.astype("float32"))}), 0.0, average_of=[part_a, part_b])

        for name, (settings, with_legacy) in NUMBER_MODELS.items():
            if not todo(name, fold):
                continue
            started = time.time()
            x, y, test = (inputs.both_x, inputs.both_y, inputs.test_x_flagged) if with_legacy else (inputs.new_x, inputs.new_y, inputs.test_x)
            model = ClosedCaseRegressor(threads=args.threads, n_rounds=rounds[settings["library"]], **settings).fit(x, y)
            save(name, fold, pd.DataFrame({"row": inputs.test_index, "pred_days": model.predict_days(test)}), time.time() - started,
                 rows_offered=model.rows_offered, train_rows=model.trained_rows)

        for name, with_legacy in CAPPED_MODELS.items():
            if not todo(name, fold):
                continue
            started = time.time()
            x, y, test = (inputs.both_x, inputs.both_y, inputs.test_x_flagged) if with_legacy else (inputs.new_x, inputs.new_y, inputs.test_x)
            out = pd.DataFrame({"row": inputs.test_index})
            facts = {"rows_offered": int(len(x))}
            for cap in CAPS:
                settings = dict(cap_days=cap, threads=args.threads)
                if rounds["lightgbm"]:
                    settings["n_rounds"] = rounds["lightgbm"]
                model = CappedTimeRegressor(**settings).fit(x, y)
                forecast = model.predict(test)
                for column in forecast.columns:
                    out[f"{column.replace('_days', '')}_{int(cap)}"] = forecast[column].to_numpy()
                facts[f"cap{int(cap)}"] = {"train_rows": model.trained_rows, "range_rows": model.range_rows, "calibration_rows": model.calibration_rows,
                                           "coverage_before_adjustment": round(model.coverage_before_adjustment, 4), "adjustment_log": round(model.adjustment_log, 4)}
            save(name, fold, out, time.time() - started, **facts)

    print(f"forecasts in {folder}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
