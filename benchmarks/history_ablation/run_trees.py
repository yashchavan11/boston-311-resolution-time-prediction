"""Fit the release model's trees on each history window, fold by fold.

One model design throughout: the time-to-event trees of the release
configuration (b311.models.HazardGBM, 400 rounds, the same settings), on
new-system cases plus legacy cases, with the input that says which system
a row came from. Only the legacy rows change.

Windows
-------
new_only                  no legacy rows at all
from_2023_release         the release configuration exactly: legacy cases opened since January 2023, the state of the
                          legacy system counted from September 2022 only (what b311.pooled.prepare_legacy does by default)
from_2023                 the same 568,271 cases, with the legacy state counted over the whole history. This is the
                          study's reference: from here on a legacy case has the same inputs in every window, and the
                          only thing that changes is which rows are trained on
from_2020                 legacy cases opened since January 2020
from_2015                 since January 2015
all_years                 every year the files hold (July 2011 on), existing safeguards only
all_reliable              every year, minus request-type years that fail a recording check (study.recording_checks)
all_reliable_decay_2y     the same rows, each weighted by its age at the training date: the weight halves every two years
all_reliable_decay_1y     sensitivity: halves every year
all_reliable_decay_4y     sensitivity: halves every four years
older_as_priors           rows as in from_2023. The years before 2023 are not trained on. They supply ten extra inputs:
                          each service's long-run closing shares, how much evidence is behind them, and how each calendar
                          month differs from the service's own year (study.older_block_tables)
older_as_priors_new_rows  the same ten inputs, with no legacy training rows at all

Added after the comparison above had been scored (exploratory, outside the decision rule)
all_reliable_age_input    the rows of all_reliable, plus one input: the age of each training case at the training
                          date, in years. A request being forecast has age zero. Plain pooling treats a 2012 case and
                          a 2026 case of the same service as the same evidence, and weighting only turns the old one
                          down. With its age as an input the model can decide for itself what an old case still has
                          to say: where old and new cases behave alike it shares them, where they differ it can split

Every forecast is for a new-system request in the test window of one of the
eight development folds, made by a model fitted on what was known at that
fold's training date. Results are written per window, seed and fold under
outputs/history_ablation/trees/, so a run can be stopped and continued.

Run:  python benchmarks/history_ablation/run_trees.py --variant from_2015 [--seeds 42 43 44] [--folds 2026-08-03] [--threads 16]
"""
import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.experiments import fold_data, git_revision, make_folds
from b311.target import horizon_columns, median_days
from benchmarks.history_ablation.study import (
    EARLIEST, FIRST_TRAINING_CUTOFF, OUTPUTS, RELEASE_START, Inputs, age_weights, build_lock, fit_trees, legacy_rows, load_study_data, machine_load,
    older_block_tables, prior_features, process_memory_gb, request_frame, to_inputs,
)


def with_age(inputs: Inputs, opened: pd.Series, cutoff: pd.Timestamp) -> Inputs:
    """The same inputs with one more column: years between a case's opening and the training date (zero for anything opened later)."""
    age = np.clip((cutoff - opened).dt.total_seconds().to_numpy() / (365.25 * 86400.0), 0.0, None)
    return Inputs(inputs.categorical, inputs.numeric, inputs.numeric_columns, age.reshape(-1, 1), ["case_age_years"])


@dataclass(frozen=True)
class Variant:
    name: str
    start: Optional[str]                     # earliest opening date of the legacy training rows; None: no legacy rows
    state: str = "full"                      # "full": legacy state counted over the whole history; "release": as the release configuration counts it
    reliable_only: bool = False
    half_life_days: Optional[float] = None
    priors: bool = False
    age_input: bool = False


VARIANTS = {v.name: v for v in (
    Variant("new_only", None),
    Variant("from_2023_release", "2023-01-01", state="release"),
    Variant("from_2023", "2023-01-01"),
    Variant("from_2020", "2020-01-01"),
    Variant("from_2015", "2015-01-01"),
    Variant("all_years", str(EARLIEST.date())),
    Variant("all_reliable", str(EARLIEST.date()), reliable_only=True),
    Variant("all_reliable_decay_2y", str(EARLIEST.date()), reliable_only=True, half_life_days=730.0),
    Variant("all_reliable_decay_1y", str(EARLIEST.date()), reliable_only=True, half_life_days=365.0),
    Variant("all_reliable_decay_4y", str(EARLIEST.date()), reliable_only=True, half_life_days=1460.0),
    Variant("older_as_priors", "2023-01-01", priors=True),
    Variant("older_as_priors_new_rows", None, priors=True),
    Variant("all_reliable_age_input", str(EARLIEST.date()), reliable_only=True, age_input=True),
)}


def older_tables(full):
    """Priors and seasonal patterns from the reliable cases opened before 2023, as known at the first training date."""
    positions, outcomes = legacy_rows(full, FIRST_TRAINING_CUTOFF, EARLIEST, reliable_only=True, end=RELEASE_START)
    services = full.history.features["service"].astype("object").to_numpy()[positions]
    opened = full.history.cases["opened_at"].iloc[positions].reset_index(drop=True)
    return older_block_tables(services, opened, outcomes), len(positions)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", nargs="+", required=True, choices=sorted(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--folds", nargs="*", default=None)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--tag", default="trees", help="output folder under outputs/history_ablation/ (a trial run uses its own)")
    args = parser.parse_args(argv)
    data = load_study_data()
    prep, full = data.prep, data.full
    folds = [f for f in make_folds() if args.folds is None or f.name in args.folds]
    opened_new = prep.cases["opened_at"]
    opened_legacy = full.history.cases["opened_at"]
    code = git_revision()

    tables = None
    for name in args.variant:
        variant = VARIANTS[name]
        extra_new = extra_legacy = None
        if variant.priors:
            if tables is None:
                tables, older_cases = older_tables(full)
                print(f"  priors from {older_cases:,} reliable legacy cases opened before 2023", flush=True)
            extra_new = prior_features(prep.features["service"].astype("object").to_numpy(), opened_new, *tables)
            extra_legacy = prior_features(full.history.features["service"].astype("object").to_numpy(), opened_legacy, *tables)
        new_inputs = to_inputs(prep.features, extra=extra_new)
        legacy_inputs = None
        if variant.start is not None:
            legacy_inputs = to_inputs(full.release_features) if variant.state == "release" else to_inputs(full.history.features, extra=extra_legacy)
        for seed in args.seeds:
            folder = OUTPUTS / args.tag / name / f"seed{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            for fold in folds:
                target = folder / f"{fold.name}.parquet"
                if target.exists():
                    continue
                _, train_y, test_index = fold_data(prep, fold)
                new_rows = np.flatnonzero((opened_new < fold.train_cutoff).to_numpy())
                positions = outcomes = new_w = legacy_w = None
                if variant.start is not None:
                    positions, outcomes = legacy_rows(full, fold.train_cutoff, pd.Timestamp(variant.start), variant.reliable_only)
                    if variant.half_life_days:
                        new_w = age_weights(opened_new.iloc[new_rows], fold.train_cutoff, variant.half_life_days)
                        legacy_w = age_weights(opened_legacy.iloc[positions], fold.train_cutoff, variant.half_life_days)
                    rows_in_inputs = positions
                    if variant.state == "release":
                        rows_in_inputs = np.searchsorted(full.release_rows, positions)
                        if not (full.release_rows[rows_in_inputs] == positions).all():
                            raise AssertionError("a release-window case is missing from the release inputs")
                fold_new, fold_legacy = new_inputs, legacy_inputs
                if variant.age_input:
                    fold_new, fold_legacy = with_age(new_inputs, opened_new, fold.train_cutoff), with_age(legacy_inputs, opened_legacy, fold.train_cutoff)
                before = machine_load()
                model, info = fit_trees(fold_new, new_rows, train_y, fold_legacy, None if positions is None else rows_in_inputs, outcomes,
                                        new_weights=new_w, legacy_weights=legacy_w, seed=seed, num_threads=args.threads, lock=build_lock())
                with_flag = variant.start is not None
                requests = request_frame(fold_new, test_index, with_flag)
                started = time.time()
                cif = model.predict_cif(requests)
                predict_seconds = time.time() - started
                out = pd.DataFrame({"model": name, "seed": seed, "fold": fold.name, "row": test_index})
                out = pd.concat([out, horizon_columns(cif)], axis=1)
                out["median_days"] = median_days(cif); out["cif"] = list(cif.astype("float32"))
                tmp = target.with_suffix(".parquet.tmp")
                out.to_parquet(tmp, index=False); tmp.replace(target)
                memory = process_memory_gb()
                cost = {"variant": name, "seed": seed, "fold": fold.name, "tag": args.tag, **info,
                        "new_system_cases": int(len(new_rows)), "legacy_cases": 0 if positions is None else int(len(positions)),
                        "effective_legacy_cases": 0.0 if positions is None else float(len(positions) if legacy_w is None else legacy_w.sum()),
                        "requests_forecast": int(len(test_index)), "predict_seconds": predict_seconds,
                        "predict_ms_per_1000_requests": 1e6 * predict_seconds / max(len(test_index), 1),
                        "model_megabytes": len(model.booster.model_to_string()) / 1e6, "process_peak_memory_gb": memory["peak_gb"],
                        "free_memory_gb_before": before["free_memory_gb"], "cpu_busy_pct_before": before["cpu_busy_pct"],
                        "finished_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), "code": code}
                with open(OUTPUTS / f"costs_{args.tag}.jsonl", "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(cost, default=str) + "\n")
                print(f"  {fold.name}  {name:26s} seed {seed}  new {len(new_rows):>7,}  legacy {cost['legacy_cases']:>9,}  rows {info['training_rows']:>10,}  "
                      f"build {info['build_seconds']:5.1f}s  train {info['train_seconds']:6.1f}s  peak {memory['peak_gb']:4.1f} GB  "
                      f"busy before {before['cpu_busy_pct']:3.0f}%", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
