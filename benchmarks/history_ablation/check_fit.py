"""Is the study's way of fitting the trees the same model as the release code?

The study fits the release model's trees on up to 2.1 million legacy cases.
``b311.models.HazardGBM`` would need about 20 GB for that, so the study
builds the training table itself (study.fit_trees). This script checks on a
real development fold that the shortcut changes nothing, one step at a time:

1. the release code, re-run today, against the forecasts stored when the
   release model was selected (is the release model reproducible at all?);
2. the study's table with the release settings, against the release code
   (same rows, same order, same codes, same numbers?);
3. the two settings the study adds (deterministic, row-wise histograms),
   on two thread counts, against the release code;
4. what would have happened with 4-byte numbers, which need half the
   memory. This is the step that fails, and the reason the study keeps
   8-byte numbers.

Writes reports/history_ablation/fit_equivalence.csv. Memory is not reported
here, because every step runs in one process and a later step would show
the peak of an earlier one. costs.py measures it, one fit per process.

Run:  python benchmarks/history_ablation/check_fit.py [--fold 2026-08-03]
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.evaluate import per_case_brier
from b311.experiments import fold_data, make_folds
from b311.models import HazardGBM
from b311.pooled import LEGACY_FLAG, LegacyHistory, legacy_training_rows
from b311.target import horizon_columns
from benchmarks.history_ablation.study import (
    RELEASE_START, REPORTS, data_root, fit_trees, legacy_rows, load_study_data, machine_load, request_frame, to_inputs,
)

HORIZON_COLUMNS = [f"closed_within_{h}d" for h in (1, 3, 7, 14, 30)]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", default="2026-08-03")
    parser.add_argument("--threads", nargs=2, type=int, default=[8, 16], help="two thread counts for the determinism check")
    args = parser.parse_args(argv)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    data = load_study_data()
    prep, full = data.prep, data.full
    fold = {f.name: f for f in make_folds()}[args.fold]
    train_x, train_y, test_index = fold_data(prep, fold)
    labels = prep.labels.iloc[test_index].reset_index(drop=True)
    print(f"fold {fold.name}: {len(train_x):,} new-system training cases, {len(test_index):,} requests to forecast; machine {machine_load()}", flush=True)

    def brier(cif):
        loss = per_case_brier(horizon_columns(cif), labels, (1, 3, 7))
        return float(np.nanmean(loss))

    rows = []

    def record(step, cif, reference, seconds, note=""):
        gap = float(np.max(np.abs(cif - reference))) if reference is not None else float("nan")
        moved = float(np.mean(np.abs(cif[:, 12] - reference[:, 12]) > 0.01)) if reference is not None else float("nan")   # interval 12 ends at 7 days
        rows.append({"step": step, "primary_brier_on_this_fold": brier(cif), "largest_gap_to_reference": gap,
                     "share_of_7_day_forecasts_moving_over_1_point": moved, "seconds": seconds, "note": note})
        print(f"  {step:62s} brier {rows[-1]['primary_brier_on_this_fold']:.5f}  largest gap {gap:.2e}  {seconds:6.1f}s", flush=True)

    # 1. The release code, exactly as benchmarks/new_system/run_strategies.py calls it.
    release = LegacyHistory(full.history.cases.iloc[full.release_rows].reset_index(drop=True), full.release_features,
                            full.history.trusted_until.iloc[full.release_rows].reset_index(drop=True), {})
    lx, ly = legacy_training_rows(release, fold.train_cutoff)
    columns = list(train_x.columns)
    both_x = pd.concat([train_x.assign(**{LEGACY_FLAG: 0.0}), lx[columns + [LEGACY_FLAG]]], ignore_index=True)
    both_y = pd.concat([train_y, ly], ignore_index=True)
    test_x = prep.features.iloc[test_index].reset_index(drop=True).assign(**{LEGACY_FLAG: 0.0})
    started = time.time()
    release_model = HazardGBM(n_rounds=400, seed=42).fit(both_x, both_y)
    cif_release = release_model.predict_cif(test_x)
    stored_path = data_root().parent / "outputs" / "experiments" / "e4_strategies" / "predictions_trees.parquet"
    stored = None
    if stored_path.exists():
        table = pd.read_parquet(stored_path)
        table = table[(table["model"] == "gbm_joint_flag") & (table["fold"] == fold.name)].set_index("row").loc[test_index]
        stored = np.vstack(table["cif"].to_numpy()).astype("float64")
    record("release code, re-run", cif_release, stored, time.time() - started,
           "reference: forecasts stored when the release model was selected (4-byte)" if stored is not None else "no stored forecasts found")
    del both_x

    # 2 to 4. The study's table.
    positions, outcomes = legacy_rows(full, fold.train_cutoff, RELEASE_START)
    local = np.searchsorted(full.release_rows, positions)
    assert (full.release_rows[local] == positions).all() and np.allclose(outcomes["time_days"], ly["time_days"]) and (outcomes["state"] == ly["state"]).all()
    new_rows = np.flatnonzero((prep.cases["opened_at"] < fold.train_cutoff).to_numpy())
    reference_note = "reference: the release code, re-run"
    for dtype, settings, threads, label in (
        (np.float64, {}, 0, "study table, release settings"),
        (np.float64, None, args.threads[0], f"study table, study settings, {args.threads[0]} threads"),
        (np.float64, None, args.threads[1], f"study table, study settings, {args.threads[1]} threads"),
        (np.float32, None, args.threads[1], f"study table in 4-byte numbers, study settings, {args.threads[1]} threads (not used)"),
    ):
        new_inputs = to_inputs(prep.features, dtype); legacy_inputs = to_inputs(full.release_features, dtype)
        started = time.time()
        model, info = fit_trees(new_inputs, new_rows, train_y, legacy_inputs, local, outcomes, seed=42, num_threads=threads, dtype=dtype, settings=settings)
        cif = model.predict_cif(request_frame(new_inputs, test_index, True))
        record(label, cif, cif_release, time.time() - started, f"{reference_note}; table {info['table_gb']:.1f} GB, {info['training_rows']:,} rows")
    out = pd.DataFrame(rows)
    out.insert(0, "fold", fold.name)
    REPORTS.mkdir(parents=True, exist_ok=True)
    out.to_csv(REPORTS / "fit_equivalence.csv", index=False)
    print(out.round(6).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
