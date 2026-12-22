"""Experiment F: revised outcome and censoring treatment, on the City's re-issued files.

Everything here uses the corrected implementation (run E in af_run.py).
Two questions are kept apart.

F1  Who is in the benchmark?  The same model design is trained and scored
    under four population rules (see af_build.py): original, no_noted,
    all_closed, event. Each is scored on its own test population (the
    number moves because the cases change) and on the test cases common to
    all four (the number moves only because the training set changed).

F2  What about the cases no rule keeps?  A request filed today may never
    be closed, may be closed after 90 days, or may be closed as a duplicate.
    The published design drops all of those before training and before
    scoring. Here every case opened in 2023 and 2024 is scored:

    * time to closure capped at 30 and at 90 days ("how many of the next 30
      days is the case still open?"), which is defined for every case;
    * closed within 1, 3, 7, 14 and 30 days, yes or no.

    Closed-only models (trained on cases that closed within 90 days) are
    compared with all-case models trained on every case old enough for the
    answer to be known at the training date.

Closure that counts as the event: recorded as resolved or noted, or with no
reason stated. A closure as duplicate, invalid, transferred, referred or
automated is not the event, and for every horizon such a case counts as
"not closed" (b311.target).

Requires: af_build.py --input december for all four populations, with
--everyone for original and event.
Run:  python benchmarks/original_study/af_population.py
"""
import json
import time

import numpy as np
import pandas as pd

from af_common import (
    AF, MINIMAL, REPORT, SEEDS, TRAIN_END, VAL_END, assemble, catboost_mae, fit_model, load_build, metrics, predict_days, restore_types,
    study_features,
)
from b311.stats import paired_block_bootstrap, week_blocks
from b311.target import EVENT_CLASSES
from corrected import apply_statistics, corrected_columns, month_grid, oof_columns, recompute_derived, study_statistics
from src.utils import detect_catboost_device

POPULATIONS = ("original", "no_noted", "all_closed", "event")
TEST_YEARS = (2023, 2024)
HORIZONS = (1, 3, 7, 14, 30)
CAP_DAYS = 90
BROKEN_RECORDING = ("BTDT", pd.Timestamp("2024-06-01"))    # transportation department: closures stop being recorded (data audit, finding 3)


def everyone_table(build: dict, years=None) -> pd.DataFrame:
    """Inputs of every case under the corrected implementation, with statistics fitted on the build's training set.

    Every case opened in the training years gets its category statistics
    out of fold, whether or not the population rule keeps it. My first
    version gave out-of-fold values to the kept cases and the plain
    training-set value to the others. The two differ in the last digits,
    so a model could read off which cases the rule had kept, which is the
    outcome itself. The all-case classifiers stopped at their first tree
    and forecast 40% where 63% closed. Cases outside the training years
    get the training-set value, as in every other run.
    """
    table = restore_types(pd.read_parquet(AF / build["name"] / "everyone.parquet"))
    if years is not None:
        table = table[table["OPEN_DT"].dt.year.isin(years)].reset_index(drop=True)
    rows = build["rows"]; n_train = build["sizes"][0]
    train_ids = pd.Index(rows["CASE_ENQUIRY_ID"].to_numpy()[:n_train])
    train_years = sorted(rows["OPEN_DT"].iloc[:n_train].dt.year.unique())
    in_training_years = table["OPEN_DT"].dt.year.isin(train_years).to_numpy()
    label_known = table["CASE_ENQUIRY_ID"].isin(train_ids).to_numpy() & (table["CLOSED_DT"] < TRAIN_END).to_numpy()
    for group in ("target_enc", "history"):
        if in_training_years.any():
            columns = oof_columns(table, in_training_years, label_known, group)
        else:                                                    # only later years requested: the training-set value for everyone
            is_train = np.arange(len(rows)) < n_train
            columns = apply_statistics(table, study_statistics(rows[is_train & (rows["CLOSED_DT"] < TRAIN_END).to_numpy()], group))
        for name in columns.columns:
            table[name] = columns[name].to_numpy()
    grid = month_grid(rows["OPEN_DT"].min(), rows["OPEN_DT"].max())
    live = corrected_columns(table, rows, build["all_cases"], ["velocity", "backlog", "workload"], grid)
    for name in live.columns:
        table[name] = live[name].to_numpy()
    return recompute_derived(table)


def add_outcome(table: pd.DataFrame, all_cases: pd.DataFrame) -> pd.DataFrame:
    info = all_cases.set_index("CASE_ENQUIRY_ID").reindex(table["CASE_ENQUIRY_ID"].to_numpy())
    days = info["resolution_days"].to_numpy(dtype="float64")
    kind = info["closure_class"].to_numpy()
    closed = ~np.isnan(days)
    is_event = closed & pd.Series(kind).isin(EVENT_CLASSES).to_numpy()
    table["closure_class"] = kind
    table["bad_dates"] = closed & (days < 0)
    table["event_days"] = np.where(is_event, days, np.inf)             # time to the event; infinite when it never happened
    table["closure_days"] = np.where(closed & (days >= 0), days, np.inf)   # time to a closure of any kind
    return table


def classifier(train_x, train_y, val_x, val_y, device: str):
    from catboost import CatBoostClassifier
    model = CatBoostClassifier(iterations=1000, depth=8, learning_rate=0.05, l2_leaf_reg=3.0, random_seed=SEEDS[0], verbose=0,
                               loss_function="Logloss", early_stopping_rounds=50, task_type=device)
    model.fit(train_x, train_y, eval_set=(val_x, val_y))
    return model


def main() -> int:
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
    device = detect_catboost_device(); features = study_features(); started = time.time()
    (AF / "predictions").mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ F1
    print("F1: one model design, four population rules", flush=True)
    own_pred, kept, table_by_population, models = {}, {}, {}, {}
    f1_rows = []
    for population in POPULATIONS:
        build = load_build(f"december__{population}", features)
        frames = assemble(build, MINIMAL, True)
        test = frames["test"].set_index("CASE_ENQUIRY_ID")
        kept[population] = test[["resolution_days", "OPEN_DT"]]
        everyone = None
        if (AF / build["name"] / "everyone.parquet").exists():
            everyone = add_outcome(everyone_table(build, None if population == "event" else TEST_YEARS), build["all_cases"])
            check = everyone.set_index("CASE_ENQUIRY_ID").loc[test.index, features].fillna(0).to_numpy() - test[features].fillna(0).to_numpy()
            worst = float(np.abs(check).max())
            print(f"  {population}: inputs of the {len(test):,} test cases agree between the two builds to within {worst:.1e}", flush=True)
            if worst > 1e-6:
                raise RuntimeError(f"{population}: the all-case inputs differ from the regular build by up to {worst:.3g}")
            table_by_population[population] = everyone
        per_seed, all_case_pred = [], []
        for seed in SEEDS:
            model, n_train = fit_model(frames, features, seed, device, True)
            pred = predict_days(model, frames["test"], features)
            per_seed.append(pred)
            if everyone is not None:
                scored = everyone[everyone["OPEN_DT"].dt.year.isin(TEST_YEARS)]
                all_case_pred.append(predict_days(model, scored, features))
            own = metrics(pred.to_numpy(), test.loc[pred.index, "resolution_days"].to_numpy())
            f1_rows.append({"population": population, "scored_on": "own test population", "seed": seed, "train_rows": n_train, "test_cases": len(pred), **own})
            print(f"  {population:10s} seed {seed}  own-population MAE {own['mae_days']:.4f}  train {n_train:,}  test {len(pred):,}", flush=True)
        own_pred[population] = per_seed
        if all_case_pred:
            models[population] = all_case_pred
        del build, frames
    common = sorted(set.intersection(*(set(kept[p].index) for p in POPULATIONS)))
    actual = kept["original"].loc[common, "resolution_days"].to_numpy()
    blocks = week_blocks(kept["original"].loc[common, "OPEN_DT"])
    errors = {}
    for population in POPULATIONS:
        per_seed = [np.abs(pred.loc[common].to_numpy() - actual) for pred in own_pred[population]]
        errors[population] = np.mean(per_seed, axis=0)
        for seed, pred in zip(SEEDS, own_pred[population]):
            f1_rows.append({"population": population, "scored_on": "test cases kept by all four rules", "seed": seed, "test_cases": len(common),
                            **metrics(pred.loc[common].to_numpy(), actual)})
    f1 = pd.DataFrame(f1_rows)
    f1.to_csv(REPORT / "af_population_runs.csv", index=False)
    f1_summary = f1.groupby(["scored_on", "population"], sort=False).agg(
        mae_days=("mae_days", "mean"), seed_min=("mae_days", "min"), seed_max=("mae_days", "max"), median_ae_days=("median_ae_days", "mean"),
        bias_days=("bias_days", "mean"), within_7d_pct=("within_7d_pct", "mean"), train_rows=("train_rows", "first"), test_cases=("test_cases", "first")).reset_index()
    f1_summary.to_csv(REPORT / "af_population_summary.csv", index=False)
    f1_diff = []
    for population in POPULATIONS[1:]:
        boot = paired_block_bootstrap(errors[population], errors["original"], blocks, n_resamples=2000, seed=1)
        f1_diff.append({"population": population, "reference": "original", "mae_difference_days": boot["difference"], "ci_low": boot["ci_low"],
                        "ci_high": boot["ci_high"], "n_cases": boot["n_cases"], "n_week_blocks": boot["n_blocks"]})
    f1_diff = pd.DataFrame(f1_diff)
    f1_diff.to_csv(REPORT / "af_population_differences.csv", index=False)
    print(f1_summary.round(4).to_string(index=False)); print(f1_diff.round(4).to_string(index=False), flush=True)

    # ------------------------------------------------------------------ F2
    print("\nF2: every case opened in 2023 and 2024", flush=True)
    table = table_by_population["event"]
    table = table[~table["bad_dates"]].reset_index(drop=True)
    year = table["OPEN_DT"].dt.year
    test = table[year.isin(TEST_YEARS)].reset_index(drop=True)
    ids = test["CASE_ENQUIRY_ID"].to_numpy()
    event_days = test["event_days"].to_numpy()
    broken = ((test["Department"] == BROKEN_RECORDING[0]) & (test["OPEN_DT"] >= BROKEN_RECORDING[1])).to_numpy()
    in_rule = {p: test["CASE_ENQUIRY_ID"].isin(kept[p].index).to_numpy() for p in POPULATIONS}
    test_blocks = week_blocks(test["OPEN_DT"])

    counts = []
    def count(label, mask):
        counts.append({"group": label, "cases": int(mask.sum()), "share_pct": round(100 * float(mask.mean()), 2),
                       "of_which_transportation_from_june_2024": int((mask & broken).sum())})
    closed_any = test["closure_class"].ne("not_closed").to_numpy()
    count("all cases opened in 2023 and 2024", np.ones(len(test), dtype=bool))
    count("kept by the study's rule (closed, 0 to 90 days, no 'Administratively Closed' or 'Case Noted' in the note)", in_rule["original"])
    count("  of those: closure recorded as Noted", in_rule["original"] & (test["closure_class"] == "noted").to_numpy())
    count("  of those: closed as duplicate, invalid, transferred, referred or automated", in_rule["original"] & ~np.isfinite(event_days))
    count("not kept: never closed", ~closed_any)
    count("not kept: closed after more than 90 days", closed_any & ~in_rule["all_closed"])
    count("not kept: closed within 90 days but dropped by the note filter", in_rule["all_closed"] & ~in_rule["original"])
    count("event within 90 days (resolved, noted or no reason stated)", event_days <= CAP_DAYS)
    count("no event within 90 days", ~(event_days <= CAP_DAYS))
    for h in HORIZONS:
        count(f"event within {h} days", event_days <= h)
    counts = pd.DataFrame(counts)
    counts.to_csv(REPORT / "af_all_cases_counts.csv", index=False)
    print(counts.to_string(index=False), flush=True)

    # Point forecasts. Two things are varied separately:
    #   which cases a model learns from: only those that closed within 90 days, or every case old enough for
    #       its first 90 days to be known at the training date, with the time capped at 90 days;
    #   what counts as closed: a closure of any kind (the study's notion), or the event defined above.
    # Each model is scored against both notions, on every case.
    opened = table["OPEN_DT"]
    fit_rows = (opened < TRAIN_END - pd.Timedelta(days=CAP_DAYS)).to_numpy()                      # answer known at the training date
    val_rows = ((opened >= TRAIN_END) & (opened < VAL_END - pd.Timedelta(days=CAP_DAYS))).to_numpy()
    truths = {"any closure": test["closure_days"].to_numpy(), "event closure": event_days}

    def all_case_regressor(column, label):
        capped = np.minimum(table[column].to_numpy(), CAP_DAYS)
        out = []
        for seed in SEEDS:
            model = catboost_mae(table.loc[fit_rows, features].fillna(0), np.log1p(capped[fit_rows]), table.loc[val_rows, features].fillna(0),
                                 np.log1p(capped[val_rows]), seed, device)
            out.append(np.clip(predict_days(model, test, features).to_numpy(), 0, CAP_DAYS))
            print(f"  all-case regressor ({label}) seed {seed}: {int(fit_rows.sum()):,} training cases, best round {model.get_best_iteration()}", flush=True)
        return out

    E_NAME = "closed cases only, any closure (run E)"
    forecasts = {
        E_NAME: [p.reindex(ids).to_numpy() for p in models["original"]],
        "closed cases only, event closures": [p.reindex(ids).to_numpy() for p in models["event"]],
        "all cases, any closure": all_case_regressor("closure_days", "any closure"),
        "all cases, event closures": all_case_regressor("event_days", "event closures"),
    }
    groups = {"all cases": np.ones(len(test), dtype=bool), "kept by the study's rule": in_rule["original"], "not kept by the study's rule": ~in_rule["original"],
              "all cases except transportation from June 2024": ~broken}
    f2_rows, f2_err = [], {}
    for name, per_seed in forecasts.items():
        for truth_name, truth_days in truths.items():
            for cap in (30, CAP_DAYS):
                truth = np.minimum(truth_days, cap)
                err = np.mean([np.abs(np.minimum(p, cap) - truth) for p in per_seed], axis=0)
                bias = np.mean([np.minimum(p, cap) - truth for p in per_seed], axis=0)
                f2_err[(name, truth_name, cap)] = err
                for group, mask in groups.items():
                    f2_rows.append({"model": name, "scored_against": truth_name, "cap_days": cap, "group": group, "cases": int(mask.sum()),
                                    "capped_mae_days": float(err[mask].mean()), "bias_days": float(bias[mask].mean()),
                                    "mean_forecast_days": float(np.mean([np.minimum(p, cap)[mask].mean() for p in per_seed])),
                                    "mean_actual_days": float(truth[mask].mean())})
    f2 = pd.DataFrame(f2_rows)
    f2.to_csv(REPORT / "af_all_cases_scores.csv", index=False)
    f2_diff = []
    pairs = [("all cases, any closure", E_NAME, "any closure", "learning from every case, the study's notion of closed"),
             ("closed cases only, event closures", E_NAME, "event closure", "changing what counts as closed, closed cases only"),
             ("all cases, event closures", "closed cases only, event closures", "event closure", "learning from every case, event closures"),
             ("all cases, event closures", "all cases, any closure", "event closure", "changing what counts as closed, every case"),
             ("all cases, event closures", E_NAME, "event closure", "both changes together")]
    for name, reference, truth_name, what in pairs:
        for cap in (30, CAP_DAYS):
            for group in ("all cases", "all cases except transportation from June 2024"):
                mask = groups[group]
                boot = paired_block_bootstrap(f2_err[(name, truth_name, cap)][mask], f2_err[(reference, truth_name, cap)][mask], test_blocks[mask], n_resamples=2000, seed=1)
                f2_diff.append({"question": what, "model": name, "reference": reference, "scored_against": truth_name, "cap_days": cap, "group": group,
                                "difference_days": boot["difference"], "ci_low": boot["ci_low"], "ci_high": boot["ci_high"],
                                "relative_pct": 100 * boot["difference"] / float(f2_err[(reference, truth_name, cap)][mask].mean()),
                                "n_cases": boot["n_cases"], "n_week_blocks": boot["n_blocks"]})
    f2_diff = pd.DataFrame(f2_diff)
    f2_diff.to_csv(REPORT / "af_all_cases_differences.csv", index=False)
    print(f2[f2["group"].isin(["all cases", "not kept by the study's rule"])].round(3).to_string(index=False)); print(f2_diff.round(3).to_string(index=False), flush=True)

    # Yes/no by horizon: the same classifier trained on closed cases only, and on every case old enough to have an answer.
    closed_ids = set()
    for part in ("train", "val"):
        closed_ids |= set(pd.read_parquet(AF / "december__event" / f"{part}.parquet", columns=["CASE_ENQUIRY_ID"])["CASE_ENQUIRY_ID"])
    closed_population = table["CASE_ENQUIRY_ID"].isin(closed_ids).to_numpy()          # closed as the event within 90 days
    closed_at = table["CLOSED_DT"]
    x_test = test[features].fillna(0)
    horizon_rows, horizon_err = [], {}
    for h in HORIZONS:
        label = (table["event_days"].to_numpy() <= h).astype(int)
        truth = (event_days <= h).astype(int)
        window = pd.Timedelta(days=h)
        designs = {
            "closed-only": (closed_population & (opened < TRAIN_END).to_numpy() & (closed_at < TRAIN_END).to_numpy(),
                            closed_population & (opened >= TRAIN_END).to_numpy() & (opened < VAL_END).to_numpy() & (closed_at < VAL_END).to_numpy()),
            "all cases": ((opened < TRAIN_END - window).to_numpy(), ((opened >= TRAIN_END) & (opened < VAL_END - window)).to_numpy()),
        }
        for design, (fit_mask, val_mask) in designs.items():
            model = classifier(table.loc[fit_mask, features].fillna(0), label[fit_mask], table.loc[val_mask, features].fillna(0), label[val_mask], device)
            p = model.predict_proba(x_test)[:, 1]
            horizon_err[(design, h)] = (p - truth) ** 2
            for group, mask in groups.items():
                horizon_rows.append({"horizon_days": h, "design": design, "group": group, "train_rows": int(fit_mask.sum()),
                                     "best_round": int(model.get_best_iteration() or 0), "cases": int(mask.sum()),
                                     "brier": float(((p - truth) ** 2)[mask].mean()), "mean_forecast": float(p[mask].mean()), "observed_share": float(truth[mask].mean()),
                                     "forecast_minus_observed": float(p[mask].mean() - truth[mask].mean())})
            print(f"  {h:2d} days  {design:11s}  Brier {((p - truth) ** 2).mean():.4f}  forecast {p.mean():.3f}  observed {truth.mean():.3f}  "
                  f"train {int(fit_mask.sum()):,}  best round {model.get_best_iteration()}", flush=True)
    horizons = pd.DataFrame(horizon_rows)
    horizons.to_csv(REPORT / "af_all_cases_horizons.csv", index=False)
    horizon_diff = []
    for h in HORIZONS:
        boot = paired_block_bootstrap(horizon_err[("all cases", h)], horizon_err[("closed-only", h)], test_blocks, n_resamples=2000, seed=1)
        horizon_diff.append({"horizon_days": h, "brier_all_cases_minus_closed_only": boot["difference"], "ci_low": boot["ci_low"], "ci_high": boot["ci_high"],
                             "relative_pct": 100 * boot["difference"] / float(horizon_err[("closed-only", h)].mean()), "n_cases": boot["n_cases"], "n_week_blocks": boot["n_blocks"]})
    horizon_diff = pd.DataFrame(horizon_diff)
    horizon_diff.to_csv(REPORT / "af_all_cases_horizon_differences.csv", index=False)
    print(horizon_diff.round(4).to_string(index=False))

    (REPORT / "af_population_summary.json").write_text(json.dumps({
        "device": device, "seeds": list(SEEDS), "features": len(features), "test_years": list(TEST_YEARS),
        "test_cases_kept_by_all_four_rules": len(common), "test_cases_by_rule": {p: int(len(kept[p])) for p in POPULATIONS},
        "all_cases_scored": int(len(test)), "cases_with_close_before_open_excluded": int(table_by_population["event"]["bad_dates"].sum()),
        "all_case_training_rows": {"regressor": int(fit_rows.sum()), "validation": int(val_rows.sum())},
        "cap_days": CAP_DAYS,
        "seconds": round(time.time() - started, 1)}, indent=1), encoding="utf-8")
    print(f"\ntotal {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
