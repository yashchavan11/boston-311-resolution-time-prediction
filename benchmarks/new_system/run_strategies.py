"""Round 3: which way of learning should the product use?

Every model below forecasts exactly the same new-system requests (the test
windows of the eight development folds) and may use only what the City had
published before each request arrived.

Counting models are refitted at every daily refresh, as they would be in
service. Tree models are fitted once per fold and held for two weeks, with
one weekly variant to measure what faster retraining buys.

New-system data only
  service_curve_daily          reference: one closing curve per service
  curve_daily_time_slot        service and time slot (working hours / weekday off-hours / weekend or holiday)
  curve_daily_neighborhood     service and neighborhood
  curve_daily_decay60          service curve with recent cases weighted more (weight halves every 60 days)
  curve_daily_family           service curve pulled toward the curve of the department that usually handles it
  gbm_new_only                 time-to-event boosted trees
  gbm_on_baseline              trees that start from the daily service curve and learn corrections
  horizon_gbm_new_only         one yes/no model per horizon

Legacy history used in five different ways (b311.pooled prepares the rows)
  gbm_harmonized               legacy rows added as if they were new-system rows (no source input)
  gbm_pretrain_adapt           trees trained on legacy rows, then trained further on new-system rows only
  gbm_joint_flag               one model on both, with an input saying which system a row came from
  gbm_joint_flag_weekly        the same, refitted every week instead of every two
  curve_daily_legacy_prior     service curve pulled toward the legacy curve of the same service, as recorded
  curve_daily_translated       the same after shifting legacy curves by the average change seen in services
                               that already have enough history in both systems
  curve_daily_slot_translated  time-slot curve on top of the translated prior
  horizon_gbm_joint_flag       one yes/no model per horizon on both systems, with the source input

Combination
  blend_slot_curve_joint_gbm   plain average of curve_daily_time_slot and gbm_joint_flag

Other outputs
  quantile_gbm_30d             low / middle / high estimates of the time to closure capped at 30 days

Selection rule, fixed before this script was first run
-------------------------------------------------------
The reference is service_curve_daily. A challenger is eligible if all of
these hold on the development folds:

1. its paired difference on the primary metric (mean Brier score over the
   1-, 3- and 7-day questions) has a 95% week-block interval entirely
   below zero, and the gain is at least 2%;
2. it is better than the reference in at least 6 of the 8 folds;
3. its calibration gap is at most 0.02 and its calibration slope is
   between 0.85 and 1.15 at each of 1, 3 and 7 days;
4. it is not worse at 30 days (the interval of the paired 30-day Brier
   difference is not entirely above zero);
5. it is not worse on the requests the product actually answers
   (status "supported"): same test as 4, on the primary metric.

Among eligible challengers the lowest primary metric wins. Models within
0.5% of each other count as tied and the simpler one is taken: counting,
then trees, then a combination. If nothing is eligible the reference
goes forward. Only models that give a full closing curve can be the
product's model; the per-horizon and quantile models are reported for
comparison.

Run:  python benchmarks/new_system/run_strategies.py
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.config import (
    DEVELOPMENT_SNAPSHOT, FINAL_HOLDOUT_START, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, SUPPORT_MONTH_OLD_CASES,
)
from b311.dataset import build_cases
from b311.evaluate import per_case_brier, quantile_days
from b311.experiments import (
    OUTPUTS, REPORTS, Fold, Prepared, asof_baseline_hazards, compare, fold_data, make_folds, prepare, primary_metric, record,
    run_models, run_refreshed_daily, score,
)
from b311.features import daily_cutoffs, feature_names, information_cutoff, support_status, support_table
from b311.models import (
    BoostedFromBaseline, EmpiricalCurve, HazardGBM, HorizonGBM, PretrainAdaptGBM, PriorCurve, QuantileGBM, StratifiedCurve, bin_counts,
    capped_days, translate_curves,
)
from b311.pooled import LEGACY_FLAG, legacy_training_rows, prepare_legacy
from b311.snapshot import SnapshotStore
from b311.stats import paired_block_bootstrap, week_blocks
from b311.target import horizon_columns, median_days

TAG = "e4_strategies"
REFERENCE = "service_curve_daily"
NO_SERVICE = [c for c in feature_names() if c != "service"]
KIND = {  # for the tie rule: simpler first
    "service_curve_daily": "counting", "curve_daily_time_slot": "counting", "curve_daily_family": "counting", "curve_daily_legacy_prior": "counting",
    "curve_daily_neighborhood": "counting", "curve_daily_decay60": "counting",
    "curve_daily_translated": "counting", "curve_daily_slot_translated": "counting",
    "gbm_new_only": "trees", "gbm_on_baseline": "trees", "gbm_harmonized": "trees", "gbm_pretrain_adapt": "trees", "gbm_joint_flag": "trees",
    "gbm_joint_flag_weekly": "trees", "blend_slot_curve_joint_gbm": "combination",
    "horizon_gbm_new_only": "per horizon (no curve)", "horizon_gbm_joint_flag": "per horizon (no curve)",
}
LEGACY_USE = {"gbm_harmonized": "pooled, no source input", "gbm_pretrain_adapt": "pretrain, then adapt", "gbm_joint_flag": "joint, source input",
              "gbm_joint_flag_weekly": "joint, source input", "curve_daily_legacy_prior": "prior, as recorded", "curve_daily_translated": "prior, translated",
              "curve_daily_slot_translated": "prior, translated", "horizon_gbm_joint_flag": "joint, source input", "blend_slot_curve_joint_gbm": "joint, source input"}


def curve_frame(name, fold_name, rows, cif, fit_seconds=0.0, train_rows=0):
    out = pd.DataFrame({"model": name, "fold": fold_name, "row": rows})
    out = pd.concat([out, horizon_columns(cif)], axis=1)
    out["median_days"] = median_days(cif); out["cif"] = list(cif.astype("float32"))
    out["fit_seconds"] = fit_seconds; out["train_rows"] = train_rows
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-ledger", action="store_true", help="do not append to the ledger (for a partial rerun)")
    parser.add_argument("--only", nargs="*", default=None, help="run only these stages: counting, counting2, trees, weekly, horizons, quantiles; 'score' rescoring only")
    args = parser.parse_args(argv)
    stages = set(args.only or ["counting", "counting2", "trees", "weekly", "horizons", "quantiles"])
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
    started = time.time()
    store = SnapshotStore(); manifest = store.load_manifest(DEVELOPMENT_SNAPSHOT)
    cases, build = build_cases(store, DEVELOPMENT_SNAPSHOT, log=lambda _m: None)
    prep = prepare(cases)
    history = prepare_legacy(cases, prep.cases, FINAL_HOLDOUT_START)
    folds = make_folds()
    out_dir = OUTPUTS / TAG; out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = REPORTS / TAG; rep_dir.mkdir(parents=True, exist_ok=True)
    print(f"development cases {len(prep.cases):,}; usable legacy cases {len(history.cases):,}; folds {[f.name for f in folds]}", flush=True)

    def save(stage, frames):
        if frames:
            pd.concat(frames, ignore_index=True).to_parquet(out_dir / f"predictions_{stage}.parquet", index=False)

    legacy_curves = {}

    def legacy_curve(fold):
        if fold.name not in legacy_curves:
            lx, ly = legacy_training_rows(history, fold.train_cutoff)
            legacy_curves[fold.name] = EmpiricalCurve(group_column="service").fit(lx, ly)
        return legacy_curves[fold.name]

    # ---------------------------------------------------------------- counting models, refreshed daily
    if "counting" in stages:
        department = prep.cases["department_raw"].astype("object").fillna("unknown").to_numpy()
        with_department = prep.features.assign(department=department)

        def fit_family(fold, cutoff, x, y):
            usual = x.groupby("service")["department"].agg(lambda v: v.value_counts().index[0])
            family = EmpiricalCurve(group_column="family").fit(x.assign(family=x["service"].map(usual).to_numpy()), y)
            closed = {s: family.hazards_closed[f] for s, f in usual.items() if f in family.hazards_closed}
            competing = {s: family.hazards_competing[f] for s, f in usual.items() if f in family.hazards_competing}
            return PriorCurve(closed, competing).fit(x, y)

        def fit_legacy_prior(fold, cutoff, x, y):
            c = legacy_curve(fold)
            return PriorCurve(c.hazards_closed, c.hazards_competing).fit(x, y)

        def translated(fold, x, y):
            c = legacy_curve(fold)
            closed, competing, _ = translate_curves(bin_counts(y, x["service"].astype("object").to_numpy()), c.hazards_closed, c.hazards_competing)
            return PriorCurve(closed, competing)

        def fit_translated(fold, cutoff, x, y):
            return translated(fold, x, y).fit(x, y)

        def fit_slot_translated(fold, cutoff, x, y):
            return StratifiedCurve(split="time_slot", base=translated(fold, x, y)).fit(x, y)

        frames = [
            run_refreshed_daily(prep, folds, lambda: EmpiricalCurve(group_column="service"), "service_curve_daily"),
            run_refreshed_daily(prep, folds, lambda: StratifiedCurve(split="time_slot"), "curve_daily_time_slot"),
            run_refreshed_daily(prep, folds, None, "curve_daily_family", fit_at=fit_family, features=with_department),
            run_refreshed_daily(prep, folds, None, "curve_daily_legacy_prior", fit_at=fit_legacy_prior),
            run_refreshed_daily(prep, folds, None, "curve_daily_translated", fit_at=fit_translated),
            run_refreshed_daily(prep, folds, None, "curve_daily_slot_translated", fit_at=fit_slot_translated),
        ]
        save("counting", frames)
        # How big is the average change between the systems? One table, at the last fold's training date.
        fold = folds[-1]
        x, y, _ = fold_data(prep, fold)
        c = legacy_curve(fold)
        _, _, shift = translate_curves(bin_counts(y, x["service"].astype("object").to_numpy()), c.hazards_closed, c.hazards_competing)
        shift.to_csv(rep_dir / "legacy_to_new_shift_by_interval.csv", index=False)
        print(f"  counting models done ({time.time() - started:.0f}s)", flush=True)

    if "counting2" in stages:
        save("counting2", [
            run_refreshed_daily(prep, folds, lambda: StratifiedCurve(split="neighborhood"), "curve_daily_neighborhood"),
            run_refreshed_daily(prep, folds, lambda: EmpiricalCurve(group_column="service"), "curve_daily_decay60", half_life_days=60.0),
        ])

    # ---------------------------------------------------------------- trees, fitted once per fold
    def tree_variants(fold, which):
        train_x, train_y, test_index = fold_data(prep, fold)
        lx, ly = legacy_training_rows(history, fold.train_cutoff)
        test_x = prep.features.iloc[test_index].reset_index(drop=True)
        columns = list(train_x.columns)
        both_x = pd.concat([train_x.assign(**{LEGACY_FLAG: 0.0}), lx[columns + [LEGACY_FLAG]]], ignore_index=True)
        both_y = pd.concat([train_y, ly], ignore_index=True)
        flagged_test = test_x.assign(**{LEGACY_FLAG: 0.0})
        out = []
        for name in which:
            t0 = time.time()
            if name == "gbm_new_only":
                model, x_test, n = HazardGBM(n_rounds=400, seed=42).fit(train_x, train_y), test_x, len(train_x)
            elif name == "gbm_harmonized":
                model, x_test, n = HazardGBM(n_rounds=400, seed=42).fit(both_x[columns], both_y), test_x, len(both_x)
            elif name in ("gbm_joint_flag", "gbm_joint_flag_weekly"):
                model, x_test, n = HazardGBM(n_rounds=400, seed=42).fit(both_x, both_y), flagged_test, len(both_x)
            elif name == "gbm_pretrain_adapt":
                model, x_test, n = PretrainAdaptGBM(pretrain_rounds=300, adapt_rounds=200, seed=42).fit(both_x, both_y), flagged_test, len(both_x)
            elif name in ("horizon_gbm_new_only", "horizon_gbm_joint_flag"):
                joint = name.endswith("joint_flag")
                model = HorizonGBM(n_rounds=300, seed=42).fit(both_x if joint else train_x, both_y if joint else train_y)
                frame = pd.concat([pd.DataFrame({"model": name, "fold": fold.name, "row": test_index}), model.predict_horizons(flagged_test if joint else test_x)], axis=1)
                frame["median_days"] = np.nan; frame["fit_seconds"] = time.time() - t0; frame["train_rows"] = len(both_x if joint else train_x)
                out.append(frame)
                print(f"  {fold.name}  {name:26s} {time.time() - t0:6.1f}s", flush=True)
                continue
            else:
                raise ValueError(name)
            out.append(curve_frame(name, fold.name, test_index, model.predict_cif(x_test), time.time() - t0, n))
            print(f"  {fold.name}  {name:26s} train {n:>8,}  {time.time() - t0:6.1f}s", flush=True)
        return out

    if "trees" in stages:
        frames = []
        for fold in folds:
            frames += tree_variants(fold, ["gbm_new_only", "gbm_harmonized", "gbm_joint_flag", "gbm_pretrain_adapt"])
            save("trees", frames)
        # Trees starting from the daily service curve (new-system rows only).
        priors = asof_baseline_hazards(prep, lambda: EmpiricalCurve(group_column="service"))
        has_prior = priors.notna().all(axis=1).to_numpy()
        reduced = Prepared(prep.cases[has_prior].reset_index(drop=True), pd.concat([prep.features, priors], axis=1)[has_prior].reset_index(drop=True),
                           prep.outcomes[has_prior].reset_index(drop=True), prep.labels[has_prior].reset_index(drop=True), prep.development_end)
        boosted = run_models(reduced, folds, {"gbm_on_baseline": lambda: BoostedFromBaseline(n_rounds=200, seed=42, use_columns=NO_SERVICE)})
        boosted["row"] = np.flatnonzero(has_prior)[boosted["row"].to_numpy()]
        frames.append(boosted)
        save("trees", frames)

    if "weekly" in stages:
        frames = []
        for fold in folds:
            for start in (fold.train_cutoff, fold.train_cutoff + pd.Timedelta(days=7)):
                half = Fold(fold.name, start, min(start + pd.Timedelta(days=7), fold.test_end))
                if half.train_cutoff < half.test_end:
                    frames += tree_variants(half, ["gbm_joint_flag_weekly"])
        save("weekly", frames)

    if "horizons" in stages:
        frames = []
        for fold in folds:
            frames += tree_variants(fold, ["horizon_gbm_new_only", "horizon_gbm_joint_flag"])
        save("horizons", frames)

    # ---------------------------------------------------------------- quantiles of the capped time
    if "quantiles" in stages:
        rows = []
        for fold in folds:
            train_x, train_y, test_index = fold_data(prep, fold)
            t0 = time.time()
            model = QuantileGBM(cap_days=30.0, n_rounds=300, seed=42).fit(train_x, train_y)
            q = model.predict_quantiles(prep.features.iloc[test_index].reset_index(drop=True))
            q.insert(0, "row", test_index); q.insert(0, "fold", fold.name)
            q["trained_rows"] = model.trained_rows; q["calibration_rows"] = model.calibration_rows
            q["coverage_before_adjustment"] = model.coverage_before_adjustment; q["adjustment_log"] = model.adjustment_log
            rows.append(q)
            print(f"  {fold.name}  quantile_gbm_30d            usable {model.trained_rows + model.calibration_rows:>7,} of {len(train_x):>7,}  {time.time() - t0:5.1f}s", flush=True)
        pd.concat(rows, ignore_index=True).to_parquet(out_dir / "quantiles.parquet", index=False)

    # ---------------------------------------------------------------- assemble and score
    parts = [pd.read_parquet(f) for f in sorted(out_dir.glob("predictions_*.parquet"))]
    predictions = pd.concat(parts, ignore_index=True)
    have = set(predictions["model"])
    if {"curve_daily_time_slot", "gbm_joint_flag"} <= have:
        a = predictions[predictions["model"] == "curve_daily_time_slot"].set_index("row").sort_index()
        b = predictions[predictions["model"] == "gbm_joint_flag"].set_index("row").sort_index()
        common = a.index.intersection(b.index)
        cif = (np.vstack(a.loc[common, "cif"].to_numpy()) + np.vstack(b.loc[common, "cif"].to_numpy())) / 2.0
        blend = curve_frame("blend_slot_curve_joint_gbm", "", common.to_numpy(), cif)
        blend["fold"] = a.loc[common, "fold"].to_numpy()
        predictions = pd.concat([predictions, blend], ignore_index=True)
    predictions.to_parquet(out_dir / "predictions.parquet", index=False)

    # Status of each request on the day it arrived (opening times only).
    dev = prep.cases
    service = dev["service_raw"].astype("object").fillna("unknown")
    support = support_table(dev.assign(service_raw=service), daily_cutoffs(dev["opened_at"].min(), FINAL_HOLDOUT_START))
    at_request = support.reindex(pd.MultiIndex.from_arrays([information_cutoff(dev["opened_at"]), service])).fillna(0.0)
    at_request.index = dev.index
    status = support_status(at_request, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, month_old_cases=SUPPORT_MONTH_OLD_CASES).to_numpy()
    history_days = np.nan_to_num(prep.features["svc_history_days"].to_numpy(), nan=0.0)

    primary = primary_metric(prep, predictions)
    scores = score(prep, predictions)
    comparisons = pd.DataFrame([compare(prep, predictions, m, REFERENCE) for m in primary["model"] if m != REFERENCE])

    def segment(model, reference, mask, horizons=(1, 3, 7)):
        a = predictions[predictions["model"] == model].set_index("row"); b = predictions[predictions["model"] == reference].set_index("row")
        idx = a.index.intersection(b.index); idx = idx[mask[idx]]
        if len(idx) < 100:
            return None
        labels = prep.labels.iloc[idx].reset_index(drop=True)
        la = per_case_brier(a.loc[idx].reset_index(drop=True), labels, horizons); lb = per_case_brier(b.loc[idx].reset_index(drop=True), labels, horizons)
        known = ~np.isnan(la) & ~np.isnan(lb)
        if known.sum() < 100:
            return None
        boot = paired_block_bootstrap(la[known], lb[known], week_blocks(dev["opened_at"].iloc[idx].reset_index(drop=True))[known])
        return {"model": model, "cases": int(known.sum()), "brier": float(la[known].mean()), "reference_brier": float(lb[known].mean()),
                "difference": boot["difference"], "ci_low": boot["ci_low"], "ci_high": boot["ci_high"], "n_blocks": boot["n_blocks"]}

    masks = {"all requests": np.ones(len(dev), dtype=bool), "supported": status == "supported", "limited": status == "limited", "unsupported": status == "unsupported",
             "service history under 30 days": history_days < 30, "service history 30 to 90 days": (history_days >= 30) & (history_days < 90),
             "service history over 90 days": history_days >= 90}
    seg_rows = []
    for label, mask in masks.items():
        for model in primary["model"]:
            row = segment(model, REFERENCE, mask) if model != REFERENCE else None
            if model == REFERENCE:
                ref = predictions[predictions["model"] == REFERENCE].set_index("row")
                idx = ref.index[mask[ref.index]]
                loss = per_case_brier(ref.loc[idx].reset_index(drop=True), prep.labels.iloc[idx].reset_index(drop=True), (1, 3, 7))
                row = {"model": model, "cases": int((~np.isnan(loss)).sum()), "brier": float(np.nanmean(loss)), "reference_brier": float(np.nanmean(loss)), "difference": 0.0}
            if row:
                seg_rows.append({"segment": label, **row})
    segments = pd.DataFrame(seg_rows)
    thirty = pd.DataFrame([r for r in (segment(m, REFERENCE, masks["all requests"], horizons=(30,)) for m in primary["model"] if m != REFERENCE) if r])

    # Folds won, calibration limits, and the selection rule.
    by_fold = scores["by_fold"]
    fold_primary = by_fold[by_fold["horizon_days"].isin([1, 3, 7])].groupby(["model", "fold"])["brier"].mean().unstack("fold")
    wins = (fold_primary.lt(fold_primary.loc[REFERENCE], axis=1)).sum(axis=1)
    cal = scores["by_horizon"][scores["by_horizon"]["horizon_days"].isin([1, 3, 7])].groupby("model").agg(
        worst_calibration_gap=("ece", "max"), lowest_slope=("calibration_slope", "min"), highest_slope=("calibration_slope", "max"))
    reference_value = float(primary.loc[primary["model"] == REFERENCE, "primary_brier"].iloc[0])
    rule = []
    for model in primary["model"]:
        if model == REFERENCE:
            continue
        c = comparisons[comparisons["model"] == model].iloc[0]
        s30 = thirty[thirty["model"] == model]; sup = segments[(segments["segment"] == "supported") & (segments["model"] == model)]
        checks = {
            "1_better_with_interval_below_zero_and_2pct": bool(c["ci_high"] < 0 and c["relative_change_pct"] <= -2.0),
            "2_better_in_6_of_8_folds": bool(wins.get(model, 0) >= 6),
            "3_calibration_within_limits": bool(model in cal.index and cal.loc[model, "worst_calibration_gap"] <= 0.02 and cal.loc[model, "lowest_slope"] >= 0.85
                                                and cal.loc[model, "highest_slope"] <= 1.15),
            "4_not_worse_at_30_days": bool(len(s30) and s30.iloc[0]["ci_low"] <= 0),
            "5_not_worse_on_supported": bool(len(sup) and sup.iloc[0]["ci_low"] <= 0),
        }
        gives_curve = KIND.get(model, "").startswith(("counting", "trees", "combination"))
        rule.append({"model": model, "kind": KIND.get(model, ""), "legacy_history": LEGACY_USE.get(model, "not used"), "primary_brier": float(c["difference"]) + reference_value,
                     "change_vs_reference_pct": float(c["relative_change_pct"]), "ci_low": float(c["ci_low"]), "ci_high": float(c["ci_high"]),
                     "folds_better": int(wins.get(model, 0)), **checks, "gives_a_full_curve": gives_curve, "eligible": bool(all(checks.values()) and gives_curve)})
    rule = pd.DataFrame(rule).sort_values("primary_brier")
    eligible = rule[rule["eligible"]]
    chosen = REFERENCE
    if len(eligible):
        best = eligible["primary_brier"].min()
        tied = eligible[eligible["primary_brier"] <= best * 1.005]
        order = {"counting": 0, "trees": 1, "combination": 2}
        chosen = tied.assign(rank=tied["kind"].map(order)).sort_values(["rank", "primary_brier"]).iloc[0]["model"]

    primary.to_csv(rep_dir / "primary_metric.csv", index=False)
    comparisons.to_csv(rep_dir / "paired_comparisons.csv", index=False)
    segments.to_csv(rep_dir / "by_status_and_service_history.csv", index=False)
    thirty.to_csv(rep_dir / "thirty_day_comparisons.csv", index=False)
    rule.to_csv(rep_dir / "selection_rule.csv", index=False)
    fold_primary.round(5).to_csv(rep_dir / "primary_metric_by_fold.csv")
    scores["by_horizon"].to_csv(rep_dir / "scores_by_horizon.csv", index=False)
    scores["durations"].to_csv(rep_dir / "duration_and_range_scores.csv", index=False)

    print("\nPRIMARY METRIC AND SELECTION RULE (reference", REFERENCE, f"= {reference_value:.5f})")
    print(rule.round(5).to_string(index=False))
    print(f"\nCHOSEN BY THE RULE: {chosen}")
    print("\nBY STATUS AND SERVICE HISTORY (difference from the reference; negative = better)")
    print(segments.pivot(index="model", columns="segment", values="difference").round(4).to_string())
    print(segments[segments["model"] == REFERENCE][["segment", "cases", "brier"]].round(4).to_string(index=False))
    print("\nBY HORIZON")
    print(scores["by_horizon"][["model", "horizon_days", "cases", "observed_share", "mean_forecast", "brier", "ece", "calibration_slope"]].round(4).to_string(index=False))
    print("\nPRIMARY METRIC BY FOLD"); print(fold_primary.round(4).to_string())

    # Ranges: the quantile model against ranges read off two closing curves, on requests watched for 30 days.
    quantile_path = out_dir / "quantiles.parquet"
    if quantile_path.exists():
        q = pd.read_parquet(quantile_path).set_index("row")
        y = pd.Series(capped_days(prep.outcomes, 30.0)); known = y.notna()
        range_rows = []

        def range_row(name, rows_index, low, mid, high):
            ok = known.iloc[rows_index].to_numpy(); t = y.iloc[rows_index].to_numpy()[ok]
            low, mid, high = low[ok], mid[ok], high[ok]
            pin = lambda pred, a: float(np.mean(np.maximum(a * (t - pred), (a - 1) * (t - pred))))
            return {"model": name, "cases": int(ok.sum()), "promised_coverage": 0.8, "coverage": float(((low - 1e-9 <= t) & (t <= high + 1e-9)).mean()),
                    "mean_width_days": float((high - low).mean()), "median_abs_error_days": float(np.mean(np.abs(mid - t))),
                    "pinball_low": pin(low, 0.1), "pinball_median": pin(mid, 0.5), "pinball_high": pin(high, 0.9)}

        range_rows.append(range_row("quantile_gbm_30d", q.index.to_numpy(), q["low_days"].to_numpy(), q["median_days"].to_numpy(), q["high_days"].to_numpy()))
        for name in (REFERENCE, "curve_daily_time_slot", "gbm_joint_flag", chosen):
            if name in have or name == "blend_slot_curve_joint_gbm":
                p = predictions[predictions["model"] == name].set_index("row")
                idx = p.index.intersection(q.index)
                cif = np.vstack(p.loc[idx, "cif"].to_numpy())
                cap = lambda v: np.where(np.isnan(v), 30.0, np.minimum(v, 30.0))     # not reached within the curve: at least 30 days
                range_rows.append(range_row(f"{name} (read off its curve)", idx.to_numpy(), cap(quantile_days(cif, 0.1)), cap(quantile_days(cif, 0.5)), cap(quantile_days(cif, 0.9))))
        ranges = pd.DataFrame(range_rows).drop_duplicates("model")
        ranges.to_csv(rep_dir / "ranges_capped_at_30_days.csv", index=False)
        print("\nRANGES FOR THE TIME TO CLOSURE, CAPPED AT 30 DAYS"); print(ranges.round(4).to_string(index=False))
        print("  conformal adjustment by fold:", q.groupby("fold")[["coverage_before_adjustment", "adjustment_log", "trained_rows", "calibration_rows"]].first().round(3).to_dict("index"))

    data = {"snapshot_id": manifest["snapshot_id"], "snapshot_content_hash": manifest["content_hash"], "build_id": build["build_id"],
            "development_end": str(FINAL_HOLDOUT_START), "development_cases": int(len(prep.cases)), "usable_legacy_cases": int(len(history.cases))}
    for row in primary.itertuples(index=False):
        entry = {"experiment": TAG, "model": row.model, "kind": KIND.get(row.model, ""), "legacy_history": LEGACY_USE.get(row.model, "not used"), "data": data,
                 "folds": [f.name for f in folds], "seed": 42, "primary_metric": "mean Brier over 1, 3, 7 days", "primary_brier": row.primary_brier, "cases_scored": row.cases}
        r = rule[rule["model"] == row.model]
        if len(r):
            entry["vs_reference"] = {k: float(r.iloc[0][k]) for k in ("change_vs_reference_pct", "ci_low", "ci_high")}
            entry["eligible_by_rule"] = bool(r.iloc[0]["eligible"])
        entry["chosen_by_rule"] = bool(row.model == chosen)
        if not args.no_ledger:
            record(entry)
    print(f"\ntotal {time.time() - started:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
