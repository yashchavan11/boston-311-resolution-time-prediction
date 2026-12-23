"""Duration benchmark, step 2: score every contender on the same cases, by the same rules.

Reads the forecasts written by run.py and the outcomes known at the end of
development, and writes the tables of reports/duration_benchmark/. No model
is fitted here.

Which cases are scored
----------------------
For a cap of 7 days: every request opened at least 7 days before the end
of development (57,721). For a cap of 30 days: at least 30 days before
(42,751). The rule looks at the calendar only. Every table is given for all
those requests and for the ones the product would have answered on the day
("answered requests").

What each kind of forecast is scored on (see metrics.py for the reasons)
------------------------------------------------------------------------
                         closing curve              one number of days         capped regression
middle estimate          its median, capped         the number, capped         its middle estimate
average estimate         area above the curve       none                       its average estimate
distribution score       the whole curve            = its absolute error       = absolute error of the middle estimate
closed within h days?    the curve at h             yes if the number <= h     yes if the middle estimate <= h (h below the cap)
range                    10% and 90% points         none                       its low and high estimates

Tables (all in reports/duration_benchmark/, aggregates only)
------------------------------------------------------------
headline.csv              every score, by cap, population and model
paired_differences.csv    model minus reference on the same cases, with a 95% interval from resampling calendar weeks
yes_no_by_horizon.csv     "closed within h days?" at 1, 3, 7, 14 and 30 days
primary_metric.csv        the product's primary metric (mean Brier score over 1, 3 and 7 days) for every model
by_fold.csv, by_outcome.csv, by_service.csv, by_status.csv
closed_cases_only.csv     the original study's kind of score. Not live accuracy: it leaves out every case that did not close
cohorts.csv               who is scored
fits.csv                  what each fit learned from and what it cost
stored_forecast_check.csv this run's curves against the forecasts stored when the product's model was selected
repeat_check.csv          a second fit of some folds (run.py --tag recheck) against the full run: does the benchmark repeat?
summary.json

Run:  python benchmarks/duration/score.py [--tag full]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.config import FINAL_HOLDOUT_START
from b311.evaluate import brier, calibration_slope_intercept, ece, log_loss, per_case_brier
from b311.experiments import git_revision, make_folds
from b311.stats import paired_block_bootstrap, week_blocks
from b311.target import CLOSED, horizon_columns, median_days
from benchmarks.duration.data import OUTPUTS, REPORTS, data_root, load
from benchmarks.duration.metrics import (
    average_estimate, capped_outcome, crps_curve, crps_number, curve_range, error_summary, middle_estimate, outcome_groups, range_summary,
    share_of_total_error, yes_no_from_number,
)

CAPS = (7, 30)
HORIZONS = (1, 3, 7, 14, 30)
PRIMARY = (1, 3, 7)
ENSEMBLE = "blend_slot_curve_joint_gbm"
BASELINE = "service_curve_daily"
ORIGINAL = "original_catboost"
STRONG = "regression_capped"
THE_FOUR = [ORIGINAL, STRONG, ENSEMBLE, BASELINE]
LABELS = {
    ORIGINAL: "Original regression, adapted (CatBoost, closed cases only)",
    STRONG: "Strong regression baseline (LightGBM, every case, capped time)",
    ENSEMBLE: "Selected survival ensemble",
    BASELINE: "Service curve, recounted daily (statistical baseline)",
    "curve_daily_time_slot": "Time-slot curve, recounted daily (half of the ensemble)",
    "gbm_joint_flag": "Survival trees on both systems (half of the ensemble)",
    "service_curve_frozen": "Service curve, counted once per fold",
    "original_catboost_new_only": "Original regression, new-system cases only",
    "original_lightgbm": "Original regression with LightGBM",
    "original_lightgbm_matured": "Original regression with LightGBM, cases at least 90 days old only",
    "regression_capped_new_only": "Strong regression baseline, new-system cases only",
}
ORDER = list(LABELS)
POPULATIONS = ("all requests", "answered requests")


def read_forecasts(folder: Path) -> dict:
    """Forecast pieces by model: one table per model with a ``fold`` column."""
    pieces = {}
    for path in sorted(folder.glob("*__*.parquet")):
        model, fold = path.stem.split("__")
        frame = pd.read_parquet(path); frame["fold"] = fold
        pieces.setdefault(model, []).append(frame)
    return {model: pd.concat(frames, ignore_index=True).sort_values("row").reset_index(drop=True) for model, frames in pieces.items()}


def kind_of(frame: pd.DataFrame) -> str:
    return "closing curve" if "cif" in frame.columns else "capped regression" if "middle_30" in frame.columns else "one number"


def case_scores(frame: pd.DataFrame, outcomes: pd.DataFrame, tau: int) -> pd.DataFrame:
    """Per request: the capped outcome and every estimate a model gives for it at this cap."""
    rows = frame["row"].to_numpy()
    y, known, closed = capped_outcome(outcomes.iloc[rows], tau)
    kind = kind_of(frame)
    nothing = np.full(len(frame), np.nan)
    y_filled = np.where(known, y, float(tau))
    if kind == "closing curve":
        cif = np.vstack(frame["cif"].to_numpy()).astype("float64")
        middle, average = middle_estimate(cif, tau), average_estimate(cif, tau)
        low, high = curve_range(cif, tau)
        distribution = crps_curve(cif, y_filled, closed & known, tau)
    elif kind == "one number":
        middle, average, low, high = np.minimum(frame["pred_days"].to_numpy(dtype="float64"), float(tau)), nothing, nothing, nothing
        distribution = crps_number(middle, y_filled, tau)
    else:
        middle, average = frame[f"middle_{tau}"].to_numpy(dtype="float64"), frame[f"average_{tau}"].to_numpy(dtype="float64")
        low, high = frame[f"low_{tau}"].to_numpy(dtype="float64"), frame[f"high_{tau}"].to_numpy(dtype="float64")
        distribution = crps_number(middle, y_filled, tau)
    return pd.DataFrame({"row": rows, "fold": frame["fold"].to_numpy(), "known": known, "capped_days": y, "closed_in_time": closed, "middle": middle,
                         "average": average, "low": low, "high": high, "distribution_score": distribution})


def yes_no(frame: pd.DataFrame) -> pd.DataFrame:
    """Each model's answer to "closed within h days?" at every horizon it can answer (missing where it cannot)."""
    kind = kind_of(frame)
    if kind == "closing curve":
        return horizon_columns(np.vstack(frame["cif"].to_numpy()).astype("float64"))
    if kind == "one number":
        return yes_no_from_number(frame["pred_days"].to_numpy(), HORIZONS)
    out = yes_no_from_number(frame["middle_30"].to_numpy(), HORIZONS)
    out["closed_within_30d"] = np.nan          # an estimate at the 30-day cap means "30 days or more": it cannot say yes or no at exactly 30
    return out


def pinball(estimate: np.ndarray, actual: np.ndarray, level: float) -> float:
    """The loss a quantile estimate is trained on: under-estimates cost ``level`` per day, over-estimates ``1 - level``."""
    gap = actual - estimate
    return float(np.mean(np.maximum(level * gap, (level - 1.0) * gap)))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tag", default="full")
    args = parser.parse_args(argv)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
    folder = OUTPUTS / args.tag
    reports = REPORTS if args.tag == "full" else folder / "tables"      # only the full run is a result
    reports.mkdir(parents=True, exist_ok=True)

    data = load(log=lambda m: print(m, flush=True))
    prep = data.prep
    forecasts = read_forecasts(folder)
    models = [m for m in ORDER if m in forecasts] + sorted(set(forecasts) - set(ORDER))
    if not models:
        raise SystemExit(f"no forecasts in {folder}")
    folds = make_folds()
    if args.tag != "full":                                              # a trial run is scored on the folds it has; the full run must have all eight
        present = set.intersection(*[set(frame["fold"]) for frame in forecasts.values()])
        folds = [f for f in folds if f.name in present]
        forecasts = {m: frame[frame["fold"].isin(present)].reset_index(drop=True) for m, frame in forecasts.items()}
    opened = prep.cases["opened_at"]
    window = np.zeros(len(opened), dtype=bool)
    for f in folds:
        window |= ((opened >= f.train_cutoff) & (opened < f.test_end)).to_numpy()
    in_windows = np.flatnonzero(window)
    complete = [m for m in models if len(forecasts[m]) == len(in_windows) and np.array_equal(forecasts[m]["row"].to_numpy(), in_windows)]
    partial = [m for m in models if m not in complete]
    if partial:
        print(f"NOT COMPLETE, left out of every table: {partial}", flush=True)
    models = complete
    assert opened.iloc[in_windows].max() < FINAL_HOLDOUT_START
    weeks = week_blocks(opened)
    status = data.status
    service = prep.cases["service_raw"].astype("object").fillna("unknown").to_numpy()
    in_population = {"all requests": np.ones(len(prep.cases), dtype=bool), "answered requests": status == "supported"}

    scores = {(m, tau): case_scores(forecasts[m], prep.outcomes, tau) for m in models for tau in CAPS}

    # ------------------------------------------------------------------ who is scored
    cohort_rows = []
    for tau in CAPS:
        y, known, closed = capped_outcome(prep.outcomes.iloc[in_windows], tau)
        groups = outcome_groups(prep.outcomes.iloc[in_windows], tau)
        for population, mask in in_population.items():
            use = known & mask[in_windows]
            row = {"cap_days": tau, "population": population, "requests_in_test_windows": int(mask[in_windows].sum()), "scored": int(use.sum()),
                   "too_recent_to_score": int((~known & mask[in_windows]).sum()), "closed_in_time": float(closed[use].mean()),
                   "handed_off": float((groups[use] == "handed off (never closed under this case)").mean()),
                   "still_open_after_cap": float((groups[use] == "still open after the cap").mean()),
                   "mean_capped_days": float(y[use].mean()), "median_capped_days": float(np.median(y[use])),
                   "first_opening_day": str(opened.iloc[in_windows][use].min().date()), "last_opening_day": str(opened.iloc[in_windows][use].max().date()),
                   "calendar_weeks": int(len(np.unique(weeks[in_windows][use])))}
            cohort_rows.append(row)
    cohorts = pd.DataFrame(cohort_rows)
    by_status = pd.DataFrame([{"cap_days": tau, "status_on_the_day": s, "scored": int(((status[in_windows] == s) & capped_outcome(prep.outcomes.iloc[in_windows], tau)[1]).sum())}
                              for tau in CAPS for s in ("supported", "limited", "unsupported")])
    by_status["share"] = by_status["scored"] / by_status.groupby("cap_days")["scored"].transform("sum")

    # ------------------------------------------------------------------ headline
    headline = []
    for tau in CAPS:
        for population, mask in in_population.items():
            for m in models:
                t = scores[(m, tau)]
                use = (t["known"] & mask[t["row"].to_numpy()]).to_numpy()
                y = t["capped_days"].to_numpy()[use]
                middle = error_summary(t["middle"].to_numpy()[use], y)
                row = {"cap_days": tau, "population": population, "model": m, "label": LABELS.get(m, m), "kind": kind_of(forecasts[m]), "cases": middle["cases"],
                       "mae_middle": middle["mae"], "median_ae_middle": middle["median_ae"], "rmse_middle": middle["rmse"], "bias_middle": middle["bias"],
                       "p90_abs_error_middle": middle["p90_abs_error"], "within_1d_middle": middle["within_1d"], "within_3d_middle": middle["within_3d"],
                       "distribution_score": float(t["distribution_score"].to_numpy()[use].mean())}
                if t["average"].notna().any():
                    average = error_summary(t["average"].to_numpy()[use], y)
                    row.update(mae_average=average["mae"], rmse_average=average["rmse"], bias_average=average["bias"])
                if t["high"].notna().any():
                    spread = range_summary(t["low"].to_numpy()[use], t["high"].to_numpy()[use], y, tau)
                    row.update({k: v for k, v in spread.items() if k != "cases"})
                    row.update(pinball_low=pinball(np.minimum(t["low"].to_numpy()[use], tau), y, 0.1), pinball_high=pinball(np.minimum(t["high"].to_numpy()[use], tau), y, 0.9))
                headline.append(row)
    headline = pd.DataFrame(headline)

    # ------------------------------------------------------------------ paired differences
    paired = []
    for reference in (ENSEMBLE, BASELINE):
        if reference not in models:
            continue
        for tau in CAPS:
            ref = scores[(reference, tau)]
            for population, mask in in_population.items():
                for m in models:
                    if m == reference:
                        continue
                    t = scores[(m, tau)]
                    use = (t["known"] & mask[t["row"].to_numpy()]).to_numpy()
                    y = t["capped_days"].to_numpy()[use]
                    blocks = weeks[t["row"].to_numpy()[use]]
                    for metric, mine, theirs in (
                        ("mae_middle", np.abs(t["middle"].to_numpy()[use] - y), np.abs(ref["middle"].to_numpy()[use] - y)),
                        ("distribution_score", t["distribution_score"].to_numpy()[use], ref["distribution_score"].to_numpy()[use]),
                    ):
                        boot = paired_block_bootstrap(mine, theirs, blocks)
                        paired.append({"cap_days": tau, "population": population, "metric": metric, "model": m, "reference": reference,
                                       "model_value": float(mine.mean()), "reference_value": float(theirs.mean()), "difference": boot["difference"],
                                       "ci_low": boot["ci_low"], "ci_high": boot["ci_high"], "relative_pct": 100.0 * boot["difference"] / float(theirs.mean()),
                                       "cases": boot["n_cases"], "calendar_weeks": boot["n_blocks"]})
    paired = pd.DataFrame(paired)

    # ------------------------------------------------------------------ yes or no at each horizon, and the product's primary metric
    answers = {m: yes_no(forecasts[m]) for m in models}
    horizon_rows, primary_rows, primary_loss = [], [], {}
    for m in models:
        rows = forecasts[m]["row"].to_numpy()
        labels = prep.labels.iloc[rows].reset_index(drop=True)
        probabilistic = kind_of(forecasts[m]) == "closing curve"
        for population, mask in in_population.items():
            keep = mask[rows]
            for h in HORIZONS:
                name = f"closed_within_{h}d"
                p = answers[m][name].to_numpy(); y = labels[name].to_numpy()
                known = ~np.isnan(y) & ~np.isnan(p) & keep
                row = {"population": population, "model": m, "label": LABELS.get(m, m), "horizon_days": h, "cases": int(known.sum()),
                       "reading": "probability from the curve" if probabilistic else "yes or no read off the number"}
                if known.sum():
                    row.update(observed_share=float(y[known].mean()), mean_forecast=float(p[known].mean()), brier=brier(p[known], y[known]))
                    if probabilistic:
                        fit = calibration_slope_intercept(p[known], y[known])
                        row.update(log_loss=log_loss(p[known], y[known]), calibration_gap=ece(p[known], y[known]), calibration_slope=fit["slope"])
                    else:
                        row.update(share_answered_yes=float(p[known].mean()), share_of_answers_wrong=float(np.mean(p[known] != y[known])))
                horizon_rows.append(row)
            loss = per_case_brier(answers[m], labels, PRIMARY)
            known = ~np.isnan(loss) & keep
            primary_rows.append({"population": population, "model": m, "label": LABELS.get(m, m), "cases": int(known.sum()), "primary_brier": float(loss[known].mean()),
                                 "reading": "probability from the curve" if probabilistic else "yes or no read off the number"})
            primary_loss[(m, population)] = (rows, loss, known)
    yes_no_table, primary = pd.DataFrame(horizon_rows), pd.DataFrame(primary_rows)
    for reference in (ENSEMBLE, BASELINE):
        if reference not in models:
            continue
        for population in POPULATIONS:
            rows, ref_loss, ref_known = primary_loss[(reference, population)]
            for m in models:
                if m == reference:
                    continue
                _, loss, known = primary_loss[(m, population)]
                both = known & ref_known
                boot = paired_block_bootstrap(loss[both], ref_loss[both], weeks[rows[both]])
                paired = pd.concat([paired, pd.DataFrame([{"cap_days": 7, "population": population, "metric": "primary_brier", "model": m, "reference": reference,
                                                           "model_value": float(loss[both].mean()), "reference_value": float(ref_loss[both].mean()),
                                                           "difference": boot["difference"], "ci_low": boot["ci_low"], "ci_high": boot["ci_high"],
                                                           "relative_pct": 100.0 * boot["difference"] / float(ref_loss[both].mean()),
                                                           "cases": boot["n_cases"], "calendar_weeks": boot["n_blocks"]}])], ignore_index=True)

    # ------------------------------------------------------------------ by fold, by what happened to the case, by service
    fold_rows, outcome_rows, service_rows = [], [], []
    for tau in CAPS:
        groups_all = outcome_groups(prep.outcomes, tau)
        for m in models:
            t = scores[(m, tau)]
            t = t[t["known"]]
            abs_error = np.abs(t["middle"].to_numpy() - t["capped_days"].to_numpy())
            frame = pd.DataFrame({"fold": t["fold"].to_numpy(), "abs_error": abs_error, "signed": t["middle"].to_numpy() - t["capped_days"].to_numpy(),
                                  "distribution_score": t["distribution_score"].to_numpy(), "service": service[t["row"].to_numpy()],
                                  "not_closed": ~t["closed_in_time"].to_numpy(), "capped_days": t["capped_days"].to_numpy(), "group": groups_all[t["row"].to_numpy()]})
            by = frame.groupby("fold", sort=True).agg(cases=("abs_error", "size"), mae_middle=("abs_error", "mean"), distribution_score=("distribution_score", "mean"),
                                                      share_not_closed_in_time=("not_closed", "mean")).reset_index()
            by.insert(0, "model", m); by.insert(0, "cap_days", tau); fold_rows.append(by)
            share = share_of_total_error(frame["abs_error"].to_numpy(), frame["group"].to_numpy())
            share["bias_middle"] = frame.groupby("group", sort=True)["signed"].mean().to_numpy()
            share["distribution_score"] = frame.groupby("group", sort=True)["distribution_score"].mean().to_numpy()
            share.insert(0, "model", m); share.insert(0, "cap_days", tau); outcome_rows.append(share)
            per = frame.groupby("service", sort=True).agg(cases=("abs_error", "size"), share_not_closed_in_time=("not_closed", "mean"), mean_capped_days=("capped_days", "mean"),
                                                          mae_middle=("abs_error", "mean"), bias_middle=("signed", "mean"),
                                                          distribution_score=("distribution_score", "mean")).reset_index()
            per = per[per["cases"] >= 300]
            per.insert(0, "model", m); per.insert(0, "cap_days", tau); service_rows.append(per)
    by_fold, by_outcome, by_service = (pd.concat(x, ignore_index=True) for x in (fold_rows, outcome_rows, service_rows))

    # ------------------------------------------------------------------ the original study's kind of score: cases that closed, nothing else
    closed_rows = []
    final = prep.outcomes
    for m in models:
        frame = forecasts[m]; rows = frame["row"].to_numpy()
        kind = kind_of(frame)
        if kind == "closing curve":
            guess = median_days(np.vstack(frame["cif"].to_numpy()).astype("float64")); note = "the curve's median; cases with no median within 90 days are left out"
        elif kind == "one number":
            guess = frame["pred_days"].to_numpy(dtype="float64"); note = "the number as given"
        else:
            guess = frame["middle_30"].to_numpy(dtype="float64"); note = "the middle estimate of the 30-day model, which cannot exceed 30"
        state = final["state"].to_numpy()[rows]; time = final["time_days"].to_numpy()[rows]
        use = (state == CLOSED) & (time <= 90.0) & ~np.isnan(guess)
        summary = error_summary(guess[use], time[use])
        closed_rows.append({"model": m, "label": LABELS.get(m, m), "cases": summary["cases"], "share_of_all_requests": float(use.mean()), "mae": summary["mae"],
                            "median_ae": summary["median_ae"], "rmse": summary["rmse"], "bias": summary["bias"], "forecast_used": note,
                            "warning": "cases that closed only: not live accuracy, and not comparable with the capped scores"})
    closed_only = pd.DataFrame(closed_rows)

    # ------------------------------------------------------------------ cost, and a check against the forecasts stored at selection time
    fits = pd.DataFrame()
    log_path = folder / "fits.jsonl"
    if log_path.exists():
        entries = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        log = pd.DataFrame([{"model": e["model"], "fold": e["fold"], "seconds": e["seconds"], "train_rows": e.get("train_rows", (e.get("cap30") or {}).get("train_rows")),
                             "rows_offered": e.get("rows_offered"), "free_memory_gb": (e.get("machine") or {}).get("free_memory_gb"), "at_utc": e["at_utc"],
                             "commit": (e.get("code") or {}).get("commit"), "calibration_rows_cap30": (e.get("cap30") or {}).get("calibration_rows"),
                             "coverage_before_adjustment_cap30": (e.get("cap30") or {}).get("coverage_before_adjustment"),
                             "coverage_before_adjustment_cap7": (e.get("cap7") or {}).get("coverage_before_adjustment")} for e in entries])
        log = log.drop_duplicates(["model", "fold"], keep="last")
        fits = log[log["model"].isin(models)].sort_values(["model", "fold"]).reset_index(drop=True)

    stored_rows = []
    stored_path = data_root().parent / "outputs" / "experiments" / "e4_strategies" / "predictions.parquet"
    if stored_path.exists():
        stored = pd.read_parquet(stored_path, columns=["model", "row", "cif"])
        for m in models:
            if kind_of(forecasts[m]) != "closing curve" or m not in set(stored["model"]):
                continue
            theirs = stored[stored["model"] == m].set_index("row").sort_index()
            mine = forecasts[m].set_index("row").sort_index()
            common = mine.index.intersection(theirs.index)
            gap = np.abs(np.vstack(mine.loc[common, "cif"].to_numpy()).astype("float64") - np.vstack(theirs.loc[common, "cif"].to_numpy()).astype("float64"))
            stored_rows.append({"model": m, "requests_compared": int(len(common)), "requests_in_this_run": int(len(mine)), "largest_difference": float(gap.max()),
                                "share_of_curve_points_differing_by_over_0.001": float((gap > 1e-3).mean())})
    stored_check = pd.DataFrame(stored_rows)

    # A second fit of the same folds from the same code, if one was made: python benchmarks/duration/run.py --tag recheck --folds ... --only ...
    repeat_rows = []
    if args.tag == "full" and (OUTPUTS / "recheck").is_dir():
        for model, again in read_forecasts(OUTPUTS / "recheck").items():
            if model not in forecasts:
                continue
            for fold_name, part in again.groupby("fold"):
                first = forecasts[model][forecasts[model]["fold"] == fold_name].set_index("row").sort_index()
                second = part.set_index("row").sort_index()
                if not first.index.equals(second.index):
                    continue
                if "cif" in second.columns:
                    gap = np.abs(np.vstack(first["cif"].to_numpy()).astype("float64") - np.vstack(second["cif"].to_numpy()).astype("float64"))
                else:
                    columns = [c for c in second.columns if c != "fold"]
                    gap = np.abs(first[columns].to_numpy(dtype="float64") - second[columns].to_numpy(dtype="float64"))
                repeat_rows.append({"model": model, "fold": fold_name, "requests": int(len(second)), "largest_difference": float(np.nanmax(gap)),
                                    "share_of_values_identical": float(np.mean(gap == 0.0))})
    repeat_check = pd.DataFrame(repeat_rows)

    # ------------------------------------------------------------------ write
    tables = {"headline": headline, "paired_differences": paired, "yes_no_by_horizon": yes_no_table, "primary_metric": primary, "by_fold": by_fold,
              "by_outcome": by_outcome, "by_service": by_service, "by_status": by_status, "closed_cases_only": closed_only, "cohorts": cohorts, "fits": fits,
              "stored_forecast_check": stored_check, "repeat_check": repeat_check}
    for name, table in tables.items():
        if len(table):
            table.to_csv(reports / f"{name}.csv", index=False, lineterminator="\n")
    summary = {
        "what": "Duration benchmark on development data: the original regression approach, a strong regression baseline, the selected survival ensemble "
                "and the statistical service baseline, on identical requests, inputs and time splits",
        "not_comparable_with": "the published 2.669 days (legacy cases of 2023 and 2024 that closed within 90 days, one split, inputs not available at prediction time)",
        "tag": args.tag, "snapshot_id": data.manifest["snapshot_id"], "snapshot_content_hash": data.manifest["content_hash"], "build_id": data.build["build_id"],
        "development_end": str(FINAL_HOLDOUT_START), "latest_opening_day_scored": str(opened.iloc[in_windows].max().date()), "reserved_period_rows_read": 0,
        "folds": [f.name for f in folds], "requests_in_test_windows": int(len(in_windows)), "models_scored": models, "models_incomplete": partial,
        "scored_by_code": git_revision(),
        "fitted_by_code": sorted(set(fits["commit"].dropna())) if len(fits) else [],
        "headline": {f"cap{tau}": {population: {m: {k: (None if pd.isna(v) else round(float(v), 4)) for k, v in
                                                       headline[(headline["cap_days"] == tau) & (headline["population"] == population) & (headline["model"] == m)]
                                                       [["cases", "mae_middle", "median_ae_middle", "rmse_middle", "bias_middle", "distribution_score"]].iloc[0].items()}
                                                   for m in models if m in THE_FOUR} for population in POPULATIONS} for tau in CAPS},
    }
    (reports / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n")

    # ------------------------------------------------------------------ print
    show = ["label", "cases", "mae_middle", "median_ae_middle", "rmse_middle", "bias_middle", "rmse_average", "bias_average", "distribution_score", "coverage", "claimed_coverage",
            "mean_width_days"]
    for tau in CAPS:
        for population in POPULATIONS:
            part = headline[(headline["cap_days"] == tau) & (headline["population"] == population)]
            print(f"\nCAP {tau} DAYS, {population.upper()}"); print(part[[c for c in show if c in part.columns]].round(3).to_string(index=False))
    print("\nWHO IS SCORED"); print(cohorts.round(4).to_string(index=False))
    print("\nPRIMARY METRIC OF THE PRODUCT (mean Brier score over 1, 3 and 7 days)"); print(primary.round(4).to_string(index=False))
    print("\nPAIRED DIFFERENCES AGAINST THE ENSEMBLE (negative = the model is better)")
    print(paired[paired["reference"] == ENSEMBLE][["cap_days", "population", "metric", "model", "difference", "ci_low", "ci_high", "relative_pct", "calendar_weeks"]].round(4).to_string(index=False))
    print("\nCLOSED CASES ONLY (the original study's kind of score; NOT live accuracy)"); print(closed_only[["label", "cases", "share_of_all_requests", "mae", "median_ae", "rmse", "bias"]].round(3).to_string(index=False))
    if len(stored_check):
        print("\nAGAINST THE FORECASTS STORED WHEN THE MODEL WAS SELECTED"); print(stored_check.to_string(index=False))
    if len(repeat_check):
        print("\nA SECOND FIT OF THE SAME FOLDS AGAINST THE FULL RUN"); print(repeat_check.to_string(index=False))
    print(f"\ntables in {reports}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
