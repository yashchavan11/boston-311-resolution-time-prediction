"""Winter services: do more winters of history forecast the next winter better?

PROTOCOL, written and committed before this script was first run.

Why this script exists
    The question "can older history improve forecasts for winter
    services?" cannot be answered on the development folds. They forecast
    new-system requests opened from 3 August to 22 November 2026, and the
    new system holds one snow request. No amount of care in the main
    comparison can measure a season it does not contain.

What can be measured instead
    The legacy system saw fourteen winters. For each of eight past
    winters, a model is fitted on 1 December with nothing but legacy
    history, as it was known that morning, and forecasts the winter-service
    requests opened from 1 December to 31 March. The only thing varied is
    how far back the training history reaches.

What this does NOT show
    Whether any of it carries over to the new system. The two systems
    close cases at different speeds in the first half day
    (docs/product/experiments.md), and no winter request has gone through
    the new one. A gain here is a reason to expect older winters to be
    useful. It is not a measurement of the product.

Winter services
    Mapped services with at least 60% of their legacy requests of
    2015-2022 opened from December to March (study.service_calendar; 33%
    would be no seasonality). The list is computed from opening dates.

Winters
    Training dates 1 December 2017 to 1 December 2024. Earlier winters are
    left out because a 4-year and an all-years history hardly differ
    before 2017. The winter of 2025-26 is left out because the existing
    reliability rule dates the breakdown of snow-plowing closure recording
    to January 2026. A request is scored only if its own record passes the
    safeguards: Insufficient Heat is scored from the winter of 2021-22 on,
    because before 2021 its closure kinds cannot be read.

Models, as in the final evaluation of the product
    counting   one closing curve per service, recounted at every daily
               publication from the cases inside the window
    trees      the release model's trees, fitted once on 1 December and
               held for the four months (legacy cases only, so there is no
               source-system input)
    blend      the average of the two

History windows, counted back from the training date
    1y                  one year
    4y                  four years: the reach of the release window (January 2023 to November 2026)
    7y                  seven years: the reach of "from 2020"
    all                 everything since July 2011
    all_decay_2y        everything, each case weighted by age (the weight halves every two years)
    4y_older_as_priors  trees only: rows of the last four years, plus ten inputs taken from the reliable cases
                        older than that (long-run closing shares and calendar-month differences per service)

Reference and measure
    Reference: 4y. Measure: mean Brier score over the 1-, 3- and 7-day
    questions on winter-service requests, pooled over the eight winters,
    with a paired bootstrap over calendar weeks. One seed (42).

Run:  python benchmarks/history_ablation/winter_backtest.py [--threads 16]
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

from b311.asof import as_of
from b311.config import FINAL_HOLDOUT_START
from b311.evaluate import horizon_scores, per_case_brier
from b311.features import information_cutoff
from b311.models import N_BINS, EmpiricalCurve, bin_counts
from b311.pooled import LegacyHistory
from b311.stats import paired_block_bootstrap, week_blocks
from b311.target import cumulative_incidence, horizon_columns, horizon_labels, outcome_frame
from benchmarks.history_ablation.study import (
    EARLIEST, OUTPUTS, REPORTS, LegacyFull, age_weights, build_lock, fit_trees, legacy_rows, load_study_data, machine_load, older_block_tables,
    prior_features, process_memory_gb, request_frame, service_calendar, to_inputs,
)

WINTERS = list(range(2017, 2025))
WINTER_SHARE = 0.60
REFERENCE = "4y"
LOOKBACK_DAYS = {"1y": 365, "4y": 1461, "7y": 2557, "all": None, "all_decay_2y": None, "4y_older_as_priors": 1461}
HALF_LIFE = {"all_decay_2y": 730.0}
PRIMARY = (1, 3, 7)
PRIOR_CASES = 20.0


def window_start(cutoff: pd.Timestamp, variant: str) -> pd.Timestamp:
    days = LOOKBACK_DAYS[variant]
    return EARLIEST if days is None else cutoff - pd.Timedelta(days=days)


def subset(full: LegacyFull, positions: np.ndarray) -> LegacyFull:
    history = LegacyHistory(full.history.cases.iloc[positions].reset_index(drop=True), full.history.features.iloc[positions].reset_index(drop=True),
                            full.history.trusted_until.iloc[positions].reset_index(drop=True), {})
    return LegacyFull(history, full.meta.iloc[positions].reset_index(drop=True))


def counting_curves(outcomes, services, weights, overall_closed, overall_competing):
    """EmpiricalCurve's formula with the all-services curve supplied: a service is pulled toward it as if 20 typical cases were added."""
    out = {}
    counts = bin_counts(outcomes, services, weights)
    for group, table in counts.groupby(level=0):
        t = table.droplevel(0).reindex(range(N_BINS)).fillna(0.0)
        n = t["at_risk"].to_numpy()
        out[group] = ((t["closed"].to_numpy() + PRIOR_CASES * overall_closed) / (n + PRIOR_CASES),
                      (t["competing"].to_numpy() + PRIOR_CASES * overall_competing) / (n + PRIOR_CASES))
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--winters", nargs="*", type=int, default=None)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args(argv)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
    data = load_study_data()
    full = data.full
    cases, meta = full.history.cases, full.meta
    opened = cases["opened_at"]
    services = full.history.features["service"].astype("object").to_numpy()
    calendar = service_calendar(full)
    winter_services = calendar.loc[calendar["december_to_march_share"] >= WINTER_SHARE, "service"].tolist()
    print(f"winter services: {winter_services}", flush=True)
    out_dir = OUTPUTS / "winter"; out_dir.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    calendar[calendar["december_to_march_share"] >= WINTER_SHARE].round(4).to_csv(REPORTS / "winter_services.csv", index=False)
    is_winter_service = np.isin(services, winter_services)
    usable_label = meta["passes_recording_checks"].to_numpy() & ~meta["inconsistent_dates"].to_numpy()
    winter_full = subset(full, np.flatnonzero(is_winter_service))
    winter_services_of = winter_full.history.features["service"].astype("object").to_numpy()
    inputs = to_inputs(full.history.features)
    design_rows = []

    for year in (args.winters or WINTERS):
        if args.score_only:
            break
        cutoff = pd.Timestamp(f"{year}-12-01"); end = pd.Timestamp(f"{year + 1}-04-01")
        test = np.flatnonzero(is_winter_service & usable_label & (opened >= cutoff).to_numpy() & (opened < end).to_numpy())
        if len(test) == 0:
            continue
        test_cases = cases.iloc[test]
        watch = full.history.trusted_until.iloc[test].clip(upper=FINAL_HOLDOUT_START); watch.index = test_cases.index
        final = outcome_frame(as_of(test_cases, FINAL_HOLDOUT_START), watch).reset_index(drop=True)
        labels = horizon_labels(final)
        test_services = services[test]
        frames = []
        for variant in LOOKBACK_DAYS:
            target = out_dir / f"{year}_{variant}.parquet"
            if target.exists():
                continue
            start = window_start(cutoff, variant)
            before = machine_load()
            # Trees: fitted once, on what was known on 1 December.
            train_rows, train_y = legacy_rows(full, cutoff, start)
            weights = age_weights(opened.iloc[train_rows], cutoff, HALF_LIFE[variant]) if variant in HALF_LIFE else None
            fit_inputs = inputs
            if variant == "4y_older_as_priors":
                older_rows, older_y = legacy_rows(full, cutoff, EARLIEST, reliable_only=True, end=start)
                tables = older_block_tables(services[older_rows], opened.iloc[older_rows].reset_index(drop=True), older_y)
                fit_inputs = to_inputs(full.history.features, extra=prior_features(services, opened, *tables))
            model, info = fit_trees(fit_inputs, train_rows, train_y, new_weights=weights, seed=42, num_threads=args.threads, lock=build_lock(), with_flag=False)
            trees = model.predict_cif(request_frame(fit_inputs, test, False))
            # Counting: recounted at every daily publication. The all-services curve it leans on is the one of the training date.
            everything = EmpiricalCurve(group_column=None).fit(None, train_y, weights)
            counting = np.zeros_like(trees)
            started = time.time()
            if variant != "4y_older_as_priors":
                cutoff_of = information_cutoff(test_cases["opened_at"]).to_numpy()
                for moment in np.unique(cutoff_of):
                    moment = pd.Timestamp(moment)
                    rows_then, y_then = legacy_rows(winter_full, moment, window_start(moment, variant))
                    w_then = age_weights(winter_full.history.cases["opened_at"].iloc[rows_then], moment, HALF_LIFE[variant]) if variant in HALF_LIFE else None
                    curves = counting_curves(y_then, winter_services_of[rows_then], w_then, everything.overall_closed, everything.overall_competing) if len(rows_then) else {}
                    here = np.flatnonzero(cutoff_of == np.datetime64(moment))
                    closed = np.tile(everything.overall_closed, (len(here), 1)); competing = np.tile(everything.overall_competing, (len(here), 1))
                    for service in np.unique(test_services[here]):
                        if service in curves:
                            pick = test_services[here] == service
                            closed[pick], competing[pick] = curves[service]
                    counting[here] = cumulative_incidence(closed, competing)
            counting_seconds = time.time() - started
            frame = pd.DataFrame({"winter": year, "variant": variant, "row": test, "service": test_services,
                                  "opened_at": test_cases["opened_at"].to_numpy(), "trees": list(trees.astype("float32")),
                                  "counting": list(counting.astype("float32")) if variant != "4y_older_as_priors" else None})
            for column in labels.columns:
                frame[column] = labels[column].to_numpy()
            tmp = target.with_suffix(".parquet.tmp"); frame.to_parquet(tmp, index=False); tmp.replace(target)
            snow_in_window = int(np.isin(services[train_rows], winter_services).sum())
            cost = {"winter": year, "variant": variant, **info, "training_cases": int(len(train_rows)), "winter_service_cases_in_training": snow_in_window,
                    "requests_forecast": int(len(test)), "counting_seconds": counting_seconds, "process_peak_memory_gb": process_memory_gb()["peak_gb"],
                    "cpu_busy_pct_before": before["cpu_busy_pct"], "free_memory_gb_before": before["free_memory_gb"]}
            with open(OUTPUTS / "costs_winter.jsonl", "a", encoding="utf-8") as handle:
                handle.write(json.dumps(cost, default=str) + "\n")
            print(f"  winter {year}-{str(year + 1)[2:]}  {variant:20s} training cases {len(train_rows):>9,} (winter services {snow_in_window:>6,})  "
                  f"requests {len(test):>6,}  trees {info['train_seconds']:6.1f}s  counting {counting_seconds:5.1f}s", flush=True)

    # ------------------------------------------------------------------ scoring
    files = sorted(out_dir.glob("*.parquet"))
    if not files:
        return 0
    everything = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    label_columns = [c for c in everything.columns if c.startswith("closed_within_")]
    reference = everything[everything["variant"] == REFERENCE].set_index(["winter", "row"]).sort_index()
    base_index = reference.index
    labels = reference[label_columns].reset_index(drop=True)
    blocks = week_blocks(pd.Series(pd.to_datetime(reference["opened_at"].to_numpy())))
    winter_of = base_index.get_level_values("winter").to_numpy(); service_of = reference["service"].to_numpy()

    def curves(variant, family):
        part = everything[everything["variant"] == variant].set_index(["winter", "row"]).reindex(base_index)
        if part["trees"].isna().any():
            return None
        trees = np.vstack(part["trees"].to_numpy()).astype("float64")
        if family == "trees":
            return trees
        if part["counting"].isna().any():
            return None
        counting = np.vstack(part["counting"].to_numpy()).astype("float64")
        return counting if family == "counting" else (trees + counting) / 2.0

    losses, scores, calibration = {}, [], []
    for family in ("blend", "trees", "counting"):
        for variant in LOOKBACK_DAYS:
            cif = curves(variant, family)
            if cif is None:
                continue
            pred = horizon_columns(cif)
            loss = per_case_brier(pred, labels, PRIMARY)
            losses[(family, variant)] = loss
            known = ~np.isnan(loss)
            row = {"family": family, "window": variant, "requests": int(known.sum()), "primary_brier": float(loss[known].mean())}
            for h in (1, 3, 7, 14, 30):
                one = per_case_brier(pred, labels, (h,)); row[f"brier_{h}d"] = float(np.nanmean(one))
            scores.append(row)
            cal = horizon_scores(pred, labels); cal.insert(0, "window", variant); cal.insert(0, "family", family); calibration.append(cal)
    scores = pd.DataFrame(scores)
    scores.to_csv(REPORTS / "winter_scores.csv", index=False)
    pd.concat(calibration, ignore_index=True).to_csv(REPORTS / "winter_calibration.csv", index=False)

    paired = []
    scopes = [("all winters, all winter services", np.ones(len(base_index), dtype=bool))]
    scopes += [(f"service: {s}", service_of == s) for s in sorted(set(service_of))]
    scopes += [(f"winter {y}-{str(y + 1)[2:]}", winter_of == y) for y in sorted(set(winter_of))]
    for (family, variant), loss in losses.items():
        if variant == REFERENCE or (family, REFERENCE) not in losses:
            continue
        base = losses[(family, REFERENCE)]
        for scope, mask in scopes:
            known = ~np.isnan(loss) & ~np.isnan(base) & mask
            if known.sum() < 100:
                continue
            result = paired_block_bootstrap(loss[known], base[known], blocks[known])
            paired.append({"family": family, "window": variant, "reference": REFERENCE, "scope": scope, "requests": int(known.sum()), "brier": float(loss[known].mean()),
                           "reference_brier": float(base[known].mean()), **{k: result[k] for k in ("difference", "ci_low", "ci_high", "n_blocks", "share_of_resamples_below_zero")},
                           "relative_change_pct": 100.0 * result["difference"] / float(base[known].mean())})
    paired = pd.DataFrame(paired)
    paired.to_csv(REPORTS / "winter_paired_differences.csv", index=False)

    design = []
    cost_path = OUTPUTS / "costs_winter.jsonl"
    if cost_path.exists():
        costs = pd.DataFrame([json.loads(line) for line in cost_path.read_text(encoding="utf-8").splitlines() if line.strip()]).drop_duplicates(["winter", "variant"], keep="last")
        design = costs[["winter", "variant", "training_cases", "winter_service_cases_in_training", "requests_forecast", "training_rows", "train_seconds", "counting_seconds",
                        "process_peak_memory_gb", "threads", "cpu_busy_pct_before"]]
        design.to_csv(REPORTS / "winter_design_and_costs.csv", index=False)
    counts = pd.crosstab(pd.Series(winter_of, name="winter starting December"), pd.Series(service_of, name="service"))
    counts.to_csv(REPORTS / "winter_requests_scored.csv")

    print("\nREQUESTS SCORED, BY WINTER AND SERVICE"); print(counts.to_string())
    print("\nWINTER SERVICES IN THE LEGACY SYSTEM: SCORES"); print(scores.round(5).to_string(index=False))
    print("\nDIFFERENCE FROM THE 4-YEAR WINDOW (negative: the window is better)")
    print(paired[paired["scope"].str.startswith(("all winters", "service"))].round(5).to_string(index=False))
    print("\nBY WINTER (blend)"); print(paired[(paired["family"] == "blend") & paired["scope"].str.startswith("winter")].pivot(index="scope", columns="window", values="difference").round(4).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
