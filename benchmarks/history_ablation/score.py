"""Score the historical-data ablation and apply the decision rule.

PROTOCOL. Everything in this section was written and committed before any
comparison between history windows had been run.

Question
    The release configuration trains on mapped legacy cases opened since
    January 2023 (568,271 of 3,494,678). Would more legacy history give
    better forecasts for new-system requests?

Requests
    The 57,721 new-system requests in the test windows of the eight
    development folds whose 1-, 3- and 7-day answers are known. They are
    the requests the release model was chosen on. Nothing opened on or
    after 23 November 2026 is read, and no closure recorded from that day.

Measure
    Primary: mean Brier score over the 1-, 3- and 7-day questions. A
    difference between two models is paired on the same requests and
    judged by a bootstrap over calendar weeks (b311.stats).

What is compared
    One model design, the release model's, with only the legacy rows
    changed (benchmarks/history_ablation/run_trees.py lists the windows):
    "blend" = the average of the time-slot counting curve, which uses no
    legacy history and is therefore the same in every window, and trees
    fitted on new-system cases plus that window's legacy cases. The blend
    is the primary object because it is what would be released. The trees
    alone, and a counting curve that starts from legacy priors
    (run_counting.py), are reported beside it.

Reference
    ``from_2023``: the release window, with the state of the legacy system
    counted over the whole history, so that a legacy case has the same
    inputs in every window. ``from_2023_release`` re-runs the release
    configuration exactly; the two are compared first, and if they differ
    by more than the tie margin of the rule both are shown as references.

Two stages, to bound the computing
    Stage 1: one seed (42) for every window.
    Stage 2: seeds 43 and 44 as well, forecasts averaged over the three
    seeds, for the reference, for ``new_only``, and for every window whose
    stage-1 blend is at least 0.5% better than the reference or has an
    interval entirely below zero. A window that is not better at stage 1
    cannot pass the rule, so it is reported from one seed and labelled so.

The rule
    A window is a SUPPORTED IMPROVEMENT if all of these hold for its blend
    against the reference blend:
    1. the paired difference in the primary metric has a 95% week-block
       interval entirely below zero, at stage 1 and again on the
       seed-averaged forecasts;
    2. it is better in at least 6 of the 8 folds;
    3. its calibration gap is at most 0.02 and its calibration slope is
       between 0.85 and 1.15 at each of 1, 3 and 7 days (the limits the
       release model was chosen under);
    4. it is not worse at 30 days and not worse on the requests the
       product answers (neither interval entirely above zero).
    A supported improvement is WORTH ITS COST if, in addition,
    5. the gain is at least 1% of the reference's primary metric, or at
       least 5% with an interval below zero on one of the three groups
       named below, with no supported loss on the other two or overall;
    6. a candidate can still be trained inside the serving budget of the
       evaluation plan (30 minutes on a 4-core machine).
    If no window is worth its cost, the release window stays. Between two
    windows that cannot be told apart the shorter one is kept: every extra
    year has to be downloaded, verified, mapped and defended.

    Why 1%: two fits of the same trees that differ only in their random
    seed differed by about 0.35% in round 1 of the experiments. 1% is
    three times that, and half of the 2% a new model had to gain on the
    reference model to be chosen.

Groups named in advance
    young services      under 30 days of new-system history when the request arrives
    rare services       30 days or more of history, and fewer than 100 cases in the 56 days before the request
    seasonal services   services whose three busiest consecutive calendar months held at least 40% of a year's
                        legacy requests in 2015-2022 (25% would be no seasonality). The list is computed from
                        opening dates alone and written to seasonal_services.csv

Seven windows against one reference
    With seven comparisons, at least one interval clears zero by chance
    alone in about one study out of six. That is why the rule also asks
    for 6 of 8 folds and a second look on averaged seeds, and why a group
    result only counts for the three groups above.

What this design cannot measure
    Winter. The test windows run from 3 August to 22 November 2026 and the
    new system holds one snow request. benchmarks/history_ablation/
    winter_backtest.py asks a narrower question that can be measured, in
    the legacy system only.

Run:  python benchmarks/history_ablation/score.py
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.config import FINAL_HOLDOUT_START, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, SUPPORT_MONTH_OLD_CASES
from b311.evaluate import horizon_scores, interval_scores, per_case_brier
from b311.experiments import make_folds
from b311.features import daily_cutoffs, information_cutoff, support_status, support_table
from b311.stats import paired_block_bootstrap, week_blocks
from b311.target import horizon_columns
from benchmarks.history_ablation.study import OUTPUTS, REPORTS, data_root, load_study_data, service_calendar

REFERENCE = "from_2023"
ALTERNATIVES = ["new_only", "from_2020", "from_2015", "all_years", "all_reliable", "all_reliable_decay_2y", "older_as_priors"]
SENSITIVITY = ["from_2023_release", "all_reliable_decay_1y", "all_reliable_decay_4y", "older_as_priors_new_rows"]
EXPLORATORY = ["all_reliable_age_input"]      # added after the comparison had been scored; reported, never judged by the rule
SEEDS = (42, 43, 44)
PRIMARY = (1, 3, 7)
MIN_FOLDS_BETTER = 6
CALIBRATION_GAP_LIMIT, SLOPE_LOW, SLOPE_HIGH = 0.02, 0.85, 1.15
MIN_GAIN_PCT, MIN_GROUP_GAIN_PCT, REPLICATION_TRIGGER_PCT = 1.0, 5.0, 0.5
SEASONAL_SHARE = 0.40
TRAINING_BUDGET_MINUTES_ON_4_CORES = 30.0
STORED = {  # forecasts stored when the release model was selected: name here -> name there
    "trees:from_2023_release": "gbm_joint_flag", "trees:new_only": "gbm_new_only", "blend:from_2023_release": "blend_slot_curve_joint_gbm",
    "slot_curve": "curve_daily_time_slot", "service_curve": "service_curve_daily", "slot_curve_prior_from_2023": "curve_daily_slot_translated",
}


# ---------------------------------------------------------------------------
# Loading forecasts
# ---------------------------------------------------------------------------

def read_trees(folds, tag: str) -> Dict[tuple, pd.DataFrame]:
    """Forecasts per (window, seed), only where every fold is present."""
    out = {}
    base = OUTPUTS / tag
    if not base.exists():
        return out
    for variant_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        for seed_dir in sorted(variant_dir.glob("seed*")):
            files = [seed_dir / f"{f.name}.parquet" for f in folds]
            if all(f.exists() for f in files):
                out[(variant_dir.name, int(seed_dir.name[4:]))] = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return out


def curves_of(frame: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    indexed = frame.set_index("row")
    if not indexed.index.is_unique or len(indexed) != len(rows):
        raise ValueError("a model does not forecast every request exactly once")
    return np.vstack(indexed.loc[rows, "cif"].to_numpy()).astype("float64")


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

class Scorer:
    def __init__(self, prep, rows: np.ndarray, fold_of: np.ndarray):
        self.prep, self.rows, self.fold_of = prep, rows, fold_of
        self.labels = prep.labels.iloc[rows].reset_index(drop=True)
        self.outcomes = prep.outcomes.iloc[rows].reset_index(drop=True)
        self.blocks = week_blocks(prep.cases["opened_at"].iloc[rows].reset_index(drop=True))
        self.loss: Dict[tuple, np.ndarray] = {}
        self.curves: Dict[str, np.ndarray] = {}

    def add(self, name: str, cif: np.ndarray) -> None:
        self.curves[name] = cif

    def per_case(self, name: str, horizons=PRIMARY) -> np.ndarray:
        key = (name, tuple(horizons))
        if key not in self.loss:
            self.loss[key] = per_case_brier(horizon_columns(self.curves[name]), self.labels, horizons)
        return self.loss[key]

    def mean(self, name: str, mask: Optional[np.ndarray] = None, horizons=PRIMARY) -> Dict[str, float]:
        loss = self.per_case(name, horizons)
        known = ~np.isnan(loss) if mask is None else (~np.isnan(loss) & mask)
        return {"cases": int(known.sum()), "brier": float(loss[known].mean()) if known.any() else float("nan")}

    def paired(self, name: str, reference: str, mask: Optional[np.ndarray] = None, horizons=PRIMARY, min_cases: int = 100) -> Optional[Dict[str, float]]:
        a, b = self.per_case(name, horizons), self.per_case(reference, horizons)
        known = ~np.isnan(a) & ~np.isnan(b)
        if mask is not None:
            known &= mask
        if known.sum() < min_cases:
            return None
        out = paired_block_bootstrap(a[known], b[known], self.blocks[known])
        reference_value = float(b[known].mean())
        out.update(brier=float(a[known].mean()), reference_brier=reference_value, relative_change_pct=100.0 * out["difference"] / reference_value)
        return out

    def folds_better(self, name: str, reference: str) -> int:
        a, b = self.per_case(name), self.per_case(reference)
        known = ~np.isnan(a) & ~np.isnan(b)
        frame = pd.DataFrame({"fold": self.fold_of[known], "a": a[known], "b": b[known]}).groupby("fold").mean()
        return int((frame["a"] < frame["b"]).sum())

    def by_fold(self, name: str) -> pd.Series:
        loss = self.per_case(name); known = ~np.isnan(loss)
        return pd.Series(loss[known]).groupby(self.fold_of[known]).mean()

    def calibration(self, name: str, mask: Optional[np.ndarray] = None) -> pd.DataFrame:
        pred = horizon_columns(self.curves[name]); labels = self.labels
        if mask is not None:
            pred, labels = pred[mask].reset_index(drop=True), labels[mask].reset_index(drop=True)
        return horizon_scores(pred, labels)

    def ranges(self, name: str, tau: float) -> Dict[str, float]:
        return interval_scores(self.curves[name], self.outcomes, tau)


def request_groups(prep, full, rows: np.ndarray) -> Dict[str, np.ndarray]:
    """Groups of requests, each decided from what was known when the request arrived."""
    dev = prep.cases
    service = dev["service_raw"].astype("object").fillna("unknown")
    support = support_table(dev.assign(service_raw=service), daily_cutoffs(dev["opened_at"].min(), FINAL_HOLDOUT_START))
    at_request = support.reindex(pd.MultiIndex.from_arrays([information_cutoff(dev["opened_at"]), service])).fillna(0.0)
    at_request.index = dev.index
    status = support_status(at_request, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, month_old_cases=SUPPORT_MONTH_OLD_CASES).to_numpy()[rows]
    history_days = np.nan_to_num(prep.features["svc_history_days"].to_numpy(), nan=0.0)[rows]
    recent_cases = np.nan_to_num(prep.features["svc_n_1d"].to_numpy(), nan=0.0)[rows]
    month = dev["opened_at"].dt.to_period("M").astype(str).to_numpy()[rows]
    seasonal = seasonal_services(full)
    service_at = service.to_numpy()[rows]
    groups = {
        "all requests": np.ones(len(rows), dtype=bool),
        "answered by the product (supported)": status == "supported", "limited": status == "limited", "unsupported": status == "unsupported",
        "young services (under 30 days of history)": history_days < 30,
        "service history 30 to 90 days": (history_days >= 30) & (history_days < 90), "service history over 90 days": history_days >= 90,
        "rare services (30+ days of history, under 100 recent cases)": (history_days >= 30) & (recent_cases < 100),
        "common services (30+ days of history, 100+ recent cases)": (history_days >= 30) & (recent_cases >= 100),
        "seasonal services": np.isin(service_at, seasonal["service"].to_numpy()),
    }
    for value in sorted(set(month)):
        groups[f"opened in {value}"] = month == value
    return groups


def seasonal_services(full) -> pd.DataFrame:
    """Services whose legacy requests of 2015-2022 bunch into three consecutive calendar months. Opening dates only."""
    calendar = service_calendar(full)
    return calendar[calendar["busiest_three_months_share"] >= SEASONAL_SHARE].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trees-tag", default="trees")
    parser.add_argument("--counting-tag", default="counting")
    parser.add_argument("--folds", nargs="*", default=None, help="score a subset of folds (for a trial run; reports go to a trial folder)")
    args = parser.parse_args(argv)
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
    data = load_study_data()
    prep, full = data.prep, data.full
    all_folds = make_folds()
    folds = [f for f in all_folds if args.folds is None or f.name in args.folds]
    trial = len(folds) != len(all_folds)
    reports = REPORTS / "trial" if trial else REPORTS
    reports.mkdir(parents=True, exist_ok=True)
    opened = prep.cases["opened_at"]
    fold_name = pd.Series("", index=prep.cases.index, dtype="object")
    for fold in folds:
        fold_name[(opened >= fold.train_cutoff) & (opened < fold.test_end)] = fold.name
    rows = np.flatnonzero((fold_name != "").to_numpy())
    scorer = Scorer(prep, rows, fold_name.to_numpy()[rows])

    counting = {}
    for path in sorted((OUTPUTS / args.counting_tag).glob("*.parquet")):
        frame = pd.read_parquet(path)
        frame = frame[frame["fold"].isin([f.name for f in folds])]
        if frame["row"].nunique() == len(rows):
            counting[path.stem] = frame
            scorer.add(path.stem, curves_of(frame, rows))
    trees = read_trees(folds, args.trees_tag)
    windows = sorted({name for name, _ in trees})
    seeds_of = {name: sorted(seed for n, seed in trees if n == name) for name in windows}
    tree_curves = {key: curves_of(frame, rows) for key, frame in trees.items()}
    del trees
    have_slot = "slot_curve" in scorer.curves
    for name in windows:
        first = tree_curves[(name, seeds_of[name][0])]
        scorer.add(f"trees:{name}", first)
        if have_slot:
            scorer.add(f"blend:{name}", (scorer.curves["slot_curve"] + first) / 2.0)
        if all(seed in seeds_of[name] for seed in SEEDS):
            averaged = np.mean([tree_curves[(name, seed)] for seed in SEEDS], axis=0)
            scorer.add(f"trees3:{name}", averaged)
            if have_slot:
                scorer.add(f"blend3:{name}", (scorer.curves["slot_curve"] + averaged) / 2.0)
        for seed in seeds_of[name]:
            scorer.add(f"trees:{name}:seed{seed}", tree_curves[(name, seed)])
            if have_slot:
                scorer.add(f"blend:{name}:seed{seed}", (scorer.curves["slot_curve"] + tree_curves[(name, seed)]) / 2.0)
    groups = request_groups(prep, full, rows)
    supported = groups["answered by the product (supported)"]
    print(f"requests forecast {len(rows):,}; with 1-, 3- and 7-day answers {scorer.mean(next(iter(scorer.curves)))['cases']:,}; "
          f"windows {windows}; seeds {seeds_of}; counting models {sorted(counting)}", flush=True)

    def family(name):
        return name.split(":")[0] if ":" in name else "counting"

    def window(name):
        return name.split(":")[1] if ":" in name else name

    headline = [n for n in scorer.curves if ":seed" not in n]

    # 1. Do the forecasts stored when the release model was selected come back?
    stored_path = data_root().parent / "outputs" / "experiments" / "e4_strategies" / "predictions.parquet"
    if stored_path.exists() and not trial:
        stored = pd.read_parquet(stored_path, columns=["model", "row", "cif"])
        check = []
        for ours, theirs in STORED.items():
            if ours in scorer.curves:
                part = stored[stored["model"] == theirs].set_index("row")
                then = np.vstack(part.loc[rows, "cif"].to_numpy()).astype("float64")
                scorer.add(f"stored:{theirs}", then)
                check.append({"study_model": ours, "stored_model": theirs, "largest_gap_in_any_forecast": float(np.abs(scorer.curves[ours] - then).max()),
                              "primary_brier_study": scorer.mean(ours)["brier"], "primary_brier_stored": scorer.mean(f"stored:{theirs}")["brier"]})
        del stored
        check = pd.DataFrame(check)
        check.to_csv(reports / "reproduction_of_release_forecasts.csv", index=False)
        print("\nFORECASTS STORED WHEN THE RELEASE MODEL WAS SELECTED, AGAINST THIS STUDY'S RE-RUN"); print(check.round(6).to_string(index=False))

    # 2. Scores.
    table = []
    for name in headline:
        if name.startswith("stored:"):
            continue
        row = {"model": name, "family": family(name), "window": window(name), "seeds": 3 if family(name).endswith("3") else 1}
        row.update({"cases": scorer.mean(name)["cases"], "primary_brier": scorer.mean(name)["brier"]})
        for h in (1, 3, 7, 14, 30):
            row[f"brier_{h}d"] = scorer.mean(name, horizons=(h,))["brier"]
        row.update({"cases_answered": scorer.mean(name, supported)["cases"], "primary_brier_answered": scorer.mean(name, supported)["brier"]})
        table.append(row)
    scores = pd.DataFrame(table).sort_values(["family", "primary_brier"]).reset_index(drop=True)
    scores.to_csv(reports / "scores.csv", index=False)
    print("\nSCORES (primary: mean Brier over 1, 3 and 7 days; lower is better)"); print(scores.round(5).to_string(index=False))

    # 3. Paired differences from the reference of each family.
    def reference_of(name):
        kind = family(name)
        if kind == "counting":
            return "slot_curve_prior_from_2023" if name.startswith("slot_curve_prior") else None
        return f"{kind}:{REFERENCE}"

    paired = []
    for name in headline:
        reference = reference_of(name)
        if name.startswith("stored:") or reference is None or reference not in scorer.curves or name == reference:
            continue
        for scope, mask, horizons in (("all requests", None, PRIMARY), ("answered by the product", supported, PRIMARY), ("30-day question", None, (30,))):
            result = scorer.paired(name, reference, mask, horizons)
            if result:
                paired.append({"model": name, "family": family(name), "window": window(name), "reference": reference, "scope": scope, **result,
                               "folds_better_of_8": scorer.folds_better(name, reference) if scope == "all requests" else np.nan})
    paired = pd.DataFrame(paired)
    paired.to_csv(reports / "paired_differences.csv", index=False)
    show = ["model", "scope", "n_cases", "brier", "reference_brier", "difference", "ci_low", "ci_high", "relative_change_pct", "folds_better_of_8", "share_of_resamples_below_zero"]
    print("\nDIFFERENCE FROM THE REFERENCE WINDOW (negative: the window is better)")
    if len(paired):
        print(paired[paired["scope"] == "all requests"][show].round(5).to_string(index=False))
    extra = []
    for name in ("slot_curve", "service_curve"):
        for other in [n for n in headline if n.startswith("slot_curve_prior")]:
            result = scorer.paired(other, name) if name in scorer.curves else None
            if result:
                extra.append({"model": other, "reference": name, **result, "folds_better_of_8": scorer.folds_better(other, name)})
    if f"blend:{REFERENCE}" in scorer.curves and "service_curve" in scorer.curves:
        for name in [n for n in headline if n.startswith(("blend:", "blend3:"))]:
            extra.append({"model": name, "reference": "service_curve", **scorer.paired(name, "service_curve"), "folds_better_of_8": scorer.folds_better(name, "service_curve")})
    pd.DataFrame(extra).to_csv(reports / "paired_differences_other_references.csv", index=False)

    by_fold = pd.DataFrame({name: scorer.by_fold(name) for name in headline if not name.startswith("stored:")}).T
    by_fold.index.name = "model"
    by_fold.round(5).to_csv(reports / "primary_metric_by_fold.csv")

    # 4. Calibration and ranges.
    calibration, ranges = [], []
    for name in headline:
        if name.startswith("stored:"):
            continue
        for scope, mask in (("all requests", None), ("answered by the product", supported)):
            cal = scorer.calibration(name, mask)
            cal.insert(0, "scope", scope); cal.insert(0, "model", name)
            calibration.append(cal)
        for tau in (7.0, 30.0):
            ranges.append({"model": name, **scorer.ranges(name, tau)})
    calibration = pd.concat(calibration, ignore_index=True)
    calibration.to_csv(reports / "calibration.csv", index=False)
    ranges = pd.DataFrame(ranges)
    ranges["coverage_minus_promised"] = ranges["coverage"] - ranges["promised_coverage"]
    ranges.to_csv(reports / "ranges.csv", index=False)

    # 5. Groups named in advance, and the rest of the breakdown.
    by_group = []
    for label, mask in groups.items():
        for name in headline:
            reference = reference_of(name)
            if name.startswith("stored:") or family(name) == "counting" and not name.startswith("slot_curve_prior"):
                continue
            if reference is None or reference not in scorer.curves:
                continue
            if name == reference:
                value = scorer.mean(name, mask)
                by_group.append({"group": label, "model": name, "family": family(name), "window": window(name), "n_cases": value["cases"], "brier": value["brier"],
                                 "reference_brier": value["brier"], "difference": 0.0})
                continue
            result = scorer.paired(name, reference, mask)
            if result:
                by_group.append({"group": label, "model": name, "family": family(name), "window": window(name), **result})
    by_group = pd.DataFrame(by_group)
    by_group.to_csv(reports / "by_group.csv", index=False)
    seasonal = seasonal_services(full)
    seasonal.round(4).to_csv(reports / "seasonal_services.csv", index=False)

    service_at = prep.cases["service_raw"].astype("object").fillna("unknown").to_numpy()[rows]
    month_at = prep.cases["opened_at"].dt.month.to_numpy()[rows]
    history_at = np.nan_to_num(prep.features["svc_history_days"].to_numpy(), nan=0.0)[rows]
    by_service = []
    blends = [n for n in headline if n.startswith("blend:") and n != f"blend:{REFERENCE}"]
    reference_blend = f"blend:{REFERENCE}"
    if reference_blend in scorer.curves:
        known = ~np.isnan(scorer.per_case(reference_blend))
        counts = pd.Series(service_at[known]).value_counts()
        seasonal_names = set(seasonal["service"])
        for service, n in counts.items():
            if n < 200 and service not in seasonal_names:
                continue
            mask = service_at == service
            row = {"service": service, "requests": int(n), "seasonal": service in seasonal_names, "median_days_of_history_at_request": float(np.median(history_at[mask & known])),
                   "reference_brier": scorer.mean(reference_blend, mask)["brier"]}
            for name in blends:
                result = scorer.paired(name, reference_blend, mask, min_cases=50)
                row[f"{window(name)}"] = result["difference"] if result else np.nan
                row[f"{window(name)}_interval_excludes_zero"] = bool(result and (result["ci_high"] < 0 or result["ci_low"] > 0))
            by_service.append(row)
    by_service = pd.DataFrame(by_service)
    by_service.to_csv(reports / "by_service.csv", index=False)
    in_season = []
    for _, s in seasonal.iterrows():
        start = int(s["busiest_three_months_start"]); peak = {((start - 1 + k) % 12) + 1 for k in range(3)}
        for label, mask in (("in its busy months", np.isin(month_at, list(peak))), ("outside its busy months", ~np.isin(month_at, list(peak)))):
            mask = mask & (service_at == s["service"])
            if reference_blend not in scorer.curves:
                continue
            base = scorer.mean(reference_blend, mask)
            row = {"service": s["service"], "when": label, "requests": base["cases"], "reference_brier": base["brier"]}
            for name in blends:
                result = scorer.paired(name, reference_blend, mask, min_cases=50)
                row[window(name)] = result["difference"] if result else np.nan
            in_season.append(row)
    pd.DataFrame(in_season).to_csv(reports / "seasonal_services_in_and_out_of_season.csv", index=False)

    # 6. Seeds.
    seed_rows = []
    for name in windows:
        for seed in seeds_of[name]:
            for kind in ("trees", "blend"):
                key = f"{kind}:{name}:seed{seed}"
                if key in scorer.curves:
                    seed_rows.append({"window": name, "family": kind, "seed": seed, "primary_brier": scorer.mean(key)["brier"]})
    seeds = pd.DataFrame(seed_rows)
    if len(seeds):
        spread = seeds.groupby(["family", "window"])["primary_brier"].agg(["count", "min", "max", "mean"]).reset_index()
        spread["spread"] = spread["max"] - spread["min"]
        seeds.to_csv(reports / "seeds.csv", index=False); spread.to_csv(reports / "seed_spread.csv", index=False)
        print("\nSEED TO SEED"); print(spread.round(5).to_string(index=False))

    # 7. Costs.
    cost_path = OUTPUTS / f"costs_{args.trees_tag}.jsonl"
    costs = pd.DataFrame()
    if cost_path.exists():
        raw = pd.DataFrame([json.loads(line) for line in cost_path.read_text(encoding="utf-8").splitlines() if line.strip()])
        raw = raw[raw["fold"].isin([f.name for f in folds])].drop_duplicates(["variant", "seed", "fold"], keep="last")
        last = raw[raw["fold"] == folds[-1].name].groupby("variant").agg(legacy_cases_last_fold=("legacy_cases", "max"), training_rows_last_fold=("training_rows", "max"),
                                                                        table_gb_last_fold=("table_gb", "max"))
        costs = raw.groupby("variant").agg(fits=("fold", "size"), threads=("threads", "max"), build_seconds_median=("build_seconds", "median"),
                                           train_seconds_median=("train_seconds", "median"), train_seconds_max=("train_seconds", "max"),
                                           process_peak_memory_gb=("process_peak_memory_gb", "max"), model_megabytes=("model_megabytes", "mean"),
                                           predict_ms_per_1000_requests=("predict_ms_per_1000_requests", "median"),
                                           cpu_busy_pct_before_mean=("cpu_busy_pct_before", "mean"), free_memory_gb_before_min=("free_memory_gb_before", "min")).join(last).reset_index()
        costs.to_csv(reports / "costs.csv", index=False)
        print("\nCOSTS (this machine, shared with the main build; see the busy and free-memory columns)"); print(costs.round(2).to_string(index=False))

    # 8. The rule.
    decisions = []
    if reference_blend in scorer.curves and len(paired):
        cal_all = calibration[(calibration["scope"] == "all requests") & calibration["horizon_days"].isin(PRIMARY)]
        named = ["young services (under 30 days of history)", "rare services (30+ days of history, under 100 recent cases)", "seasonal services"]
        for name in ALTERNATIVES + SENSITIVITY + EXPLORATORY:
            blend = f"blend:{name}"
            if blend not in scorer.curves:
                continue
            pick = lambda model, scope: paired[(paired["model"] == model) & (paired["scope"] == scope)]
            one = pick(blend, "all requests").iloc[0]
            thirty, answered = pick(blend, "30-day question"), pick(blend, "answered by the product")
            three = pick(f"blend3:{name}", "all requests")
            cal = cal_all[cal_all["model"] == blend]
            group_rows = by_group[(by_group["model"] == blend) & by_group["group"].isin(named)]
            group_gain = group_rows[(group_rows["relative_change_pct"] <= -MIN_GROUP_GAIN_PCT) & (group_rows["ci_high"] < 0)]
            group_loss = group_rows[group_rows["ci_low"] > 0]
            checks = {
                "1a_interval_below_zero_one_seed": bool(one["ci_high"] < 0),
                "1b_interval_below_zero_three_seeds": bool(len(three) and three.iloc[0]["ci_high"] < 0),
                "2_better_in_6_of_8_folds": bool(one["folds_better_of_8"] >= MIN_FOLDS_BETTER),
                "3_calibration_within_limits": bool(len(cal) and cal["ece"].max() <= CALIBRATION_GAP_LIMIT and cal["calibration_slope"].min() >= SLOPE_LOW
                                                    and cal["calibration_slope"].max() <= SLOPE_HIGH),
                "4_not_worse_at_30_days_or_on_answered": bool(len(thirty) and thirty.iloc[0]["ci_low"] <= 0 and len(answered) and answered.iloc[0]["ci_low"] <= 0),
            }
            improvement = all(checks.values())
            gain = -float(one["relative_change_pct"])
            decisions.append({
                "window": name, "role": "alternative" if name in ALTERNATIVES else ("sensitivity" if name in SENSITIVITY else "exploratory, added after scoring"),
                "blend_primary_brier": float(one["brier"]),
                "reference_primary_brier": float(one["reference_brier"]), "change_pct": float(one["relative_change_pct"]), "ci_low": float(one["ci_low"]),
                "ci_high": float(one["ci_high"]), "folds_better_of_8": int(one["folds_better_of_8"]),
                "replicated_with_three_seeds": bool(len(three)), "change_pct_three_seeds": float(three.iloc[0]["relative_change_pct"]) if len(three) else np.nan,
                "ci_low_three_seeds": float(three.iloc[0]["ci_low"]) if len(three) else np.nan, "ci_high_three_seeds": float(three.iloc[0]["ci_high"]) if len(three) else np.nan,
                "folds_better_of_8_three_seeds": int(three.iloc[0]["folds_better_of_8"]) if len(three) else np.nan,
                "due_for_three_seeds": bool(gain >= REPLICATION_TRIGGER_PCT or one["ci_high"] < 0 or name == "new_only"), **checks,
                "supported_improvement": improvement, "supported_loss": bool(one["ci_low"] > 0),
                "5_gain_of_1pct_or_5pct_on_a_named_group": bool(gain >= MIN_GAIN_PCT or (len(group_gain) > 0 and len(group_loss) == 0 and one["ci_low"] <= 0)),
                "named_groups_with_supported_gain": "; ".join(group_gain["group"]), "named_groups_with_supported_loss": "; ".join(group_loss["group"]),
            })
        decisions = pd.DataFrame(decisions)
        decisions["worth_its_cost_before_the_training_budget_check"] = decisions["supported_improvement"] & decisions["5_gain_of_1pct_or_5pct_on_a_named_group"]
        decisions.to_csv(reports / "decision_rule.csv", index=False)
        print("\nTHE RULE, WINDOW BY WINDOW (blend against the blend of the reference window)")
        print(decisions.round(5).T.to_string())
        print("\nNAMED GROUPS (blend, difference from the reference window)")
        print(by_group[by_group["family"] == "blend"].pivot_table(index="window", columns="group", values="difference").round(4).T.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
