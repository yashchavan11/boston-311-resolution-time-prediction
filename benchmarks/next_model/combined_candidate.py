"""Everything that helped, at once: how far is the counting half from earning a shadow run?

The other scripts try one change at a time to the counting half of the
released model. Three of them help on the development folds:

split-scaled start   a service with few cases starts from the all-services curve scaled to its own speed,
                     with one speed for the first three days and one for later (little_history.py)
three scales         the last days and the last weeks count more than the long run (counting_candidates.py)
channel split        the counting curve is split by how a request was reported, within the time slot (filing_inputs.py)

This script stacks them in that order and scores each step against the
released model, on the same requests and with the same information as
every product experiment. The trained half of the model is the stored
trees, unchanged.

Why it is run. The evaluation plan asks a challenger with a different
recipe to beat the model in service by 2% over at least eight weeks of
shadow running, with an interval entirely below zero. The steps here were
each chosen on these development folds, so their sum is the most these
ideas could show there, and it is flattering. If the most they could show
is under 2%, that is worth knowing before anyone builds a shadow run.

The channel step comes last on purpose. It depends on a label whose
stability after filing has not been verified (filing_inputs.py), so the
step before it is the one that could be built today.

Tables in reports/next_model/combined_candidate/
------------------------------------------------
ladder.csv        the product's primary metric after each step, by population, against the released model
by_horizon.csv    each horizon from 1 to 90 days
by_fold.csv       each step against the released model, fold by fold
calibration.csv   calibration gap and slope at 1, 3, 7 and 30 days
criteria.csv      the selection rule of the strategy comparison and the 2% of the evaluation plan, applied to each step

Run:  python benchmarks/next_model/combined_candidate.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.config import FINAL_HOLDOUT_START
from b311.evaluate import calibration_slope_intercept, ece
from b311.experiments import make_folds
from b311.features import daily_cutoffs, information_cutoff
from b311.models import TIME_SLOTS, time_slot
from b311.target import BIN_EDGES_DAYS, CLOSED
from benchmarks.next_model.common import (
    REFERENCE, RELEASED, REPORTS, SLOT_CURVE, TREES, load_new_system, paired, record_run, request_status, stored_forecasts, write,
)
from benchmarks.next_model.counting_candidates import FAST_HALF_LIFE, FAST_STRENGTH, ORIGIN, RECENT_HALF_LIFE, RECENT_STRENGTH, SCALE_EVIDENCE, SERVICE_PRIOR, SLOT_PRIOR
from benchmarks.next_model.little_history import BLOCKS
from benchmarks.next_model.tracking import N_BINS, CountingReplay, Counts, curves, cutoffs_ns, group_chances, scaled_start, utc_ns, wall_days

FOLDER = REPORTS / "combined_candidate"
PRIMARY = (1, 3, 7)
HORIZONS = (1, 3, 7, 14, 30, 60, 90)
EDGE = {h: list(BIN_EDGES_DAYS).index(float(h)) for h in HORIZONS}
CHANNEL_PRIOR = 50.0                                    # a split within a time slot is pulled toward the slot as a slot is toward the service
SLOW = ["Illegal Graffiti", "Planting Request", "Pruning Request", "Sidewalk Repair", "Street Light Other", "Street Light Outage", "Utility Contractor Complaints"]
STEPS = ("split_scaled_start", "and_three_scales", "and_channel")
REQUIRED_GAIN_PCT = 2.0                                 # evaluation plan, section 7: a different recipe must beat the model in service by 2%


def main() -> int:
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
    started = time.time()
    prep = load_new_system(log=lambda m: print(m, flush=True))
    status_all = request_status(prep)
    stored = stored_forecasts("e4_strategies", [REFERENCE, SLOT_CURVE, TREES, RELEASED], with_curves=True)
    rows = stored[REFERENCE].index.to_numpy()
    cases = prep.cases
    opened = cases["opened_at"]
    assert opened.iloc[rows].max() < FINAL_HOLDOUT_START
    folds = make_folds()

    service = cases["service_raw"].astype("object").where(cases["service_raw"].notna(), "unknown")
    names = sorted(service.unique())
    service_code = service.map({name: i for i, name in enumerate(names)}).to_numpy()
    slot_code = pd.Series(time_slot(prep.features)).map({name: i for i, name in enumerate(TIME_SLOTS)}).to_numpy()
    channel = cases["channel_raw"].astype("object").where(cases["channel_raw"].notna(), "unknown")
    channel_names = sorted(channel.unique())
    channel_code = channel.map({name: i for i, name in enumerate(channel_names)}).to_numpy()
    n_services, n_slots, n_channels = len(names), len(TIME_SLOTS), len(channel_names)
    slot_cell = service_code * n_slots + slot_code
    cell = slot_cell * n_channels + channel_code
    engine = CountingReplay(utc_ns(cases["opened_at_utc"]), prep.outcomes["time_days"].to_numpy(), prep.outcomes["state"].to_numpy(), cell,
                            n_groups=n_services * n_slots * n_channels, ended_ns=utc_ns(cases["closed_at_utc"]), weight_days=wall_days(opened, ORIGIN))
    mornings = daily_cutoffs(folds[0].train_cutoff, folds[-1].test_end)
    utc = cutoffs_ns(mornings); wall = wall_days(mornings, ORIGIN)
    morning_of = pd.Index(mornings).get_indexer(information_cutoff(opened.iloc[rows]))
    assert (morning_of >= 0).all()

    def fold_up(counts: Counts, groups: int, per_group: int) -> Counts:
        """Add up the cells inside each group."""
        add = lambda a: a.reshape(a.shape[0], groups, per_group, N_BINS).sum(axis=2)
        return Counts(add(counts.at_risk), add(counts.closed), add(counts.competing))

    spread = lambda chances, times: tuple(np.repeat(part, times, axis=1) for part in chances)
    by_slot = lambda counts: fold_up(counts, n_services * n_slots, n_channels)
    cells_plain = engine.counts(utc, None)
    cells_recent = engine.counts(utc, RECENT_HALF_LIFE, weight_mornings=wall)
    cells_fast = engine.counts(utc, FAST_HALF_LIFE, weight_mornings=wall)
    slots_plain, slots_recent, slots_fast = by_slot(cells_plain), by_slot(cells_recent), by_slot(cells_fast)
    services_plain = fold_up(slots_plain, n_services, n_slots)

    at_slot = lambda chances: curves(*chances)[morning_of, slot_cell[rows]]
    at_cell = lambda chances: curves(*chances)[morning_of, cell[rows]]

    release_service = group_chances(services_plain, SERVICE_PRIOR)
    release_slot = group_chances(slots_plain, SLOT_PRIOR, toward=spread(release_service, n_slots))
    scaled_service = group_chances(services_plain, SERVICE_PRIOR, toward=scaled_start(services_plain, SCALE_EVIDENCE, blocks=BLOCKS))
    scaled_slot = group_chances(slots_plain, SLOT_PRIOR, toward=spread(scaled_service, n_slots))
    recent_slot = group_chances(slots_recent, RECENT_STRENGTH, toward=scaled_slot)
    three_scales_slot = group_chances(slots_fast, FAST_STRENGTH, toward=recent_slot)
    scaled_cell = group_chances(cells_plain, CHANNEL_PRIOR, toward=spread(scaled_slot, n_channels))
    recent_cell = group_chances(cells_recent, RECENT_STRENGTH, toward=scaled_cell)
    three_scales_cell = group_chances(cells_fast, FAST_STRENGTH, toward=recent_cell)

    as_stored = lambda name: np.vstack(stored[name]["cif"].to_numpy()).astype("float64")
    trees = as_stored(TREES)
    counting = {"release": at_slot(release_slot), "split_scaled_start": at_slot(scaled_slot), "and_three_scales": at_slot(three_scales_slot), "and_channel": at_cell(three_scales_cell)}
    rebuilt = float(np.abs(counting["release"] - as_stored(SLOT_CURVE)).max())
    print(f"the released counting half rebuilt here differs from the stored one by at most {rebuilt:.1e}")
    assert rebuilt < 1e-6
    forecasts = {"reference": as_stored(REFERENCE), "released": as_stored(RELEASED)}
    for step in STEPS:
        forecasts[step] = (counting[step] + trees) / 2.0
    assert float(np.abs((counting["release"] + trees) / 2.0 - forecasts["released"]).max()) < 1e-6

    outcomes = prep.outcomes.iloc[rows].reset_index(drop=True)
    time_days = outcomes["time_days"].to_numpy(); closed = outcomes["state"].to_numpy() == CLOSED; follow = outcomes["follow_up_days"].to_numpy()
    y = {h: np.where(follow >= h, (closed & (time_days <= h)).astype("float64"), np.nan) for h in HORIZONS}
    opened_rows = opened.iloc[rows].reset_index(drop=True)
    status = status_all[rows]
    age = np.nan_to_num(prep.features["svc_history_days"].to_numpy()[rows], nan=0.0)
    service_rows = service.to_numpy()[rows]
    fold = stored[REFERENCE]["fold"].to_numpy()
    cohort7 = ~np.isnan(y[1]) & ~np.isnan(y[3]) & ~np.isnan(y[7])
    populations = {"all requests": np.ones(len(rows), dtype=bool), "answered requests": status == "supported", "requests not answered": status != "supported",
                   "service under 30 days old": age < 30, "service over 90 days old": age >= 90, "slow services": np.isin(service_rows, SLOW),
                   "Illegal Parking": service_rows == "Illegal Parking"}
    gap = {(name, h): (cif[:, EDGE[h]] - y[h]) ** 2 for name, cif in forecasts.items() for h in HORIZONS}
    primary = {name: (gap[(name, 1)] + gap[(name, 3)] + gap[(name, 7)]) / 3.0 for name in forecasts}

    # ---------------------------------------------------------------- the ladder
    out = []
    for population, mask in populations.items():
        use = cohort7 & mask
        for name in ("reference", "released") + STEPS:
            row = {"population": population, "model": name, "cases": int(use.sum()), "primary_brier": float(primary[name][use].mean())}
            if name in STEPS:
                d = paired(primary[name][use], primary["released"][use], opened_rows[use])
                row.update(vs_released=d["difference"], ci_low=d["ci_low"], ci_high=d["ci_high"], vs_released_pct=100.0 * d["difference"] / float(primary["released"][use].mean()))
            out.append(row)
    ladder = pd.DataFrame(out)
    write(ladder, FOLDER, "ladder")
    print("\nTHE LADDER: primary metric against the released model (percent; negative = better). Each step keeps the ones above it.")
    print(ladder[ladder["model"].isin(STEPS)].pivot_table(index="model", columns="population", values="vs_released_pct", sort=False).round(2).to_string())
    print(ladder[ladder["model"].isin(STEPS) & ladder["population"].isin(["all requests", "answered requests"])][["population", "model", "cases", "primary_brier", "vs_released", "ci_low", "ci_high"]]
          .round(5).to_string(index=False))

    out = []
    for population, mask in populations.items():
        for h in HORIZONS:
            use = mask & ~np.isnan(y[h]) & (cohort7 if h in PRIMARY else True)
            if use.sum() < 300:
                continue
            for name in STEPS:
                d = paired(gap[(name, h)][use], gap[("released", h)][use], opened_rows[use])
                out.append({"population": population, "horizon_days": h, "model": name, "cases": int(use.sum()), "released_brier": float(gap[("released", h)][use].mean()),
                            "brier": float(gap[(name, h)][use].mean()), "vs_released": d["difference"], "ci_low": d["ci_low"], "ci_high": d["ci_high"],
                            "vs_released_pct": 100.0 * d["difference"] / float(gap[("released", h)][use].mean())})
    by_horizon = pd.DataFrame(out)
    write(by_horizon, FOLDER, "by_horizon")
    print("\nBY HORIZON (percent; negative = better)")
    shown = by_horizon[by_horizon["population"].isin(["all requests", "answered requests", "service under 30 days old"])]
    print(shown.pivot_table(index=["population", "model"], columns="horizon_days", values="vs_released_pct", sort=False).round(2).to_string())

    out = []
    for population in ("all requests", "answered requests"):
        for name in STEPS:
            for f in sorted(set(fold)):
                use = cohort7 & populations[population] & (fold == f)
                if use.sum() >= 200:
                    out.append({"population": population, "model": name, "fold": f, "cases": int(use.sum()), "released": float(primary["released"][use].mean()),
                                "candidate": float(primary[name][use].mean()), "difference": float(primary[name][use].mean() - primary["released"][use].mean())})
    by_fold = pd.DataFrame(out)
    write(by_fold, FOLDER, "by_fold")
    folds_better = {(population, name): int((part["difference"] < 0).sum()) for (population, name), part in by_fold.groupby(["population", "model"])}

    out = []
    for name in ("reference", "released") + STEPS:
        for h in (1, 3, 7, 30):
            use = ~np.isnan(y[h]) & (cohort7 if h in PRIMARY else True)
            p = forecasts[name][use, EDGE[h]]
            out.append({"model": name, "horizon_days": h, "cases": int(use.sum()), "calibration_gap": ece(p, y[h][use]), "calibration_slope": calibration_slope_intercept(p, y[h][use])["slope"]})
    calibration = pd.DataFrame(out)
    write(calibration, FOLDER, "calibration")
    print("\nCALIBRATION"); print(calibration.pivot_table(index="model", columns="horizon_days", values=["calibration_gap", "calibration_slope"], sort=False).round(3).to_string())

    # ---------------------------------------------------------------- the rules, applied on development folds
    out = []
    for name in STEPS:
        overall = ladder[(ladder["model"] == name) & (ladder["population"] == "all requests")].iloc[0]
        answered = ladder[(ladder["model"] == name) & (ladder["population"] == "answered requests")].iloc[0]
        thirty = by_horizon[(by_horizon["model"] == name) & (by_horizon["population"] == "all requests") & (by_horizon["horizon_days"] == 30)].iloc[0]
        cal = calibration[(calibration["model"] == name) & calibration["horizon_days"].isin(PRIMARY)]
        out.append({"model": name, "gain_pct": -float(overall["vs_released_pct"]), "interval_below_zero": bool(overall["ci_high"] < 0), "folds_better_of_8": folds_better[("all requests", name)],
                    "calibration_gap_at_most_0.02": bool((cal["calibration_gap"] <= 0.02).all()), "calibration_slope_0.85_to_1.15": bool(cal["calibration_slope"].between(0.85, 1.15).all()),
                    "not_worse_at_30_days": bool(thirty["ci_low"] <= 0), "not_worse_on_answered_requests": bool(answered["ci_low"] <= 0),
                    "gain_on_answered_requests_pct": -float(answered["vs_released_pct"]), "answered_interval_below_zero": bool(answered["ci_high"] < 0),
                    "reaches_the_2_pct_of_the_evaluation_plan": bool(-float(overall["vs_released_pct"]) >= REQUIRED_GAIN_PCT)})
    criteria = pd.DataFrame(out)
    write(criteria, FOLDER, "criteria")
    print("\nTHE RULES, APPLIED ON THE DEVELOPMENT FOLDS (a real test needs requests that do not exist yet)"); print(criteria.round(3).T.to_string())

    record_run("combined_candidate", prep.snapshot,
               {"steps": list(STEPS), "recent_half_life_days": RECENT_HALF_LIFE, "recent_strength": RECENT_STRENGTH, "fast_half_life_days": FAST_HALF_LIFE, "fast_strength": FAST_STRENGTH,
                "scale_evidence": SCALE_EVIDENCE, "split_at_days": 3.0, "channel_prior": CHANNEL_PRIOR, "channels": channel_names, "trees": "stored forecasts of gbm_joint_flag, unchanged"},
               {"requests": int(cohort7.sum()), "largest_difference_from_stored_counting_half": rebuilt,
                "vs_released_pct": {name: {population: round(float(ladder[(ladder["model"] == name) & (ladder["population"] == population)]["vs_released_pct"].iloc[0]), 3)
                                           for population in populations} for name in STEPS},
                "interval_all_requests": {name: [round(float(ladder[(ladder["model"] == name) & (ladder["population"] == "all requests")][c].iloc[0]), 6) for c in ("ci_low", "ci_high")]
                                          for name in STEPS},
                "folds_better": {name: folds_better[("all requests", name)] for name in STEPS}},
               time.time() - started)
    print(f"\ntables in {FOLDER}; {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
