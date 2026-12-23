"""Three changes to the counting half of the released model, tried on the development folds.

The released model is the average of two closing curves. One is counted
(service and time slot, recounted daily). The other comes from trees
trained on both systems. This script changes only how the first one is
counted, keeps the stored trees as they are, and scores the result on the
same requests, with the same information, as every product experiment.

The three changes
-----------------
Scaled start
    A service with few cases is pulled toward a starting curve. The
    released model uses the all-services curve as it is. Here that curve is
    first scaled to the service's own speed (tracking.scaled_start): a
    service that closes half as often as average where it can be compared
    is assumed to close half as often where it has no cases yet. Why: a
    young service has no cases old enough for the later intervals, so those
    intervals are forecast from the starting curve alone.
Recent over long run
    Count the last weeks more (half-life 28 days) and pull that count
    toward the same cell's long-run curve with a strength of 200 cases. A
    busy service follows its recent weeks, a quiet one stays near its long
    run. Why: the legacy replay (drift_tracking.py) shows a count over all
    history falling behind once a record is more than a few months old.
Three scales
    The same, with the last few days (half-life 3 days, strength 100)
    pulled toward the recent count. Why: some services have runs of bad
    days. Illegal Parking's daily closing share carries over to the next
    day with a correlation of 0.6.

The settings (half-lives of 28 and 3 days, strengths of 200 and 100, 5
closures of evidence for the scale) were not fixed blind. The 28-day
half-life comes from the legacy replay. The others were picked after
exploratory runs on these same development folds, which tried half-lives
from 1 to 60 days, strengths from 100 to 1,000 and 2 to 20 closures of
evidence. The development scores of the candidates are therefore somewhat
flattering, which is one more reason they need a prospective test. Every
variant in this script is reported, also the ones that lose.

Models
------
service_curve, slot_curve    the reference and the released counting half, rebuilt by the fast replay and checked against the stored forecasts
slot_scaled_start            slot curve with the scaled start
slot_recent                  slot curve, recent over long run
slot_three_scales            slot curve, three scales
slot_scaled_recent           scaled start and recent over long run
slot_scaled_three_scales     scaled start and three scales
released                     the released model, as stored
candidate_<variant>          the average of a counting variant and the stored trees

Nothing here changes the released model. A candidate that looks better on
development folds has earned a prospective test on cases that do not exist
yet, and nothing more.

Tables in reports/next_model/counting_candidates/
-------------------------------------------------
rebuild_check.csv    the replay against the stored forecasts of the two released counting models
scores.csv           the product's primary metric by population, against the reference and against the released model
by_horizon.csv       each horizon from 1 to 90 days, by population, including young services, slow services and Illegal Parking
by_fold.csv          every candidate against the released model, fold by fold
service_weeks.csv    how far a service's week is from its 7-day forecast
illegal_parking.csv  Illegal Parking week by week
illegal_parking_by_day.csv   Illegal Parking by the day of the week a request was filed, from its second week on: does a count that
                             follows recent days unlearn the slow first weekend sooner?

Run:  python benchmarks/next_model/counting_candidates.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.config import FINAL_HOLDOUT_START
from b311.experiments import make_folds
from b311.features import daily_cutoffs, information_cutoff
from b311.models import TIME_SLOTS, time_slot
from b311.stats import week_blocks
from b311.target import BIN_EDGES_DAYS, CLOSED
from benchmarks.next_model.common import (
    REFERENCE, RELEASED, REPORTS, SLOT_CURVE, TREES, load_new_system, paired, record_run, request_status, stored_forecasts, write,
)
from benchmarks.next_model.tracking import N_BINS, CountingReplay, Counts, curves, cutoffs_ns, group_chances, scaled_start, utc_ns, wall_days

FOLDER = REPORTS / "counting_candidates"
ORIGIN = pd.Timestamp("2025-01-01")
PRIMARY = (1, 3, 7)
HORIZONS = (1, 3, 7, 14, 30, 60, 90)
EDGE = {h: list(BIN_EDGES_DAYS).index(float(h)) for h in HORIZONS}
SERVICE_PRIOR, SLOT_PRIOR = 20.0, 50.0                 # the release settings (b311.models.EmpiricalCurve, StratifiedCurve)
RECENT_HALF_LIFE, RECENT_STRENGTH = 28.0, 200.0
FAST_HALF_LIFE, FAST_STRENGTH = 3.0, 100.0
SCALE_EVIDENCE = 5.0
SLOW_SHARE, SLOW_MIN_CASES = 0.60, 300                 # a slow service: fewer than 60% of its cases closed within 30 days, on 300 or more cases old enough
VARIANTS = ("slot_scaled_start", "slot_recent", "slot_three_scales", "slot_scaled_recent", "slot_scaled_three_scales")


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
    names = sorted(service.unique()); code = {name: i for i, name in enumerate(names)}
    service_code = service.map(code).to_numpy()
    slot_code = pd.Series(time_slot(prep.features)).map({name: i for i, name in enumerate(TIME_SLOTS)}).to_numpy()
    n_services, n_slots = len(names), len(TIME_SLOTS)
    cell = service_code * n_slots + slot_code
    engine = CountingReplay(utc_ns(cases["opened_at_utc"]), prep.outcomes["time_days"].to_numpy(), prep.outcomes["state"].to_numpy(), cell,
                            n_groups=n_services * n_slots, ended_ns=utc_ns(cases["closed_at_utc"]), weight_days=wall_days(opened, ORIGIN))
    mornings = daily_cutoffs(folds[0].train_cutoff, folds[-1].test_end)
    utc = cutoffs_ns(mornings); wall = wall_days(mornings, ORIGIN)
    morning_of = pd.Index(mornings).get_indexer(information_cutoff(opened.iloc[rows]))
    assert (morning_of >= 0).all()

    def by_service(counts: Counts) -> Counts:
        fold_slots = lambda a: a.reshape(a.shape[0], n_services, n_slots, N_BINS).sum(axis=2)
        return Counts(fold_slots(counts.at_risk), fold_slots(counts.closed), fold_slots(counts.competing))

    spread = lambda chances: tuple(np.repeat(part, n_slots, axis=1) for part in chances)       # a service's chances repeated for each of its time slots
    at_service = lambda chances: curves(*chances)[morning_of, service_code[rows]]
    at_slot = lambda chances: curves(*chances)[morning_of, cell[rows]]

    plain = engine.counts(utc, None)
    recent = engine.counts(utc, RECENT_HALF_LIFE, weight_mornings=wall)
    fast = engine.counts(utc, FAST_HALF_LIFE, weight_mornings=wall)
    service_counts = by_service(plain)
    long_service = group_chances(service_counts, SERVICE_PRIOR)
    long_service_scaled = group_chances(service_counts, SERVICE_PRIOR, toward=scaled_start(service_counts, SCALE_EVIDENCE))
    long_slot = group_chances(plain, SLOT_PRIOR, toward=spread(long_service))
    long_slot_scaled = group_chances(plain, SLOT_PRIOR, toward=spread(long_service_scaled))
    medium = group_chances(recent, RECENT_STRENGTH, toward=long_slot)
    medium_scaled = group_chances(recent, RECENT_STRENGTH, toward=long_slot_scaled)

    forecasts = {
        "service_curve": at_service(long_service), "service_scaled_start": at_service(long_service_scaled), "slot_curve": at_slot(long_slot),
        "slot_scaled_start": at_slot(long_slot_scaled), "slot_recent": at_slot(medium),
        "slot_three_scales": at_slot(group_chances(fast, FAST_STRENGTH, toward=medium)),
        "slot_scaled_recent": at_slot(medium_scaled),
        "slot_scaled_three_scales": at_slot(group_chances(fast, FAST_STRENGTH, toward=medium_scaled)),
    }
    trees = np.vstack(stored[TREES]["cif"].to_numpy()).astype("float64")
    forecasts["released"] = np.vstack(stored[RELEASED]["cif"].to_numpy()).astype("float64")
    for variant in VARIANTS:
        forecasts[f"candidate_{variant[5:]}"] = (forecasts[variant] + trees) / 2.0

    # ---------------------------------------------------------------- the replay against the stored forecasts
    check = []
    for mine, theirs in (("service_curve", REFERENCE), ("slot_curve", SLOT_CURVE)):
        gap = np.abs(forecasts[mine] - np.vstack(stored[theirs]["cif"].to_numpy()).astype("float64"))
        check.append({"rebuilt": mine, "stored": theirs, "requests": int(len(rows)), "largest_difference": float(gap.max()), "mean_difference": float(gap.mean())})
    check = pd.DataFrame(check)
    write(check, FOLDER, "rebuild_check")
    print("\nTHE REPLAY AGAINST THE STORED FORECASTS OF THE RELEASED COUNTING MODELS"); print(check.to_string(index=False))
    assert check["largest_difference"].max() < 1e-6, "the replay does not reproduce the released counting models"

    # ---------------------------------------------------------------- who is who
    outcomes = prep.outcomes.iloc[rows].reset_index(drop=True)
    time_days = outcomes["time_days"].to_numpy(); closed = outcomes["state"].to_numpy() == CLOSED; follow = outcomes["follow_up_days"].to_numpy()
    y = {h: np.where(follow >= h, (closed & (time_days <= h)).astype("float64"), np.nan) for h in HORIZONS}
    opened_rows = opened.iloc[rows].reset_index(drop=True)
    status = status_all[rows]
    age = np.nan_to_num(prep.features["svc_history_days"].to_numpy()[rows], nan=0.0)
    service_rows = service.to_numpy()[rows]
    everything = prep.outcomes
    old_enough = everything["follow_up_days"].to_numpy() >= 30.0
    closed30 = (everything["state"].to_numpy() == CLOSED) & (everything["time_days"].to_numpy() <= 30.0)
    per_service = pd.DataFrame({"service": service.to_numpy()[old_enough], "closed": closed30[old_enough]}).groupby("service")["closed"].agg(["size", "mean"])
    slow_names = sorted(per_service[(per_service["size"] >= SLOW_MIN_CASES) & (per_service["mean"] < SLOW_SHARE)].index)
    cohort7 = ~np.isnan(y[1]) & ~np.isnan(y[3]) & ~np.isnan(y[7])
    populations = {
        "all requests": np.ones(len(rows), dtype=bool), "answered requests": status == "supported", "requests not answered": status != "supported",
        "service under 30 days old": age < 30, "service 30 to 90 days old": (age >= 30) & (age < 90), "service over 90 days old": age >= 90,
        "slow services": np.isin(service_rows, slow_names), "Illegal Parking": service_rows == "Illegal Parking",
    }
    print(f"\nslow services ({len(slow_names)}): {', '.join(slow_names)}")

    # ---------------------------------------------------------------- the primary metric
    gap = {(name, h): (cif[:, EDGE[h]] - y[h]) ** 2 for name, cif in forecasts.items() for h in HORIZONS}
    primary = {name: (gap[(name, 1)] + gap[(name, 3)] + gap[(name, 7)]) / 3.0 for name in forecasts}
    out = []
    for population, mask in populations.items():
        use = cohort7 & mask
        for name in forecasts:
            row = {"population": population, "model": name, "cases": int(use.sum()), "primary_brier": float(primary[name][use].mean())}
            for against, key in (("service_curve", "reference"), ("slot_curve", "slot_curve"), ("released", "released")):
                if name != against:
                    d = paired(primary[name][use], primary[against][use], opened_rows[use])
                    row.update({f"vs_{key}": d["difference"], f"vs_{key}_ci_low": d["ci_low"], f"vs_{key}_ci_high": d["ci_high"],
                                f"vs_{key}_pct": 100.0 * d["difference"] / float(primary[against][use].mean())})
            out.append(row)
    scores = pd.DataFrame(out)
    write(scores, FOLDER, "scores")
    counting = ["slot_curve"] + list(VARIANTS)
    blends = ["released"] + [f"candidate_{v[5:]}" for v in VARIANTS]
    print("\nCOUNTING HALF ALONE: primary metric, change against the released counting half (percent; negative = better)")
    print(scores[scores["model"].isin(counting)].pivot_table(index="model", columns="population", values="vs_slot_curve_pct").reindex(counting[1:]).round(2).to_string())
    print("\nAVERAGED WITH THE STORED TREES: primary metric, change against the released model (percent; negative = better)")
    print(scores[scores["model"].isin(blends)].pivot_table(index="model", columns="population", values="vs_released_pct").reindex(blends[1:]).round(2).to_string())
    shown = scores[scores["model"].isin(blends[1:]) & scores["population"].isin(["all requests", "answered requests", "requests not answered"])]
    print(shown[["population", "model", "cases", "primary_brier", "vs_released", "vs_released_ci_low", "vs_released_ci_high"]].round(5).to_string(index=False))

    # ---------------------------------------------------------------- each horizon, from 1 to 90 days
    out = []
    for population, mask in populations.items():
        for h in HORIZONS:
            use = mask & ~np.isnan(y[h]) & (cohort7 if h in PRIMARY else True)
            if use.sum() < 300:
                continue
            for name in forecasts:
                row = {"population": population, "horizon_days": h, "model": name, "cases": int(use.sum()), "share_closed": float(y[h][use].mean()),
                       "brier": float(gap[(name, h)][use].mean()), "mean_forecast_minus_share_closed": float(forecasts[name][use, EDGE[h]].mean() - y[h][use].mean())}
                against = "released" if name.startswith("candidate_") else "slot_curve" if name.startswith("slot_") and name != "slot_curve" else None
                if against:
                    d = paired(gap[(name, h)][use], gap[(against, h)][use], opened_rows[use])
                    row.update(compared_with=against, difference=d["difference"], ci_low=d["ci_low"], ci_high=d["ci_high"],
                               difference_pct=100.0 * d["difference"] / float(gap[(against, h)][use].mean()))
                out.append(row)
    by_horizon = pd.DataFrame(out)
    write(by_horizon, FOLDER, "by_horizon")
    for label, models in (("COUNTING HALF ALONE against the released counting half", counting[1:]), ("AVERAGED WITH THE STORED TREES against the released model", blends[1:])):
        print(f"\n{label}: change in Brier score by horizon (percent; negative = better)")
        part = by_horizon[by_horizon["model"].isin(models)]
        print(part.pivot_table(index=["population", "model"], columns="horizon_days", values="difference_pct", sort=False).round(2).to_string())
    bias = by_horizon[by_horizon["model"].isin(["slot_curve", "slot_scaled_start", "released", "candidate_scaled_start", "candidate_scaled_three_scales"])]
    print("\nAVERAGE FORECAST MINUS SHARE CLOSED, by horizon")
    print(bias[bias["population"].isin(["service under 30 days old", "slow services", "Illegal Parking", "all requests"])]
          .pivot_table(index=["population", "model"], columns="horizon_days", values="mean_forecast_minus_share_closed", sort=False).round(3).to_string())

    # ---------------------------------------------------------------- fold by fold
    fold = stored[REFERENCE]["fold"].to_numpy()
    out = []
    for population in ("all requests", "answered requests"):
        for name in blends[1:]:
            for f in sorted(set(fold)):
                use = cohort7 & populations[population] & (fold == f)
                if use.sum() >= 200:
                    out.append({"population": population, "model": name, "fold": f, "cases": int(use.sum()), "released": float(primary["released"][use].mean()),
                                "candidate": float(primary[name][use].mean()), "difference": float(primary[name][use].mean() - primary["released"][use].mean())})
    by_fold = pd.DataFrame(out)
    write(by_fold, FOLDER, "by_fold")
    print("\nCANDIDATES MINUS THE RELEASED MODEL, FOLD BY FOLD (all requests)")
    wide = by_fold[by_fold["population"] == "all requests"].pivot_table(index="model", columns="fold", values="difference").reindex(blends[1:])
    wide["folds_better"] = (wide < 0).sum(axis=1)
    print(wide.round(5).to_string())

    # ---------------------------------------------------------------- a service's week against its forecast
    weeks = week_blocks(opened_rows)
    known7 = ~np.isnan(y[7])
    frame = pd.DataFrame({"service": service_rows[known7], "week": weeks[known7], "y": y[7][known7], **{name: cif[known7, EDGE[7]] for name, cif in forecasts.items()}})
    agg = frame.groupby(["service", "week"]).agg(n=("y", "size"), y=("y", "mean"), **{name: (name, "mean") for name in forecasts}).reset_index()
    big = agg[agg["n"] >= 100]
    service_weeks = pd.DataFrame([{"model": name, "service_weeks": int(len(big)), "mean_abs_gap_7d": float((big[name] - big["y"]).abs().mean()),
                                   "mean_abs_gap_7d_weighted_by_cases": float(((big[name] - big["y"]).abs() * big["n"]).sum() / big["n"].sum()),
                                   "share_over_5_points": float(((big[name] - big["y"]).abs() > 0.05).mean()),
                                   "share_over_10_points": float(((big[name] - big["y"]).abs() > 0.10).mean())} for name in forecasts])
    write(service_weeks, FOLDER, "service_weeks")
    print("\nA SERVICE'S WEEK AGAINST ITS 7-DAY FORECAST (service-weeks with 100 or more requests)"); print(service_weeks.round(4).to_string(index=False))

    # ---------------------------------------------------------------- Illegal Parking, week by week
    parking = populations["Illegal Parking"]
    shown_models = ["service_curve", "slot_curve", "released", "slot_three_scales", "candidate_three_scales", "candidate_scaled_three_scales"]
    out = []
    for week in sorted(set(weeks[parking])):
        for h in (1, 7):
            use = parking & (weeks == week) & ~np.isnan(y[h])
            if use.sum() >= 100:
                out.append({"week": week, "horizon_days": h, "requests": int(use.sum()), "share_closed": float(y[h][use].mean()),
                            **{name: float(forecasts[name][use, EDGE[h]].mean()) for name in shown_models}})
    parking_table = pd.DataFrame(out)
    write(parking_table, FOLDER, "illegal_parking")
    print("\nILLEGAL PARKING: share closed and each model's average forecast, by opening week"); print(parking_table.round(3).to_string(index=False))

    # Parking's first weekend closed a quarter to a third of its requests within a day. Later weekends closed most of them.
    # A count over all history keeps the first weekend in every later weekend forecast. From the second week on, by day of filing:
    weekday = prep.features["day_of_week"].to_numpy()[rows].astype(int)
    kind = np.where(weekday <= 3, "Monday to Thursday", np.where(weekday == 4, "Friday", np.where(weekday == 5, "Saturday", "Sunday")))
    later = parking & (opened_rows >= pd.Timestamp("2026-10-19")).to_numpy()
    out = []
    for label in ("Monday to Thursday", "Friday", "Saturday", "Sunday"):
        for h in (1, 7):
            use = later & (kind == label) & ~np.isnan(y[h])
            out.append({"filed_on": label, "horizon_days": h, "requests": int(use.sum()), "share_closed": float(y[h][use].mean()),
                        **{name: float(forecasts[name][use, EDGE[h]].mean()) for name in shown_models},
                        **{f"{name}_brier": float(gap[(name, h)][use].mean()) for name in shown_models}})
    parking_days = pd.DataFrame(out)
    write(parking_days, FOLDER, "illegal_parking_by_day")
    print("\nILLEGAL PARKING FROM ITS SECOND WEEK, BY DAY OF FILING: share closed and each model's average forecast")
    print(parking_days[["filed_on", "horizon_days", "requests", "share_closed"] + shown_models].round(3).to_string(index=False))
    print("Brier scores"); print(parking_days[["filed_on", "horizon_days"] + [f"{name}_brier" for name in shown_models]].round(4).to_string(index=False))

    released_row = lambda population, name, column: float(scores[(scores["population"] == population) & (scores["model"] == name)][column].iloc[0])
    record_run("counting_candidates", prep.snapshot,
               {"recent_half_life_days": RECENT_HALF_LIFE, "recent_strength": RECENT_STRENGTH, "fast_half_life_days": FAST_HALF_LIFE, "fast_strength": FAST_STRENGTH,
                "scale_evidence": SCALE_EVIDENCE, "slow_services": slow_names, "trees": "stored forecasts of gbm_joint_flag, unchanged"},
               {"requests": int(cohort7.sum()), "largest_difference_from_stored_counting_models": float(check["largest_difference"].max()),
                "primary_brier_released": released_row("all requests", "released", "primary_brier"),
                "candidates_vs_released_pct": {name: {population: round(released_row(population, name, "vs_released_pct"), 3) for population in populations} for name in blends[1:]},
                "candidates_vs_released_interval_all_requests": {name: [round(released_row("all requests", name, "vs_released_ci_low"), 6),
                                                                        round(released_row("all requests", name, "vs_released_ci_high"), 6)] for name in blends[1:]}},
               time.time() - started)
    print(f"\ntables in {FOLDER}; {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
