"""Why does most of the released model's gain over the reference come from the one-day question?

In the final evaluation the released model beat the reference by 0.0102 at
1 day, 0.0027 at 3 days and 0.0012 at 7 days (answered requests, each
horizon on its own cohort). About 70% of the gain is the one-day question.
This script looks for the reason on development folds, where it can be
taken apart. It reads the forecasts stored by the strategy comparison and
fits nothing.

Questions, each answered by one table in reports/next_model/horizon_gain/
--------------------------------------------------------------------------
gain_by_horizon.csv         Is the pattern there in development too? For which requests, and for which half of the model?
gain_by_fold.csv            Is it there in every fold?
headroom.csv                How much is there to gain at each horizon once the service is known?
murphy.csv                  Is the gain better separation of quick from slow cases, or better calibration?
recalibration_ceiling.csv   How much would a perfect after-the-fact recalibration add at each horizon?
gain_by_time_slot.csv       Does the gain depend on when the request was filed?
closing_share_by_slot.csv   How far apart are the closing curves of requests filed at different times, hour by hour and day by day?
filing_time_gap.csv         The same within services, against what chance alone would produce.
input_groups_by_horizon.csv What is each kind of input worth at each horizon (trees refitted without it, round 1)?
gain_by_service.csv         Which services carry the gain?
gain_along_the_curve.csv    The gain at every point of the closing curve, from one hour to thirty days, not only at the reported horizons.

Terms
-----
Squared gap    (stated chance - what happened) squared, per request. Its average is the Brier score. Lower is better.
7-day cohort   requests whose answers at 1, 3 and 7 days are all known. The product's primary metric is computed on it.
Answered       requests the product would have answered on the day (status "supported").
Time slot      working hours (Monday to Friday, 7 am to 5 pm), weekday off-hours, weekend or holiday (from Friday 5 pm).

Run:  python benchmarks/next_model/horizon_gain.py
"""
import sys
import time as clock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.config import FINAL_HOLDOUT_START
from b311.models import time_slot
from b311.target import BIN_EDGES_DAYS, CLOSED
from benchmarks.next_model.common import (
    NAMES, REFERENCE, RELEASED, REPORTS, SLOT_CURVE, TREES, load_new_system, murphy, paired, record_run, request_status, stored_forecasts, write,
)

FOLDER = REPORTS / "horizon_gain"
PRIMARY = (1, 3, 7)
ALL_HORIZONS = (1, 3, 7, 14, 30)
ROUND1 = {"hazard_gbm_no_calendar": "hour, weekday, holiday and season", "hazard_gbm_no_neighborhood": "neighborhood",
          "hazard_gbm_no_state": "state of the system (open cases, recent arrivals and closures)", "hazard_gbm_no_service_category": "the service name itself"}


def isotonic_fit(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The best non-decreasing relabelling of the forecasts, fitted on the very cases it is scored on. An upper bound, not a method."""
    from sklearn.isotonic import IsotonicRegression
    return IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y).predict(p)


def main() -> int:
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
    started = clock.time()
    prep = load_new_system(log=lambda m: print(m, flush=True))
    status_all = request_status(prep)
    forecasts = stored_forecasts("e4_strategies", [REFERENCE, SLOT_CURVE, TREES, RELEASED], with_curves=True)
    rows = forecasts[REFERENCE].index.to_numpy()
    for name, table in forecasts.items():
        assert np.array_equal(table.index.to_numpy(), rows), f"{name} forecast different requests"
    opened = prep.cases["opened_at"].iloc[rows].reset_index(drop=True)
    assert opened.max() < FINAL_HOLDOUT_START
    labels = prep.labels.iloc[rows].reset_index(drop=True)
    features = prep.features.iloc[rows].reset_index(drop=True)
    outcomes = prep.outcomes.iloc[rows].reset_index(drop=True)
    status = status_all[rows]
    service = prep.cases["service_raw"].astype("object").fillna("unknown").to_numpy()[rows]
    fold = forecasts[REFERENCE]["fold"].to_numpy()
    slot = time_slot(features)
    y = {h: labels[f"closed_within_{h}d"].to_numpy() for h in ALL_HORIZONS}
    gap = {(m, h): (forecasts[m][f"closed_within_{h}d"].to_numpy() - y[h]) ** 2 for m in forecasts for h in ALL_HORIZONS}
    cohort7 = ~np.isnan(y[1]) & ~np.isnan(y[3]) & ~np.isnan(y[7])
    populations = {"all requests": np.ones(len(rows), dtype=bool), "answered requests": status == "supported", "requests not answered": status != "supported"}
    print(f"{len(rows):,} requests forecast in development; {int(cohort7.sum()):,} in the 7-day cohort; {int((cohort7 & populations['answered requests']).sum()):,} of them answered")

    # ---------------------------------------------------------------- 1. the pattern, by population and by half of the model
    rows_out = []
    for population, mask in populations.items():
        for model in (SLOT_CURVE, TREES, RELEASED):
            use = cohort7 & mask
            parts = {h: paired(gap[(model, h)][use], gap[(REFERENCE, h)][use], opened[use]) for h in PRIMARY}
            total = sum(parts[h]["difference"] for h in PRIMARY)
            for h in PRIMARY:
                rows_out.append({"population": population, "model": model, "name": NAMES[model], "horizon_days": h, "cases": int(use.sum()),
                                 "reference_brier": float(gap[(REFERENCE, h)][use].mean()), "model_brier": float(gap[(model, h)][use].mean()),
                                 "difference": parts[h]["difference"], "ci_low": parts[h]["ci_low"], "ci_high": parts[h]["ci_high"],
                                 "share_of_primary_gain": parts[h]["difference"] / total, "primary_difference": total / 3.0})
    gain = pd.DataFrame(rows_out)
    write(gain, FOLDER, "gain_by_horizon")
    print("\nGAIN OVER THE REFERENCE BY HORIZON (negative = better than the reference)")
    print(gain[["population", "model", "horizon_days", "cases", "reference_brier", "difference", "ci_low", "ci_high", "share_of_primary_gain"]].round(4).to_string(index=False))

    # ---------------------------------------------------------------- 2. fold by fold
    rows_out = []
    for population in ("all requests", "answered requests"):
        for name in sorted(set(fold)):
            use = cohort7 & populations[population] & (fold == name)
            if use.sum() < 200:
                continue
            d = {h: float(gap[(RELEASED, h)][use].mean() - gap[(REFERENCE, h)][use].mean()) for h in PRIMARY}
            total = sum(d.values())
            rows_out.append({"population": population, "fold": name, "cases": int(use.sum()), **{f"difference_{h}d": d[h] for h in PRIMARY},
                             "primary_difference": total / 3.0, "share_from_1d": d[1] / total if total < 0 else np.nan})
    by_fold = pd.DataFrame(rows_out)
    write(by_fold, FOLDER, "gain_by_fold")
    print("\nRELEASED MODEL MINUS REFERENCE, FOLD BY FOLD"); print(by_fold.round(4).to_string(index=False))

    # ---------------------------------------------------------------- 3. headroom: what is left to explain once the service is known
    rows_out = []
    for population in ("all requests", "answered requests"):
        for h in ALL_HORIZONS:
            use = populations[population] & ~np.isnan(y[h]) & (cohort7 if h in PRIMARY else True)
            frame = pd.DataFrame({"y": y[h][use], "service": service[use], "slot": slot[use]})
            base = frame["y"].mean()
            by_service = frame.groupby("service")["y"].transform("mean")
            by_both = frame.groupby(["service", "slot"])["y"].transform("mean")
            row = {"population": population, "horizon_days": h, "cases": int(use.sum()), "share_closed": float(base), "outcome_variance": float(base * (1 - base)),
                   "explained_by_service": float(((by_service - base) ** 2).mean()), "added_by_time_slot": float(((by_both - by_service) ** 2).mean())}
            row["left_after_service"] = row["outcome_variance"] - row["explained_by_service"]
            for m in (REFERENCE, RELEASED):
                row[f"brier_{'reference' if m == REFERENCE else 'released'}"] = float(gap[(m, h)][use].mean())
            row["gain"] = row["brier_released"] - row["brier_reference"]
            row["gain_as_share_of_what_is_left"] = -row["gain"] / row["left_after_service"]
            rows_out.append(row)
    headroom = pd.DataFrame(rows_out)
    write(headroom, FOLDER, "headroom")
    print("\nHEADROOM: outcome variance, what the service explains, what the time slot adds (group shares counted on the scored cases themselves)")
    print(headroom.round(4).to_string(index=False))

    # ---------------------------------------------------------------- 4. separation or calibration?
    rows_out, ceiling = [], []
    for population in ("all requests", "answered requests"):
        for h in ALL_HORIZONS:
            use = populations[population] & ~np.isnan(y[h]) & (cohort7 if h in PRIMARY else True)
            for m in (REFERENCE, SLOT_CURVE, TREES, RELEASED):
                p = forecasts[m][f"closed_within_{h}d"].to_numpy()[use]
                parts = murphy(p, y[h][use])
                rows_out.append({"population": population, "horizon_days": h, "model": m, "name": NAMES[m], "cases": int(use.sum()), **parts})
                best = float(np.mean((isotonic_fit(p, y[h][use]) - y[h][use]) ** 2))
                ceiling.append({"population": population, "horizon_days": h, "model": m, "name": NAMES[m], "brier": parts["brier"], "brier_if_perfectly_recalibrated": best,
                                "lost_to_miscalibration": parts["brier"] - best})
    decomposition, ceiling = pd.DataFrame(rows_out), pd.DataFrame(ceiling)
    reference_rows = decomposition[decomposition["model"] == REFERENCE].set_index(["population", "horizon_days"])
    for column in ("resolution", "reliability"):
        decomposition[f"{column}_minus_reference"] = decomposition[column].to_numpy() - reference_rows[column].reindex(pd.MultiIndex.from_frame(decomposition[["population", "horizon_days"]])).to_numpy()
    write(decomposition, FOLDER, "murphy"); write(ceiling, FOLDER, "recalibration_ceiling")
    print("\nSEPARATION (resolution, earned) AND CALIBRATION (reliability, wasted), AGAINST THE REFERENCE")
    print(decomposition[decomposition["model"] != REFERENCE][["population", "horizon_days", "model", "brier", "resolution_minus_reference", "reliability_minus_reference"]].round(4).to_string(index=False))
    print("\nWHAT A PERFECT RECALIBRATION, FITTED WITH HINDSIGHT, WOULD LEAVE"); print(ceiling.round(4).to_string(index=False))

    # ---------------------------------------------------------------- 5. by time of filing
    rows_out = []
    for population in ("all requests", "answered requests"):
        for s in sorted(set(slot)):
            use = cohort7 & populations[population] & (slot == s)
            for h in PRIMARY:
                d = paired(gap[(RELEASED, h)][use], gap[(REFERENCE, h)][use], opened[use])
                rows_out.append({"population": population, "time_slot": s, "horizon_days": h, "cases": int(use.sum()), "share_of_cases": float(use.sum() / (cohort7 & populations[population]).sum()),
                                 "share_closed": float(y[h][use].mean()), "reference_mean_forecast": float(forecasts[REFERENCE][f"closed_within_{h}d"].to_numpy()[use].mean()),
                                 "released_mean_forecast": float(forecasts[RELEASED][f"closed_within_{h}d"].to_numpy()[use].mean()),
                                 "reference_brier": float(gap[(REFERENCE, h)][use].mean()), "difference": d["difference"], "ci_low": d["ci_low"], "ci_high": d["ci_high"]})
    by_slot = pd.DataFrame(rows_out)
    write(by_slot, FOLDER, "gain_by_time_slot")
    print("\nBY TIME OF FILING"); print(by_slot.round(4).to_string(index=False))

    # ---------------------------------------------------------------- 6. how far apart the closing curves of the three time slots are, over time
    # Every request here was opened at least 30 days before the end of development, so each point of its curve is known.
    watched = (outcomes["follow_up_days"].to_numpy() >= 30.0)
    time = outcomes["time_days"].to_numpy(); closed = outcomes["state"].to_numpy() == CLOSED
    edges = [e for e in BIN_EDGES_DAYS if e <= 30.0]
    rows_out, gaps = [], []
    rng = np.random.default_rng(0)
    for population in ("all requests", "answered requests"):
        use = watched & populations[population]
        frame = pd.DataFrame({"service": service[use], "slot": slot[use]})
        cell_size = frame.groupby(["service", "slot"])["slot"].transform("size").to_numpy()
        big = cell_size >= 200                                         # service and slot cells large enough to read
        for e in edges:
            done = (closed & (time <= e))[use].astype("float64")
            frame["y"] = done
            row = {"population": population, "days": e, "hours": e * 24.0, "cases": int(use.sum()), "all": float(done.mean())}
            for s in sorted(set(slot)):
                row[s] = float(done[frame["slot"].to_numpy() == s].mean())
            row["largest_gap_between_slots"] = max(row[s] for s in set(slot)) - min(row[s] for s in set(slot))
            rows_out.append(row)
            part = frame[big]
            def spread(table):
                return float((table.groupby(["service", "slot"])["y"].transform("mean") - table.groupby("service")["y"].transform("mean")).abs().mean())
            seen = spread(part)
            by_chance = []
            for _ in range(20):                                        # the same cells with filing times shuffled within each service
                shuffled = part.copy()
                shuffled["slot"] = shuffled.groupby("service")["slot"].transform(lambda v: rng.permutation(v.to_numpy()))
                by_chance.append(spread(shuffled))
            gaps.append({"population": population, "days": e, "hours": e * 24.0, "cases_in_large_cells": int(big.sum()), "services": int(part["service"].nunique()),
                         "mean_gap_between_slot_and_service": seen, "expected_by_chance": float(np.mean(by_chance)), "excess_over_chance": seen - float(np.mean(by_chance))})
    by_time, filing_gap = pd.DataFrame(rows_out), pd.DataFrame(gaps)
    write(by_time, FOLDER, "closing_share_by_slot"); write(filing_gap, FOLDER, "filing_time_gap")
    print("\nSHARE CLOSED BY EACH MOMENT, BY TIME OF FILING (requests watched for 30 days)"); print(by_time.round(4).to_string(index=False))
    print("\nWITHIN SERVICES: average distance between a time slot's closing share and its service's, against chance"); print(filing_gap.round(4).to_string(index=False))

    # ---------------------------------------------------------------- 7. what each kind of input is worth at each horizon (round 1: trees on new-system data, refitted without it)
    round1 = stored_forecasts("e1_model_families", ["hazard_gbm"] + list(ROUND1))
    rows_out = []
    full = round1["hazard_gbm"]
    assert np.array_equal(full.index.to_numpy(), rows)
    for variant, what in ROUND1.items():
        for population in ("all requests", "answered requests"):
            for h in ALL_HORIZONS:
                use = populations[population] & ~np.isnan(y[h]) & (cohort7 if h in PRIMARY else True)
                without = (round1[variant][f"closed_within_{h}d"].to_numpy() - y[h]) ** 2
                with_it = (full[f"closed_within_{h}d"].to_numpy() - y[h]) ** 2
                d = paired(without[use], with_it[use], opened[use])
                rows_out.append({"input_removed": what, "population": population, "horizon_days": h, "cases": int(use.sum()), "brier_with_every_input": float(with_it[use].mean()),
                                 "cost_of_removing_it": d["difference"], "ci_low": d["ci_low"], "ci_high": d["ci_high"]})
    inputs = pd.DataFrame(rows_out)
    write(inputs, FOLDER, "input_groups_by_horizon")
    print("\nCOST OF REMOVING ONE KIND OF INPUT, BY HORIZON (positive = the input was worth that much)")
    print(inputs.pivot_table(index=["input_removed", "population"], columns="horizon_days", values="cost_of_removing_it").round(4).to_string())

    # ---------------------------------------------------------------- 8. which services carry the gain
    use = cohort7 & populations["answered requests"]
    frame = pd.DataFrame({"service": service[use], **{f"d{h}": (gap[(RELEASED, h)] - gap[(REFERENCE, h)])[use] for h in PRIMARY}, **{f"y{h}": y[h][use] for h in PRIMARY}})
    per = frame.groupby("service").agg(cases=("d1", "size"), **{f"closed_{h}d": (f"y{h}", "mean") for h in PRIMARY}, **{f"difference_{h}d": (f"d{h}", "mean") for h in PRIMARY}).reset_index()
    for h in PRIMARY:
        per[f"contribution_{h}d"] = per[f"difference_{h}d"] * per["cases"] / len(frame)       # adds up to the overall difference at that horizon
    per = per.sort_values("contribution_1d").reset_index(drop=True)
    write(per, FOLDER, "gain_by_service")
    print("\nSERVICES BY THEIR CONTRIBUTION TO THE ONE-DAY GAIN (answered requests; contributions add up to the overall difference)")
    print(per.head(15).round(4).to_string(index=False))

    # ---------------------------------------------------------------- 9. the gain at every point of the curve
    # Requests watched for 30 days, so that every point from one hour to thirty days is known for all of them.
    rows_out = []
    cif = {m: np.vstack(forecasts[m]["cif"].to_numpy()).astype("float64") for m in forecasts}
    for population in ("all requests", "answered requests"):
        use = watched & populations[population]
        for j, e in enumerate(BIN_EDGES_DAYS):
            if e > 30.0:
                break
            done = (closed & (time <= e))[use].astype("float64")
            base = float(done.mean())
            ref_gap = (cif[REFERENCE][use, j] - done) ** 2
            row = {"population": population, "days": e, "hours": e * 24.0, "cases": int(use.sum()), "share_closed": base, "outcome_variance": base * (1 - base),
                   "reference_brier": float(ref_gap.mean())}
            for m, key in ((SLOT_CURVE, "time_slot_curve"), (TREES, "trees"), (RELEASED, "released")):
                d = paired((cif[m][use, j] - done) ** 2, ref_gap, opened[use])
                row.update({f"{key}_difference": d["difference"], f"{key}_ci_low": d["ci_low"], f"{key}_ci_high": d["ci_high"]})
            row["released_gain_pct"] = -100.0 * row["released_difference"] / row["reference_brier"]
            rows_out.append(row)
    along = pd.DataFrame(rows_out)
    write(along, FOLDER, "gain_along_the_curve")
    print("\nGAIN OVER THE REFERENCE AT EVERY POINT OF THE CURVE (requests watched for 30 days)")
    print(along[["population", "hours", "days", "share_closed", "reference_brier", "time_slot_curve_difference", "trees_difference", "released_difference", "released_ci_low", "released_ci_high",
                 "released_gain_pct"]].round(4).to_string(index=False))
    released_gain = gain[gain["model"] == RELEASED].set_index(["population", "horizon_days"])
    answered_curve = along[along["population"] == "answered requests"].assign(whole_hours=lambda t: t["hours"].round().astype(int)).set_index("whole_hours")
    record_run("horizon_gain", prep.snapshot, {"forecasts": "stored by the strategy comparison (e4_strategies) and by round 1 (e1_model_families)", "fitted": "nothing"},
               {"requests_in_7_day_cohort": int(cohort7.sum()),
                "share_of_primary_gain_from_1_day": {p: round(float(released_gain.loc[(p, 1), "share_of_primary_gain"]), 3) for p in populations},
                "released_minus_reference_by_horizon_answered": {str(h): round(float(released_gain.loc[("answered requests", h), "difference"]), 5) for h in PRIMARY},
                "released_gain_pct_along_the_curve_answered": {f"{h}h": round(float(answered_curve.loc[h, "released_gain_pct"]), 2) for h in (2, 4, 8, 12, 24, 72, 168, 720)}},
               clock.time() - started)
    print(f"\ntables in {FOLDER}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
