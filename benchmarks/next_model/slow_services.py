"""Long-duration services: how well are they forecast, and what would it take to do better?

A slow service here is one where fewer than 60% of requests are closed
within 30 days (on at least 300 requests old enough to say). For these
services the product shows chances by horizon and no typical duration.

Questions, each answered by one table in reports/next_model/slow_services/
---------------------------------------------------------------------------
services.csv           Which services are slow, and how slow, out to 90 days?
forecast_quality.csv   How good are the forecasts for slow services at each horizon, next to the other services? How much of what
                       could be explained is explained (skill)?
by_service.csv         Service by service: forecast against outcome at 7, 30 and 90 days.
what_separates.csv     Within a slow service, how much do the things a resident can tell us (neighborhood, time of filing, month)
                       separate requests that close from requests that do not, beyond what chance alone would show?
inputs.csv             What each kind of input is worth to the trees for slow services (round 1, trees refitted without it).

Terms
-----
Skill        1 - Brier score / (share closed x share not closed). 0 means no better than quoting the overall share. 1 means perfect.
Brier score  the squared gap between a stated chance and what happened, averaged.

Run:  python benchmarks/next_model/slow_services.py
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
    NAMES, REFERENCE, RELEASED, REPORTS, SLOT_CURVE, TREES, load_new_system, paired, record_run, request_status, stored_forecasts, write,
)

FOLDER = REPORTS / "slow_services"
SLOW_SHARE, SLOW_MIN_CASES = 0.60, 300
MIN_CELL = 30                                    # no closing share is reported for fewer requests than this
HORIZONS = (1, 7, 14, 30, 60, 90)
EDGE = {h: list(BIN_EDGES_DAYS).index(float(h)) for h in HORIZONS}
ROUND1 = {"hazard_gbm_no_calendar": "hour, weekday, holiday and season", "hazard_gbm_no_neighborhood": "neighborhood",
          "hazard_gbm_no_state": "state of the system (open cases, recent arrivals and closures)", "hazard_gbm_no_service_category": "the service name itself"}


def main() -> int:
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
    started = clock.time()
    prep = load_new_system(log=lambda m: print(m, flush=True))
    status_all = request_status(prep)
    cases, outcomes = prep.cases, prep.outcomes
    assert cases["opened_at"].max() < FINAL_HOLDOUT_START
    service_all = cases["service_raw"].astype("object").fillna("unknown").to_numpy()
    time_all = outcomes["time_days"].to_numpy(); closed_all = outcomes["state"].to_numpy() == CLOSED; follow_all = outcomes["follow_up_days"].to_numpy()

    # ---------------------------------------------------------------- which services are slow
    pieces = []
    for h in (7, 30, 60, 90):
        known = follow_all >= h
        table = pd.DataFrame({"service": service_all[known], "closed": (closed_all & (time_all <= h))[known]}).groupby("service")["closed"].agg(["size", "mean"])
        pieces.append(table.rename(columns={"size": f"requests_{h}d", "mean": f"closed_{h}d"}))
    services = pd.concat(pieces, axis=1).reset_index()
    services = services[services["requests_30d"] >= SLOW_MIN_CASES].copy()
    for h in (7, 30, 60, 90):                                             # a share of a handful of requests says what happened to single cases: leave it out
        services.loc[services[f"requests_{h}d"] < MIN_CELL, f"closed_{h}d"] = np.nan
    services["slow"] = services["closed_30d"] < SLOW_SHARE
    services = services.sort_values("closed_30d").reset_index(drop=True)
    write(services, FOLDER, "services")
    slow_names = services.loc[services["slow"], "service"].tolist()
    print(f"\n{len(slow_names)} SLOW SERVICES of {len(services)} with {SLOW_MIN_CASES}+ requests old enough")
    print(services[services["slow"]].round(3).to_string(index=False))

    # ---------------------------------------------------------------- forecasts for the development folds
    stored = stored_forecasts("e4_strategies", [REFERENCE, SLOT_CURVE, TREES, RELEASED], with_curves=True)
    rows = stored[REFERENCE].index.to_numpy()
    cif = {m: np.vstack(stored[m]["cif"].to_numpy()).astype("float64") for m in stored}
    opened = cases["opened_at"].iloc[rows].reset_index(drop=True)
    service = service_all[rows]; time_days = time_all[rows]; closed = closed_all[rows]; follow = follow_all[rows]
    slow = np.isin(service, slow_names)
    y = {h: np.where(follow >= h, (closed & (time_days <= h)).astype("float64"), np.nan) for h in HORIZONS}
    share_of_requests = float(slow.mean())

    out = []
    for label, mask in (("slow services", slow), ("other services", ~slow)):
        for h in HORIZONS:
            use = mask & ~np.isnan(y[h])
            base = float(y[h][use].mean()); spread = base * (1.0 - base)
            row = {"group": label, "horizon_days": h, "requests": int(use.sum()), "share_closed": base, "what_could_be_explained": spread}
            for m, key in ((REFERENCE, "reference"), (SLOT_CURVE, "time_slot_curve"), (TREES, "trees"), (RELEASED, "released")):
                score = float(((cif[m][use, EDGE[h]] - y[h][use]) ** 2).mean())
                row.update({f"{key}_brier": score, f"{key}_skill": 1.0 - score / spread, f"{key}_forecast_minus_closed": float(cif[m][use, EDGE[h]].mean() - base)})
            d = paired((cif[RELEASED][use, EDGE[h]] - y[h][use]) ** 2, (cif[REFERENCE][use, EDGE[h]] - y[h][use]) ** 2, opened[use])
            row.update(released_minus_reference=d["difference"], ci_low=d["ci_low"], ci_high=d["ci_high"])
            out.append(row)
    quality = pd.DataFrame(out)
    write(quality, FOLDER, "forecast_quality")
    print(f"\nFORECAST QUALITY (slow services are {100 * share_of_requests:.1f}% of the requests forecast in development)")
    print(quality[["group", "horizon_days", "requests", "share_closed", "reference_brier", "reference_skill", "released_skill", "trees_skill", "reference_forecast_minus_closed",
                   "released_forecast_minus_closed", "trees_forecast_minus_closed", "released_minus_reference", "ci_low", "ci_high"]].round(4).to_string(index=False))

    out = []
    for name in slow_names:
        for h in (7, 30, 90):
            use = (service == name) & ~np.isnan(y[h])
            if use.sum() < 50:
                continue
            row = {"service": name, "horizon_days": h, "requests": int(use.sum()), "share_closed": float(y[h][use].mean())}
            for m, key in ((REFERENCE, "reference"), (TREES, "trees"), (RELEASED, "released")):
                row[f"{key}_forecast"] = float(cif[m][use, EDGE[h]].mean()); row[f"{key}_brier"] = float(((cif[m][use, EDGE[h]] - y[h][use]) ** 2).mean())
            row["released_minus_closed"] = row["released_forecast"] - row["share_closed"]
            out.append(row)
    by_service = pd.DataFrame(out)
    write(by_service, FOLDER, "by_service")
    print("\nSERVICE BY SERVICE"); print(by_service[["service", "horizon_days", "requests", "share_closed", "reference_forecast", "trees_forecast", "released_forecast",
                                                    "released_minus_closed", "released_brier"]].round(3).to_string(index=False))

    # ---------------------------------------------------------------- what separates requests within a slow service?
    # For each grouping, the share of the outcome's spread that the grouping explains inside each service, and the same after the
    # groups have been shuffled within the service. Small groups explain something by chance alone, so only the excess counts.
    features = prep.features
    everything = pd.DataFrame({"service": service_all, "neighborhood": cases["neighborhood"].astype("object").fillna("unknown").to_numpy(), "time slot": time_slot(features),
                               "weekday": features["day_of_week"].to_numpy().astype(int), "month": cases["opened_at"].dt.strftime("%Y-%m").to_numpy(),
                               "status": status_all})
    rng = np.random.default_rng(0)
    out = []
    for h in (7, 30):
        known = follow_all >= h
        done = (closed_all & (time_all <= h)).astype("float64")
        for name in slow_names + ["every other service"]:
            pick = known & ((service_all == name) if name != "every other service" else ~np.isin(service_all, slow_names))
            part = everything[pick].copy(); part["y"] = done[pick]
            inside = part.groupby("service")["y"].transform("mean")
            left = float(((part["y"] - inside) ** 2).mean())                       # spread left once the service is known
            for grouping in ("neighborhood", "time slot", "weekday", "month"):
                explained = lambda frame: float(((frame.groupby(["service", grouping])["y"].transform("mean") - frame.groupby("service")["y"].transform("mean")) ** 2).mean())
                seen = explained(part)
                by_chance = []
                for _ in range(20):
                    shuffled = part.copy()
                    shuffled[grouping] = shuffled.groupby("service")[grouping].transform(lambda v: rng.permutation(v.to_numpy()))
                    by_chance.append(explained(shuffled))
                out.append({"service": name, "horizon_days": h, "requests": int(len(part)), "share_closed": float(part["y"].mean()), "spread_left_after_service": left,
                            "grouping": grouping, "groups": int(part[grouping].nunique()), "explained": seen, "explained_by_chance": float(np.mean(by_chance)),
                            "explained_beyond_chance": seen - float(np.mean(by_chance)), "share_of_what_is_left": (seen - float(np.mean(by_chance))) / left if left > 0 else np.nan})
    separates = pd.DataFrame(out)
    write(separates, FOLDER, "what_separates")
    print("\nWHAT SEPARATES REQUESTS WITHIN A SERVICE: share of the spread left after the service is known, beyond chance")
    print(separates.pivot_table(index=["horizon_days", "service"], columns="grouping", values="share_of_what_is_left", sort=False).round(3).to_string())

    # ---------------------------------------------------------------- what each kind of input is worth for slow services (round 1)
    round1 = stored_forecasts("e1_model_families", ["hazard_gbm", "service_curve_daily"] + list(ROUND1))
    assert np.array_equal(round1["hazard_gbm"].index.to_numpy(), rows)
    out = []
    for label, mask in (("slow services", slow), ("other services", ~slow)):
        for h in (1, 7, 14, 30):
            use = mask & ~np.isnan(y[h])
            full = (round1["hazard_gbm"][f"closed_within_{h}d"].to_numpy() - y[h]) ** 2
            for variant, what in ROUND1.items():
                d = paired(((round1[variant][f"closed_within_{h}d"].to_numpy() - y[h]) ** 2)[use], full[use], opened[use])
                out.append({"group": label, "horizon_days": h, "input_removed": what, "requests": int(use.sum()), "brier_with_every_input": float(full[use].mean()),
                            "brier_of_the_daily_service_curve": float(((round1["service_curve_daily"][f"closed_within_{h}d"].to_numpy() - y[h]) ** 2)[use].mean()),
                            "cost_of_removing_it": d["difference"], "ci_low": d["ci_low"], "ci_high": d["ci_high"]})
    inputs = pd.DataFrame(out)
    write(inputs, FOLDER, "inputs")
    print("\nCOST OF REMOVING ONE KIND OF INPUT FROM THE NEW-SYSTEM TREES (positive = the input was worth that much; negative = the trees are better without it)")
    print(inputs.pivot_table(index=["group", "input_removed"], columns="horizon_days", values="cost_of_removing_it").round(4).to_string())
    print(inputs[inputs["input_removed"].str.startswith("state") & (inputs["group"] == "slow services")][["horizon_days", "brier_with_every_input", "brier_of_the_daily_service_curve",
                                                                                                             "cost_of_removing_it", "ci_low", "ci_high"]].round(4).to_string(index=False))

    at = lambda group, h, column: round(float(quality[(quality["group"] == group) & (quality["horizon_days"] == h)][column].iloc[0]), 4)
    record_run("slow_services", prep.snapshot, {"slow_rule": f"fewer than {SLOW_SHARE:.0%} closed within 30 days on {SLOW_MIN_CASES}+ requests", "forecasts": "stored (e4_strategies, e1_model_families)"},
               {"slow_services": slow_names, "share_of_requests": round(share_of_requests, 4),
                "released_skill": {group: {str(h): at(group, h, "released_skill") for h in HORIZONS} for group in ("slow services", "other services")},
                "forecast_minus_closed_at_90_days_slow": {key: at("slow services", 90, f"{key}_forecast_minus_closed") for key in ("reference", "trees", "released")}},
               clock.time() - started)
    print(f"\ntables in {FOLDER}; {clock.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
