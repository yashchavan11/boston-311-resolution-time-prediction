"""What else can a resident tell us? Counting curves split by the things known at filing.

The released counting curve is split by service and by three time slots.
This script tries other splits, each on something that is known when a
request is filed, and scores them on the development folds with the fast
replay. It is a cheap way to ask whether an input carries information, and
at which horizon, before any model is trained on it.

Splits tried (each cell is pulled toward the level above it, as in the release code)
-----------------------------------------------------------------------------------
slot                      the release: working hours, weekday off-hours, weekend or holiday
channel                   how the request was reported: the City's app or website, or a phone call
slot and channel          six cells per service
filing time, finer        six parts of the day by three kinds of day (Monday to Thursday, Friday, weekend or holiday): 18 cells
neighborhood              the planning neighborhood of the request
slot and neighborhood     three slots within each neighborhood

A caution about the channel. In the legacy files the reporting channel of
the same case differs between two versions of the same file for 41% to 53%
of cases, which is why the product does not use it (decision D9). The new
system's label has two clean values and may be sound, but only one
snapshot of it exists. Its use would first need daily snapshots showing
that a case's label does not change after filing. And a difference between
channels is not a reason to tell a resident to phone: requests that people
phone in may simply be different requests.

Tables in reports/next_model/filing_inputs/
-------------------------------------------
shares.csv        who reports how: share of each channel and its closing shares, overall and for the largest services
scores.csv        the product's primary metric for every split, alone and averaged with the stored trees
by_horizon.csv    each horizon from 1 to 30 days, for all requests, answered requests, slow services and Illegal Parking

Run:  python benchmarks/next_model/filing_inputs.py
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
from b311.target import BIN_EDGES_DAYS, CLOSED
from benchmarks.next_model.common import (
    REFERENCE, RELEASED, REPORTS, SLOT_CURVE, TREES, load_new_system, paired, record_run, request_status, stored_forecasts, write,
)
from benchmarks.next_model.tracking import N_BINS, CountingReplay, Counts, curves, cutoffs_ns, group_chances, utc_ns

FOLDER = REPORTS / "filing_inputs"
PRIMARY = (1, 3, 7)
HORIZONS = (1, 3, 7, 14, 30)
EDGE = {h: list(BIN_EDGES_DAYS).index(float(h)) for h in HORIZONS}
SERVICE_PRIOR, CELL_PRIOR = 20.0, 50.0                 # the release settings for a service and for a split within a service
SLOW = ["Illegal Graffiti", "Planting Request", "Pruning Request", "Sidewalk Repair", "Street Light Other", "Street Light Outage", "Utility Contractor Complaints"]


def codes_of(values) -> tuple:
    names = sorted(pd.unique(pd.Series(values).astype("object")))
    lookup = {name: i for i, name in enumerate(names)}
    return pd.Series(values).astype("object").map(lookup).to_numpy(), len(names)


def main() -> int:
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
    started = time.time()
    prep = load_new_system(log=lambda m: print(m, flush=True))
    status_all = request_status(prep)
    stored = stored_forecasts("e4_strategies", [REFERENCE, SLOT_CURVE, TREES, RELEASED], with_curves=True)
    rows = stored[REFERENCE].index.to_numpy()
    cases, features = prep.cases, prep.features
    opened = cases["opened_at"]
    assert opened.iloc[rows].max() < FINAL_HOLDOUT_START
    folds = make_folds()
    mornings = daily_cutoffs(folds[0].train_cutoff, folds[-1].test_end)
    utc = cutoffs_ns(mornings)
    morning_of = pd.Index(mornings).get_indexer(information_cutoff(opened.iloc[rows]))

    service_code, n_services = codes_of(cases["service_raw"].astype("object").where(cases["service_raw"].notna(), "unknown"))
    slot_code = pd.Series(time_slot(features)).map({name: i for i, name in enumerate(TIME_SLOTS)}).to_numpy()
    channel_code, n_channels = codes_of(cases["channel_raw"].astype("object").where(cases["channel_raw"].notna(), "unknown"))
    neighborhood_code, n_neighborhoods = codes_of(cases["neighborhood"].astype("object").where(cases["neighborhood"].notna(), "unknown"))
    hour = features["hour"].to_numpy(); weekday = features["day_of_week"].to_numpy(); holiday = features["is_holiday"].to_numpy() > 0
    part_of_day = np.minimum(np.digitize(hour, [6, 9, 12, 15, 18]), 5)  # six parts: before 6, 6 to 9, 9 to 12, 12 to 15, 15 to 18, 18 and later
    kind_of_day = np.where((weekday >= 5) | holiday, 2, np.where(weekday == 4, 1, 0))
    filing_time_code = kind_of_day * 6 + part_of_day

    opened_ns = utc_ns(cases["opened_at_utc"]); ended_ns = utc_ns(cases["closed_at_utc"])
    time_days = prep.outcomes["time_days"].to_numpy(); state = prep.outcomes["state"].to_numpy()

    def replay(cell_code, cells_per_service):
        engine = CountingReplay(opened_ns, time_days, state, service_code * cells_per_service + cell_code, n_groups=n_services * cells_per_service, ended_ns=ended_ns)
        return engine.counts(utc, None)

    def pooled(counts: Counts, groups: int, per_group: int) -> Counts:
        """Add up the cells inside each group: from (services x groups x per_group) cells to (services x groups)."""
        fold = lambda a: a.reshape(a.shape[0], n_services * groups, per_group, N_BINS).sum(axis=2)
        return Counts(fold(counts.at_risk), fold(counts.closed), fold(counts.competing))

    spread = lambda chances, times: tuple(np.repeat(part, times, axis=1) for part in chances)

    def one_level(cell_code, n_cells):
        """Service, then one split within the service."""
        counts = replay(cell_code, n_cells)
        service_chances = group_chances(pooled(counts, 1, n_cells), SERVICE_PRIOR)
        cell = group_chances(counts, CELL_PRIOR, toward=spread(service_chances, n_cells))
        return curves(*cell)[morning_of, (service_code * n_cells + cell_code)[rows]]

    def two_levels(outer_code, n_outer, inner_code, n_inner):
        """Service, then an outer split, then an inner split within it."""
        counts = replay(outer_code * n_inner + inner_code, n_outer * n_inner)
        outer_counts = pooled(counts, n_outer, n_inner)
        service_chances = group_chances(pooled(outer_counts, 1, n_outer), SERVICE_PRIOR)
        outer = group_chances(outer_counts, CELL_PRIOR, toward=spread(service_chances, n_outer))
        cell = group_chances(counts, CELL_PRIOR, toward=spread(outer, n_inner))
        return curves(*cell)[morning_of, (service_code * n_outer * n_inner + outer_code * n_inner + inner_code)[rows]]

    forecasts = {
        "slot": one_level(slot_code, len(TIME_SLOTS)),
        "channel": one_level(channel_code, n_channels),
        "slot and channel": two_levels(slot_code, len(TIME_SLOTS), channel_code, n_channels),
        "filing time, finer": one_level(filing_time_code, 18),
        "neighborhood": one_level(neighborhood_code, n_neighborhoods),
        "slot and neighborhood": two_levels(slot_code, len(TIME_SLOTS), neighborhood_code, n_neighborhoods),
    }
    rebuilt_gap = float(np.abs(forecasts["slot"] - np.vstack(stored[SLOT_CURVE]["cif"].to_numpy()).astype("float64")).max())
    print(f"the slot split rebuilt here differs from the stored time-slot curve by at most {rebuilt_gap:.1e}")
    assert rebuilt_gap < 1e-6
    trees = np.vstack(stored[TREES]["cif"].to_numpy()).astype("float64")
    splits = list(forecasts)
    for name in splits:
        forecasts[f"{name}, with trees"] = (forecasts[name] + trees) / 2.0
    released = np.vstack(stored[RELEASED]["cif"].to_numpy()).astype("float64")
    assert np.abs(forecasts["slot, with trees"] - released).max() < 1e-6

    # ---------------------------------------------------------------- who reports how
    outcomes = prep.outcomes
    frame = pd.DataFrame({"service": cases["service_raw"].astype("object").fillna("unknown").to_numpy(), "channel": cases["channel_raw"].astype("object").fillna("unknown").to_numpy()})
    for h in (1, 7, 30):
        done = ((outcomes["state"].to_numpy() == CLOSED) & (outcomes["time_days"].to_numpy() <= h)).astype("float64")
        frame[f"closed_{h}d"] = np.where(outcomes["follow_up_days"].to_numpy() >= h, done, np.nan)
    big = frame["service"].value_counts()
    big = big[big >= 1000].index
    parts = [frame.assign(service="every service")] + [frame[frame["service"] == name] for name in big]
    # The columns that start with an underscore hold how many requests were old enough for each answer, and the service's total. write() checks
    # each share against them and does not publish them. A channel with fewer than 11 requests is not dropped: its count is written as "under 11",
    # and a second count of the same service is held back with it, so that the total cannot give it away.
    shares = pd.concat([part.groupby(["service", "channel"]).agg(requests=("closed_1d", "size"), _n_1d=("closed_1d", "count"), _n_7d=("closed_7d", "count"),
                                                                 _n_30d=("closed_30d", "count"), closed_1d=("closed_1d", "mean"), closed_7d=("closed_7d", "mean"),
                                                                 closed_30d=("closed_30d", "mean")).reset_index() for part in parts], ignore_index=True)
    shares["_service_requests"] = shares.groupby("service")["requests"].transform("sum")
    shares["share_of_service"] = shares["requests"] / shares["_service_requests"]
    shares = write(shares, FOLDER, "shares")

    # ---------------------------------------------------------------- scores
    labels = prep.labels.iloc[rows].reset_index(drop=True)
    y = {h: labels[f"closed_within_{h}d"].to_numpy() for h in HORIZONS}
    opened_rows = opened.iloc[rows].reset_index(drop=True)
    status = status_all[rows]
    service_rows = cases["service_raw"].astype("object").fillna("unknown").to_numpy()[rows]
    cohort7 = ~np.isnan(y[1]) & ~np.isnan(y[3]) & ~np.isnan(y[7])
    populations = {"all requests": np.ones(len(rows), dtype=bool), "answered requests": status == "supported", "requests not answered": status != "supported",
                   "slow services": np.isin(service_rows, SLOW), "Illegal Parking": service_rows == "Illegal Parking"}
    gap = {(name, h): (cif[:, EDGE[h]] - y[h]) ** 2 for name, cif in forecasts.items() for h in HORIZONS}
    primary = {name: (gap[(name, 1)] + gap[(name, 3)] + gap[(name, 7)]) / 3.0 for name in forecasts}
    base_of = lambda name: "slot, with trees" if name.endswith("with trees") else "slot"
    out, horizon_rows = [], []
    for population, mask in populations.items():
        use = cohort7 & mask
        for name in forecasts:
            row = {"population": population, "split": name, "cases": int(use.sum()), "primary_brier": float(primary[name][use].mean())}
            if name != base_of(name):
                d = paired(primary[name][use], primary[base_of(name)][use], opened_rows[use])
                row.update(compared_with=base_of(name), difference=d["difference"], ci_low=d["ci_low"], ci_high=d["ci_high"],
                           difference_pct=100.0 * d["difference"] / float(primary[base_of(name)][use].mean()))
            out.append(row)
        for h in HORIZONS:
            use = mask & ~np.isnan(y[h]) & (cohort7 if h in PRIMARY else True)
            for name in forecasts:
                row = {"population": population, "horizon_days": h, "split": name, "cases": int(use.sum()), "brier": float(gap[(name, h)][use].mean())}
                if name != base_of(name):
                    d = paired(gap[(name, h)][use], gap[(base_of(name), h)][use], opened_rows[use])
                    row.update(compared_with=base_of(name), difference=d["difference"], ci_low=d["ci_low"], ci_high=d["ci_high"],
                               difference_pct=100.0 * d["difference"] / float(gap[(base_of(name), h)][use].mean()))
                horizon_rows.append(row)
    scores, by_horizon = pd.DataFrame(out), pd.DataFrame(horizon_rows)
    write(scores, FOLDER, "scores"); write(by_horizon, FOLDER, "by_horizon")
    print("\nPRIMARY METRIC: change against the release split (percent; negative = better). Counting curve alone, then averaged with the stored trees")
    print(scores[scores["difference_pct"].notna()].pivot_table(index="split", columns="population", values="difference_pct", sort=False).round(2).to_string())
    shown = scores[scores["split"].str.endswith("with trees") & scores["difference"].notna() & scores["population"].isin(["all requests", "answered requests"])]
    print(shown[["population", "split", "cases", "primary_brier", "difference", "ci_low", "ci_high"]].round(5).to_string(index=False))
    print("\nBY HORIZON: change in Brier score (percent; negative = better)")
    print(by_horizon[by_horizon["difference_pct"].notna()].pivot_table(index=["population", "split"], columns="horizon_days", values="difference_pct", sort=False).round(2).to_string())

    pick = lambda name, population: round(float(scores[(scores["split"] == name) & (scores["population"] == population)]["difference_pct"].iloc[0]), 3)
    record_run("filing_inputs", prep.snapshot, {"service_prior": SERVICE_PRIOR, "cell_prior": CELL_PRIOR, "trees": "stored forecasts of gbm_joint_flag, unchanged", "slow_services": SLOW},
               {"change_vs_release_split_pct": {name: {population: pick(name, population) for population in populations} for name in forecasts if name != base_of(name)}},
               time.time() - started)
    print(f"\ntables in {FOLDER}; {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
