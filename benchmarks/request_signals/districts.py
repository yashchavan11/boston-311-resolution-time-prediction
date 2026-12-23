"""Which map does the work follow?

The released model knows a request's neighborhood. Neighborhoods are how
residents name places. Crews are sent out by other maps: Public Works
has district yards, the police have districts, and the City's file
carries six such units for every case. If the map that work is actually
organised on differs from the neighborhood map, a split by that map
should forecast better than a split by neighborhood.

Each unit is tried the same cheap way as every other idea here: as one
more split of the locked counting curve.

1, 3 and 7 days   the service curve on two scales, split by the unit, against the same curve unsplit
8 hours           the locked 8-hour curve has the neighborhood as its last split. The unit takes the
                  neighborhood's place, and the result is compared with the locked curve itself. So
                  this column asks directly: is this map better than the neighborhood map?

A unit a resident does not know (a ward, a Public Works district) can still be used: it follows
from the neighborhood or from a point on a map, with no address.

Tables in reports/request_signals/districts/
--------------------------------------------
units.csv           the units, how many values each has, and how often each is missing
splits.csv          every unit, question and population
by_department.csv   the same for the requests of each department with 2,000 or more supportable requests

Run:  python benchmarks/request_signals/districts.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from benchmarks.request_signals import common, department_state
from benchmarks.request_signals.baselines import current_mix_weights, supportable_status
from benchmarks.request_signals.common import REFERENCE
from benchmarks.request_signals.counting import Replay, brier_at, primary_loss

FOLDER = common.REPORTS / "districts"
UNITS = {"neighborhood": "neighborhood", "neighborhood group": "neighborhood_group", "Public Works district": "public_works_district",
         "police district": "police_district", "ward": "ward", "city council district": "city_council_district", "fire district": "fire_district"}
QUESTIONS = (("primary", None), ("8 hours", 8 / 24), ("1 day", 1.0), ("7 days", 7.0))


def main() -> int:
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
    started = time.time()
    prep = common.load_new_system(log=lambda m: print(m, flush=True))
    stored = common.stored_forecasts("e4_strategies", [REFERENCE])
    rows = stored[REFERENCE].index.to_numpy()
    cases = prep.cases
    opened = cases["opened_at"].iloc[rows].reset_index(drop=True)
    service_all = cases["service_raw"].astype("object").fillna("unknown")
    service = service_all.iloc[rows].to_numpy()
    supportable = supportable_status(prep)[rows] == "supported"
    department = service_all.map(department_state.usual_unit(cases, "department_raw")["unit"]).fillna("(not yet known)").iloc[rows].to_numpy()

    units = pd.DataFrame([{"unit": name, "values": int(cases[column].nunique(dropna=True)), "share_of_cases_without_one": float(cases[column].isna().mean()),
                           "cases_in_the_smallest": int(cases[column].astype("object").value_counts().min())} for name, column in UNITS.items()])
    FOLDER.mkdir(parents=True, exist_ok=True)
    common.write(common.mask_small_counts(units.round(4), {"cases_in_the_smallest": []}), FOLDER, "units", counts=["cases_in_the_smallest"])
    common.show(common.mask_small_counts(units.round(4), {"cases_in_the_smallest": []}), counts=["cases_in_the_smallest"])

    replay = Replay(prep, rows)
    kind, part = replay.day_kind_level(), replay.part_of_day_level()
    hood = replay.column_level("neighborhood", cases["neighborhood"])
    base = {"primary": replay.nested([], recent_half_life=28.0, recent_strength=200.0), "short": replay.nested([kind, part, hood])}
    with_unit = {}
    for name, column in UNITS.items():
        t = time.time()
        level = replay.column_level(name, cases[column])
        with_unit[name] = {"primary": replay.nested([level], recent_half_life=28.0, recent_strength=200.0),
                           "short": base["short"] if name == "neighborhood" else replay.nested([kind, part, level])}
        print(f"  {name:24s} {level.size:3d} values  replayed in {time.time() - t:5.1f} s", flush=True)

    def losses(curves, horizon):
        if horizon is None:
            return primary_loss(curves["primary"], prep, rows)
        return brier_at(curves["short" if horizon < 1 else "primary"], prep, rows, horizon)

    split_rows, department_rows = [], []
    big = [d for d, n in pd.Series(department[supportable]).value_counts().items() if n >= 2000]
    for label, horizon in QUESTIONS:
        lb = losses(base, horizon)
        known = ~np.isnan(lb) & supportable
        weights, _ = current_mix_weights(service, opened, supportable, known)
        for name, curves in with_unit.items():
            la = losses(curves, horizon)
            against = "the locked 8-hour curve, which uses the neighborhood" if (horizon is not None and horizon < 1) else "the locked curve, unsplit"
            for population, mask, w in (("supportable", known, np.ones(len(rows))), ("current mix", known & (weights > 0), weights)):
                out = common.paired_weighted(la[mask], lb[mask], w[mask], opened[mask])
                split_rows.append({"unit": name, "question": label, "against": against, "population": population, "requests": int(mask.sum()), "without": out["reference"],
                                   "difference_pct": out["difference_pct"], "ci_low_pct": out["ci_low_pct"], "ci_high_pct": out["ci_high_pct"]})
            for dept in big:
                m = known & (department == dept)
                out = common.paired_weighted(la[m], lb[m], np.ones(int(m.sum())), opened[m])
                department_rows.append({"unit": name, "question": label, "department": dept, "requests": int(m.sum()), "without": out["reference"],
                                        "difference_pct": out["difference_pct"], "ci_low_pct": out["ci_low_pct"], "ci_high_pct": out["ci_high_pct"]})
    split_table, department_table = pd.DataFrame(split_rows), pd.DataFrame(department_rows)
    common.write(split_table, FOLDER, "splits")
    common.write(department_table, FOLDER, "by_department")
    for population in ("supportable", "current mix"):
        view = split_table[split_table["population"] == population].pivot(index="unit", columns="question", values="difference_pct")[["primary", "1 day", "7 days", "8 hours"]]
        print(f"\n% against the locked curve, {population}"); common.show(view.round(2), index=True)
    for label in ("primary", "8 hours"):
        view = department_table[department_table["question"] == label].pivot(index="unit", columns="department", values="difference_pct")
        print(f"\n{label}: % against the locked curve, by the department that usually handles the service"); common.show(view.round(2), index=True)

    best = split_table[(split_table["question"] == "primary") & (split_table["population"] == "current mix")].set_index("unit")["difference_pct"].to_dict()
    common.record_run("districts", prep.snapshot, {"units": UNITS, "base_primary": "service_recent", "base_short": "day_kind_part_neighborhood"},
                      {"primary_current_mix_pct": best}, time.time() - started)
    print(f"done in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
