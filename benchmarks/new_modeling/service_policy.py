"""Should each service have its own forecasting method?

An enforcement request, a missed collection and a cracked sidewalk are different work. This script lets every service, or every kind
of service, use the method that has served it best, and judges the whole procedure of choosing, not the chosen methods.

THE METHODS TO CHOOSE FROM (``METHODS``). The released model is the average of a counting curve and trained trees. The others change
the counting half, or leave one half out. Each was found useful somewhere in earlier research, and none is new here.

THE PROCEDURES (``POLICIES``)
    each service        At the start of each two-week window a service takes the method with the lowest error on its own requests of the
                        eight weeks before, if that beat the released model by at least 1% on at least 300 requests. Otherwise it stays
                        with the released model. That is the fallback for every sparse service.
    each kind           The same, for eight kinds of service named beforehand (``KINDS``), so that small services share evidence.
    one for all         The same, one method for every service.
    a weighted mix      No choice: each service averages all methods, and those that served it better weigh more. The weights start from
                        what served all services and move with the service's own record (exponential weights, the rate for squared error).
    hindsight           The best method of each service on the very requests it is scored on. Not a procedure anyone could follow. It shows
                        how much there would be to win.

What would count as success was committed before the first run: at least 2% lower error than the released model on the product's primary
metric, on all requests, on answered ones, or on the mix of services of the last four weeks, with an interval that excludes zero.

The first choice is made on 31 August 2026, with four weeks of forecasts behind it, and six windows up to 22 November are scored.
Development requests only, exploratory. Illegal Graffiti stays with counts only whatever comes out here.

Tables in reports/new_modeling/service_policy/
    policies.csv       every procedure against the released model, on three populations
    methods.csv        every single method against the released model, for all services alike
    by_kind.csv        what the choice by service changed in each kind of service, and what hindsight would have
    choices.csv        which method each service chose at each date

Run:  python benchmarks/new_modeling/service_policy.py
      python benchmarks/new_modeling/service_policy.py --rehearse    outcomes shuffled within the week of filing, nothing shown
"""
import argparse
import sys
import time as clock
from pathlib import Path
from typing import Dict, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.asof import cutoff_to_utc
from b311.config import FINAL_HOLDOUT_START
from b311.experiments import make_folds
from b311.features import daily_cutoffs, information_cutoff
from b311.models import TIME_SLOTS, time_slot
from b311.target import BIN_EDGES_DAYS, CLOSED
from benchmarks.new_modeling.common import (
    OUTPUTS, RELEASED, REPORTS, SLOT_CURVE, TREES, load_development, load_new_system, paired, paired_weighted, record_run, request_status, say, show, snapshot_of, stored_forecasts, write,
)
from benchmarks.new_modeling.displayed_duration import FIRST_CHECK
from benchmarks.new_modeling.fast_and_slow import PARTS_OF_DAY, put_together, shape_of
from benchmarks.next_model.tracking import DAY_NS, CountingReplay, curves, cutoffs_ns, group_chances, scaled_start, utc_ns

FOLDER = REPORTS / "service_policy"
EDGES = [float(e) for e in BIN_EDGES_DAYS]
PRIMARY, READ = (1, 3, 7), (1, 3, 7, 14, 30)
POINTS = [EDGES.index(float(h)) for h in READ]
SERVICE_PRIOR, SLOT_PRIOR, FINE_PRIOR, SCALE_EVIDENCE = 20.0, 50.0, 50.0, 5.0
HALF_LIFE, STRENGTH = 28.0, 200.0
WINDOW_DAYS, MIN_REQUESTS, MIN_GAIN = 56, 300, 0.01
MIX_RATE, SHARED = 2.0, 500.0                      # the rate at which exponential weights are safe for squared error, and how many requests the shared start is worth
DEFAULT = "released model"
METHODS = (DEFAULT, "trees alone", "time slots alone", "scaled start", "recent weeks", "hour of the week", "hour of the week alone", "recent hour of the week", "neighborhood")
KINDS = {
    "enforcement": ("Illegal Parking", "Improper Trash Storage", "Trash Placed Out Early", "Illegal Dumping or Disposal", "Illegally Blocked Sidewalk", "Unauthorized Signage", "Unauthorized Vending",
                    "Construction Debris", "Abandoned Vehicles"),
    "collection and cleaning": ("Missed Waste Pick-up", "Litter & Debris", "Overflowing Trash", "Dead Animal General", "Needle Pickup", "Sticker Request", "Overgrown Weeds", "Illegal Graffiti"),
    "animals": ("Domestic Animal Issue", "Wild Animal Issue", "Lost Pet"),
    "streets and lights": ("Pothole", "Street Light Outage", "Street Light Knockdown", "Street Light Other", "Traffic Signal Request", "Missing / Knocked Down Sign", "New / Modified Sign Request", "Install New Signal"),
    "long repairs": ("Sidewalk Repair", "Planting Request", "Pruning Request", "Tree or Stump Removal"),
    "parks": ("Park Groundskeeping", "Broken Park Equipment", "Parks General Request", "Park Litter & Debris", "Ballfield Issue", "Fallen Tree or Branches"),
    "inspections": ("Rat Activity", "Utility Contractor Complaints", "Building Maintenance Violations", "No Building Permit or Violation of Permit", "ISD Emergency Response"),
}
ANYTHING_ELSE = "anything else"


def kind_of(service: str) -> str:
    return next((kind for kind, names in KINDS.items() if service in names), ANYTHING_ELSE)


def best_so_far(losses: np.ndarray, min_requests: int = MIN_REQUESTS, min_gain: float = MIN_GAIN) -> int:
    """The method (a column) that served these past requests best, if it beat the first column clearly enough and there were enough of them. Otherwise the first."""
    if len(losses) < min_requests:
        return 0
    average = losses.mean(axis=0)
    best = int(average.argmin())
    return best if average[best] <= (1.0 - min_gain) * average[0] else 0


def mixing_weights(own: np.ndarray, everyone: np.ndarray, rate: float = MIX_RATE, shared: float = SHARED) -> np.ndarray:
    """How much each method weighs for a service: less for every bit of error it made on the service's past requests, from a start shared by all services."""
    record = own.sum(axis=0) + shared * everyone.mean(axis=0) if len(own) else shared * everyone.mean(axis=0)
    power = -rate * (record - record.min())
    weights = np.exp(power)
    return weights / weights.sum()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rehearse", action="store_true", help="shuffle the outcomes, write outside the repository, show nothing")
    rehearsal = parser.parse_args(argv).rehearse
    folder = OUTPUTS / "rehearsal" / "service_policy" if rehearsal else FOLDER
    tell = (lambda text: None) if rehearsal else say
    display = (lambda *args, **kwargs: None) if rehearsal else show

    started = clock.time()
    dev = load_development(log=lambda m: tell(m))
    snapshot = snapshot_of(dev)
    prep = load_new_system(dev, log=lambda m: None)
    cases = prep.cases
    opened = cases["opened_at"]
    assert opened.max() < FINAL_HOLDOUT_START
    time_days, state, follow = (prep.outcomes[c].to_numpy() for c in ("time_days", "state", "follow_up_days"))
    opened_ns, ended_ns = utc_ns(cases["opened_at_utc"]), utc_ns(cases["closed_at_utc"])
    if rehearsal:
        rng, order = np.random.default_rng(0), np.arange(len(cases))
        weeks = opened.dt.to_period("W").astype(str).reset_index(drop=True)
        for index in weeks.groupby(weeks).groups.values():
            order[np.asarray(index)] = rng.permutation(np.asarray(index))
        time_days, state = np.minimum(time_days[order], follow), state[order]
        ended_ns = opened_ns + np.rint(time_days * DAY_NS).astype("int64")

    # ---------------------------------------------------------------- every method's forecast for every request of the eight windows
    stored = stored_forecasts("e4_strategies", [SLOT_CURVE, TREES, RELEASED], with_curves=True)
    rows = stored[RELEASED].index.to_numpy()
    folds = make_folds()
    text = lambda column: cases[column].astype("object").where(cases[column].notna(), "unknown").astype(str)
    service, area = text("service_raw"), text("neighborhood")
    index_of = lambda values: pd.factorize(values, sort=True)
    s_code, s_names = index_of(service); a_code, a_names = index_of(area)
    slot = pd.Series(time_slot(prep.features)).map({n: i for i, n in enumerate(TIME_SLOTS)}).to_numpy()
    hour = opened.dt.hour.to_numpy()
    part = np.select([(hour >= a) & (hour < b) for a, b, _ in PARTS_OF_DAY], np.arange(len(PARTS_OF_DAY)), default=0)
    fine = opened.dt.dayofweek.to_numpy() * len(PARTS_OF_DAY) + part                          # 42 cells of the week
    S, K, F, A = len(s_names), len(TIME_SLOTS), 7 * len(PARTS_OF_DAY), len(a_names)
    mornings = daily_cutoffs(folds[0].train_cutoff, folds[-1].test_end)
    utc = cutoffs_ns(mornings)
    at = pd.Index(mornings).get_indexer(information_cutoff(opened.iloc[rows]))
    assert (at >= 0).all()
    replay = lambda cell, n: CountingReplay(opened_ns, time_days, state, cell, n_groups=n, ended_ns=ended_ns)
    wide = lambda chances, n: tuple(np.repeat(p, n, axis=1) for p in chances)
    read = lambda chances, cell: curves(*chances)[at, cell[rows]][:, POINTS]
    by_service, by_slot, by_fine, by_area = replay(s_code, S), replay(s_code * K + slot, S * K), replay(s_code * F + fine, S * F), replay(s_code * A + a_code, S * A)
    own = by_service.counts(utc)
    release = group_chances(own, SERVICE_PRIOR)
    slot_counts, slot_cell, fine_cell = by_slot.counts(utc), s_code * K + slot, s_code * F + fine
    slots = group_chances(slot_counts, SLOT_PRIOR, toward=wide(release, K))
    slot_of_cell = np.repeat(np.arange(S), F) * K + np.array([_slot_of(day, p) for _ in range(S) for day in range(7) for p in range(len(PARTS_OF_DAY))])
    in_the_week = group_chances(by_fine.counts(utc), FINE_PRIOR, toward=tuple(p[:, slot_of_cell] for p in slots))
    scaled = group_chances(own, SERVICE_PRIOR, toward=scaled_start(own, SCALE_EVIDENCE))
    as_stored = lambda name: np.vstack(stored[name]["cif"].to_numpy()).astype("float64")[:, POINTS]
    trees, released = as_stored(TREES), as_stored(RELEASED)
    counting = {
        "time slots alone": read(slots, slot_cell), "scaled start": read(group_chances(slot_counts, SLOT_PRIOR, toward=wide(scaled, K)), slot_cell),
        "recent weeks": read(group_chances(by_slot.counts(utc, HALF_LIFE), STRENGTH, toward=slots), slot_cell), "hour of the week alone": read(in_the_week, fine_cell),
        "recent hour of the week": read(group_chances(by_fine.counts(utc, HALF_LIFE), STRENGTH, toward=in_the_week), fine_cell),
    }
    counting["neighborhood"] = put_together(read(group_chances(by_area.counts(utc), FINE_PRIOR, toward=wide(release, A)), s_code * A + a_code)[:, -1], shape_of(counting["time slots alone"]))
    if not rehearsal:
        assert float(np.abs(counting["time slots alone"] - as_stored(SLOT_CURVE)).max()) < 1e-6, "the replay does not reproduce the stored forecasts"
    half = lambda name: (counting[name] + trees) / 2.0
    forecasts = np.stack([released, trees, counting["time slots alone"], half("scaled start"), half("recent weeks"), half("hour of the week alone"), counting["hour of the week alone"],
                          half("recent hour of the week"), half("neighborhood")], axis=1)[:, :, :len(PRIMARY)]                            # (requests, methods, horizons)
    assert forecasts.shape[1] == len(METHODS)

    # ---------------------------------------------------------------- choose from the past, score what follows
    closed_after, watched = np.where(state[rows] == CLOSED, time_days[rows], np.inf), follow[rows]
    y = np.column_stack([(closed_after <= h).astype("float64") for h in PRIMARY])
    known = watched >= 7.0
    loss = ((forecasts - y[:, None, :]) ** 2).mean(axis=2)
    names, kinds = service.iloc[rows].to_numpy(), np.array([kind_of(s) for s in service.iloc[rows]], dtype=object)
    opened_rows, opened_utc = opened.iloc[rows].reset_index(drop=True), cases["opened_at_utc"].iloc[rows].reset_index(drop=True)
    fold_of = stored[RELEASED]["fold"].astype(str).to_numpy()
    checks = [fold for fold in folds if fold.name >= FIRST_CHECK]
    chosen = {policy: np.zeros(len(rows), dtype="int64") for policy in ("each service", "each kind", "one for all")}
    mixed, choice_rows = released[:, :len(PRIMARY)].copy(), []
    for fold in checks:
        start = cutoff_to_utc(fold.train_cutoff)
        settled = opened_utc + pd.Timedelta(days=7)
        past, now = (known & (settled <= start) & (settled > start - pd.Timedelta(days=WINDOW_DAYS))).to_numpy(), fold_of == fold.name
        chosen["one for all"][now] = best_so_far(loss[past])
        for kind in sorted(set(kinds[now])):
            chosen["each kind"][now & (kinds == kind)] = best_so_far(loss[past & (kinds == kind)])
        for name in sorted(set(names[now])):
            mine, before = now & (names == name), past & (names == name)
            pick = best_so_far(loss[before])
            chosen["each service"][mine] = pick
            choice_rows.append({"service": name, "chosen_on": fold.name, "method": METHODS[pick], "enough": bool(before.sum() >= MIN_REQUESTS)})
            mixed[mine] = np.tensordot(forecasts[mine], mixing_weights(loss[before], loss[past]), axes=([1], [0]))
    scored = known & (fold_of >= FIRST_CHECK)
    everyone = np.arange(len(rows))
    errors = {policy: loss[everyone, pick] for policy, pick in chosen.items()}
    errors["a weighted mix"] = ((mixed - y) ** 2).mean(axis=1)
    hindsight = np.zeros(len(rows), dtype="int64")
    for name in set(names[scored]):
        mine = scored & (names == name)
        hindsight[mine] = int(loss[mine].mean(axis=0).argmin())
    errors["hindsight (not a procedure)"] = loss[everyone, hindsight]
    base = loss[:, 0]

    answered = request_status(prep)[rows] == "supported"
    lately = pd.Series(names[answered & (opened_utc > cutoff_to_utc(FINAL_HOLDOUT_START) - pd.Timedelta(days=28)).to_numpy()]).value_counts(normalize=True)
    in_scope = pd.Series(names[scored & answered]).value_counts(normalize=True)
    weight = pd.Series(names).map((lately / in_scope).replace([np.inf], np.nan)).fillna(0.0).to_numpy()
    populations = {"all requests": (scored, None), "answered requests": (scored & answered, None), "answered, on the mix of the last four weeks": (scored & answered & (weight > 0), weight)}

    def contest(candidates: Dict[str, np.ndarray], label: str) -> pd.DataFrame:
        out = []
        for population, (mask, weights) in populations.items():
            for name, error in candidates.items():
                if weights is None:
                    d = paired(error[mask], base[mask], opened_rows[mask]); level = float(base[mask].mean())
                    d = {k: 100.0 * d[k] / level for k in ("difference", "ci_low", "ci_high")}
                    score = float(error[mask].mean())
                else:
                    w = paired_weighted(error[mask], base[mask], weights[mask], opened_rows[mask]); d = {"difference": w["difference_pct"], "ci_low": w["ci_low_pct"], "ci_high": w["ci_high_pct"]}
                    score = float(np.average(error[mask], weights=weights[mask]))
                out.append({"population": population, label: name, "_requests": int(mask.sum()), "squared_error": score, "difference_pct": d["difference"], "low_pct": d["ci_low"], "high_pct": d["ci_high"]})
        return pd.DataFrame(out)

    policies = contest(errors, "procedure")
    display(write(policies, folder, "policies"), view_of="service_policy/policies.csv", title="EVERY PROCEDURE AGAINST THE RELEASED MODEL, on the six later windows (percent, negative is better)", float_format=lambda v: f"{v:.3f}")
    methods = contest({name: loss[:, i] for i, name in enumerate(METHODS) if i}, "method")
    display(write(methods, folder, "methods"), view_of="service_policy/methods.csv", title="EVERY SINGLE METHOD FOR ALL SERVICES ALIKE", float_format=lambda v: f"{v:.3f}")
    table_rows = []
    for kind in list(KINDS) + [ANYTHING_ELSE]:
        mask = scored & (kinds == kind)
        if mask.sum() < 500:
            continue
        level = float(base[mask].mean())
        row = {"kind": kind, "_requests": int(mask.sum()), "squared_error_of_the_released_model": level}
        for policy, column in (("each service", "each_service"), ("each kind", "each_kind"), ("a weighted mix", "weighted_mix"), ("hindsight (not a procedure)", "hindsight")):
            d = paired(errors[policy][mask], base[mask], opened_rows[mask])
            row.update({f"{column}_pct": 100.0 * d["difference"] / level, f"{column}_low": 100.0 * d["ci_low"] / level, f"{column}_high": 100.0 * d["ci_high"] / level})
        table_rows.append(row)
    by_kind = pd.DataFrame(table_rows)
    display(write(by_kind, folder, "by_kind")[["kind", "squared_error_of_the_released_model", "each_service_pct", "each_kind_pct", "weighted_mix_pct", "weighted_mix_low", "weighted_mix_high", "hindsight_pct"]],
            view_of="service_policy/by_kind.csv", title="BY KIND OF SERVICE (percent against the released model)", float_format=lambda v: f"{v:.3f}")
    choices = pd.DataFrame(choice_rows)
    kept = choices[choices["enough"]].drop(columns="enough")                                  # a service with too little evidence stays with the released model, and is not listed
    display(write(kept, folder, "choices").pivot(index="service", columns="chosen_on", values="method").fillna("").reset_index(), view_of="service_policy/choices.csv", title="WHAT EACH SERVICE CHOSE")

    if rehearsal:
        say(f"the rehearsal ran to the end in {clock.time() - started:.0f}s, on shuffled outcomes. Nothing is shown.")
        return 0
    procedures = policies[policies["procedure"] != "hindsight (not a procedure)"]
    met = procedures[(procedures["difference_pct"] <= -2.0) & (procedures["high_pct"] < 0)]
    record_run("service_policy", snapshot, {"window_days": WINDOW_DAYS, "min_requests": MIN_REQUESTS, "min_gain": MIN_GAIN, "mix_rate": MIX_RATE, "shared": SHARED, "methods": list(METHODS), "bar_pct": 2.0},
               {"procedures_over_the_bar": sorted(set(met["procedure"])),
                "difference_pct": {population: {row["procedure"]: round(float(row["difference_pct"]), 3) for _, row in part.iterrows()} for population, part in policies.groupby("population")}},
               clock.time() - started)
    say(f"\nprocedures at least 2% better than the released model: {', '.join(sorted(set(met['procedure']))) or 'none'}")
    say(f"tables in {folder.relative_to(ROOT).as_posix()}; {clock.time() - started:.0f}s")
    return 0


def _slot_of(weekday: int, part: int) -> int:
    """The release's time slot that most of a cell of the week lies in, ignoring public holidays: where a cell's curve starts from."""
    middle = (PARTS_OF_DAY[part][0] + PARTS_OF_DAY[part][1]) / 2.0
    name = "weekend_or_holiday" if weekday >= 5 or (weekday == 4 and middle >= 17) else "working_hours" if 7 <= middle < 17 else "weekday_off_hours"
    return TIME_SLOTS.index(name)


if __name__ == "__main__":
    raise SystemExit(main())
