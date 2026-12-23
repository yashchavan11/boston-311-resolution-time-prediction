"""Which simple model is the one to beat?

Before any new piece of information is tried, the comparison it has to
win is fixed. The brief names the candidates: the service curve recounted
daily, the curve split by service, time slot and neighborhood, an
hour-of-week and holiday curve with partial pooling, the trees alone and
the released blend. This script scores them all on the same requests and
locks one simple comparator, by a rule that is written here before the
script was first run.

Every counting model is recounted each morning from what the City had
published by then (the replay of ``counting.py``). The trees and the
blend are the forecasts stored when the released model was chosen.

The candidates
--------------
service                  one closing curve per service: the product's reference
slot                     service, then three time slots: the released model's counting half
slot_neighborhood        service, time slot, neighborhood
day_kind_part            service, kind of day (Monday to Thursday; Friday or the eve of a holiday;
                         Saturday; Sunday or a holiday), then six parts of the day: 24 cells
                         that stand for the hour of the week, each pulled toward its kind of day
slot_part                service, time slot, then the six parts of the day
day_kind_part_neighborhood   the hour-of-week curve, then neighborhood
*_recent                 the same splits on two scales: the last weeks (cases halve in weight every
                         28 days) pulled toward the cell's own long run as if 200 cases of it were added

Which requests
--------------
answered       the product would have shown a forecast on the day (the released support rule). This is
               the population of the earlier comparisons. Illegal Parking is 0.6% of it.
supportable    the service had at least 100 cases of support for each of the 1-, 3- and 7-day questions
               on the day: the support rule without its month-old requirement. Opening times only.
               Illegal Parking enters a week after it joined the new system.
current mix    supportable requests, each service weighted to its share of the last 28 days of
               development (opening times only). This is the mix the product faces now.

The rule that locks the comparator, fixed before the first run
---------------------------------------------------------------
For the primary metric (mean Brier score over 1, 3 and 7 days): the counting model with the lowest
score on supportable requests at the current mix. A model within 0.2% of the best counts as tied
with it, and among tied models the one with the fewest splits is taken, and all-history before two
scales. The same rule, on the 8-hour Brier score, locks the comparator of the short-horizon study.
The trees and the blend are not candidates: they are what a simple model is compared against.

This choice is made on the same development requests on which challengers will later be compared.
A comparator picked as the best of several on those requests is a little flattered, which makes it
harder to beat, not easier.

Tables in reports/request_signals/baselines/
--------------------------------------------
scores.csv          every model, population and horizon, with its difference from the reference and an interval
by_service.csv      every service with 500 or more supportable requests
current_mix.csv     the weights
selection.json      the rule applied

Run:  python benchmarks/request_signals/baselines.py
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.config import FINAL_HOLDOUT_START, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES
from b311.experiments import make_folds
from b311.features import daily_cutoffs, information_cutoff, support_status, support_table
from benchmarks.request_signals import common
from benchmarks.request_signals.common import REFERENCE, RELEASED, SLOT_CURVE, TREES
from benchmarks.request_signals.counting import Replay, brier_at, primary_loss, stack

FOLDER = common.REPORTS / "baselines"
HORIZONS = (("primary", None), ("4 hours", 4 / 24), ("8 hours", 8 / 24), ("1 day", 1.0), ("3 days", 3.0), ("7 days", 7.0), ("14 days", 14.0), ("30 days", 30.0))
MIX_WINDOW_DAYS = 28
TIE_PCT = 0.2
# fewest splits first; an all-history model before its two-scale twin
SIMPLICITY = ["service", "slot", "day_kind_part", "slot_part", "slot_neighborhood", "day_kind_part_neighborhood",
              "service_recent", "slot_recent", "day_kind_part_recent", "slot_neighborhood_recent"]


def supportable_status(prep) -> np.ndarray:
    """The released support rule without its month-old requirement, for every development request. Opening times only."""
    dev = prep.cases
    service = dev["service_raw"].astype("object").fillna("unknown")
    support = support_table(dev.assign(service_raw=service), daily_cutoffs(dev["opened_at"].min(), FINAL_HOLDOUT_START))
    at_request = support.reindex(pd.MultiIndex.from_arrays([information_cutoff(dev["opened_at"]), service])).fillna(0.0)
    at_request.index = dev.index
    return support_status(at_request, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, month_old_cases=0).to_numpy()


def current_mix_weights(service: np.ndarray, opened: pd.Series, eligible: np.ndarray, scored: np.ndarray, min_scored: int = 50):
    """A weight per request so that scored requests stand for the mix of services of the last weeks of development.

    ``eligible`` marks the population (supportable requests), ``scored`` the eligible requests that have a score at
    the horizon in question. A service's share is counted on eligible requests opened in the last ``MIX_WINDOW_DAYS``
    days of development, from opening times alone. Each of its scored requests gets share / number scored. A service
    with fewer than ``min_scored`` scored requests is left out and the other shares are scaled up. Returns the
    weights and a table of the mix.
    """
    recent = eligible & (opened >= FINAL_HOLDOUT_START - pd.Timedelta(days=MIX_WINDOW_DAYS)).to_numpy()
    share = pd.Series(service[recent]).value_counts(normalize=True)
    n_scored = pd.Series(service[scored]).value_counts()
    table = pd.DataFrame({"share_of_recent_requests": share, "scored_requests": n_scored.reindex(share.index).fillna(0).astype(int)})
    table["used"] = table["scored_requests"] >= min_scored
    table["weight"] = np.where(table["used"], table["share_of_recent_requests"], 0.0)
    table["weight"] = table["weight"] / table["weight"].sum()
    per_request = pd.Series(service).map(table["weight"] / table["scored_requests"].replace(0, np.nan)).fillna(0.0).to_numpy()
    per_request = np.where(scored, per_request, 0.0)
    return per_request, table.reset_index().rename(columns={"index": "service"})


def main() -> int:
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
    started = time.time()
    prep = common.load_new_system(log=lambda m: print(m, flush=True))
    stored = common.stored_forecasts("e4_strategies", [REFERENCE, SLOT_CURVE, TREES, RELEASED], with_curves=True)
    rows = stored[REFERENCE].index.to_numpy()
    cases = prep.cases
    opened = cases["opened_at"].iloc[rows].reset_index(drop=True)
    fold_of = stored[REFERENCE]["fold"].to_numpy()
    service = cases["service_raw"].astype("object").fillna("unknown").iloc[rows].to_numpy()
    status = common.request_status(prep)[rows]
    supportable = supportable_status(prep)[rows] == "supported"

    replay = Replay(prep, rows)
    slot = replay.slot_level(); hood = replay.column_level("neighborhood", cases["neighborhood"])
    kind = replay.day_kind_level(); part = replay.part_of_day_level()
    chains = {"service": [], "slot": [slot], "slot_neighborhood": [slot, hood], "day_kind_part": [kind, part], "slot_part": [slot, part],
              "day_kind_part_neighborhood": [kind, part, hood]}
    curves = {}
    for name, levels in chains.items():
        t = time.time()
        curves[name] = replay.nested(levels)
        print(f"  {name:28s} replayed in {time.time() - t:5.1f} s", flush=True)
    for name in ("service", "slot", "day_kind_part", "slot_neighborhood"):
        t = time.time()
        curves[f"{name}_recent"] = replay.nested(chains[name], recent_half_life=28.0, recent_strength=200.0)
        print(f"  {name + '_recent':28s} replayed in {time.time() - t:5.1f} s", flush=True)
    assert np.abs(curves["service"] - stack(stored[REFERENCE])).max() < 1e-6 and np.abs(curves["slot"] - stack(stored[SLOT_CURVE])).max() < 1e-6
    curves["trees"] = stack(stored[TREES]); curves["blend"] = stack(stored[RELEASED])
    simple = [name for name in curves if name not in ("trees", "blend")]

    def loss_of(name: str, horizon) -> np.ndarray:
        return primary_loss(curves[name], prep, rows) if horizon is None else brier_at(curves[name], prep, rows, horizon)

    folds = [f.name for f in make_folds()]
    score_rows, mix_tables = [], {}
    for label, horizon in HORIZONS:
        losses = {name: loss_of(name, horizon) for name in curves}
        known = ~np.isnan(losses["service"])
        populations = {"answered": known & (status == "supported"), "supportable": known & supportable, "all requests": known}
        weights, mix = current_mix_weights(service, opened, supportable, known & supportable)
        mix_tables[label] = mix
        for population, mask in list(populations.items()) + [("current mix", known & supportable & (weights > 0))]:
            w = weights[mask] if population == "current mix" else np.ones(int(mask.sum()))
            for name in curves:
                value = float(np.average(losses[name][mask], weights=w))
                row = {"population": population, "horizon": label, "model": name, "requests": int(mask.sum()), "score": value}
                if name != "service":
                    out = common.paired_weighted(losses[name][mask], losses["service"][mask], w, opened[mask])
                    row.update({"vs_reference_pct": out["difference_pct"], "ci_low_pct": out["ci_low_pct"], "ci_high_pct": out["ci_high_pct"]})
                    if population != "current mix":
                        row["folds_better"] = sum(1 for f in folds if (mask & (fold_of == f)).sum() > 0
                                                  and losses[name][mask & (fold_of == f)].mean() < losses["service"][mask & (fold_of == f)].mean())
                score_rows.append(row)
    scores = pd.DataFrame(score_rows)
    common.write(scores, FOLDER, "scores")
    mix = mix_tables["primary"].merge(mix_tables["8 hours"][["service", "scored_requests"]].rename(columns={"scored_requests": "scored_requests_8_hours"}), on="service")
    common.write(mix, FOLDER, "current_mix")

    for label in ("primary", "8 hours", "4 hours"):
        view = scores[scores["horizon"] == label].pivot(index="model", columns="population", values="vs_reference_pct").reindex(list(curves))
        base = scores[(scores["horizon"] == label)].pivot(index="model", columns="population", values="score").reindex(list(curves))
        print(f"\n{label}: score, then % against the reference (negative is better)")
        print(base.round(5).join(view.round(2), rsuffix=" %").to_string(), flush=True)

    # ------------------------------------------------------------------ by service
    known = ~np.isnan(loss_of("service", None))
    known8 = ~np.isnan(loss_of("service", 8 / 24))
    by_service = []
    counts = pd.Series(service[known & supportable]).value_counts()
    for name_s, count in counts.items():
        if count < 500:
            continue
        m = known & supportable & (service == name_s); m8 = known8 & supportable & (service == name_s)
        row = {"service": name_s, "requests": int(count)}
        for label, horizon, mask in (("primary", None, m), ("8h", 8 / 24, m8)):
            ref = float(loss_of("service", horizon)[mask].mean())
            row[f"{label}_reference"] = ref
            for model in curves:
                if model != "service":
                    row[f"{label}_{model}_pct"] = 100 * (float(loss_of(model, horizon)[mask].mean()) - ref) / ref
        by_service.append(row)
    by_service = pd.DataFrame(by_service)
    common.write(by_service, FOLDER, "by_service")
    show = ["service", "requests", "primary_reference"] + [f"primary_{m}_pct" for m in ("slot", "slot_neighborhood", "day_kind_part", "slot_recent", "day_kind_part_recent", "trees", "blend")]
    print("\nby service, primary metric: % against the reference")
    print(by_service[show].round(3).to_string(index=False), flush=True)
    show8 = ["service", "requests", "8h_reference"] + [f"8h_{m}_pct" for m in ("slot", "slot_neighborhood", "day_kind_part", "slot_part", "day_kind_part_recent", "trees", "blend")]
    print("\nby service, 8 hours: % against the reference")
    print(by_service[show8].round(3).to_string(index=False), flush=True)

    # ------------------------------------------------------------------ the rule
    def lock(label: str) -> dict:
        table = scores[(scores["horizon"] == label) & (scores["population"] == "current mix") & scores["model"].isin(simple)].set_index("model")["score"]
        best = float(table.min())
        tied = [m for m in SIMPLICITY if m in table.index and 100 * (table[m] - best) / best <= TIE_PCT]
        chosen = tied[0]
        return {"horizon": label, "best_model": str(table.idxmin()), "best_score": best, "tied_within_pct": TIE_PCT, "tied_models": tied, "locked": chosen,
                "locked_score": float(table[chosen]), "scores": {m: float(table[m]) for m in SIMPLICITY if m in table.index}}

    selection = {"rule": "lowest score among counting models on supportable requests at the current mix of services; models within 0.2% of the best are tied "
                         "and the one with the fewest splits is taken, all-history before two scales",
                 "primary": lock("primary"), "eight_hours": lock("8 hours"), "four_hours": lock("4 hours")}
    for label, key in (("primary", "primary"), ("8 hours", "eight_hours")):
        chosen = selection[key]["locked"]
        horizon = dict(HORIZONS)[label]
        la, lb = loss_of("blend", horizon), loss_of(chosen, horizon)
        knownh = ~np.isnan(la)
        weights, _ = current_mix_weights(service, opened, supportable, knownh & supportable)
        m = knownh & supportable & (weights > 0)
        selection[key]["blend_against_locked_current_mix"] = common.paired_weighted(la[m], lb[m], weights[m], opened[m])
        m2 = knownh & supportable
        selection[key]["blend_against_locked_supportable"] = common.paired_weighted(la[m2], lb[m2], np.ones(int(m2.sum())), opened[m2])
        lt = loss_of("trees", horizon)
        selection[key]["trees_against_locked_current_mix"] = common.paired_weighted(lt[m], lb[m], weights[m], opened[m])
    FOLDER.mkdir(parents=True, exist_ok=True)
    (FOLDER / "selection.json").write_text(json.dumps(selection, indent=1, default=float) + "\n", encoding="utf-8")
    print(json.dumps(selection, indent=1, default=float), flush=True)
    common.record_run("baselines", prep.snapshot,
                      {"candidates": simple, "recent_half_life_days": 28, "recent_strength_cases": 200, "mix_window_days": MIX_WINDOW_DAYS, "tie_pct": TIE_PCT},
                      {"locked_primary": selection["primary"]["locked"], "locked_eight_hours": selection["eight_hours"]["locked"],
                       "primary_scores_current_mix": selection["primary"]["scores"], "eight_hour_scores_current_mix": selection["eight_hours"]["scores"]},
                      time.time() - started)
    print(f"done in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
