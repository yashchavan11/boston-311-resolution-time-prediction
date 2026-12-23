"""The little-history questions asked of the legacy system, where there are years to ask them in.

little_history.py makes large new-system services look new and finds that
a starting curve scaled to the service's speed gets a counting curve to
its full accuracy with about half as many cases. That rests on 15 weeks
and 19 services, and its settings were looked at on those same weeks. The
legacy system has five years and 39 large request types that none of
those settings ever saw.

Two parts
---------
1. Does early speed carry over? For each service, its closing speed in a
   stretch of intervals is its closures there divided by the closures it
   would have had at the all-services chances. If a service that is twice
   as fast as average in its first day were twice as fast in every later
   interval, scaling the whole curve by one number would be exact. The
   table gives, for both systems, how much of the speed measured in one
   stretch shows up in a later one (the slope of one log speed on the
   other, across services).

2. Large legacy request types made to look new. As in little_history.py:
   only the cases a type opened in the last D days are visible, everything
   else in the system stays, and the forecasts for its real requests are
   scored. The legacy files name a "reason" for each request type (Street
   Lights, Sanitation), which stands in for the new system's team.

   Every fifth morning of 2019 to 2023 is replayed (366 mornings, so every
   day of the week comes up equally often), with history from January
   2017.

Starting points: as in little_history.py, with the reason in the team's
place. The full-history curve here counts every case since 2017 the same.
drift_tracking.py shows that such a curve falls behind after a few months,
so a type with 56 days of visible history can beat it. The share of the
full-history gain is still the right yardstick for the first weeks.

Tables in reports/next_model/little_history/
--------------------------------------------
speed_carry_over.csv          part 1, both systems
legacy_made_young.csv         part 2, all 39 types together
legacy_made_young_by_type.csv part 2, per request type

Run:  python benchmarks/next_model/little_history_legacy.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.config import FINAL_HOLDOUT_START
from b311.features import daily_cutoffs, information_cutoff
from b311.target import BIN_EDGES_DAYS
from benchmarks.next_model.common import REPORTS, load_development, load_new_system, paired, record_run, snapshot_of, write
from benchmarks.next_model.drift_tracking import HISTORY_FROM, MIN_CASES, SCORED_FROM, SCORED_UNTIL, labels_of, legacy_cases
from benchmarks.next_model.little_history import (
    CHALLENGERS, METHODS, SERVICE_PRIOR, YOUNG_DAYS, made_new, pooled_by_group, usual_group, window_counts,
)
from benchmarks.next_model.tracking import CountingReplay, Counts, curves, cutoffs_ns, group_chances, overall_chances, utc_ns

FOLDER = REPORTS / "little_history"
EVERY = 5                                               # every fifth morning is replayed
HORIZONS = (1, 3, 7, 30)                                # as in drift_tracking.labels_of
EDGE = {h: list(BIN_EDGES_DAYS).index(float(h)) for h in HORIZONS}
EDGES = np.array(BIN_EDGES_DAYS)
STRETCHES = {"first day": EDGES <= 1.0, "1 to 3 days": (EDGES > 1) & (EDGES <= 3), "3 to 7 days": (EDGES > 3) & (EDGES <= 7), "7 to 14 days": (EDGES > 7) & (EDGES <= 14),
             "14 to 30 days": (EDGES > 14) & (EDGES <= 30), "30 to 90 days": EDGES > 30}
MIN_EXPECTED = {"legacy": 30.0, "new system": 10.0}     # a speed is measured only where this many closures were expected; the new system is smaller
NEW_SYSTEM_MIN_CASES = 500


def log_speeds(counts: Counts, names, min_expected: float) -> pd.DataFrame:
    """Log of (closures seen / closures expected at the all-groups chances) for each group and stretch, at the one morning in ``counts``."""
    closed0, _ = overall_chances(counts)
    out = {}
    for label, mask in STRETCHES.items():
        expected = (counts.at_risk[0][:, mask] * closed0[0][None, mask]).sum(axis=1)
        seen = counts.closed[0][:, mask].sum(axis=1)
        out[label] = np.where(expected >= min_expected, np.log((seen + 1.0) / (expected + 1.0)), np.nan)
    return pd.DataFrame(out, index=names)


def carry_over(speeds: pd.DataFrame, system: str) -> pd.DataFrame:
    labels = list(STRETCHES)
    out = []
    for i, early in enumerate(labels[:-1]):
        for late in labels[i + 1:]:
            both = speeds[[early, late]].dropna()
            if len(both) < 10:
                continue
            slope = float(np.polyfit(both[early].to_numpy(), both[late].to_numpy(), 1)[0])
            out.append({"system": system, "speed_measured_in": early, "applied_to": late, "services": int(len(both)), "carried_over_slope": slope,
                        "correlation": float(both.corr().iloc[0, 1])})
    return pd.DataFrame(out)


def main() -> int:
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
    started = time.time()
    dev = load_development(log=lambda m: print(m, flush=True))
    snapshot = snapshot_of(dev)

    # ---------------------------------------------------------------- the new system, for part 1 only
    prep = load_new_system(dev, log=lambda m: None)
    service = prep.cases["service_raw"].astype("object").where(prep.cases["service_raw"].notna(), "unknown")
    volume = service.value_counts()
    new_names = sorted(volume.index)
    new_code = service.map({name: i for i, name in enumerate(new_names)}).to_numpy()
    new_engine = CountingReplay(utc_ns(prep.cases["opened_at_utc"]), prep.outcomes["time_days"].to_numpy(), prep.outcomes["state"].to_numpy(), new_code, n_groups=len(new_names),
                                ended_ns=utc_ns(prep.cases["closed_at_utc"]))
    last_morning = [m for m in daily_cutoffs(FINAL_HOLDOUT_START - pd.Timedelta(days=3), FINAL_HOLDOUT_START) if m < FINAL_HOLDOUT_START][-1]
    new_speeds = log_speeds(new_engine.counts(cutoffs_ns([last_morning])), new_names, MIN_EXPECTED["new system"])
    new_speeds = new_speeds.loc[[name for name in new_names if volume[name] >= NEW_SYSTEM_MIN_CASES and name != "unknown"]]
    del prep, new_engine

    # ---------------------------------------------------------------- the legacy system
    cases = legacy_cases(dev)
    legacy = dev[(dev["source_system"] == "legacy") & (dev["opened_at"] >= HISTORY_FROM) & (dev["opened_at"] < SCORED_UNTIL)]
    assert len(legacy) == len(cases) and (utc_ns(legacy["opened_at_utc"]) == cases["opened_ns"].to_numpy()).all()
    cases["reason"] = legacy["service_group_raw"].astype("object").where(legacy["service_group_raw"].notna(), "unknown").to_numpy()
    cases["type"] = cases["type"].where(cases["type"].notna(), "unknown")
    del dev, legacy
    in_scored = (cases["opened_at"] >= SCORED_FROM) & (cases["opened_at"] < SCORED_UNTIL)
    volume = cases.loc[in_scored, "type"].value_counts()
    large = sorted(name for name in volume[volume >= MIN_CASES].index if name != "unknown")
    names = sorted(cases["type"].unique()); code = {name: i for i, name in enumerate(names)}
    type_code = cases["type"].map(code).to_numpy()
    opened_ns = cases["opened_ns"].to_numpy(); ended_ns = cases["closed_ns"].to_numpy()
    time_days = cases["time_days"].to_numpy(); state = cases["state"].to_numpy()
    print(f"legacy cases from {HISTORY_FROM:%Y}: {len(cases):,} of {len(names)} request types; {len(large)} types with {MIN_CASES:,} or more cases in {SCORED_FROM:%Y} to {SCORED_UNTIL.year - 1}")
    engine = CountingReplay(opened_ns, time_days, state, type_code, n_groups=len(names), ended_ns=ended_ns)
    mornings = daily_cutoffs(SCORED_FROM, SCORED_UNTIL)[::EVERY]
    utc = cutoffs_ns(mornings)
    n_mornings = len(mornings)
    type_counts = engine.counts(utc, None)
    del engine
    everyone = Counts(*(part.sum(axis=1, keepdims=True) for part in (type_counts.at_risk, type_counts.closed, type_counts.competing)))

    # ---------------------------------------------------------------- part 1: does early speed carry over?
    legacy_speeds = log_speeds(Counts(type_counts.at_risk[-1:], type_counts.closed[-1:], type_counts.competing[-1:]), names, MIN_EXPECTED["legacy"]).loc[large]
    carry = pd.concat([carry_over(legacy_speeds, f"legacy, {len(legacy_speeds)} request types"), carry_over(new_speeds, f"new system, {len(new_speeds)} services")], ignore_index=True)
    write(carry, FOLDER, "speed_carry_over")
    print("\nPART 1. HOW MUCH OF A SERVICE'S SPEED IN ONE STRETCH SHOWS UP IN A LATER ONE (1 = all of it, 0 = none, below 0 = the opposite)")
    print(carry.pivot_table(index=["system", "speed_measured_in"], columns="applied_to", values="carried_over_slope", sort=False).round(2).to_string())

    # ---------------------------------------------------------------- part 2: large types made to look new
    usual_reason, reason_names = usual_group(cases["reason"].to_numpy(), type_code, opened_ns, utc, len(names))
    reason_counts = pooled_by_group(type_counts, usual_reason, len(reason_names))
    full_curves = curves(*group_chances(type_counts, SERVICE_PRIOR))

    scored = cases[in_scored & cases["type"].isin(large)].reset_index(drop=True)
    morning_of = pd.Index(mornings).get_indexer(information_cutoff(scored["opened_at"]))
    scored = scored[morning_of >= 0].reset_index(drop=True); morning_of = morning_of[morning_of >= 0]
    y = labels_of(scored)                                                                 # closed within 1, 3, 7 and 30 days; missing where not watched that long
    cohort7 = ~np.isnan(y[:, :3]).any(axis=1); known30 = ~np.isnan(y[:, 3])
    scored_code = scored["type"].map(code).to_numpy()
    print(f"\nPART 2. {len(large)} LARGE LEGACY TYPES MADE TO LOOK NEW: {len(mornings)} mornings, {len(scored):,} requests forecast, {int(cohort7.sum()):,} with all three primary answers")

    sorted_by_type = {}
    for name in large:
        of = np.flatnonzero(type_code == code[name]); of = of[np.argsort(opened_ns[of], kind="stable")]
        sorted_by_type[name] = (opened_ns[of], time_days[of], state[of], ended_ns[of])
    pooled, per_type = [], []
    methods = METHODS + ("full_history",)
    for days in YOUNG_DAYS:
        loss = {method: np.full((len(scored), len(HORIZONS)), np.nan) for method in methods}
        visible_cases = {}
        for name in large:
            s = code[name]
            mine = scored_code == s
            visible = window_counts(*sorted_by_type[name], utc, days)
            r = usual_reason[:, s]
            pool = tuple(np.where((r >= 0)[:, None], part[np.arange(n_mornings), np.maximum(r, 0)], whole[:, 0])
                         for part, whole in zip((reason_counts.at_risk, reason_counts.closed, reason_counts.competing), (everyone.at_risk, everyone.closed, everyone.competing)))
            made = made_new(visible, (type_counts.at_risk[:, s], type_counts.closed[:, s], type_counts.competing[:, s]), everyone, pool)
            made["full_history"] = full_curves[:, s, :]
            at = morning_of[mine]
            visible_cases[name] = float(visible[0][at, 0].mean())
            for method, curve in made.items():
                loss[method][mine] = (curve[at][:, [EDGE[h] for h in HORIZONS]] - y[mine]) ** 2
        primary = {method: loss[method][:, :3].mean(axis=1) for method in methods}
        for scope, mask in [("all of them", np.ones(len(scored), dtype=bool))] + [(name, scored_code == code[name]) for name in large]:
            use7, use30 = mask & cohort7, mask & known30
            floor, ceiling = float(primary["knows_nothing"][use7].mean()), float(primary["full_history"][use7].mean())
            floor30, ceiling30 = float(loss["knows_nothing"][use30, 3].mean()), float(loss["full_history"][use30, 3].mean())
            for method in methods:
                score, score30 = float(primary[method][use7].mean()), float(loss[method][use30, 3].mean())
                row = {"days_of_history_visible": days, "request_type": scope, "method": method, "requests": int(use7.sum()),
                       "visible_cases": float(np.mean(list(visible_cases.values()))) if scope == "all of them" else visible_cases[scope],
                       "primary_brier": score, "share_of_full_history_gain": (floor - score) / (floor - ceiling) if floor > ceiling else np.nan,
                       "requests_30d": int(use30.sum()), "brier_30d": score30, "share_of_full_history_gain_30d": (floor30 - score30) / (floor30 - ceiling30) if floor30 > ceiling30 else np.nan}
                if scope == "all of them" and method in CHALLENGERS:
                    d = paired(primary[method][use7], primary["release_start"][use7], scored.loc[use7, "opened_at"])
                    d30 = paired(loss[method][use30, 3], loss["release_start"][use30, 3], scored.loc[use30, "opened_at"])
                    row.update(vs_release_start=d["difference"], ci_low=d["ci_low"], ci_high=d["ci_high"], vs_release_start_pct=100.0 * d["difference"] / float(primary["release_start"][use7].mean()),
                               vs_release_start_30d=d30["difference"], ci_low_30d=d30["ci_low"], ci_high_30d=d30["ci_high"],
                               vs_release_start_30d_pct=100.0 * d30["difference"] / float(loss["release_start"][use30, 3].mean()))
                (pooled if scope == "all of them" else per_type).append(row)
        print(f"  {days} days of history visible: done ({time.time() - started:.0f}s)", flush=True)
    young, by_type = pd.DataFrame(pooled), pd.DataFrame(per_type)
    write(young, FOLDER, "legacy_made_young"); write(by_type, FOLDER, "legacy_made_young_by_type")

    print("\nprimary metric (lower is better), and the share of the full-history gain each starting point recovers")
    print(young.pivot_table(index="days_of_history_visible", columns="method", values="primary_brier", sort=False).round(4).to_string())
    print(young.pivot_table(index="days_of_history_visible", columns="method", values="share_of_full_history_gain", sort=False).round(3).to_string())
    print("visible cases per type, on average:", young.groupby("days_of_history_visible")["visible_cases"].first().round(0).to_dict())
    print("the 30-day question:")
    print(young.pivot_table(index="days_of_history_visible", columns="method", values="share_of_full_history_gain_30d", sort=False).round(3).to_string())
    print("against the released starting point (percent, with 95% intervals of the difference):")
    print(young[young["method"].isin(CHALLENGERS)][["days_of_history_visible", "method", "vs_release_start_pct", "ci_low", "ci_high", "vs_release_start_30d_pct", "ci_low_30d", "ci_high_30d"]]
          .round(5).to_string(index=False))
    better = by_type[by_type["method"].isin(("release_start", "scaled_start", "split_scaled"))].pivot_table(index=["days_of_history_visible", "request_type"], columns="method", values="primary_brier")
    wins = better.groupby(level=0).apply(lambda t: pd.Series({"types": len(t), "scaled_start_better_in": int((t["scaled_start"] < t["release_start"]).sum()),
                                                              "split_scaled_better_in": int((t["split_scaled"] < t["release_start"]).sum())}))
    print("\nin how many of the request types a scaled start beats the released one (primary metric):"); print(wins.to_string())

    pick = lambda days, method, column: round(float(young[(young["days_of_history_visible"] == days) & (young["method"] == method)][column].iloc[0]), 4)
    def slope(system, early, late):
        found = carry[carry["system"].str.startswith(system) & (carry["speed_measured_in"] == early) & (carry["applied_to"] == late)]["carried_over_slope"]
        return round(float(found.iloc[0]), 3) if len(found) else None
    record_run("little_history_legacy", snapshot,
               {"history_from": str(HISTORY_FROM.date()), "scored_from": str(SCORED_FROM.date()), "scored_until": str(SCORED_UNTIL.date()), "every_nth_morning": EVERY,
                "min_cases": MIN_CASES, "types": len(large), "young_days": list(YOUNG_DAYS)},
               {"requests": int(cohort7.sum()),
                "share_of_full_history_gain": {str(days): {method: pick(days, method, "share_of_full_history_gain") for method in METHODS} for days in YOUNG_DAYS},
                "share_of_full_history_gain_30d": {str(days): {method: pick(days, method, "share_of_full_history_gain_30d") for method in METHODS} for days in YOUNG_DAYS},
                "first_day_speed_carried_to": {system: {late: slope(system, "first day", late) for late in ("1 to 3 days", "3 to 7 days", "7 to 14 days", "14 to 30 days")}
                                               for system in ("legacy", "new system")}},
               time.time() - started)
    print(f"\ntables in {FOLDER}; {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
