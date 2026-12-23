"""When a service's closing behaviour shifts, which way of counting follows it?

Why this is asked
-----------------
In the final evaluation the released model said 94% of Illegal Parking
requests would be closed within a week, and 84.5% were. The model averages
over everything a service has done since it joined the new system. If the
service changes, an average over all history follows slowly. A count that
trusts recent cases more follows quickly and is noisier when nothing has
changed. Which of the two costs more cannot be learned from the new
system: it has 15 weeks of development forecasts and one service that
moved. The legacy system has years, for dozens of request types, including
the one that became Illegal Parking.

What is replayed
----------------
Every legacy request type with at least 5,000 cases in 2019 to 2023. For
each morning of those five years the closing curve of each type is counted
from what had been recorded by 08:30 that morning, starting from January
2017, and used to forecast the requests of the following day, exactly as
the reference model works (information cutoff, exclusive cutoffs, small
types pulled toward the all-types curve). Only the weighting of cases
differs between the variants:

all_history                  every case since January 2017 counts the same: the reference model, grown old
decay_H                      a case counts one half for every H days of age (H = 14, 28, 60, 180, 365)
recent_H_over_long_run_M     cases weighted with half-life H, pulled toward the type's own all-history curve as if M cases of
                             it had been added. A busy type follows its recent cases, a quiet one stays near its long run.
recent_28_over_year_200      the same with the long run itself fading (half-life 365 days)
three_scales                 the last few days (half-life 3, strength 100) pulled toward recent_28_over_long_run_200: a service that
                             has a bad run of days is followed at once, and forgets the run as quickly

This is a replay of history, not a live prediction. The legacy system is
not the new one: its closures were often entered at the end of the day,
and its request types are not today's services. The replay can say which
way of counting follows a moving service. It cannot say how much the new
system's services will move.

Tables in reports/next_model/drift_tracking/
--------------------------------------------
overall.csv            Brier score at 1, 3, 7 and 30 days for every variant, and the paired difference from all_history
weekly_gap.csv         how far the average forecast of a type's week is from what happened that week
by_type.csv            the same scores for each request type
by_year.csv            the difference from all_history in each calendar year: is it one bad year or every year?
by_history_length.csv  the same when the history starts only three months before the first forecast, by months of history:
                       how old does a service's record have to be before forgetting pays?
stability.csv          how much a type's weekly closing share moves, and how long a move lasts
parking_weeks.csv      Parking Enforcement week by week, including the weeks its recording collapsed

Run:  python benchmarks/next_model/drift_tracking.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.features import daily_cutoffs, information_cutoff
from b311.stats import paired_block_bootstrap, week_blocks
from b311.target import BIN_EDGES_DAYS, CLOSED, outcome_frame
from benchmarks.next_model.common import REPORTS, assert_development_only, load_development, record_run, snapshot_of, write
from benchmarks.next_model.tracking import CountingReplay, curves, cutoffs_ns, group_chances, utc_ns, wall_days

FOLDER = REPORTS / "drift_tracking"
HISTORY_FROM = pd.Timestamp("2017-01-01")
SCORED_FROM = pd.Timestamp("2019-01-01")
SCORED_UNTIL = pd.Timestamp("2024-01-01")
MIN_CASES = 5000
HORIZONS = (1, 3, 7, 30)
EDGE_INDEX = {h: list(BIN_EDGES_DAYS).index(float(h)) for h in HORIZONS}
ORIGIN = pd.Timestamp("2017-01-01")
PARKING = "Parking Enforcement"
DECAYS = (14, 28, 60, 180, 365)
TWO_SCALE = ((3, 100), (7, 200), (14, 200), (14, 1000), (28, 200), (28, 1000))


def legacy_cases(dev: pd.DataFrame, until: pd.Timestamp = SCORED_UNTIL, history_from: pd.Timestamp = HISTORY_FROM) -> pd.DataFrame:
    """Legacy cases from the start of the history window, with outcomes as recorded up to the end of each yearly file."""
    legacy = dev[(dev["source_system"] == "legacy") & (dev["opened_at"] >= history_from) & (dev["opened_at"] < until)].reset_index(drop=True)
    assert_development_only(legacy, "the legacy table")
    outcomes = outcome_frame(legacy, legacy["file_last_event_at"]).reset_index(drop=True)
    return pd.DataFrame({"type": legacy["service_raw"].astype("object").to_numpy(), "opened_at": legacy["opened_at"].to_numpy(),
                         "opened_ns": utc_ns(legacy["opened_at_utc"]), "closed_ns": utc_ns(legacy["closed_at_utc"]), "opened_wall_days": wall_days(legacy["opened_at"], ORIGIN),
                         "time_days": outcomes["time_days"].to_numpy(), "state": outcomes["state"].to_numpy(), "follow_up_days": outcomes["follow_up_days"].to_numpy()})


def replay_forecasts(cases: pd.DataFrame, names: list, scored_from: pd.Timestamp, scored_until: pd.Timestamp, log=print) -> tuple:
    """Forecasts of every variant for every case opened in the scored period. Returns (scored cases, {variant: chance at each horizon})."""
    code = {name: i for i, name in enumerate(names)}
    group = cases["type"].map(code).to_numpy()
    engine = CountingReplay(cases["opened_ns"].to_numpy(), cases["time_days"].to_numpy(), cases["state"].to_numpy(), group, n_groups=len(names),
                            ended_ns=cases["closed_ns"].to_numpy(), weight_days=cases["opened_wall_days"].to_numpy())
    mornings = daily_cutoffs(scored_from, scored_until)
    utc = cutoffs_ns(mornings)
    wall = wall_days(mornings, ORIGIN)
    scored = cases[(cases["opened_at"] >= scored_from) & (cases["opened_at"] < scored_until)].reset_index(drop=True)
    morning_of = pd.Index(mornings).get_indexer(information_cutoff(scored["opened_at"]))
    assert (morning_of >= 0).all()
    group_of = scored["type"].map(code).to_numpy()
    columns = [EDGE_INDEX[h] for h in HORIZONS]

    def lookup(chances):
        return curves(*chances)[morning_of, group_of][:, columns]

    out = {}
    plain = engine.counts(utc, None)
    long_run = group_chances(plain, prior_cases=20.0)
    out["all_history"] = lookup(long_run)
    for half_life in DECAYS:
        out[f"decay_{half_life}"] = lookup(group_chances(engine.counts(utc, float(half_life), weight_mornings=wall), prior_cases=20.0))
    recent = {h: engine.counts(utc, float(h), weight_mornings=wall) for h in sorted({h for h, _ in TWO_SCALE})}
    for half_life, strength in TWO_SCALE:
        out[f"recent_{half_life}_over_long_run_{strength}"] = lookup(group_chances(recent[half_life], prior_cases=float(strength), toward=long_run))
    year = group_chances(engine.counts(utc, 365.0, weight_mornings=wall), prior_cases=20.0)
    out["recent_28_over_year_200"] = lookup(group_chances(recent[28], prior_cases=200.0, toward=year))
    out["three_scales"] = lookup(group_chances(recent[3], prior_cases=100.0, toward=group_chances(recent[28], prior_cases=200.0, toward=long_run)))
    log(f"  replayed {len(mornings):,} mornings for {len(names)} request types; {len(scored):,} requests forecast by {len(out)} variants")
    return scored, out


def labels_of(scored: pd.DataFrame) -> np.ndarray:
    """Closed within h days, for each horizon. Missing where the case could not be watched that long (calendar only)."""
    time = scored["time_days"].to_numpy(); state = scored["state"].to_numpy(); follow = scored["follow_up_days"].to_numpy()
    y = np.column_stack([np.where((state == CLOSED) & (time <= h), 1.0, 0.0) for h in HORIZONS])
    y[np.column_stack([follow < h for h in HORIZONS])] = np.nan
    return y


def main() -> int:
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
    started = time.time()
    dev = load_development(log=lambda m: print(m, flush=True))
    snapshot = snapshot_of(dev)
    cases = legacy_cases(dev)
    del dev
    in_scored = (cases["opened_at"] >= SCORED_FROM) & (cases["opened_at"] < SCORED_UNTIL)
    volume = cases[in_scored].groupby("type").size().sort_values(ascending=False)
    names = sorted(volume[volume >= MIN_CASES].index)
    cases = cases[cases["type"].isin(names)].reset_index(drop=True)
    print(f"{len(names)} legacy request types with {MIN_CASES:,}+ cases in 2019 to 2023; {len(cases):,} cases since {HISTORY_FROM:%B %Y}", flush=True)

    scored, forecasts = replay_forecasts(cases, names, SCORED_FROM, SCORED_UNTIL, log=lambda m: print(m, flush=True))
    y = labels_of(scored)
    weeks = week_blocks(scored["opened_at"])
    reference = forecasts["all_history"]

    # ---------------------------------------------------------------- overall
    rows = []
    for name, p in forecasts.items():
        for k, h in enumerate(HORIZONS):
            known = ~np.isnan(y[:, k])
            mine, theirs = (p[known, k] - y[known, k]) ** 2, (reference[known, k] - y[known, k]) ** 2
            row = {"variant": name, "horizon_days": h, "cases": int(known.sum()), "share_closed": float(y[known, k].mean()), "mean_forecast": float(p[known, k].mean()),
                   "brier": float(mine.mean())}
            if name != "all_history":
                boot = paired_block_bootstrap(mine, theirs, weeks[known])
                row.update(difference=boot["difference"], ci_low=boot["ci_low"], ci_high=boot["ci_high"], relative_pct=100.0 * boot["difference"] / float(theirs.mean()),
                           calendar_weeks=boot["n_blocks"])
            rows.append(row)
    overall = pd.DataFrame(rows)
    write(overall, FOLDER, "overall")
    print("\nOVERALL (difference from all_history; negative = better)")
    print(overall.pivot_table(index="variant", columns="horizon_days", values="relative_pct").round(2).to_string())
    print(overall[overall["variant"] == "all_history"][["horizon_days", "cases", "share_closed", "mean_forecast", "brier"]].round(4).to_string(index=False))

    # ---------------------------------------------------------------- how far a type's week is from its forecast
    week_rows, stability_rows = [], []
    frame = pd.DataFrame({"type": scored["type"].to_numpy(), "week": weeks})
    for k, h in enumerate(HORIZONS):
        known = ~np.isnan(y[:, k])
        part = frame[known].copy(); part["y"] = y[known, k]
        for name, p in forecasts.items():
            part[name] = p[known, k]
        agg = part.groupby(["type", "week"]).agg(n=("y", "size"), y=("y", "mean"), **{name: (name, "mean") for name in forecasts}).reset_index()
        big = agg[agg["n"] >= 100]
        for name in forecasts:
            gap = (big[name] - big["y"]).abs()
            week_rows.append({"variant": name, "horizon_days": h, "type_weeks": int(len(big)), "mean_abs_gap": float(gap.mean()),
                              "mean_abs_gap_weighted_by_cases": float((gap * big["n"]).sum() / big["n"].sum()), "share_of_type_weeks_over_10_points": float((gap > 0.10).mean()),
                              "share_of_type_weeks_over_5_points": float((gap > 0.05).mean())})
        if h in (1, 7):
            for name, series in big.groupby("type"):
                if len(series) < 150:
                    continue
                series = series.sort_values("week")
                values = series["y"].to_numpy()
                yearly = series.groupby(series["week"].str[:4])["y"].transform("mean").to_numpy()
                moved = values - yearly
                lag = lambda d: float(np.corrcoef(moved[:-d], moved[d:])[0, 1]) if len(moved) > d + 10 and moved.std() > 0 else np.nan
                stability_rows.append({"type": name, "horizon_days": h, "weeks": int(len(series)), "mean_share": float(values.mean()), "sd_between_weeks": float(values.std()),
                                       "sd_within_a_year": float(moved.std()), "sd_of_week_to_week_change": float(np.diff(values).std()),
                                       "carried_to_next_week": lag(1), "carried_two_weeks": lag(2), "carried_four_weeks": lag(4), "carried_eight_weeks": lag(8)})
    weekly, stability = pd.DataFrame(week_rows), pd.DataFrame(stability_rows)
    write(weekly, FOLDER, "weekly_gap"); write(stability, FOLDER, "stability")
    print("\nA TYPE'S WEEK AGAINST ITS FORECAST: mean absolute gap, weighted by cases")
    print(weekly.pivot_table(index="variant", columns="horizon_days", values="mean_abs_gap_weighted_by_cases").round(4).to_string())
    print("share of type-weeks more than 10 points off at 7 days:", weekly[weekly["horizon_days"] == 7].set_index("variant")["share_of_type_weeks_over_10_points"].round(4).to_dict())
    seven = stability[stability["horizon_days"] == 7]
    print(f"\nHOW MUCH A TYPE'S WEEKLY 7-DAY SHARE MOVES ({len(seven)} types with 150+ weeks of 100+ cases): median over types")
    print(seven[["sd_within_a_year", "sd_of_week_to_week_change", "carried_to_next_week", "carried_two_weeks", "carried_four_weeks", "carried_eight_weeks"]].median().round(3).to_string())

    # ---------------------------------------------------------------- by request type
    rows = []
    for k, h in enumerate(HORIZONS):
        known = ~np.isnan(y[:, k])
        part = pd.DataFrame({"type": scored["type"].to_numpy()[known], **{name: (p[known, k] - y[known, k]) ** 2 for name, p in forecasts.items()}})
        per = part.groupby("type").mean()
        per.insert(0, "cases", part.groupby("type").size()); per.insert(0, "horizon_days", h)
        per["best_variant"] = per[list(forecasts)].idxmin(axis=1)
        rows.append(per.reset_index())
    by_type = pd.concat(rows, ignore_index=True)
    write(by_type, FOLDER, "by_type")
    at7 = by_type[by_type["horizon_days"] == 7]
    print("\nBEST VARIANT BY REQUEST TYPE AT 7 DAYS:", at7["best_variant"].value_counts().to_dict())
    better = (at7["recent_28_over_long_run_200"] < at7["all_history"])
    print(f"recent_28_over_long_run_200 beats all_history in {int(better.sum())} of {len(at7)} types at 7 days")

    # ---------------------------------------------------------------- is it every year?
    shown_variants = ["decay_28", "decay_60", "decay_365", "recent_3_over_long_run_100", "recent_28_over_long_run_200", "recent_28_over_year_200", "three_scales"]
    year_of = scored["opened_at"].dt.year.to_numpy()
    rows = []
    for year in sorted(set(year_of)):
        for k, h in enumerate(HORIZONS):
            known = ~np.isnan(y[:, k]) & (year_of == year)
            theirs = (reference[known, k] - y[known, k]) ** 2
            for name in shown_variants:
                boot = paired_block_bootstrap((forecasts[name][known, k] - y[known, k]) ** 2, theirs, weeks[known])
                rows.append({"year": int(year), "variant": name, "horizon_days": h, "cases": int(known.sum()), "all_history_brier": float(theirs.mean()),
                             "difference": boot["difference"], "ci_low": boot["ci_low"], "ci_high": boot["ci_high"], "relative_pct": 100.0 * boot["difference"] / float(theirs.mean())})
    by_year = pd.DataFrame(rows)
    write(by_year, FOLDER, "by_year")
    print("\nDIFFERENCE FROM all_history BY YEAR, AT 7 DAYS (percent; negative = better)")
    print(by_year[by_year["horizon_days"] == 7].pivot_table(index="variant", columns="year", values="relative_pct").round(2).to_string())

    # ---------------------------------------------------------------- how old must a record be before forgetting pays?
    # The same replay with a history that starts three months before the first forecast, as a service new to a system would have.
    dev = load_development(log=lambda _m: None)
    rows = []
    for first in ("2019-01-01", "2021-01-01", "2022-01-01"):
        first = pd.Timestamp(first)
        young = legacy_cases(dev, until=first + pd.DateOffset(years=2), history_from=first - pd.Timedelta(days=92))
        young = young[young["type"].isin(names)].reset_index(drop=True)
        scored_y, forecasts_y = replay_forecasts(young, names, first, first + pd.DateOffset(years=2), log=lambda _m: None)
        y_y = labels_of(scored_y)
        months = ((scored_y["opened_at"] - (first - pd.Timedelta(days=92))).dt.days // 30.44).astype(int).to_numpy()
        band = np.select([months < 4, months < 6, months < 9, months < 12, months < 18], ["3 to 4", "4 to 6", "6 to 9", "9 to 12", "12 to 18"], default="18 to 27")
        weeks_y = week_blocks(scored_y["opened_at"])
        for label in ("3 to 4", "4 to 6", "6 to 9", "9 to 12", "12 to 18", "18 to 27"):
            for k, h in enumerate(HORIZONS):
                known = ~np.isnan(y_y[:, k]) & (band == label)
                theirs = (forecasts_y["all_history"][known, k] - y_y[known, k]) ** 2
                for name in shown_variants:
                    boot = paired_block_bootstrap((forecasts_y[name][known, k] - y_y[known, k]) ** 2, theirs, weeks_y[known])
                    rows.append({"history_starts": str((first - pd.Timedelta(days=92)).date()), "months_of_history": label, "variant": name, "horizon_days": h, "cases": int(known.sum()),
                                 "all_history_brier": float(theirs.mean()), "difference": boot["difference"], "ci_low": boot["ci_low"], "ci_high": boot["ci_high"],
                                 "relative_pct": 100.0 * boot["difference"] / float(theirs.mean())})
    del dev
    by_length = pd.DataFrame(rows)
    by_length["months_of_history"] = pd.Categorical(by_length["months_of_history"], ["3 to 4", "4 to 6", "6 to 9", "9 to 12", "12 to 18", "18 to 27"], ordered=True)
    write(by_length, FOLDER, "by_history_length")
    print("\nDIFFERENCE FROM all_history BY MONTHS OF HISTORY, AT 7 DAYS (percent; three starting dates averaged)")
    print(by_length[by_length["horizon_days"] == 7].pivot_table(index="variant", columns="months_of_history", values="relative_pct", observed=True).round(2).to_string())
    print("at 1 day:")
    print(by_length[by_length["horizon_days"] == 1].pivot_table(index="variant", columns="months_of_history", values="relative_pct", observed=True).round(2).to_string())
    print("by starting date, recent_28_over_long_run_200 at 7 days:")
    print(by_length[(by_length["horizon_days"] == 7) & (by_length["variant"] == "recent_28_over_long_run_200")].pivot_table(index="history_starts", columns="months_of_history", values="relative_pct", observed=True).round(2).to_string())

    # ---------------------------------------------------------------- Parking Enforcement, through the weeks its recording collapsed
    dev = load_development(log=lambda _m: None)
    until = pd.Timestamp("2024-05-01")
    parking = legacy_cases(dev, until=until)
    del dev
    parking = parking[parking["type"] == PARKING].reset_index(drop=True)
    scored_p, forecasts_p = replay_forecasts(parking, [PARKING], pd.Timestamp("2022-01-01"), until, log=lambda m: print(m, flush=True))
    y_p = labels_of(scored_p)
    weeks_p = week_blocks(scored_p["opened_at"])
    shown = ["all_history", "decay_28", "recent_3_over_long_run_100", "recent_28_over_long_run_200", "three_scales"]
    table = pd.DataFrame({"week": weeks_p})
    for k, h in enumerate(HORIZONS):
        if h in (1, 7):
            table[f"closed_{h}d"] = y_p[:, k]
            for name in shown:
                table[f"{name}_{h}d"] = forecasts_p[name][:, k]
    parking_weeks = table.groupby("week").agg(cases=("week", "size"), **{c: (c, "mean") for c in table.columns if c != "week"}).reset_index()
    write(parking_weeks, FOLDER, "parking_weeks")
    late = parking_weeks[parking_weeks["week"] >= "2023-10-01"]
    print("\nPARKING ENFORCEMENT, WEEK BY WEEK, FROM OCTOBER 2023 (share closed within 7 days and each variant's average forecast)")
    print(late[["week", "cases", "closed_7d"] + [f"{name}_7d" for name in shown]].round(3).to_string(index=False))
    calm = parking_weeks[(parking_weeks["week"] >= "2022-01-01") & (parking_weeks["week"] < "2023-11-27")]
    broke = parking_weeks[parking_weeks["week"] >= "2023-11-27"]
    for label, part in (("calm weeks (January 2022 to November 2023)", calm), ("after the recording collapsed (from 27 November 2023)", broke)):
        gaps = {name: round(float((part[f"{name}_7d"] - part["closed_7d"]).abs().mean()), 4) for name in shown}
        print(f"  mean weekly gap at 7 days, {label}: {gaps}")
    at = lambda table, variant, h: round(float(table[(table["variant"] == variant) & (table["horizon_days"] == h)]["relative_pct"].iloc[0]), 2)
    length7 = by_length[by_length["horizon_days"] == 7].pivot_table(index="variant", columns="months_of_history", values="relative_pct", observed=True)
    record_run("drift_tracking", snapshot,
               {"system": "legacy", "history_from": str(HISTORY_FROM.date()), "scored": f"{SCORED_FROM.date()} to {SCORED_UNTIL.date()}", "request_types": len(names),
                "min_cases_per_type": MIN_CASES, "decay_half_lives_days": list(DECAYS), "two_scale_settings": [list(pair) for pair in TWO_SCALE]},
               {"requests_forecast": int(len(scored)),
                "change_vs_all_history_pct": {variant: {str(h): at(overall, variant, h) for h in HORIZONS} for variant in forecasts if variant != "all_history"},
                "change_vs_all_history_pct_at_7_days_by_months_of_history": {variant: {str(k): round(float(v), 2) for k, v in length7.loc[variant].items()} for variant in length7.index},
                "share_of_type_weeks_over_10_points_at_7_days": {variant: round(float(weekly[(weekly["variant"] == variant) & (weekly["horizon_days"] == 7)]["share_of_type_weeks_over_10_points"].iloc[0]), 4)
                                                               for variant in ("all_history", "recent_28_over_long_run_200", "three_scales")}},
               time.time() - started)
    print(f"\ntables in {FOLDER}; {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
