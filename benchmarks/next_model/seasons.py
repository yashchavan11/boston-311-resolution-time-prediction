"""Seasons: do closing speeds follow the calendar, and can a forecast use it?

The new system is at most sixteen months old and most services have been
in it for under six. It cannot show a season yet. The legacy system has
ten years. Three questions are asked of it, on development data.

1. How seasonal is closing? (seasonal_pattern.csv, seasonal_types.csv)
   For each large legacy request type and each calendar month of 2016 to
   2022: the share closed within 7 days, as a difference from that type's
   average for the year. A pattern counts as real only if it repeats: the
   pattern of the even years is compared with the pattern of the odd years.

2. Does knowing the season improve a forecast that already follows recent
   weeks? (seasonal_start.csv)
   The five-year replay of drift_tracking.py, with one more variant. The
   recent count (half-life 28 days) is pulled toward what the same request
   type did in the same part of the year in earlier years (this month and
   its two neighbours), instead of toward its record of all months.

3. Does the legacy pattern show in the new system's first year?
   (new_system_first_year.csv)
   For the few services with ten or more months in the new system: their
   monthly closing shares against the legacy pattern of the request types
   mapped to them.

Snow requests are a different matter: they do not exist outside winter and
have no history in the new system at all. They are a service with nothing
to learn from, which is the subject of the historical-data study, not a
seasonal change in the speed of a service that runs all year.

Run:  python benchmarks/next_model/seasons.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.features import daily_cutoffs, information_cutoff
from b311.pooled import MAPPINGS_DIR
from b311.stats import paired_block_bootstrap, week_blocks
from b311.target import BIN_EDGES_DAYS, CLOSED
from benchmarks.next_model.common import REPORTS, load_development, load_new_system, record_run, snapshot_of, write
from benchmarks.next_model.drift_tracking import MIN_CASES, ORIGIN, SCORED_FROM, SCORED_UNTIL, labels_of, legacy_cases
from benchmarks.next_model.tracking import N_BINS, CountingReplay, Counts, curves, cutoffs_ns, group_chances

FOLDER = REPORTS / "seasons"
PATTERN_YEARS = (2016, 2022)                      # before closures stopped being recorded for some request types
HORIZONS = (1, 3, 7, 30)
EDGE = {h: list(BIN_EDGES_DAYS).index(float(h)) for h in HORIZONS}
RECENT_HALF_LIFE, RECENT_STRENGTH, SEASON_STRENGTH = 28.0, 200.0, 200.0
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def monthly_pattern(frame: pd.DataFrame, key: str, min_cases: int = 50) -> pd.DataFrame:
    """Share closed within 7 days by month, as a difference from the same key's average for that year."""
    cell = frame.groupby([key, "year", "month"]).agg(n=("closed_7d", "size"), share=("closed_7d", "mean")).reset_index()
    cell = cell[cell["n"] >= min_cases]
    cell["against_the_year"] = cell["share"] - cell.groupby([key, "year"])["share"].transform("mean")
    cell["months_in_year"] = cell.groupby([key, "year"])["month"].transform("size")
    return cell[cell["months_in_year"] >= 10]


def main() -> int:
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
    started = time.time()
    dev = load_development(log=lambda m: print(m, flush=True))
    snapshot = snapshot_of(dev)

    # ---------------------------------------------------------------- 1. how seasonal is closing?
    history = legacy_cases(dev, until=pd.Timestamp(f"{PATTERN_YEARS[1] + 1}-01-01"), history_from=pd.Timestamp(f"{PATTERN_YEARS[0]}-01-01"))
    history["closed_7d"] = ((history["state"] == CLOSED) & (history["time_days"] <= 7.0)).astype("float64")
    history = history[history["follow_up_days"] >= 7.0]
    history["year"] = history["opened_at"].dt.year; history["month"] = history["opened_at"].dt.month
    volume = history.groupby("type").size()
    big = sorted(volume[volume >= 7 * 1000].index)                              # a thousand cases a year on average
    pattern = monthly_pattern(history[history["type"].isin(big)], "type")
    by_month = pattern.groupby(["type", "month"]).agg(years=("against_the_year", "size"), against_the_year=("against_the_year", "mean")).reset_index()
    rows = []
    for name, part in pattern.groupby("type"):
        even = part[part["year"] % 2 == 0].groupby("month")["against_the_year"].mean()
        odd = part[part["year"] % 2 == 1].groupby("month")["against_the_year"].mean()
        both = pd.concat([even, odd], axis=1, keys=["even", "odd"]).dropna()
        months = part.groupby("month")["against_the_year"].mean()
        if len(both) < 10 or part["year"].nunique() < 4:
            continue
        rows.append({"type": name, "requests": int(volume[name]), "years": int(part["year"].nunique()), "mean_closed_7d": float(history.loc[history["type"] == name, "closed_7d"].mean()),
                     "slowest_month": MONTHS[int(months.idxmin()) - 1], "slowest_month_against_the_year": float(months.min()),
                     "fastest_month": MONTHS[int(months.idxmax()) - 1], "fastest_month_against_the_year": float(months.max()),
                     "swing_between_months": float(months.max() - months.min()), "spread_of_a_month_between_years": float(part.groupby("month")["against_the_year"].std().mean()),
                     "even_years_against_odd_years": float(both["even"].corr(both["odd"]))})
    types = pd.DataFrame(rows).sort_values("swing_between_months", ascending=False).reset_index(drop=True)
    types["repeats"] = types["even_years_against_odd_years"] >= 0.5
    write(by_month, FOLDER, "seasonal_pattern"); write(types, FOLDER, "seasonal_types")
    print(f"\nHOW SEASONAL IS CLOSING? {len(types)} legacy request types, {PATTERN_YEARS[0]} to {PATTERN_YEARS[1]}, share closed within 7 days")
    print(types.round(3).to_string(index=False))
    print(f"\nmedian swing between the slowest and fastest month: {types['swing_between_months'].median():.3f}; "
          f"types whose pattern repeats between even and odd years (correlation 0.5 or more): {int(types['repeats'].sum())} of {len(types)}")

    # ---------------------------------------------------------------- 2. does the season improve a forecast that already follows recent weeks?
    cases = legacy_cases(dev, history_from=pd.Timestamp("2015-01-01"))
    in_scored = (cases["opened_at"] >= SCORED_FROM) & (cases["opened_at"] < SCORED_UNTIL)
    counted = cases[in_scored].groupby("type").size()
    names = sorted(counted[counted >= MIN_CASES].index)
    cases = cases[cases["type"].isin(names)].reset_index(drop=True)
    code = {name: i for i, name in enumerate(names)}
    type_code = cases["type"].map(code).to_numpy(); month_code = (cases["opened_at"].dt.month - 1).to_numpy()
    engine = CountingReplay(cases["opened_ns"].to_numpy(), cases["time_days"].to_numpy(), cases["state"].to_numpy(), type_code * 12 + month_code, n_groups=len(names) * 12,
                            ended_ns=cases["closed_ns"].to_numpy(), weight_days=cases["opened_wall_days"].to_numpy())
    mornings = daily_cutoffs(SCORED_FROM, SCORED_UNTIL)
    utc = cutoffs_ns(mornings); wall = np.asarray((pd.DatetimeIndex(mornings) - ORIGIN) / pd.Timedelta(days=1), dtype="float64")
    scored = cases[(cases["opened_at"] >= SCORED_FROM) & (cases["opened_at"] < SCORED_UNTIL)].reset_index(drop=True)
    morning_of = pd.Index(mornings).get_indexer(information_cutoff(scored["opened_at"]))
    cell_of = scored["type"].map(code).to_numpy() * 12 + (scored["opened_at"].dt.month - 1).to_numpy()
    type_of = scored["type"].map(code).to_numpy()
    columns = [EDGE[h] for h in HORIZONS]

    def by_type(counts: Counts) -> Counts:
        fold = lambda a: a.reshape(a.shape[0], len(names), 12, N_BINS).sum(axis=2)
        return Counts(fold(counts.at_risk), fold(counts.closed), fold(counts.competing))

    def with_neighbours(counts: Counts) -> Counts:
        """Each month's cell becomes that month and its two neighbours, December next to January."""
        roll = lambda a: sum(np.roll(a.reshape(a.shape[0], len(names), 12, N_BINS), shift, axis=2) for shift in (-1, 0, 1)).reshape(a.shape)
        return Counts(roll(counts.at_risk), roll(counts.closed), roll(counts.competing))

    spread = lambda chances: tuple(np.repeat(part, 12, axis=1) for part in chances)
    plain = engine.counts(utc, None)
    recent = engine.counts(utc, RECENT_HALF_LIFE, weight_mornings=wall)
    long_run = group_chances(by_type(plain), 20.0)
    recent_by_type = by_type(recent)
    season = group_chances(with_neighbours(plain), SEASON_STRENGTH, toward=spread(long_run))                 # same part of the year, pulled toward all months
    repeat12 = lambda counts: Counts(*(np.repeat(part, 12, axis=1) for part in (counts.at_risk, counts.closed, counts.competing)))
    forecasts = {
        "all_history": curves(*long_run)[morning_of, type_of][:, columns],
        "same_season": curves(*season)[morning_of, cell_of][:, columns],
        "recent_over_long_run": curves(*group_chances(recent_by_type, RECENT_STRENGTH, toward=long_run))[morning_of, type_of][:, columns],
        "recent_over_same_season": curves(*group_chances(repeat12(recent_by_type), RECENT_STRENGTH, toward=season))[morning_of, cell_of][:, columns],
    }
    del plain, recent, season
    y = labels_of(scored)
    weeks = week_blocks(scored["opened_at"])
    seasonal_names = set(types.loc[types["repeats"] & (types["swing_between_months"] >= 0.05), "type"])
    groups = {"every request type": np.ones(len(scored), dtype=bool), "types with a repeating seasonal swing of 5 points or more": scored["type"].isin(seasonal_names).to_numpy(),
              "the other types": ~scored["type"].isin(seasonal_names).to_numpy()}
    rows = []
    for label, mask in groups.items():
        for k, h in enumerate(HORIZONS):
            known = ~np.isnan(y[:, k]) & mask
            if known.sum() < 1000:
                continue
            for name, against in (("same_season", "all_history"), ("recent_over_long_run", "all_history"), ("recent_over_same_season", "recent_over_long_run")):
                mine = (forecasts[name][known, k] - y[known, k]) ** 2; theirs = (forecasts[against][known, k] - y[known, k]) ** 2
                boot = paired_block_bootstrap(mine, theirs, weeks[known])
                rows.append({"request_types": label, "horizon_days": h, "variant": name, "compared_with": against, "requests": int(known.sum()), "brier": float(mine.mean()),
                             "difference": boot["difference"], "ci_low": boot["ci_low"], "ci_high": boot["ci_high"], "difference_pct": 100.0 * boot["difference"] / float(theirs.mean())})
    seasonal_start = pd.DataFrame(rows)
    write(seasonal_start, FOLDER, "seasonal_start")
    print(f"\nDOES THE SEASON HELP? {len(scored):,} legacy requests of 2019 to 2023, {len(names)} request types, {len(seasonal_names & set(names))} of them seasonal")
    print(seasonal_start[["request_types", "horizon_days", "variant", "compared_with", "requests", "difference", "ci_low", "ci_high", "difference_pct"]].round(4).to_string(index=False))

    # ---------------------------------------------------------------- 3. does the legacy pattern show in the new system's first year?
    prep = load_new_system(dev, log=lambda m: None)
    new = pd.DataFrame({"service": prep.cases["service_raw"].astype("object").fillna("unknown").to_numpy(), "opened_at": prep.cases["opened_at"].to_numpy(),
                        "closed_7d": ((prep.outcomes["state"].to_numpy() == CLOSED) & (prep.outcomes["time_days"].to_numpy() <= 7.0)).astype("float64"),
                        "follow_up_days": prep.outcomes["follow_up_days"].to_numpy()})
    new = new[new["follow_up_days"] >= 7.0]
    new["label"] = new["opened_at"].dt.strftime("%Y-%m"); new["month"] = new["opened_at"].dt.month
    monthly = new.groupby(["service", "label", "month"]).agg(n=("closed_7d", "size"), share=("closed_7d", "mean")).reset_index()
    monthly = monthly[monthly["n"] >= 50]
    long_enough = monthly.groupby("service")["label"].size()
    mapping = pd.read_csv(MAPPINGS_DIR / "service_legacy_to_new.csv", dtype=str, keep_default_na=False)
    mapping = mapping[mapping["confidence"].isin(["high", "medium"])]
    legacy_month = history.assign(service=history["type"].map(dict(zip(mapping["legacy_type"], mapping["new_service"]))))
    legacy_pattern = monthly_pattern(legacy_month[legacy_month["service"].notna()], "service").groupby(["service", "month"])["against_the_year"].mean()
    rows = []
    for name in long_enough[long_enough >= 10].index:
        part = monthly[monthly["service"] == name].sort_values("label")
        part = part.assign(against_its_average=part["share"] - part["share"].mean())
        if name not in legacy_pattern.index.get_level_values(0):
            rows.append({"service": name, "months_in_new_system": int(len(part)), "legacy_pattern": "no mapped legacy type with enough history"})
            continue
        old = legacy_pattern.loc[name].reindex(part["month"]).to_numpy()
        ok = ~np.isnan(old)
        rows.append({"service": name, "months_in_new_system": int(len(part)), "first_month": part["label"].iloc[0], "last_month": part["label"].iloc[-1],
                     "swing_in_new_system": float(part["share"].max() - part["share"].min()), "legacy_swing_between_months": float(np.nanmax(old) - np.nanmin(old)),
                     "new_against_legacy_pattern": float(np.corrcoef(part["against_its_average"].to_numpy()[ok], old[ok])[0, 1]) if ok.sum() >= 8 and np.nanstd(old) > 0 else np.nan,
                     "legacy_pattern": "from mapped legacy request types"})
    first_year = pd.DataFrame(rows)
    write(first_year, FOLDER, "new_system_first_year")
    print("\nDOES THE LEGACY PATTERN SHOW IN THE NEW SYSTEM'S FIRST YEAR? (services with 10 or more months of 50 or more requests)")
    print(first_year.round(3).to_string(index=False))

    pick = lambda label, variant, h: round(float(seasonal_start[(seasonal_start["request_types"] == label) & (seasonal_start["variant"] == variant) & (seasonal_start["horizon_days"] == h)]["difference_pct"].iloc[0]), 3)
    record_run("seasons", snapshot, {"pattern_years": list(PATTERN_YEARS), "recent_half_life_days": RECENT_HALF_LIFE, "recent_strength": RECENT_STRENGTH, "season_strength": SEASON_STRENGTH,
                                     "season_window": "the month of the request and its two neighbours, all earlier years"},
               {"request_types_with_a_pattern": int(len(types)), "median_swing_between_months": round(float(types["swing_between_months"].median()), 4),
                "types_whose_pattern_repeats": int(types["repeats"].sum()), "seasonal_types": sorted(seasonal_names),
                "recent_over_same_season_vs_recent_over_long_run_pct": {label: {str(h): pick(label, "recent_over_same_season", h) for h in HORIZONS} for label in groups
                                                                        if ((seasonal_start["request_types"] == label)).any()}},
               time.time() - started)
    print(f"\ntables in {FOLDER}; {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
