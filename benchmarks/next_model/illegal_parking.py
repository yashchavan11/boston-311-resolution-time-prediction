"""Illegal Parking: what kind of service it is, and what its forecasts missed in development.

Why this is asked
-----------------
In the final evaluation Illegal Parking was a third of the answered
requests. The released model said 94.0% would be closed within a week and
84.5% were, a miss of 9.5 points against a limit of 10. Parking had been
in the new system for six weeks when the reserved period began.

The reserved cases are not reopened here. This script describes the
service on development data: the six weeks from its arrival on
12 October to 22 November 2026, and its predecessor in the legacy system.

Tables in reports/next_model/illegal_parking/
---------------------------------------------
by_week.csv              requests and closing shares by opening week, with the average forecast of the reference and of the released model
by_day.csv               the same by opening day
by_weekday.csv           by day of the week, with the average one-day and seven-day forecasts
by_hour.csv              by time of day, weekdays and weekends apart, with the average one-day forecasts
timing.csv               how long the closed ones took, and what happens to a request that is not closed within a day
persistence.csv          how much a bad day carries over to the next days
other_services.csv       how much every large service's weekly and daily closing shares move: is parking unusual?
three_week_windows.csv   every large service over every three-week window of development: how often is the released model more than 10 points off?
three_week_windows_by_service.csv   the same, counted per service
windows_by_length.csv    the same question for windows of two, three and four weeks: a longer window lets smaller services into the check
legacy_by_year.csv       Parking Enforcement in the legacy system, year by year
legacy_weeks.csv         its weekly 7-day closing share: level, spread and carry-over, year by year

Run:  python benchmarks/next_model/illegal_parking.py
"""
import sys
import time as clock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.config import FINAL_HOLDOUT_START
from b311.stats import week_blocks
from b311.target import CLOSED, COMPETING, EVENT_CLASSES
from benchmarks.next_model.common import REFERENCE, RELEASED, REPORTS, load_development, load_new_system, record_run, request_status, stored_forecasts, write

FOLDER = REPORTS / "illegal_parking"
SERVICE = "Illegal Parking"
LEGACY_TYPE = "Parking Enforcement"
STEADY_FROM = pd.Timestamp("2026-10-12")          # first week of steady intake (one stray case arrived in September)
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
WINDOW_DAYS = 21                                  # about the length of the final evaluation's 7-day cohort
WINDOW_LENGTHS = (14, 21, 28)                     # 14 days is a development fold, the length the release thresholds were checked on
WINDOW_MIN_REQUESTS = 200                         # release criterion R5 looks at services with at least 200 answered requests
GAP_LIMIT = 0.10


def closed_by(frame: pd.DataFrame, days: float) -> pd.Series:
    """1 if closed within ``days``, 0 if not, missing if the request is too recent to say (calendar only)."""
    done = ((frame["state"] == CLOSED) & (frame["time_days"] <= days)).astype("float64")
    return done.where(frame["follow_up_days"] >= days)


def carry_over(values: np.ndarray, lag: int) -> float:
    values = values[~np.isnan(values)]
    return float(np.corrcoef(values[:-lag], values[lag:])[0, 1]) if len(values) > lag + 5 and values.std() > 0 else float("nan")


def main() -> int:
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
    started = clock.time()
    dev = load_development(log=lambda m: print(m, flush=True))
    prep = load_new_system(dev, log=lambda m: None)
    status = request_status(prep)
    cases, outcomes, features = prep.cases, prep.outcomes, prep.features
    service = cases["service_raw"].astype("object").fillna("unknown")
    assert cases["opened_at"].max() < FINAL_HOLDOUT_START

    everything = pd.DataFrame({"service": service.to_numpy(), "opened": cases["opened_at"].to_numpy(), "time_days": outcomes["time_days"].to_numpy(),
                               "state": outcomes["state"].to_numpy(), "follow_up_days": outcomes["follow_up_days"].to_numpy(),
                               "hour": features["hour"].to_numpy(), "weekday": features["day_of_week"].to_numpy().astype(int), "holiday": features["is_holiday"].to_numpy(),
                               "status": status})
    everything["week"] = week_blocks(everything["opened"])
    everything["day"] = everything["opened"].dt.normalize()
    for name, days in (("closed_4h", 4 / 24), ("closed_1d", 1.0), ("closed_3d", 3.0), ("closed_7d", 7.0)):
        everything[name] = closed_by(everything, days)
    everything["handed_off_7d"] = ((everything["state"] == COMPETING) & (everything["time_days"] <= 7.0)).astype("float64").where(everything["follow_up_days"] >= 7.0)
    parking = everything[(everything["service"] == SERVICE) & (everything["opened"] >= STEADY_FROM)].copy()
    print(f"{SERVICE}: {len(parking):,} requests from {parking['opened'].min():%d %B} to {parking['opened'].max():%d %B %Y}")

    # ---------------------------------------------------------------- forecasts stored for the development folds
    stored = stored_forecasts("e4_strategies", [REFERENCE, RELEASED])
    for model, key in ((REFERENCE, "reference"), (RELEASED, "released")):
        for h in (1, 7):
            everything[f"{key}_{h}d"] = stored[model][f"closed_within_{h}d"].reindex(everything.index).to_numpy()
    parking = everything.loc[parking.index]

    # ---------------------------------------------------------------- by week and by day
    def summary(frame, by):
        out = frame.groupby(by).agg(requests=("closed_1d", "size"), closed_4h=("closed_4h", "mean"), closed_1d=("closed_1d", "mean"), closed_3d=("closed_3d", "mean"),
                                    closed_7d=("closed_7d", "mean"), handed_off_7d=("handed_off_7d", "mean"), answered=("status", lambda s: float((s == "supported").mean())),
                                    reference_1d=("reference_1d", "mean"), released_1d=("released_1d", "mean"), reference_7d=("reference_7d", "mean"),
                                    released_7d=("released_7d", "mean")).reset_index()
        # A forecast is compared with the outcome only where the outcome is known.
        for h in (1, 7):
            known = frame[frame[f"closed_{h}d"].notna()]
            for key in ("reference", "released"):
                out[f"{key}_{h}d"] = out[by].map(known.groupby(by)[f"{key}_{h}d"].mean())
            out[f"released_minus_closed_{h}d"] = out[f"released_{h}d"] - out[f"closed_{h}d"]
        return out

    by_week = summary(parking, "week")
    by_day = summary(parking, "day")
    by_day.insert(1, "weekday", by_day["day"].dt.dayofweek.map(lambda d: DAY_NAMES[d]))
    by_day["holiday"] = by_day["day"].map(parking.groupby("day")["holiday"].max()).to_numpy() > 0
    by_day["day"] = by_day["day"].dt.strftime("%Y-%m-%d")
    write(by_week, FOLDER, "by_week"); write(by_day, FOLDER, "by_day")
    print("\nBY OPENING WEEK"); print(by_week[["week", "requests", "closed_4h", "closed_1d", "closed_7d", "handed_off_7d", "answered", "reference_7d", "released_7d",
                                               "released_minus_closed_7d", "released_minus_closed_1d"]].round(3).to_string(index=False))

    def with_forecasts(frame, by):
        """Closing shares of each group, and the average forecasts over the same requests (those whose answer is known and that were forecast in development)."""
        out = frame.groupby(by, observed=True).agg(requests=("closed_1d", "size"), closed_4h=("closed_4h", "mean"), closed_1d=("closed_1d", "mean"), closed_7d=("closed_7d", "mean")).reset_index()
        for h in (1, 7):
            known = frame[frame[f"closed_{h}d"].notna() & frame[f"released_{h}d"].notna()]
            scored = known.groupby(by, observed=True).agg(**{f"forecast_requests_{h}d": (f"closed_{h}d", "size"), f"closed_{h}d_of_those": (f"closed_{h}d", "mean"),
                                                             f"reference_{h}d": (f"reference_{h}d", "mean"), f"released_{h}d": (f"released_{h}d", "mean")}).reset_index()
            out = out.merge(scored, on=by, how="left")
        return out

    by_weekday = with_forecasts(parking, "weekday")
    by_weekday.insert(1, "name", by_weekday["weekday"].map(lambda d: DAY_NAMES[d]))
    parking["hours"] = pd.cut(parking["hour"], [-1, 5, 8, 11, 14, 17, 20, 23], labels=["midnight to 6", "6 to 9", "9 to 12", "12 to 15", "15 to 18", "18 to 21", "21 to midnight"])
    parking["part_of_week"] = np.where(parking["weekday"] >= 5, "Saturday and Sunday", np.where(parking["weekday"] == 4, "Friday", "Monday to Thursday"))
    by_hour = with_forecasts(parking, ["part_of_week", "hours"])
    write(by_weekday, FOLDER, "by_weekday"); write(by_hour, FOLDER, "by_hour")
    print("\nBY DAY OF THE WEEK"); print(by_weekday[["name", "requests", "closed_4h", "closed_1d", "closed_7d", "closed_1d_of_those", "reference_1d", "released_1d",
                                                     "closed_7d_of_those", "reference_7d", "released_7d"]].round(3).to_string(index=False))
    print("\nBY TIME OF DAY: closed within one day"); print(by_hour.pivot_table(index="hours", columns="part_of_week", values="closed_1d", observed=True).round(3).to_string())
    print("the released model's average one-day forecast for the same cells")
    print(by_hour.pivot_table(index="hours", columns="part_of_week", values="released_1d", observed=True).round(3).to_string())
    print("the reference's")
    print(by_hour.pivot_table(index="hours", columns="part_of_week", values="reference_1d", observed=True).round(3).to_string())

    # ---------------------------------------------------------------- hours or never
    done = parking[(parking["state"] == CLOSED)]
    week_old = parking[parking["follow_up_days"] >= 7.0]
    open_after_a_day = week_old[week_old["closed_1d"] == 0]
    timing = pd.DataFrame([
        {"what": "requests", "value": len(parking)},
        {"what": "closed so far", "value": len(done)},
        {"what": "median hours to closure, of the closed", "value": float(done["time_days"].median() * 24)},
        {"what": "three in four closed within hours", "value": float(done["time_days"].quantile(0.75) * 24)},
        {"what": "nine in ten closed within hours", "value": float(done["time_days"].quantile(0.90) * 24)},
        {"what": "share of closures that came within one day", "value": float((done["time_days"] <= 1.0).mean())},
        {"what": "requests a week old", "value": len(week_old)},
        {"what": "of those, closed within one day", "value": float(week_old["closed_1d"].mean())},
        {"what": "of those, closed within seven days", "value": float(week_old["closed_7d"].mean())},
        {"what": "requests still open after one day", "value": len(open_after_a_day)},
        {"what": "of those, closed by day seven", "value": float(open_after_a_day["closed_7d"].mean())},
        {"what": "of those, handed off by day seven", "value": float(open_after_a_day["handed_off_7d"].mean())},
    ])
    write(timing, FOLDER, "timing")
    print("\nHOURS OR NEVER"); print(timing.round(3).to_string(index=False))

    # ---------------------------------------------------------------- do bad days come in runs?
    daily = parking.groupby("day").agg(requests=("closed_1d", "size"), weekday=("weekday", "first"), closed_1d=("closed_1d", "mean")).reset_index()
    daily = daily[daily["closed_1d"].notna()]
    daily["against_its_weekday"] = daily["closed_1d"] - daily.groupby("weekday")["closed_1d"].transform("mean")
    persistence = pd.DataFrame([
        {"what": "days", "value": len(daily)},
        {"what": "spread of the daily one-day closing share (standard deviation)", "value": float(daily["closed_1d"].std())},
        {"what": "the same after removing the day-of-week pattern", "value": float(daily["against_its_weekday"].std())},
        {"what": "carried over to the next day (correlation)", "value": carry_over(daily["against_its_weekday"].to_numpy(), 1)},
        {"what": "carried over two days", "value": carry_over(daily["against_its_weekday"].to_numpy(), 2)},
        {"what": "carried over a week", "value": carry_over(daily["against_its_weekday"].to_numpy(), 7)},
        {"what": "correlation between a day's number of requests and its closing share", "value": float(daily[["requests", "closed_1d"]].corr().iloc[0, 1])},
    ])
    write(persistence, FOLDER, "persistence")
    print("\nDO BAD DAYS COME IN RUNS?"); print(persistence.round(3).to_string(index=False))

    # ---------------------------------------------------------------- is parking unusual? every large service, weekly and daily
    rows = []
    for name, part in everything.groupby("service"):
        weekly = part.groupby("week").agg(n=("closed_7d", "count"), closed_7d=("closed_7d", "mean"), closed_1d=("closed_1d", "mean"))
        weekly = weekly[weekly["n"] >= 100]
        days = part.groupby("day").agg(n=("closed_1d", "count"), closed_1d=("closed_1d", "mean"), weekday=("weekday", "first"))
        days = days[days["n"] >= 30]
        if len(weekly) < 4 or len(days) < 20:
            continue
        adjusted = (days["closed_1d"] - days.groupby("weekday")["closed_1d"].transform("mean")).to_numpy()
        rows.append({"service": name, "weeks": int(len(weekly)), "mean_closed_7d": float(weekly["closed_7d"].mean()), "sd_of_weekly_closed_7d": float(weekly["closed_7d"].std()),
                     "range_of_weekly_closed_7d": float(weekly["closed_7d"].max() - weekly["closed_7d"].min()), "sd_of_weekly_closed_1d": float(weekly["closed_1d"].std()),
                     "days": int(len(days)), "sd_of_daily_closed_1d": float(days["closed_1d"].std()), "daily_carried_to_next_day": carry_over(adjusted, 1)})
    others = pd.DataFrame(rows).sort_values("sd_of_weekly_closed_7d", ascending=False).reset_index(drop=True)
    others.insert(1, "rank_by_weekly_spread", np.arange(1, len(others) + 1))
    write(others, FOLDER, "other_services")
    print(f"\nHOW MUCH EVERY LARGE SERVICE MOVES ({len(others)} services with 4 or more weeks of 100 requests)"); print(others.round(3).to_string(index=False))

    # ---------------------------------------------------------------- how often is any large service 10 points off over three weeks?
    scored = everything[everything["released_7d"].notna() & everything["closed_7d"].notna() & (everything["status"] == "supported")]

    def windows_of(days: int):
        """Every service with enough answered requests in every window of ``days`` days (a new window starts each week), and the same counted per window."""
        rows = []
        first, last = scored["opened"].min().normalize(), scored["opened"].max().normalize() - pd.Timedelta(days=days - 1)
        for start in pd.date_range(first, last, freq="7D"):
            window = scored[(scored["opened"] >= start) & (scored["opened"] < start + pd.Timedelta(days=days))]
            agg = window.groupby("service").agg(requests=("closed_7d", "size"), closed_7d=("closed_7d", "mean"), released_7d=("released_7d", "mean"), reference_7d=("reference_7d", "mean"))
            agg = agg[agg["requests"] >= WINDOW_MIN_REQUESTS].reset_index()
            agg.insert(0, "window_starts", start.strftime("%Y-%m-%d"))
            rows.append(agg)
        table = pd.concat(rows, ignore_index=True)
        table["released_gap"] = table["released_7d"] - table["closed_7d"]; table["reference_gap"] = table["reference_7d"] - table["closed_7d"]
        each = table.groupby("window_starts").agg(services=("service", "size"), released_over_10=("released_gap", lambda g: int((g.abs() > GAP_LIMIT).sum())),
                                                  reference_over_10=("reference_gap", lambda g: int((g.abs() > GAP_LIMIT).sum())),
                                                  largest_released_gap=("released_gap", lambda g: float(g.abs().max())))
        return table, each

    by_length = []
    for days in WINDOW_LENGTHS:
        table, each = windows_of(days)
        by_length.append({"window_days": days, "windows": int(len(each)), "checks": int(len(table)), "services_checked_per_window": float(each["services"].mean()),
                          "median_requests_of_a_checked_service": float(table["requests"].median()),
                          "share_of_checks_over_10_points_released": float((table["released_gap"].abs() > GAP_LIMIT).mean()),
                          "share_of_checks_over_10_points_reference": float((table["reference_gap"].abs() > GAP_LIMIT).mean()),
                          "share_of_windows_with_a_service_over_10_points_released": float((each["released_over_10"] > 0).mean()),
                          "share_of_windows_with_a_service_over_10_points_reference": float((each["reference_over_10"] > 0).mean())})
    by_length = pd.DataFrame(by_length)
    write(by_length, FOLDER, "windows_by_length")
    windows, per_window = windows_of(WINDOW_DAYS)
    write(windows, FOLDER, "three_week_windows")
    by_service = windows.groupby("service").agg(windows_checked=("requests", "size"), requests_per_window=("requests", "mean"), closed_7d=("closed_7d", "mean"),
                                                windows_over_10_points_released=("released_gap", lambda g: int((g.abs() > GAP_LIMIT).sum())),
                                                windows_over_10_points_reference=("reference_gap", lambda g: int((g.abs() > GAP_LIMIT).sum())),
                                                mean_abs_gap_released=("released_gap", lambda g: float(g.abs().mean())),
                                                largest_abs_gap_released=("released_gap", lambda g: float(g.abs().max()))).reset_index()
    by_service = by_service.sort_values(["windows_over_10_points_released", "mean_abs_gap_released"], ascending=False).reset_index(drop=True)
    write(by_service, FOLDER, "three_week_windows_by_service")
    print(f"\nTHREE-WEEK WINDOWS OF ANSWERED REQUESTS (services with 200 or more in the window): {len(windows)} service-windows in {len(per_window)} windows")
    print(per_window.round(3).to_string())
    summary_windows = {"service_windows": int(len(windows)), "windows": int(len(per_window)),
                       "share_of_service_windows_released_over_10_points": float((windows["released_gap"].abs() > 0.10).mean()),
                       "share_of_service_windows_reference_over_10_points": float((windows["reference_gap"].abs() > 0.10).mean()),
                       "share_of_windows_with_at_least_one_service_over_10_points_released": float((per_window["released_over_10"] > 0).mean()),
                       "share_of_windows_with_at_least_one_service_over_10_points_reference": float((per_window["reference_over_10"] > 0).mean()),
                       "median_abs_gap_released": float(windows["released_gap"].abs().median()), "p90_abs_gap_released": float(windows["released_gap"].abs().quantile(0.9))}
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in summary_windows.items()})
    print("\nPER SERVICE, THREE-WEEK WINDOWS"); print(by_service.round(3).to_string(index=False))
    print("\nTHE SAME QUESTION FOR WINDOWS OF OTHER LENGTHS"); print(by_length.round(3).to_string(index=False))

    # ---------------------------------------------------------------- the legacy predecessor
    legacy = dev[(dev["source_system"] == "legacy") & (dev["service_raw"].astype("object") == LEGACY_TYPE)]
    days = (legacy["closed_at_utc"] - legacy["opened_at_utc"]).dt.total_seconds() / 86400.0
    event = legacy["is_closed"].astype(bool) & legacy["closure_class"].astype(str).isin(list(EVENT_CLASSES))
    old = pd.DataFrame({"opened": legacy["opened_at"].to_numpy(), "closed_1d": (event & (days <= 1)).to_numpy().astype(float), "closed_7d": (event & (days <= 7)).to_numpy().astype(float),
                        "closed_30d": (event & (days <= 30)).to_numpy().astype(float), "any_closure_7d": (legacy["is_closed"].astype(bool) & (days <= 7)).to_numpy().astype(float),
                        "never_closed": (~legacy["is_closed"].astype(bool)).to_numpy().astype(float)})
    old["year"] = old["opened"].dt.year
    legacy_by_year = old.groupby("year").agg(requests=("closed_1d", "size"), closed_1d=("closed_1d", "mean"), closed_7d=("closed_7d", "mean"), closed_30d=("closed_30d", "mean"),
                                             any_closure_7d=("any_closure_7d", "mean"), never_closed=("never_closed", "mean")).reset_index()
    write(legacy_by_year, FOLDER, "legacy_by_year")
    old["week"] = week_blocks(old["opened"])
    weekly = old[(old["year"] >= 2016) & (old["year"] <= 2024)].groupby("week").agg(n=("closed_7d", "size"), closed_7d=("closed_7d", "mean")).reset_index()
    weekly = weekly[weekly["n"] >= 200]
    weekly["year"] = weekly["week"].str[:4].astype(int)
    rows = []
    for year, part in weekly.groupby("year"):
        values = part["closed_7d"].to_numpy()
        rows.append({"year": int(year), "weeks": int(len(part)), "mean_weekly_closed_7d": float(values.mean()), "sd_between_weeks": float(values.std()),
                     "lowest_week": float(values.min()), "highest_week": float(values.max()), "carried_to_next_week": carry_over(values - values.mean(), 1)})
    legacy_weeks = pd.DataFrame(rows)
    write(legacy_weeks, FOLDER, "legacy_weeks")
    print(f"\n{LEGACY_TYPE.upper()} IN THE LEGACY SYSTEM, BY YEAR"); print(legacy_by_year[legacy_by_year["year"] >= 2015].round(3).to_string(index=False))
    print("\nITS WEEKLY 7-DAY CLOSING SHARE"); print(legacy_weeks.round(3).to_string(index=False))

    record_run("illegal_parking", prep.snapshot, {"service": SERVICE, "from": str(STEADY_FROM.date()), "legacy_type": LEGACY_TYPE, "window_days": WINDOW_DAYS},
               {"requests": int(len(parking)), "weekly_closed_7d": {r["week"]: round(float(r["closed_7d"]), 3) for _, r in by_week.iterrows() if pd.notna(r["closed_7d"])},
                "released_minus_closed_7d_by_week": {r["week"]: round(float(r["released_minus_closed_7d"]), 3) for _, r in by_week.iterrows() if pd.notna(r["released_minus_closed_7d"])},
                "daily_carry_over": round(float(persistence.loc[3, "value"]), 3), "sd_of_daily_closed_1d": round(float(persistence.loc[1, "value"]), 3),
                "rank_by_weekly_spread": int(others.loc[others["service"] == SERVICE, "rank_by_weekly_spread"].iloc[0]) if (others["service"] == SERVICE).any() else None,
                "three_week_windows": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary_windows.items()}},
               clock.time() - started)
    print(f"\ntables in {FOLDER}; {clock.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
