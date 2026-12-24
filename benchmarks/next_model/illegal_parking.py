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
from benchmarks.next_model import report_rule
from benchmarks.next_model.common import (
    REFERENCE, RELEASED, REPORTS, SmallGroupFound, load_development, load_new_system, record_run, request_status, stored_forecasts, write,
)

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


def timing_is_safe(n_closed: int, closed_within_a_day: int, n_week_old: int, week_old_closed_1d: int, week_old_closed_7d: int, n_open_after_a_day: int,
                   later_closed: int, later_handed_off: int) -> None:
    """Stop unless every figure of the table of single facts may be written under the small-group rule.

    That table has one row per fact, so its rows cannot be classified one by one in report_rule.py. Each share is
    checked here against its own numerator and what is left of its group, and each percentile against the number
    of closures on either side of it.
    """
    shares = {"closures within a day": (closed_within_a_day, n_closed), "a week old, closed within a day": (week_old_closed_1d, n_week_old),
              "a week old, closed within seven days": (week_old_closed_7d, n_week_old), "open after a day, closed by day seven": (later_closed, n_open_after_a_day),
              "open after a day, handed off by day seven": (later_handed_off, n_open_after_a_day)}
    unsafe = [name for name, (k, n) in shares.items() if not report_rule.share_is_safe(k, n)]
    unsafe += [f"the {int(100 * q)}th percentile of hours to closure" for q in (0.5, 0.75, 0.9) if not report_rule.quantile_is_safe(n_closed, q)]
    unsafe += [name for name, n in {"closures": n_closed, "requests a week old": n_week_old, "requests open after a day": n_open_after_a_day}.items()
               if not report_rule.count_is_safe(n)]
    if unsafe:
        raise SmallGroupFound("the table of single facts would rest on fewer than 11 requests in: " + ", ".join(unsafe))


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
        # The columns that start with an underscore hold how many requests were old enough for each answer. write() checks each
        # share against them and does not publish them.
        out = frame.groupby(by, observed=True).agg(requests=("closed_1d", "size"), _n_4h=("closed_4h", "count"), _n_1d=("closed_1d", "count"), _n_3d=("closed_3d", "count"),
                                                   _n_7d=("closed_7d", "count"), closed_4h=("closed_4h", "mean"), closed_1d=("closed_1d", "mean"), closed_3d=("closed_3d", "mean"),
                                                   closed_7d=("closed_7d", "mean"), handed_off_7d=("handed_off_7d", "mean"),
                                                   answered=("status", lambda s: float((s == "supported").mean())),
                                                   reference_1d=("reference_1d", "mean"), released_1d=("released_1d", "mean"), reference_7d=("reference_7d", "mean"),
                                                   released_7d=("released_7d", "mean")).reset_index()
        # A forecast is compared with the outcome only where the outcome is known.
        for h in (1, 7):
            known = frame[frame[f"closed_{h}d"].notna()]
            means = known.groupby(by, observed=True)[[f"reference_{h}d", f"released_{h}d"]].mean().reset_index()
            out = out.drop(columns=[f"reference_{h}d", f"released_{h}d"]).merge(means, on=by, how="left")
            out[f"released_minus_closed_{h}d"] = out[f"released_{h}d"] - out[f"closed_{h}d"]
        return out

    by_week = summary(parking, "week")
    by_day = summary(parking, "day")
    by_day.insert(1, "weekday", by_day["day"].dt.dayofweek.map(lambda d: DAY_NAMES[d]))
    by_day["holiday"] = by_day["day"].map(parking.groupby("day")["holiday"].max()).to_numpy() > 0
    by_day["day"] = by_day["day"].dt.strftime("%Y-%m-%d")
    by_week_written = write(by_week, FOLDER, "by_week"); write(by_day, FOLDER, "by_day")

    def with_forecasts(frame, by):
        """Closing shares of each group, and the average forecasts over the requests whose answer is known."""
        keep = ["requests", "_n_4h", "_n_1d", "_n_7d", "closed_4h", "closed_1d", "closed_7d", "reference_1d", "released_1d", "reference_7d", "released_7d"]
        return summary(frame, by)[(by if isinstance(by, list) else [by]) + keep]

    by_weekday = with_forecasts(parking, "weekday")
    by_weekday.insert(1, "name", by_weekday["weekday"].map(lambda d: DAY_NAMES[d]))
    parking["hours"] = pd.cut(parking["hour"], [-1, 5, 8, 11, 14, 17, 20, 23], labels=["midnight to 6", "6 to 9", "9 to 12", "12 to 15", "15 to 18", "18 to 21", "21 to midnight"])
    parking["part_of_week"] = np.where(parking["weekday"] >= 5, "Saturday and Sunday", np.where(parking["weekday"] == 4, "Friday", "Monday to Thursday"))
    by_hour = with_forecasts(parking, ["part_of_week", "hours"])
    write(by_weekday, FOLDER, "by_weekday"); write(by_hour, FOLDER, "by_hour")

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
    timing_is_safe(n_closed=len(done), closed_within_a_day=int((done["time_days"] <= 1.0).sum()), n_week_old=len(week_old),
                   week_old_closed_1d=int(week_old["closed_1d"].sum()), week_old_closed_7d=int(week_old["closed_7d"].sum()), n_open_after_a_day=len(open_after_a_day),
                   later_closed=int(open_after_a_day["closed_7d"].sum()), later_handed_off=int(open_after_a_day["handed_off_7d"].sum()))
    write(timing, FOLDER, "timing")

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
                     "sd_of_weekly_closed_1d": float(weekly["closed_1d"].std()),
                     "days": int(len(days)), "sd_of_daily_closed_1d": float(days["closed_1d"].std()), "daily_carried_to_next_day": carry_over(adjusted, 1)})
    others = pd.DataFrame(rows).sort_values("sd_of_weekly_closed_7d", ascending=False).reset_index(drop=True)
    others.insert(1, "rank_by_weekly_spread", np.arange(1, len(others) + 1))
    write(others, FOLDER, "other_services")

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
    windows_written = write(windows, FOLDER, "three_week_windows")
    by_service = windows.groupby("service").agg(windows_checked=("requests", "size"), requests_per_window=("requests", "mean"),
                                                windows_over_10_points_released=("released_gap", lambda g: int((g.abs() > GAP_LIMIT).sum())),
                                                windows_over_10_points_reference=("reference_gap", lambda g: int((g.abs() > GAP_LIMIT).sum())),
                                                mean_abs_gap_released=("released_gap", lambda g: float(g.abs().mean()))).reset_index()
    by_service = by_service.sort_values(["windows_over_10_points_released", "mean_abs_gap_released"], ascending=False).reset_index(drop=True)
    # A mean over a service's windows, with the other windows' gaps, gives a held-back window back. So it is left empty for such a service.
    held_back = set(windows_written.loc[pd.to_numeric(windows_written["closed_7d"], errors="coerce").isna(), "service"])
    by_service.loc[by_service["service"].isin(held_back), "mean_abs_gap_released"] = np.nan
    write(by_service, FOLDER, "three_week_windows_by_service")
    summary_windows = {"service_windows": int(len(windows)), "windows": int(len(per_window)),
                       "share_of_service_windows_released_over_10_points": float((windows["released_gap"].abs() > 0.10).mean()),
                       "share_of_service_windows_reference_over_10_points": float((windows["reference_gap"].abs() > 0.10).mean()),
                       "share_of_windows_with_at_least_one_service_over_10_points_released": float((per_window["released_over_10"] > 0).mean()),
                       "share_of_windows_with_at_least_one_service_over_10_points_reference": float((per_window["reference_over_10"] > 0).mean())}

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
                     "carried_to_next_week": carry_over(values - values.mean(), 1)})
    legacy_weeks = pd.DataFrame(rows)
    write(legacy_weeks, FOLDER, "legacy_weeks")

    def as_written(column: str) -> dict:
        """A week's figure as by_week.csv holds it: nothing that the rule held back there is repeated in the ledger."""
        values = pd.to_numeric(by_week_written[column], errors="coerce")
        return {week: round(float(value), 3) for week, value in zip(by_week_written["week"], values) if pd.notna(value)}

    record_run("illegal_parking", prep.snapshot, {"service": SERVICE, "from": str(STEADY_FROM.date()), "legacy_type": LEGACY_TYPE, "window_days": WINDOW_DAYS},
               {"requests": int(len(parking)), "weekly_closed_7d": as_written("closed_7d"), "released_minus_closed_7d_by_week": as_written("released_minus_closed_7d"),
                "daily_carry_over": round(float(persistence.loc[3, "value"]), 3), "sd_of_daily_closed_1d": round(float(persistence.loc[1, "value"]), 3),
                "rank_by_weekly_spread": int(others.loc[others["service"] == SERVICE, "rank_by_weekly_spread"].iloc[0]) if (others["service"] == SERVICE).any() else None,
                "three_week_windows": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary_windows.items()}},
               clock.time() - started)
    print(f"\ntables in {FOLDER}; {clock.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
