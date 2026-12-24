"""On which weekdays does the City work at holiday pace, and does the model know them?

The product treats a request as filed on a holiday if the day is a federal holiday. Boston keeps its own list: City offices also close on
Patriots' Day, the third Monday of April, and stay open on Evacuation Day (17 March) and Bunker Hill Day (17 June)
(https://www.boston.gov/departments/311/city-boston-holidays). The same page says that trash and recycling pickups are delayed in some
neighborhoods during most holiday weeks. If the City slows down on a day the model takes for a working day, the page promises too much on it.

Every named day is compared with the same weekday one and two weeks before and after, on the same mix of request types, for requests filed
between 7 AM and 5 PM. Legacy requests of 2015 to 2025, one named day a year, and an interval from resampling the years. Federal holidays
on weekdays are the yardstick.

A day belongs in the calendar if its share closed within a day lies at least half as far below its neighbours as on federal holidays, with
an interval that excludes zero. That was written down before the first run. The days themselves were chosen from the City's list and from
the days next to its holidays, not from the data.

Tables in reports/new_modeling/days_off/
    days.csv             each named day against its neighbours, all request types
    holiday_weeks.csv    the rest of a week after a Monday holiday, for missed collections and for everything else

Run:  python benchmarks/new_modeling/days_off.py
"""
import sys
import time as clock
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from b311.config import FINAL_HOLDOUT_START
from b311.target import EVENT_CLASSES
from benchmarks.new_modeling.common import REPORTS, load_development, record_run, say, show, snapshot_of, write

FOLDER = REPORTS / "days_off"
YEARS = range(2015, 2026)
WORKING_HOURS, HOURS = (7, 17), (8, 24)
NEIGHBOURS = (-14, -7, 7, 14)
DRAWS = 2000
COLLECTION = "Missed Trash/Recycling/Yard Waste/Bulk Item"


def named_days(year: int) -> Dict[str, List[pd.Timestamp]]:
    """The weekdays asked about in one year, by name. A day that falls on a weekend, or is a federal holiday itself, is left out."""
    federal = [d for d in USFederalHolidayCalendar().holidays(f"{year}-01-01", f"{year}-12-31") if d.dayofweek < 5]
    third_monday = pd.date_range(f"{year}-04-01", f"{year}-04-30", freq="W-MON")[2]
    thanksgiving = pd.date_range(f"{year}-11-01", f"{year}-11-30", freq="W-THU")[3]
    days = {"federal holidays (the yardstick)": federal, "Patriots' Day": [third_monday], "Evacuation Day, 17 March": [pd.Timestamp(year, 3, 17)], "Bunker Hill Day, 17 June": [pd.Timestamp(year, 6, 17)],
            "day after Thanksgiving": [thanksgiving + pd.Timedelta(days=1)], "Christmas Eve": [pd.Timestamp(year, 12, 24)], "New Year's Eve": [pd.Timestamp(year, 12, 31)],
            "weekdays from 26 to 30 December": list(pd.date_range(f"{year}-12-26", f"{year}-12-30")), "day before a federal holiday": [d - pd.Timedelta(days=1) for d in federal],
            "Tuesday after a Monday holiday": [d + pd.Timedelta(days=1) for d in federal if d.dayofweek == 0]}
    taken = set(federal)
    return {name: [d for d in dates if d.dayofweek < 5 and (name.startswith("federal") or d not in taken)] for name, dates in days.items()}


def against_neighbours(per: pd.DataFrame, dates: List[pd.Timestamp], avoid: set, column: str) -> List[float]:
    """For each date: the sum over request types of (closed on the day minus closed on the neighbours, on the day's mix), and the day's requests.

    ``per`` has one row per date and type with ``n`` and the number closed. Neighbours are the same weekday one and two weeks away that are not
    special themselves. A type counts only if the neighbours have it too.
    """
    out = []
    for date in dates:
        if date not in per.index.get_level_values(0):
            continue
        near = [date + pd.Timedelta(days=k) for k in NEIGHBOURS]
        near = [d for d in near if d not in avoid and d in per.index.get_level_values(0)]
        if not near:
            continue
        mine, other = per.loc[date], per.loc[near].groupby(level=1).sum()
        both = mine.index.intersection(other.index)
        n = mine.loc[both, "n"]
        gap = mine.loc[both, column] / n - other.loc[both, column] / other.loc[both, "n"]
        out.append((float((gap * n).sum()), float(n.sum()), float((other.loc[both, column] / other.loc[both, "n"] * n).sum()), date.year))
    return out


def summarised(rows: list, rng: np.random.Generator) -> Dict[str, float]:
    table = pd.DataFrame(rows, columns=["gap", "n", "usual", "year"]).groupby("year").sum()
    point = 100.0 * table["gap"].sum() / table["n"].sum()
    picks = rng.integers(0, len(table), size=(DRAWS, len(table)))
    draws = 100.0 * table["gap"].to_numpy()[picks].sum(axis=1) / table["n"].to_numpy()[picks].sum(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"requests": int(table["n"].sum()), "years": len(table), "usually_closed_pct": 100.0 * table["usual"].sum() / table["n"].sum(), "difference_points": point, "low": float(low), "high": float(high)}


def main() -> int:
    started = clock.time()
    dev = load_development(log=lambda m: say(m))
    snapshot = snapshot_of(dev)
    legacy = dev[(dev["source_system"] == "legacy") & dev["service_raw"].notna()]
    opened = legacy["opened_at"]
    assert opened.max() < FINAL_HOLDOUT_START
    keep = opened.dt.year.isin(YEARS) & (opened.dt.hour >= WORKING_HOURS[0]) & (opened.dt.hour < WORKING_HOURS[1]) & (opened.dt.dayofweek < 5)
    legacy = legacy[keep]
    took = (legacy["closed_at_utc"] - legacy["opened_at_utc"]) / pd.Timedelta(hours=1)
    done = legacy["closure_class"].astype(str).isin(EVENT_CLASSES)
    frame = pd.DataFrame({"date": legacy["opened_at"].dt.normalize().to_numpy(), "type": legacy["service_raw"].astype(str).to_numpy(), "n": 1, **{f"within_{h}h": (done & (took <= h)).to_numpy() for h in HOURS}})
    per = frame.groupby(["date", "type"]).sum()

    every = {year: named_days(year) for year in YEARS}
    avoid = {d for days in every.values() for name, dates in days.items() for d in dates if name != "weekdays from 26 to 30 December"} | {d for days in every.values() for d in days["weekdays from 26 to 30 December"]}
    rng, rows = np.random.default_rng(0), []
    for name in every[YEARS[0]]:
        dates = [d for days in every.values() for d in days[name]]
        row = {"day": name}
        for h in HOURS:
            found = summarised(against_neighbours(per, dates, avoid, f"within_{h}h"), rng)
            row.update({"requests": found["requests"], "years": found["years"], f"usually_closed_in_{h}h_pct": round(found["usually_closed_pct"], 1), f"difference_in_{h}h_points": round(found["difference_points"], 1),
                        f"low_{h}h": round(found["low"], 1), f"high_{h}h": round(found["high"], 1)})
        rows.append(row)
    days = pd.DataFrame(rows)
    yardstick = float(days.loc[days["day"].str.startswith("federal"), "difference_in_24h_points"].iloc[0])
    days["belongs_in_the_calendar"] = np.where(days["day"].str.startswith("federal"), "is in it", np.where((days["difference_in_24h_points"] <= yardstick / 2.0) & (days["high_24h"] < 0), "yes", "no"))
    show(write(days, FOLDER, "days"), view_of="days_off/days.csv", title="EACH NAMED DAY AGAINST THE SAME WEEKDAY ONE AND TWO WEEKS AWAY (points; requests filed 7 AM to 5 PM)")

    mondays = [d for days_of in every.values() for d in days_of["federal holidays (the yardstick)"] if d.dayofweek == 0]
    rows = []
    for label, types in (("missed collections", per.index.get_level_values(1) == COLLECTION), ("everything else", per.index.get_level_values(1) != COLLECTION)):
        for k, weekday in enumerate(("Tuesday", "Wednesday", "Thursday", "Friday"), start=1):
            found = summarised(against_neighbours(per[types], [d + pd.Timedelta(days=k) for d in mondays], avoid | {d + pd.Timedelta(days=j) for d in mondays for j in range(1, 5)}, "within_24h"), rng)
            rows.append({"requests_for": label, "weekday": weekday, "requests": found["requests"], "usually_closed_in_24h_pct": round(found["usually_closed_pct"], 1), "difference_points": round(found["difference_points"], 1),
                         "low": round(found["low"], 1), "high": round(found["high"], 1)})
    weeks = pd.DataFrame(rows)
    show(write(weeks, FOLDER, "holiday_weeks"), view_of="days_off/holiday_weeks.csv", title="THE REST OF A WEEK AFTER A MONDAY HOLIDAY, closed within a day (points)")
    record_run("days_off", snapshot, {"years": [YEARS[0], YEARS[-1]], "neighbours_days": list(NEIGHBOURS)},
               {"belongs_in_the_calendar": sorted(days.loc[days["belongs_in_the_calendar"] == "yes", "day"]), "difference_in_24h_points": {r["day"]: float(r["difference_in_24h_points"]) for _, r in days.iterrows()}}, clock.time() - started)
    say(f"\ntables in {FOLDER.relative_to(ROOT).as_posix()}; {clock.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
