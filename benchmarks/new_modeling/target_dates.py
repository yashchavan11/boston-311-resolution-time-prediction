"""The City's target closure date: what it is, when it is set, whether it moves, and how often it is met.

The City's file carries a target closing date for almost every request.
Before asking whether it helps a forecast, this script asks what it is.
It fits nothing and scores no model. target_forecasts.py does that.

Questions, each answered by one table in reports/new_modeling/target_dates/
----------------------------------------------------------------------------
coverage.csv               How many requests carry a target, in each system?
offsets.csv                How does the target sit against the opening time: a whole number of 24-hour days later, to the second?
durations.csv              Which targets exist, in days, and how many requests carry each?
working_day_rules.csv      The services whose targets are not whole days: are they a number of working days, due at a fixed time?
by_service.csv             One target per service? Which one, how often is it met, and what happens to a request that misses it?
by_department.csv          The same by department.
by_month.csv               How often the target was met, by month of opening.
by_service_month.csv       The same for the largest services: is a service's record steady over time?
target_changes.csv         The services whose target changed on a date: each target, the months it was in use, and what closed under it.
closing_by_stretch.csv     Where a large service's target changed: its chance of closing in each stretch of time under the old target and the new.
around_the_deadline.csv    Do closures bunch just before a deadline? Requests with a 1-day target and requests with a 3-day target,
                           each watched around the 24-hour mark and around the 72-hour mark, so that each is the other's comparison.
first_seen.csv             Is the target already there when a request first appears in the City's file? (two daily copies)
changed_between_copies.csv Does a target change from one day's file to the next, and does the service change with it?
legacy_by_year.csv         The legacy system, year by year: how many requests carry a target, and how often it was met.
legacy_versions.csv        Did the legacy files' targets change between the copies of March and December 2026?

What is read
------------
Development data: every table but first_seen.csv, changed_between_copies.csv and legacy_versions.csv. A request
"met its target" if the City recorded it closed on or before the target, and it is counted only if its target moment
lies inside development, so that the answer is known for every request counted. A hand-off is not a closure, as
everywhere in the product.

The three other tables need more than one copy of a file. first_seen.csv and changed_between_copies.csv read two
daily copies of the City's file kept by the collector of the request-signals research (22 and 23 December 2026).
Requests that first appear in the later copy were filed after development ended. Of each copy this script reads
four columns and no other (``DAILY_COPY_COLUMNS``): the case number, to pair the copies and never written anywhere,
the opening time, the service name and the target. It does not read whether or when anything closed.
legacy_versions.csv reads the case number and the target from two versions of each legacy yearly file.

The ``on_time`` column of the City's file is never read. It is filled in when a case closes.

Counts
------
A count of a service's requests is always the same number: all of its development requests on the new system. The
requests a share is computed from (those with a target, those whose target moment has passed) are never written
beside it, because the difference would be a small count of its own. Where a table splits a total that another
table gives (a service's requests by target, all requests by department), it carries a row for the rest, so that
the rule can see the whole split and hold back what would give a small part away. Every group of new-system requests
whose size is written is also compared with every other, across tables (``recoverable.py``).

Run:  python benchmarks/new_modeling/target_dates.py
"""
import sys
import time as clock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.config import DEVELOPMENT_SNAPSHOT, FINAL_HOLDOUT_START
from b311.snapshot import SnapshotStore
from b311.target import BIN_EDGES_DAYS, CLOSED, EVENT_CLASSES, STILL_OPEN
from benchmarks.new_modeling.common import REPORTS, SmallGroupFound, data_root, load_development, load_new_system, number, record_run, rule, say, show, snapshot_of, write
from benchmarks.new_modeling.recoverable import Groups, publish

FOLDER = REPORTS / "target_dates"
MIN_SERVICE = 300            # a service or department is listed by name with at least this many requests
MIN_ERA = 100                # a target counts as one a service really used with at least this many requests
MIN_RULE = 50                # a service's working-day rule is described with at least this many requests
MIN_STRETCH = 1000           # closing by stretch is shown for a target carried by at least this many requests
TOP_BY_MONTH = 12            # the largest services shown month by month
RECENT_DAYS = 28             # a service's current target is the most common one among its requests of the last four weeks of development
MORE_DAYS = (7, 30, 90)      # after a missed target: closed within this many more days
EARLIER_IMPORT = "20260311T000000Z-local-import"       # the legacy yearly files as they were in March 2026
DAILY_COPY_COLUMNS = ("case_id", "open_date", "service_name", "target_close_date")       # these four and no other: no status, no closing time
OTHER_TARGET, OTHER_DEPARTMENT = "any other, or none", "any other department"
SECOND = 1.0 / 86400.0


def new_system_requests(prep) -> pd.DataFrame:
    """One row per new-system development request: its target against its opening, and how it ended as known at the end of development."""
    cases, outcomes = prep.cases, prep.outcomes
    named = lambda column: cases[column].astype("object").where(cases[column].notna(), "unknown").to_numpy()
    frame = pd.DataFrame({"service": named("service_raw"), "department": named("department_raw"), "opened": cases["opened_at"].to_numpy(), "target": cases["target_at"].to_numpy(),
                          "time_days": outcomes["time_days"].to_numpy(), "state": outcomes["state"].to_numpy(), "follow_up_days": outcomes["follow_up_days"].to_numpy()})
    # Time from the opening to the target is measured on the clock that never jumps, as time to closure is. A target at an hour that
    # happens twice, on the night the clocks go back, cannot be placed on that clock and falls back on the wall clock.
    target_utc = cases["target_at"].dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")
    elapsed = ((target_utc - cases["opened_at_utc"]) / pd.Timedelta(days=1)).to_numpy()
    wall = ((frame["target"] - frame["opened"]) / pd.Timedelta(days=1)).to_numpy()
    frame["target_after_days"] = np.where(np.isnan(elapsed), wall, elapsed)
    frame["target_days"] = np.rint(frame["target_after_days"])                             # the target in whole 24-hour days
    frame["off_seconds"] = (frame["target_after_days"] - frame["target_days"]) / SECOND
    frame["exact"] = frame["off_seconds"].abs() < 0.5
    frame["whole_days"] = frame["exact"] | ((frame["off_seconds"] > 0) & (frame["off_seconds"] <= 60.5))   # a whole number of days, give or take the rounding to a minute
    frame["target_weekday"] = frame["target"].dt.dayofweek
    frame["target_hour_utc"] = target_utc.dt.hour.to_numpy()
    frame["working_days"] = np.nan
    has = frame["target"].notna().to_numpy()
    frame.loc[has, "working_days"] = np.busday_count(frame.loc[has, "opened"].dt.date.to_numpy().astype("datetime64[D]"), frame.loc[has, "target"].dt.date.to_numpy().astype("datetime64[D]"))
    frame["closed"] = frame["state"] == CLOSED
    frame["ended"] = frame["state"] != STILL_OPEN
    frame["due"] = frame["target"].notna() & (frame["follow_up_days"] >= frame["target_after_days"])
    frame["met"] = frame["due"] & frame["closed"] & (frame["time_days"] <= frame["target_after_days"])
    frame["month"] = frame["opened"].dt.strftime("%Y-%m")
    return frame


def most_common(values: pd.Series) -> float:
    counts = values.value_counts()
    return float(counts.index[0]) if len(counts) else float("nan")


def closed_within(part: pd.DataFrame, days) -> pd.Series:
    """1 if closed within ``days`` of the opening, 0 if not, missing if the request is too recent to say. ``days`` may be one number or one per request."""
    return (part["closed"] & (part["time_days"] <= days)).astype("float64").where(part["follow_up_days"] >= days)


def target_record(part: pd.DataFrame) -> dict:
    """How often a group of requests met its target: the helper columns and the share. Every table says "met" the same way."""
    due = part[part["due"]]
    return {"_due_k": len(due), "share_due": len(due) / len(part) if len(part) else np.nan, "_due": len(due), "_met": int(due["met"].sum()),
            "met": float(due["met"].mean()) if len(due) else np.nan}


def share_of(answers) -> dict:
    """Numerator, denominator and share of a yes/no column in which a missing value means "cannot be said yet"."""
    answers = np.asarray(answers, dtype="float64")
    known = ~np.isnan(answers)
    n, k = int(known.sum()), int(np.nansum(answers[known]))
    return {"n": n, "k": k, "share": k / n if n else np.nan}


def chance_by_stretch(part: pd.DataFrame, edges) -> pd.DataFrame:
    """For each stretch of time since the opening: how many requests were still open at its start, and how many of those closed in it."""
    time_days, ended, closed = part["time_days"].to_numpy(), part["ended"].to_numpy(), part["closed"].to_numpy()
    rows, start = [], 0.0
    for end in edges:
        entered = (time_days > start) if start > 0 else np.ones(len(part), dtype=bool)
        ended_here = entered & ended & (time_days <= end)
        survived = entered & ((ended & (time_days > end)) | (~ended & (time_days >= end)))
        at_risk = int(ended_here.sum() + survived.sum())
        rows.append({"from_days": start, "to_days": float(end), "_open": at_risk, "_closed": int((ended_here & closed).sum()),
                     "closed_in_it": float((ended_here & closed).sum() / at_risk) if at_risk else np.nan})
        start = float(end)
    return pd.DataFrame(rows)


def around_a_mark(part: pd.DataFrame, mark_days: float, note=None) -> dict:
    """Closures in the tenth of the time before a mark and in the tenth after it, each among the requests still open at its start.

    ``note`` is told which requests were still open and which of them closed before the mark, to be compared with other tables.
    """
    before, after = 0.9 * mark_days, 1.1 * mark_days
    watched = part[part["follow_up_days"] >= after]
    open_before = watched[~(watched["ended"] & (watched["time_days"] <= before))]
    closed_before = open_before["closed"] & (open_before["time_days"] <= mark_days)
    open_at_mark = open_before[~(open_before["ended"] & (open_before["time_days"] <= mark_days))]
    closed_after = open_at_mark["closed"] & (open_at_mark["time_days"] <= after)
    first = float(closed_before.mean()) if len(open_before) else np.nan
    if note is not None:
        note(open_before.index, closed_before)
    second = float(closed_after.mean()) if len(open_at_mark) else np.nan
    return {"open_before": len(open_before), "_closed_before": int(closed_before.sum()), "closed_in_the_tenth_before": first, "_open_at_the_mark": len(open_at_mark),
            "_closed_after": int(closed_after.sum()), "closed_in_the_tenth_after": second}


def protect_a_split(row: dict, parts: dict) -> dict:
    """Where shares add up to one and exactly one of them is too small to write, hold back a second one, so that the first cannot be worked out.

    ``parts`` maps each numerator column to its share column. The rule holds back the small one itself. A part of nobody hides nothing.
    """
    small = [k for k in parts if 1 <= row[k] < rule.SMALL]
    others = [k for k in parts if k not in small and row[k] > 0]
    if len(small) == 1 and others:
        second = min(others, key=lambda k: row[k])
        row[second], row[parts[second]] = np.nan, np.nan
    return row


def stretch_label(start: float, end: float) -> str:
    one = lambda days: f"{days * 24:g} hours" if days < 1 else f"{days:g} days"
    return f"up to {one(end)}" if start == 0 else f"{one(start)} to {one(end)}"


def boston_from_utc(text: pd.Series) -> pd.Series:
    """Moments written in UTC without a label, as Boston wall-clock time."""
    return pd.to_datetime(text.str.slice(0, 19), errors="coerce").dt.tz_localize("UTC").dt.tz_convert("America/New_York").dt.tz_localize(None)


def main() -> int:
    started = clock.time()
    dev = load_development(log=lambda m: say(m))
    snapshot = snapshot_of(dev)
    prep = load_new_system(dev, log=lambda m: None)
    requests = new_system_requests(prep)
    with_target = requests[requests["target"].notna()].copy()
    groups = Groups(len(requests))                                                           # every group of new-system requests whose size is published
    assert (requests.index == np.arange(len(requests))).all()
    only_met = lambda part: {k: v for k, v in target_record(part).items() if k in ("_due", "_met", "met")}

    # ---------------------------------------------------------------- how many requests carry a target
    legacy = dev[dev["source_system"] == "legacy"]
    coverage = pd.DataFrame([
        {"system": "new system", "requests": len(requests), "_with": len(with_target), "with_a_target": len(with_target) / len(requests),
         "_group": groups.add("coverage", "new system", requests.index)},
        {"system": "legacy system", "requests": len(legacy), "_with": int(legacy["target_at"].notna().sum()), "with_a_target": float(legacy["target_at"].notna().mean()),
         "_group": groups.add("coverage", "legacy system, none of these requests", [])},
    ])
    show(publish(coverage, FOLDER, "coverage", groups, "requests"), view_of="target_dates/coverage.csv", title="HOW MANY REQUESTS CARRY A TARGET (development requests)")

    # ---------------------------------------------------------------- which services follow a working-day rule
    whole_by_service = with_target.groupby("service")["whole_days"].agg(["size", "mean"])
    working_day_services = sorted(whole_by_service[(whole_by_service["size"] >= MIN_RULE) & (whole_by_service["mean"] < 0.5)].index)
    rows = []
    for name in working_day_services:
        part = with_target[with_target["service"] == name]
        usual, hour = most_common(part["working_days"]), most_common(part["target_hour_utc"])
        rows.append({"service": name, "requests": int((requests["service"] == name).sum()), "_group": groups.add("working_day_rules", name, requests.index[requests["service"] == name]),
                     "_with": len(part), "_whole": int(part["whole_days"].sum()),
                     "a_whole_number_of_days": float(part["whole_days"].mean()), "_working": int((part["target_weekday"] < 5).sum()),
                     "target_on_a_working_day": float((part["target_weekday"] < 5).mean()), "usual_working_days": usual, "_at_usual": int((part["working_days"] == usual).sum()),
                     "at_the_usual_working_days": float((part["working_days"] == usual).mean()), "_at_hour": int((part["target_hour_utc"] == hour).sum()),
                     "at_the_usual_time_of_day": float((part["target_hour_utc"] == hour).mean())})
    # One more row for comparison: every other service together. Their targets fall on any day of the week.
    others = with_target[~with_target["service"].isin(working_day_services)]
    rows.append({"service": "every other service", "requests": int((~requests["service"].isin(working_day_services)).sum()), "_with": len(others), "_whole": int(others["whole_days"].sum()),
                 "_group": groups.add("working_day_rules", "every other service", requests.index[~requests["service"].isin(working_day_services)]),
                 "a_whole_number_of_days": float(others["whole_days"].mean()), "_working": int((others["target_weekday"] < 5).sum()),
                 "target_on_a_working_day": float((others["target_weekday"] < 5).mean())})
    working = pd.DataFrame(rows)

    # ---------------------------------------------------------------- how the target sits against the opening
    # Two groups that share no request. A group inside another would publish the difference between them row by row.
    on_a_rule = with_target["service"].isin(working_day_services)
    rows = []
    for population, part in (("services whose targets are whole days", with_target[~on_a_rule]), ("services on a working-day rule", with_target[on_a_rule])):
        minute = part["whole_days"] & ~part["exact"]
        for label, mask in (("a whole number of 24-hour days after the opening, to the second", part["exact"]),
                            ("a whole number of 24-hour days, and up to a minute more", minute), ("anything else", ~part["whole_days"])):
            rows.append({"population": population, "what": label, "requests": int(mask.sum()), "_all": len(part), "share": float(mask.mean()),
                         "_group": groups.add("offsets", f"{population}, {label}", part.index[mask])})
    offsets = pd.DataFrame(rows)
    show(publish(offsets, FOLDER, "offsets", groups, "requests"), view_of="target_dates/offsets.csv", title="THE TARGET AGAINST THE OPENING TIME (new system)")
    if len(working):
        show(publish(working, FOLDER, "working_day_rules", groups, "requests"), view_of="target_dates/working_day_rules.csv",
             title=f"SERVICES WHOSE TARGETS ARE NOT WHOLE DAYS ({MIN_RULE} or more requests, fewer than half of them at a whole number of days)")

    # ---------------------------------------------------------------- which targets exist
    counts = with_target.groupby("target_days").size().rename("requests").reset_index()
    listed = counts[counts["requests"] >= rule.SMALL].copy()
    listed["target_days"] = listed["target_days"].astype(int).astype(str)
    durations = pd.concat([listed, pd.DataFrame([{"target_days": "any other", "requests": int(counts.loc[counts["requests"] < rule.SMALL, "requests"].sum())}])], ignore_index=True)
    durations["_all"] = len(with_target)
    durations["share_of_requests"] = durations["requests"] / len(with_target)
    rare = set(counts.loc[counts["requests"] < rule.SMALL, "target_days"])
    durations["_group"] = [groups.add("durations", days, with_target.index[with_target["target_days"].isin(rare) if days == "any other" else with_target["target_days"] == float(days)])
                           for days in durations["target_days"]]
    durations = durations.sort_values("requests", ascending=False)
    show(publish(durations, FOLDER, "durations", groups, "requests"), view_of="target_dates/durations.csv", title="WHICH TARGETS EXIST, IN WHOLE DAYS AFTER THE OPENING")

    # ---------------------------------------------------------------- service by service
    recent_from = FINAL_HOLDOUT_START - pd.Timedelta(days=RECENT_DAYS)
    rows, current = [], {}
    for name, everything in requests.groupby("service"):
        part = everything[everything["target"].notna()]
        recent = part[part["opened"] >= recent_from]
        if len(recent) >= rule.SMALL and name not in working_day_services and float((recent["target_days"] == most_common(recent["target_days"])).mean()) >= 0.9:
            current[name] = most_common(recent["target_days"])
        if len(everything) < MIN_SERVICE or name == "unknown":
            continue
        usual = most_common(part["target_days"])
        seen = part["target_days"].value_counts()
        due = part[part["due"]]
        twice = share_of(closed_within(part, 2.0 * part["target_after_days"]))
        still_open = due[~(due["ended"] & (due["time_days"] <= due["target_after_days"]))]
        row = {"service": name, "requests": len(everything), "_group": groups.add("by_service", name, everything.index), "_with": len(part), "usual_target_days": usual, "_at_usual": int((part["target_days"] == usual).sum()),
               "share_at_the_usual_target": float((part["target_days"] == usual).mean()), "targets_with_11_or_more_requests": int((seen >= rule.SMALL).sum()),
               "_recent": len(recent), "current_target_days": most_common(recent["target_days"]), **target_record(everything),
               "_n_twice": twice["n"], "_k_twice": twice["k"], "closed_within_twice_the_target": twice["share"],
               "_open": len(still_open), "still_open_at_the_target": len(still_open) / len(due) if len(due) else np.nan}
        for more in MORE_DAYS:
            later = share_of(closed_within(still_open, still_open["target_after_days"] + more))
            row.update({f"_n_{more}_more": later["n"], f"_k_{more}_more": later["k"], f"of_those_closed_within_{more}_more_days": later["share"]})
        rows.append(row)
    by_service = pd.DataFrame(rows).sort_values("requests", ascending=False).reset_index(drop=True)
    by_service_written = publish(by_service, FOLDER, "by_service", groups, "requests")
    first = ["service", "requests", "usual_target_days", "share_at_the_usual_target", "targets_with_11_or_more_requests", "current_target_days", "share_due", "met", "closed_within_twice_the_target"]
    show(by_service_written[first], view_of="target_dates/by_service.csv", title=f"SERVICE BY SERVICE ({len(by_service)} services with {MIN_SERVICE} or more requests)")
    show(by_service_written[["service", "usual_target_days", "still_open_at_the_target"] + [f"of_those_closed_within_{more}_more_days" for more in MORE_DAYS]],
         view_of="target_dates/by_service.csv", title="AFTER A MISSED TARGET: of the requests still open at their target, the share closed within so many more days")

    # ---------------------------------------------------------------- by department
    rows = []
    listed_services = set(by_service["service"])
    for name, everything in requests.groupby("department"):
        part = everything[everything["target"].notna()]
        if len(everything) < MIN_SERVICE or name == "unknown":
            continue
        days = part["target_days"]
        row = {"department": name, "requests": len(everything), "_group": groups.add("by_department", name, everything.index), "services": int((everything.groupby("service").size() >= rule.SMALL).sum()), "_with": len(part),
               "_k1": int((days <= 1).sum()), "_k23": int(days.between(2, 3).sum()), "_klong": int((days > 3).sum()), "target_1_day": float((days <= 1).mean()),
               "target_2_or_3_days": float(days.between(2, 3).mean()), "target_longer": float((days > 3).mean()), **target_record(everything)}
        row = protect_a_split(row, {"_k1": "target_1_day", "_k23": "target_2_or_3_days", "_klong": "target_longer"})
        # by_service.csv gives the requests of each listed service. Where a department is those services and a few requests more,
        # its total would give the few away, so it is held back here.
        unlisted = int((~everything["service"].isin(listed_services)).sum())
        if 1 <= unlisted < rule.SMALL:
            row["requests"] = rule.WITHHELD
        rows.append(row)
    by_department = pd.DataFrame(rows)
    rest = requests.index[~requests["department"].isin(set(by_department["department"]))]
    by_department = pd.concat([by_department.sort_values("_with", ascending=False),
                               pd.DataFrame([{"department": OTHER_DEPARTMENT, "requests": len(rest), "_group": groups.add("by_department", OTHER_DEPARTMENT, rest)}])], ignore_index=True)
    show(publish(by_department, FOLDER, "by_department", groups, "requests"), view_of="target_dates/by_department.csv", title="BY DEPARTMENT")

    # ---------------------------------------------------------------- by month, and the largest services month by month
    by_month = pd.DataFrame([{"month": month, "requests": len(part), "_group": groups.add("by_month", month, part.index), **only_met(part)} for month, part in requests.groupby("month")])
    show(publish(by_month, FOLDER, "by_month", groups, "requests"), view_of="target_dates/by_month.csv", title="BY MONTH OF OPENING: how often the target was met")
    top = list(by_service["service"].head(TOP_BY_MONTH))
    by_service_month = pd.DataFrame([{"service": name, "month": month, "requests": len(part), "_group": groups.add(f"by_service_month, {name}", month, part.index), **only_met(part)}
                                     for name in top for month, part in requests[requests["service"] == name].groupby("month")])
    written = publish(by_service_month, FOLDER, "by_service_month", groups, "requests")
    wide = written.assign(met=number(written["met"])).pivot_table(index="service", columns="month", values="met", aggfunc="first", sort=False)
    wide = wide[sorted(wide.columns)]
    show(wide.reset_index(), view_of="target_dates/by_service_month.csv", title=f"THE {TOP_BY_MONTH} LARGEST SERVICES MONTH BY MONTH: share that met the target",
         float_format=lambda v: f"{v:.2f}", na_rep="")

    # ---------------------------------------------------------------- services whose target changed
    rows, eras = [], []
    for name, everything in requests.groupby("service"):
        part = everything[everything["target"].notna()]
        seen = part["target_days"].value_counts()
        used = sorted(seen[seen >= MIN_ERA].index)
        if len(used) < 2 or name == "unknown" or name in working_day_services:
            continue
        for days in used:
            era = part[part["target_days"] == days]
            months = era.groupby("month").size()
            months = months[months >= rule.SMALL].index
            seven, thirty = share_of(closed_within(era, 7.0)), share_of(closed_within(era, 30.0))
            rows.append({"service": name, "target": f"{int(days)} days" if days != 1 else "1 day", "first_month": min(months), "last_month": max(months), "requests": len(era), "_group": groups.add(f"target_changes, {name}", f"{int(days)} days", era.index),
                         **target_record(era), "_n7": seven["n"], "_k7": seven["k"], "closed_7d": seven["share"], "_n30": thirty["n"], "_k30": thirty["k"], "closed_30d": thirty["share"]})
            eras.append((name, int(days), era))
        rest = everything.index[~everything["target_days"].isin(used)]
        rows.append({"service": name, "target": OTHER_TARGET, "requests": len(rest), "_group": groups.add(f"target_changes, {name}", OTHER_TARGET, rest)})
    target_changes = pd.DataFrame(rows)
    show(publish(target_changes, FOLDER, "target_changes", groups, "requests"), view_of="target_dates/target_changes.csv",
         title=f"SERVICES WHOSE TARGET CHANGED (each target carried by {MIN_ERA} or more requests)")

    edges = [float(e) for e in BIN_EDGES_DAYS if e <= 30.0]
    stretches = []
    for name, days, era in eras:
        if len(era) < MIN_STRETCH:
            continue
        table = chance_by_stretch(era, edges)
        table.insert(0, "service", name); table.insert(1, "target_days", days)
        table.insert(2, "stretch", [stretch_label(a, b) for a, b in zip(table["from_days"], table["to_days"])])
        stretches.append(table)
    if stretches:
        per_day = lambda t: t.assign(closed_per_day=(number(t["closed_in_it"]) / (t["to_days"] - t["from_days"])).round(3))
        written = write(pd.concat(stretches, ignore_index=True), FOLDER, "closing_by_stretch", derive=per_day)
        wide = written.assign(closed_per_day=number(written["closed_per_day"])).pivot_table(
            index=["to_days", "stretch"], columns=["service", "target_days"], values="closed_per_day", aggfunc="first", sort=True)
        wide.columns = [f"{service}, target {days} days" for service, days in wide.columns]
        show(wide.reset_index().drop(columns="to_days"), view_of="target_dates/closing_by_stretch.csv",
             title="UNDER THE OLD TARGET AND THE NEW: chance per day of closing in each stretch, for a request still open at its start", float_format=lambda v: f"{v:.3f}")

    # ---------------------------------------------------------------- do closures bunch before a deadline?
    regular = with_target[with_target["whole_days"]]
    rows, numbers = [], []
    for mark in (1.0, 3.0):
        for days in (1, 3):
            note = lambda index, closed: numbers.append(groups.add(f"around_the_deadline, {int(mark * 24)} hours", f"target {days} days", index, {f"closed before {int(mark * 24)} hours": closed}))
            rows.append({"mark_hours": int(mark * 24), "requests_with_a_target_of_days": days, **around_a_mark(regular[regular["target_days"] == days], mark, note)})
    around = pd.DataFrame(rows).assign(_group=numbers)
    ratio = lambda t: t.assign(before_over_after=(number(t["closed_in_the_tenth_before"]) / number(t["closed_in_the_tenth_after"])).round(2))
    show(publish(around, FOLDER, "around_the_deadline", groups, "open_before", {f"closed before {hours} hours": "closed_in_the_tenth_before" for hours in (24, 72)}, derive=ratio), view_of="target_dates/around_the_deadline.csv",
         title="AROUND A DEADLINE: closures in the tenth of the time before the mark and in the tenth after, among requests still open")

    # ---------------------------------------------------------------- two daily copies: is the target there from the first day, and does it move?
    copies = sorted((data_root() / "prospective" / "snapshots").glob("new_system_*.csv.gz"))
    copy_facts = {"daily_copies_found": len(copies)}
    if len(copies) >= 2:
        earlier, later = (pd.read_csv(path, usecols=list(DAILY_COPY_COLUMNS), dtype="string") for path in (copies[0], copies[-1]))
        empty = lambda text: text.isna() | (text.str.strip() == "")
        new = later[~later["case_id"].isin(set(earlier["case_id"]))].copy()
        has = ~empty(new["target_close_date"])
        days = (pd.to_datetime(new["target_close_date"], utc=True, errors="coerce") - pd.to_datetime(new["open_date"], utc=True, errors="coerce")) / pd.Timedelta(days=1)
        off = (days - days.round()) / SECOND
        whole = has & (off > -0.5) & (off <= 60.5)
        comparable = has & new["service_name"].isin(list(current)).fillna(False).astype(bool)
        as_expected = comparable & (days.round() == new["service_name"].map(current).astype("float64"))
        first_seen = pd.DataFrame([{"what": "requests that are in the later copy and not in the earlier one", "requests": len(new), "_with": int(has.sum()),
                                    "with_a_target": float(has.mean()), "_whole": int(whole.sum()), "target_a_whole_number_of_days_after_the_opening": float(whole.mean()),
                                    "_comparable": int(comparable.sum()), "_as_expected": int(as_expected.sum()),
                                    "target_is_the_current_one_of_its_service": float(as_expected.sum() / max(int(comparable.sum()), 1))}])
        show(write(first_seen, FOLDER, "first_seen"), view_of="target_dates/first_seen.csv", title="WHEN A REQUEST FIRST APPEARS IN THE CITY'S FILE")
        both = earlier.merge(later, on="case_id", suffixes=("_earlier", "_later"))
        moved = ~empty(both["target_close_date_earlier"]) & ~empty(both["target_close_date_later"]) & (both["target_close_date_earlier"] != both["target_close_date_later"])
        service_moved = both["service_name_earlier"].fillna("") != both["service_name_later"].fillna("")
        filled = empty(both["target_close_date_earlier"]) & ~empty(both["target_close_date_later"])
        changed = pd.DataFrame([{"requests_in_both_copies": len(both), "target_differs": int(moved.sum()), "target_and_service_name_both_differ": int((moved & service_moved).sum()),
                                 "service_name_differs": int(service_moved.sum()), "target_empty_in_the_earlier_copy_and_filled_in_the_later": int(filled.sum())}])
        show(write(changed, FOLDER, "changed_between_copies"), view_of="target_dates/changed_between_copies.csv", title="ONE DAY APART: THE SAME REQUESTS IN TWO COPIES OF THE CITY'S FILE")
        copy_facts.update(earlier_copy=copies[0].name.split("_")[2][:8], later_copy=copies[-1].name.split("_")[2][:8])
        del earlier, later, both, new
    else:
        say("fewer than two daily copies were found: first_seen.csv and changed_between_copies.csv are not written")

    # ---------------------------------------------------------------- the legacy system, year by year
    target, closed_at = legacy["target_at"], legacy["closed_at"]
    frame = pd.DataFrame({"year": legacy["opened_at"].dt.year.to_numpy(), "has": target.notna().to_numpy(), "working": (target.dt.dayofweek < 5).to_numpy(),
                          "due": (target.notna() & (target < FINAL_HOLDOUT_START)).to_numpy(),
                          "met": (legacy["closure_class"].astype(str).isin(EVENT_CLASSES) & closed_at.notna() & (closed_at <= target)).to_numpy()})
    frame["met"] &= frame["due"]
    rows = [{"year": int(year), "requests": len(part), "_with": int(part["has"].sum()), "with_a_target": float(part["has"].mean()), "_working": int((part["has"] & part["working"]).sum()),
             "target_on_a_working_day": float((part["has"] & part["working"]).sum() / max(int(part["has"].sum()), 1)), "_due": int(part["due"].sum()), "_met": int(part["met"].sum()),
             "met": float(part["met"].sum() / max(int(part["due"].sum()), 1))} for year, part in frame.groupby("year")]
    legacy_by_year = pd.DataFrame(rows)
    show(write(legacy_by_year, FOLDER, "legacy_by_year"), view_of="target_dates/legacy_by_year.csv", title="THE LEGACY SYSTEM, YEAR BY YEAR")

    # ---------------------------------------------------------------- legacy files: two versions nine months apart
    store = SnapshotStore(data_root() / "snapshots")
    rows = []
    try:
        earlier_manifest, later_manifest = store.load_manifest(EARLIER_IMPORT), store.load_manifest(DEVELOPMENT_SNAPSHOT)
        keys = sorted({entry["source_key"] for entry in earlier_manifest["resources"]} & {entry["source_key"] for entry in later_manifest["resources"]})
    except Exception:
        keys = []
    for key in keys:
        read = lambda manifest: pd.read_csv(store.resource_path(manifest, key), usecols=["case_enquiry_id", "sla_target_dt"], dtype="string")
        both = read(earlier_manifest).merge(read(later_manifest), on="case_enquiry_id", suffixes=("_earlier", "_later"))
        # The March files were written on the Boston clock and the December files in UTC. Both are brought to the Boston clock before they are compared.
        before, after = pd.to_datetime(both["sla_target_dt_earlier"].str.slice(0, 19), errors="coerce"), boston_from_utc(both["sla_target_dt_later"])
        have = before.notna() & after.notna()
        same = have & ((after - before).abs() < pd.Timedelta(seconds=1))
        one_only = before.notna() != after.notna()
        rows.append({"legacy_file": key.replace("legacy_", ""), "cases_in_both_versions": len(both), "_have_k": int(have.sum()), "with_a_target_in_both": float(have.mean()),
                     "_have": int(have.sum()), "_same": int(same.sum()), "target_is_the_same_moment": float(same.sum() / max(int(have.sum()), 1)),
                     "target_differs": int((have & ~same).sum()), "target_in_one_version_only": int(one_only.sum())})
    legacy_versions = pd.DataFrame(rows)
    if len(legacy_versions):
        show(write(legacy_versions, FOLDER, "legacy_versions"), view_of="target_dates/legacy_versions.csv", title="LEGACY YEARLY FILES: THE COPY OF MARCH 2026 AGAINST THE COPY OF DECEMBER 2026")
    else:
        say("the earlier import of the legacy files was not found: legacy_versions.csv is not written")

    left_over = groups.problems()
    if left_over:
        raise SmallGroupFound(f"{len(left_over)} small group(s) can be worked out by combining tables, the first: {left_over[0]}")

    due_all = with_target[with_target["due"]]
    at_usual = with_target["target_days"] == with_target.groupby("service")["target_days"].transform(most_common)
    record_run("target_dates", snapshot, {"min_service": MIN_SERVICE, "min_era": MIN_ERA, "min_rule": MIN_RULE, "min_stretch": MIN_STRETCH, "recent_days": RECENT_DAYS,
                                          "earlier_legacy_import": EARLIER_IMPORT, **copy_facts},
               {"requests": int(len(requests)), "with_a_target": len(with_target) / len(requests), "requests_due": int(len(due_all)), "met": float(due_all["met"].mean()),
                "services_listed": int(len(by_service)), "services_on_a_working_day_rule": working_day_services, "services_whose_target_changed": sorted({name for name, _, _ in eras}),
                "share_of_requests_at_their_service_usual_target": float(at_usual.mean())},
               clock.time() - started)
    say(f"\ntables in {FOLDER.relative_to(ROOT).as_posix()}; {clock.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
