"""Does the City's file change a case after it has published it?

A forecast made "after filing" may use what the City file shows about a
case on that day. The file shows only today's value of every field, so
whether a value seen on one day is still there the next can only be
learned by keeping each day's copy and comparing.

The copies are kept by the daily collector (``daily_collection/collect.py``,
and the same code in the private study repository): one reduced copy per
publication, 22 columns, in a private folder that Git does not track.
This script reads that folder. It downloads nothing.

    python benchmarks/request_signals/city_file_changes.py by-day     # every copy against the one before it
    python benchmarks/request_signals/city_file_changes.py compare    # the first copy against the latest, field by field

by-day     what the collector recorded when it stored each copy: cases added, gone, closed, reopened, and how many
           had each compared field changed. One row per copy.
compare    the first and the latest copy read through the product's own adapter and compared case by case, by the
           age of the case on the earlier day. The three lists of kinds (which service became which, which team
           handed to which, which services arrived late) name a kind only if at least 11 cases are behind it. A
           list of kinds that each rest on a handful of cases would say little and point at those cases, so only
           the number of such kinds is kept, in summary.json.

Counts and shares only are written, under the small-group rule, to
reports/request_signals/city_file_changes/.

The cases involved were opened in or after the reserved period as well as
before it. Nothing here scores a forecast: the comparison is about
fields, and the only outcome it counts is how many cases changed status
between two days.

An earlier version of this script downloaded the City's whole file, with
every column, into this study's working folder. It no longer does: the
collector keeps the approved columns only, and that download is gone.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.request_signals import common
from benchmarks.request_signals.prospective import data

STORE = common.data_root() / "prospective"
REPORT = common.REPORTS / "city_file_changes"
FIELDS = {"service": "service_raw", "team": "team_raw", "department": "department_raw", "channel": "channel_raw", "neighborhood": "neighborhood_raw",
          "opening time": "opened_at", "topic": "service_group_raw"}


def by_day(copies: data.Copies) -> pd.DataFrame:
    """One row per stored copy that was compared with the copy before it, from what the collector recorded at the time."""
    published = {entry["copy"]["file"]: entry["published_boston_date"] for entry in copies.manifest}
    rows = []
    for entry in copies.manifest:
        found = entry.get("compared_with_previous")
        if not found:
            continue
        rows.append({"copy_published": entry["published_boston_date"], "compared_with": published.get(found.get("previous_copy"), str(found.get("previous_copy"))),
                     "cases_in_both": int(found["cases_in_both"]), "cases_added": int(found["cases_added"]),
                     "added_but_opened_before_the_earlier_copy_ended": int(found["added_but_opened_before_the_earlier_copy_ended"]),
                     "cases_gone": int(found["cases_gone"]), "open_then_closed": int(found["open_then_closed"]), "closed_then_open": int(found["closed_then_open"]),
                     **{f"changed_{name}": int(count) for name, count in found["cases_with_a_changed_field"].items()}})
    return pd.DataFrame(rows)


def changes(earlier: pd.DataFrame, later: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Compare two normalised copies of the file. Returns aggregate tables only."""
    end = earlier["file_last_event_at"].iloc[0]
    a = earlier.set_index("case_id"); b = later.set_index("case_id")
    both = a.index.intersection(b.index)
    a2, b2 = a.loc[both], b.loc[both]
    age_days = (end - a2["opened_at"]).dt.total_seconds() / 86400.0
    band = pd.cut(age_days, [-np.inf, 1, 3, 7, 30, np.inf], labels=["under 1 day", "1 to 3 days", "3 to 7 days", "7 to 30 days", "over 30 days"])
    was_open = ~a2["is_closed"].astype(bool)
    rows = []
    for label, column in FIELDS.items():
        before = a2[column].astype("object"); after = b2[column].astype("object")
        differs = ~((before == after) | (before.isna() & after.isna()))
        filled = before.isna() & after.notna()
        for group_name, mask in [("all cases", np.ones(len(both), dtype=bool)), ("open on the earlier day", was_open.to_numpy())] + \
                                [(f"open, {name}", (was_open & (band == name)).to_numpy()) for name in band.cat.categories]:
            rows.append({"field": label, "cases": group_name, "n": int(mask.sum()), "changed": int(differs.to_numpy()[mask].sum()),
                         "share_changed": float(differs.to_numpy()[mask].mean()) if mask.sum() else np.nan,
                         "of_which_was_empty_before": int(filled.to_numpy()[mask].sum())})
    fields = pd.DataFrame(rows)
    fields["share_changed"] = fields["share_changed"].round(5)

    closed_later = was_open & b2["is_closed"].astype(bool)
    reopened = a2["is_closed"].astype(bool) & ~b2["is_closed"].astype(bool)
    presence = pd.DataFrame([
        {"what": "cases in the earlier copy", "cases": int(len(a))},
        {"what": "cases in the later copy", "cases": int(len(b))},
        {"what": "in both", "cases": int(len(both))},
        {"what": "in the earlier copy and gone from the later", "cases": int(len(a.index.difference(b.index)))},
        {"what": "new in the later copy, opened after the earlier copy ends", "cases": int((b.loc[b.index.difference(a.index), "opened_at"] > end).sum())},
        {"what": "new in the later copy, opened before the earlier copy ends", "cases": int((b.loc[b.index.difference(a.index), "opened_at"] <= end).sum())},
        {"what": "open on the earlier day, closed on the later", "cases": int(closed_later.sum())},
        {"what": "closed on the earlier day, open on the later", "cases": int(reopened.sum())},
    ])
    moved = pd.DataFrame({"from": a2["service_raw"].astype("object"), "to": b2["service_raw"].astype("object")})
    moved = moved[(moved["from"] != moved["to"]) & ~(moved["from"].isna() & moved["to"].isna())]
    service_moves = moved.fillna("(none)").groupby(["from", "to"]).size().reset_index(name="cases").sort_values("cases", ascending=False)
    team = pd.DataFrame({"service": a2["service_raw"].astype("object"), "from": a2["team_raw"].astype("object"), "to": b2["team_raw"].astype("object"), "open": was_open})
    team = team[team["open"] & ((team["from"] != team["to"]) & ~(team["from"].isna() & team["to"].isna()))]
    team_moves = team.fillna("(none)").groupby(["service", "from", "to"]).size().reset_index(name="cases").sort_values("cases", ascending=False)
    # the late arrivals: cases the earlier copy should have held and did not
    late = b.loc[b.index.difference(a.index)]
    late = late[late["opened_at"] <= end]
    late_by_service = late["service_raw"].astype("object").fillna("(none)").value_counts().reset_index()
    late_by_service.columns = ["service", "cases"]
    late_age = ((end - late["opened_at"]).dt.total_seconds() / 86400.0)
    late_summary = pd.DataFrame([{"late_arrivals": int(len(late)), "opened_within_a_day_of_the_earlier_end": int((late_age <= 1).sum()),
                                  "opened_1_to_7_days_before": int(((late_age > 1) & (late_age <= 7)).sum()),
                                  "opened_more_than_7_days_before": int((late_age > 7).sum()),
                                  "by_app": int((late["channel_raw"].astype(str) == "BOS311").sum()), "by_phone": int((late["channel_raw"].astype(str) == "Call").sum())}])
    return {"fields": fields, "presence": presence, "service_moves": service_moves, "team_moves": team_moves, "late_by_service": late_by_service,
            "late_summary": late_summary}


def write_by_day(store: Path = STORE, log=print) -> pd.DataFrame:
    started = time.time()
    copies = data.open_store(store)
    table = by_day(copies)
    if not len(table):
        raise SystemExit("the folder holds no copy that was compared with one before it yet")
    table = common.write(table, REPORT, "by_day")
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    common.show(table, view_of=common.report_name(REPORT, "by_day"), log=log)
    common.record_run("city_file_changes", {"copies_in_the_folder": str(len(copies.manifest))}, {"command": "by-day"},
                      {"copies_compared_with_the_one_before": str(len(table)), "first_copy_published": str(copies.manifest[0]["published_boston_date"]),
                       "latest_copy_published": str(copies.manifest[-1]["published_boston_date"])}, time.time() - started)
    return table


def compare(store: Path = STORE, log=print) -> None:
    started = time.time()
    copies = data.open_store(store)
    if len(copies.manifest) < 2:
        raise SystemExit("two copies are needed: the collector has stored fewer")
    first, latest = copies.manifest[0], copies.manifest[-1]
    with tempfile.TemporaryDirectory(dir=str(common.OUTPUTS)) as scratch:            # the adapter needs the City's layout on disk for a moment. It is deleted again
        earlier, _ = data.new_system_cases(copies, first, Path(scratch) / "earlier")
        later, _ = data.new_system_cases(copies, latest, Path(scratch) / "later")
    tables = changes(earlier, later)
    kinds_held_back = {}
    for key in ("service_moves", "team_moves", "late_by_service"):                   # a kind is named only with 11 or more cases behind it
        named = tables[key]["cases"] >= common.SMALL_GROUP
        kinds_held_back[key] = int((~named).sum())
        tables[key] = tables[key][named].reset_index(drop=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    written = {name: common.write(tables[key], REPORT, name) for key, name in (("fields", "fields_changed"), ("presence", "presence"), ("service_moves", "service_changes"),
                                                                             ("team_moves", "team_changes_of_open_cases"), ("late_by_service", "late_arrivals_by_service"),
                                                                             ("late_summary", "late_arrivals"))}
    summary = common.write_json({"earlier_copy_published": str(first["published_boston_date"]), "earlier_copy_ends": str(earlier["file_last_event_at"].iloc[0])[:16],
                                 "later_copy_published": str(latest["published_boston_date"]), "later_copy_ends": str(later["file_last_event_at"].iloc[0])[:16],
                                 "later_copy_sha256": str(latest["copy"]["sha256"]),
                                 "kinds_of_service_change_not_named_for_fewer_than_11_cases": str(kinds_held_back["service_moves"]),
                                 "kinds_of_team_change_not_named_for_fewer_than_11_cases": str(kinds_held_back["team_moves"]),
                                 "services_with_late_arrivals_not_named_for_fewer_than_11_cases": str(kinds_held_back["late_by_service"])}, REPORT, "summary")
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
    log(json.dumps(summary, indent=1))                                                # safe: two dates, two times to the minute of a whole file, and a file's hash
    key = lambda name: common.report_name(REPORT, name)
    common.show(written["presence"], view_of=key("presence"), log=log)
    shown = written["fields_changed"]
    common.show(shown[shown["cases"].isin(["all cases", "open on the earlier day", "open, under 1 day", "open, 1 to 3 days"])], view_of=key("fields_changed"), log=log)
    common.show(written["late_arrivals"], view_of=key("late_arrivals"), log=log)
    for name in ("late_arrivals_by_service", "service_changes", "team_changes_of_open_cases"):
        if len(written[name]):
            common.show(written[name].head(15), view_of=key(name), log=log)
    common.record_run("city_file_changes", {"copies_in_the_folder": str(len(copies.manifest))}, {"command": "compare"},
                      {"earlier_copy_published": str(first["published_boston_date"]), "later_copy_published": str(latest["published_boston_date"])}, time.time() - started)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["by-day", "compare"])
    parser.add_argument("--store", type=Path, default=STORE, help="the private folder of daily copies")
    args = parser.parse_args(argv)
    write_by_day(args.store) if args.command == "by-day" else compare(args.store)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
