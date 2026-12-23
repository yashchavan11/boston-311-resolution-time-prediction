"""Does the City's file change a case after it has published it?

A forecast made "after filing" may use what the City file shows about a
case on that day. The file shows only today's value of every field, so
whether a value seen on one day is still there the next can only be
learned by keeping each day's copy and comparing. This script keeps a
copy of the new-system file per day, in this study's own folder, and
compares two days case by case.

    python benchmarks/request_signals/city_file_changes.py fetch      # today's copy of the new-system file
    python benchmarks/request_signals/city_file_changes.py compare    # the earliest copy against the latest

The first copy is the snapshot the product was developed on
(22 December 2026), read where it lies. Later copies go to
``outputs/request_signals/city_files/`` (ignored by Git) with their hash
and row count. The product's own snapshot store is not touched.

What is compared, for cases present in both copies:
the service, the handling team and department, the reporting channel,
the neighborhood, the opening time, and whether the case is closed.
Counts and shares only are written, by the age of the case on the
earlier day, to reports/request_signals/city_file_changes/.

The cases involved were opened in or after the reserved period as well as
before it. Nothing here scores a forecast: the comparison is about
fields, and the only outcome it counts is how many cases changed status
between the two days.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from b311.adapters import adapt_new_system
from b311.catalog import NEW_SYSTEM, fetch_catalog, parse_catalog
from b311.config import DEVELOPMENT_SNAPSHOT
from b311.snapshot import SnapshotStore, download_resource, inspect_csv, validate_resource
from benchmarks.request_signals import common

FOLDER = common.OUTPUTS / "city_files"
REPORT = common.REPORTS / "city_file_changes"
FIELDS = {"service": "service_raw", "team": "team_raw", "department": "department_raw", "channel": "channel_raw", "neighborhood": "neighborhood_raw",
          "opening time": "opened_at", "topic": "service_group_raw"}


def fetch(log=print) -> Dict[str, object]:
    """Download today's new-system file, check it as the product's snapshot tool does, and record its hash."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    catalog = parse_catalog(fetch_catalog(session))
    resource = next(r for r in catalog["resources"] if r.family == NEW_SYSTEM)
    stamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
    path = FOLDER / f"new_system_{stamp}.csv"
    got = download_resource(resource, path, session)
    info = inspect_csv(path)
    warnings = validate_resource(resource, info, None, allow_shrink=False)
    record = {"retrieved_at_utc": stamp, "file": path.name, "sha256": got.sha256, "size_bytes": got.size_bytes, "rows": info["row_count"],
              "catalog_last_modified": resource.catalog_last_modified, "license": catalog["license_title"], "warnings": warnings}
    same = [r for r in manifest() if r["sha256"] == got.sha256]
    if same:
        path.unlink()
        log(f"the City's file has not changed since {same[0]['retrieved_at_utc']} (same hash); nothing kept")
        return same[0]
    with open(FOLDER / "manifest.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    log(json.dumps(record))
    return record


def manifest() -> List[Dict[str, object]]:
    path = FOLDER / "manifest.jsonl"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as handle:
        return [json.loads(t) for t in handle]


def development_file() -> Path:
    store = SnapshotStore(common.data_root() / "snapshots")
    return store.resource_path(store.load_manifest(DEVELOPMENT_SNAPSHOT), "new_system")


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


def publishable(tables: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """The comparison's tables with every count from 1 to 10 written as "under 11", once, for the files and for the terminal alike.

    A field that changed for a handful of cases is exactly what this comparison looks for, so the masked count is the
    finding: "under 11 of 9,000" says the field is stable. The share is blanked with it, because a share of a known
    total is the count again.
    """
    out = dict(tables)
    out["fields"] = common.mask_small_counts(tables["fields"], {"n": ["share_changed"], "changed": ["share_changed"], "of_which_was_empty_before": []})
    out["presence"] = common.mask_small_counts(tables["presence"], {"cases": []})
    for name in ("service_moves", "team_moves", "late_by_service"):
        out[name] = common.mask_small_counts(tables[name], {"cases": []})
    late = tables["late_summary"]
    out["late_summary"] = common.mask_small_counts(late, {column: [] for column in late.columns})
    return out


def compare(log=print) -> None:
    copies = manifest()
    if not copies:
        raise SystemExit("no later copy yet: run `city_file_changes.py fetch` first")
    earlier, _ = adapt_new_system(development_file())
    later, _ = adapt_new_system(FOLDER / copies[-1]["file"])
    tables = publishable(changes(earlier, later))
    REPORT.mkdir(parents=True, exist_ok=True)
    common.write(tables["fields"], REPORT, "fields_changed")
    common.write(tables["presence"], REPORT, "presence")
    common.write(tables["service_moves"], REPORT, "service_changes")
    common.write(tables["team_moves"], REPORT, "team_changes_of_open_cases")
    common.write(tables["late_by_service"], REPORT, "late_arrivals_by_service")
    common.write(tables["late_summary"], REPORT, "late_arrivals", counts=list(tables["late_summary"].columns))
    summary = {"earlier_copy": f"development snapshot {DEVELOPMENT_SNAPSHOT}", "earlier_copy_ends": str(earlier["file_last_event_at"].iloc[0])[:16],
               "later_copy_retrieved_utc": copies[-1]["retrieved_at_utc"], "later_copy_ends": str(later["file_last_event_at"].iloc[0])[:16],
               "later_copy_sha256": copies[-1]["sha256"]}
    (REPORT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
    log(json.dumps(summary, indent=1))
    common.show(tables["presence"], log=log)
    common.show(tables["fields"][tables["fields"]["cases"].isin(["all cases", "open on the earlier day", "open, under 1 day", "open, 1 to 3 days"])], log=log)
    common.show(tables["late_summary"], log=log)
    common.show(tables["late_by_service"].head(12), log=log)
    common.show(tables["service_moves"].head(12), log=log)
    common.show(tables["team_moves"].head(15), log=log)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["fetch", "compare"])
    args = parser.parse_args(argv)
    fetch() if args.command == "fetch" else compare()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
