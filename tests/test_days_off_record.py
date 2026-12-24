"""Verify the recorded study without re-running it or opening any source cases."""
import csv
import json

from benchmarks.new_modeling.days_off import FOLDER, NEIGHBOURS, YEARS


def _table(name):
    with (FOLDER / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def test_completed_holiday_study_agrees_with_frozen_code_and_rule():
    entries = [json.loads(s) for s in (FOLDER.parent / "ledger.jsonl").read_text("utf8").splitlines() if s.strip()]
    entry, = [e for e in entries if e["experiment"] == "days_off"]
    assert entry["code"] == {"commit": "6c981a8de81fe19f3a78b5ffb4d492d61f134b66", "uncommitted_changes": False}
    assert not entry["code_files_not_in_the_commit"]
    assert entry["data"]["snapshot_id"] == "20261222T165551Z"
    assert entry["data"]["development_end"] == "2026-11-23 00:00:00"
    assert entry["settings"] == {"years": [YEARS[0], YEARS[-1]], "neighbours_days": list(NEIGHBOURS)}
    days, weeks = _table("days"), _table("holiday_weeks")
    gaps = {r["day"]: float(r["difference_in_24h_points"]) for r in days}
    reference = gaps["federal holidays (the yardstick)"]
    assert len(gaps) == len(days) == 10 and reference < 0
    selected = []
    for row in days:
        if row["day"].startswith("federal"):
            assert row["belongs_in_the_calendar"] == "is in it"
            continue
        take = gaps[row["day"]] <= reference / 2 and float(row["high_24h"]) < 0
        assert row["belongs_in_the_calendar"] == ("yes" if take else "no")
        if take:
            selected.append(row["day"])
    assert entry["results"] == {"belongs_in_the_calendar": sorted(selected), "difference_in_24h_points": gaps}
    assert len(weeks) == 8
    assert {(r["requests_for"], r["weekday"]) for r in weeks} == {
        (service, day) for service in ("everything else", "missed collections")
        for day in ("Tuesday", "Wednesday", "Thursday", "Friday")
    }


def test_unrounded_disjoint_groups_are_required_for_release():
    from benchmarks.new_modeling.days_off_check import safe_partition
    assert safe_partition([0, 11, 21, 99])
    for small in range(1, 11):
        assert not safe_partition([120, small, 216])
        assert not safe_partition([small, 666, 0])
        assert not safe_partition([99, 20, small])


def test_rounding_cannot_conceal_a_small_numerator_or_complement_within_one_horizon():
    # Both levels and their difference were rounded to a tenth of a
    # percentage point. Allow the full rounding uncertainty on each side.
    for row in _table("days") + _table("holiday_weeks"):
        n = int(row["requests"])
        assert n >= 1000
        for h in ((8, 24) if "day" in row else (24,)):
            base = float(row[f"usually_closed_in_{h}h_pct"])
            delta = float(row[f"difference_in_{h}h_points" if "day" in row else "difference_points"])
            for pct in (base, base + delta):
                assert n * (min(pct, 100 - pct) - .1) / 100 >= 11
        # The 8-to-24-hour difference can fall inside the rounding margin.
        # days_off_check.verify tests its exact numerator before release.
