"""The new modeling research: nothing leaves it unclassified or small, and the target-date study counts what it says.

Every request in these tests is invented. The published tables are read as they lie in reports/new_modeling.
"""
import ast
import json
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from b311.target import CLOSED, COMPETING, STILL_OPEN
from benchmarks.new_modeling import common, fields, target_dates
from benchmarks.request_signals import report_fields as rule
from benchmarks.request_signals.report_fields import COUNT, KEY, Table, count, share

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "benchmarks" / "new_modeling"
STUDIES = sorted(path for path in PACKAGE.glob("*.py") if path.name not in ("__init__.py", "common.py", "fields.py"))
PUBLISHED = sorted(common.REPORTS.rglob("*.csv"))
key_of = lambda path: path.relative_to(common.REPORTS).as_posix()


# ---- what is published ----------------------------------------------------------------------------------------------------------

def test_there_are_published_tables_to_check():
    assert PUBLISHED, "reports/new_modeling holds no table: run the studies before the tests"


@pytest.mark.parametrize("path", PUBLISHED, ids=key_of)
def test_a_published_table_is_classified_and_holds_nothing_the_rule_forbids(path):
    frame = pd.read_csv(path)
    assert key_of(path) in fields.REGISTRY, f"{key_of(path)} has no classification in fields.py"
    left = rule.check(key_of(path), frame, fields.REGISTRY)
    assert not left, [(b.column, b.rule, b.cells) for b in left]
    assert not [c for c in frame.columns if str(c).startswith("_")], "a helper column reached the file"


@pytest.mark.parametrize("path", PUBLISHED, ids=key_of)
def test_two_counts_written_side_by_side_never_differ_by_a_few_requests(path):
    frame, spec = pd.read_csv(path), fields.REGISTRY[key_of(path)]
    counts = [c for c in frame.columns if spec.field_of(c).kind == "count"]
    for a, b in combinations(counts, 2):
        gap = (pd.to_numeric(frame[a], errors="coerce") - pd.to_numeric(frame[b], errors="coerce")).abs()
        assert not ((gap >= 1) & (gap < rule.SMALL)).any(), f"{a} and {b} differ by fewer than {rule.SMALL} requests in some row"


@pytest.mark.parametrize("path", PUBLISHED, ids=key_of)
def test_a_share_is_never_written_to_more_than_four_places(path):
    frame, spec = pd.read_csv(path), fields.REGISTRY[key_of(path)]
    for column in frame.columns:
        if spec.field_of(column).kind == "share":
            values = pd.to_numeric(frame[column], errors="coerce").dropna()
            assert np.allclose(values, values.round(common.MAX_SHARE_DECIMALS), atol=1e-12), column


@pytest.mark.parametrize("n, places", [(11, 1), (99, 1), (100, 2), (294, 2), (999, 2), (1000, 3), (9999, 3), (10000, 4), (3_000_000, 4), (float("nan"), 1)])
def test_a_share_gets_the_places_its_group_allows(n, places):
    assert common.share_decimals(n) == places


def test_a_rounded_share_fits_every_count_around_the_true_one():
    """Why the places are limited: 191 of 294 written as 0.6497 fits no other count from 284 to 304. Written as 0.65 it fits them all."""
    fits = lambda written, places, n: abs(round(written * n) / n - written) <= 0.5 * 10 ** -places + 1e-12
    exact = round(191 / 294, 4)
    assert [n for n in range(284, 305) if fits(exact, 4, n)] == [294]
    coarse = round(191 / 294, common.share_decimals(294))
    assert coarse == 0.65 and all(fits(coarse, 2, n) for n in range(284, 305))


def test_nothing_else_lies_in_the_reports_folder():
    allowed = {key_of(path) for path in PUBLISHED} | {"ledger.jsonl"}
    assert {key_of(path) for path in common.REPORTS.rglob("*") if path.is_file()} <= allowed
    assert {key_of(path) for path in PUBLISHED} <= set(fields.REGISTRY)


def test_every_ledger_line_is_classified_and_safe():
    ledger = common.REPORTS / "ledger.jsonl"
    lines = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()] if ledger.exists() else []
    assert lines, "the ledger is empty: run the studies before the tests"
    for entry in lines:
        assert entry["experiment"] in fields.LEDGER
        left = rule.check(entry["experiment"], rule.json_frame(entry), fields.LEDGER)
        assert not left, [(b.column, b.rule) for b in left]


def test_a_field_declared_safe_by_a_reason_gives_the_reason():
    for registry in (fields.REGISTRY, fields.LEDGER):
        certified = rule.certified_fields(registry)
        assert (certified["why_it_is_safe"].str.len() >= 30).all()


def test_what_another_table_gives_cannot_be_subtracted_out_of_the_target_tables():
    """by_service.csv gives each listed service's requests. The tables that split a service's requests must not leave a few over."""
    folder = common.REPORTS / "target_dates"
    by_service = pd.read_csv(folder / "by_service.csv").set_index("service")["requests"]
    for name in ("target_changes", "by_service_month"):
        table = pd.read_csv(folder / f"{name}.csv")
        for service, part in table.groupby("service"):
            shown = pd.to_numeric(part["requests"], errors="coerce")
            if service in by_service.index and shown.isna().any():
                rest = float(by_service[service]) - float(shown.sum())
                assert not 1 <= rest < rule.SMALL, f"{name}: what is held back for {service} adds up to fewer than {rule.SMALL} requests"
            elif service in by_service.index:
                assert float(shown.sum()) == float(by_service[service]), f"{name}: the rows of {service} do not add up to its requests"
    by_department = pd.read_csv(folder / "by_department.csv")
    kinds = by_department[["target_1_day", "target_2_or_3_days", "target_longer"]].isna().sum(axis=1)
    assert not (kinds == 1).any(), "one kind of target is held back alone: the two beside it give it away"
    departments = pd.to_numeric(by_department["requests"], errors="coerce")
    total = float(pd.read_csv(folder / "coverage.csv").set_index("system").loc["new system", "requests"])
    assert departments.isna().sum() != 1 and (departments.isna().any() or float(departments.sum()) == total)
    assert not 1 <= total - float(departments.sum()) < rule.SMALL


# ---- how a table leaves a script ------------------------------------------------------------------------------------------------

def calls_of(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            yield node.func.id if isinstance(node.func, ast.Name) else node.func.attr if isinstance(node.func, ast.Attribute) else ""


@pytest.mark.parametrize("path", STUDIES, ids=lambda p: p.name)
def test_a_study_prints_and_writes_only_through_common(path):
    forbidden = {"print", "to_csv", "to_string", "to_json", "to_parquet", "to_markdown", "to_html", "to_excel", "write_text", "write_bytes", "dump", "savefig"}
    used = forbidden & set(calls_of(path))
    assert not used, f"{path.name} calls {sorted(used)}: a table leaves a study through common.write, common.show or common.record_run"


def test_the_daily_copies_are_read_for_four_columns_and_never_for_an_outcome():
    assert target_dates.DAILY_COPY_COLUMNS == ("case_id", "open_date", "service_name", "target_close_date")
    tree = ast.parse((PACKAGE / "target_dates.py").read_text(encoding="utf-8"))
    docstring = ast.get_docstring(tree)
    literals = {node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value != docstring}
    assert not literals & {"on_time", "case_status", "close_date", "closure_reason", "closed_dt", "closure_comments"}
    reads = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "read_csv"]
    assert reads and all(any(keyword.arg == "usecols" for keyword in node.keywords) for node in reads), "every file is read for named columns only"


def test_write_refuses_a_table_nobody_classified(tmp_path):
    with pytest.raises(common.Unclassified):
        common.write(pd.DataFrame({"service": ["a"], "requests": [50]}), tmp_path / "nowhere", "table")


def test_write_refuses_a_column_nobody_classified(tmp_path, monkeypatch):
    monkeypatch.setitem(fields.REGISTRY, "made_up/table.csv", Table({"service": KEY, "requests": COUNT}))
    with pytest.raises(common.Unclassified):
        common.write(pd.DataFrame({"service": ["a"], "requests": [50], "new_count": [3]}), tmp_path / "made_up", "table")
    assert not (tmp_path / "made_up" / "table.csv").exists()


def test_write_holds_back_small_groups_rounds_shares_and_drops_helpers(tmp_path, monkeypatch):
    spec = Table({"service": KEY, "requests": COUNT, "_k": count(part_of="requests"), "share": share("requests", k="_k")})
    monkeypatch.setitem(fields.REGISTRY, "made_up/table.csv", spec)
    table = pd.DataFrame({"service": ["a", "b", "c", "d"], "requests": [3000, 66, 7, 900], "_k": [1000, 65, 3, 0], "share": [1000 / 3000, 65 / 66, 3 / 7, 0.0]})
    out = common.write(table, tmp_path / "made_up", "table")
    written = pd.read_csv(tmp_path / "made_up" / "table.csv")
    assert list(written.columns) == ["service", "requests", "share"] and list(out.columns) == list(written.columns)
    assert written["requests"].tolist() == ["3000", "66", rule.UNDER, "900"]
    assert written["share"].tolist()[0] == 0.333 and written["share"].tolist()[3] == 0.0          # a share of 3,000 requests: three places
    assert written["share"].isna().tolist() == [False, True, True, False]            # 65 of 66 says the same as 1 of 66, and 3 of 7 is a small group


def test_the_rule_is_decided_before_the_rounding(tmp_path, monkeypatch):
    # 10 of 60,000 rounds to 0.0002, which would read as 12 requests. Without a numerator column the rule has to work from the exact share.
    monkeypatch.setitem(fields.REGISTRY, "made_up/table.csv", Table({"service": KEY, "requests": COUNT, "share": share("requests")}))
    out = common.write(pd.DataFrame({"service": ["a", "b"], "requests": [60000, 60000], "share": [10 / 60000, 30000 / 60000]}), tmp_path / "made_up", "table")
    assert np.isnan(float(out["share"].iloc[0])) and float(out["share"].iloc[1]) == 0.5


def test_a_derived_column_is_computed_from_what_is_written(tmp_path, monkeypatch):
    spec = Table({"service": KEY, "requests": COUNT, "_k": count(part_of="requests"), "share": share("requests", k="_k"), "per_day": rule.follows("share")})
    monkeypatch.setitem(fields.REGISTRY, "made_up/table.csv", spec)
    table = pd.DataFrame({"service": ["a", "b"], "requests": [294, 66], "_k": [191, 65], "share": [191 / 294, 65 / 66]})
    out = common.write(table, tmp_path / "made_up", "table", derive=lambda t: t.assign(per_day=common.number(t["share"]) / 2))
    assert out["share"].tolist()[0] == 0.65 and out["per_day"].tolist()[0] == 0.325          # half of the written 0.65, not of 191/294
    assert np.isnan(out["share"].tolist()[1]) and np.isnan(out["per_day"].tolist()[1])
    assert list(out.columns) == ["service", "requests", "share", "per_day"]


def test_show_refuses_a_table_without_a_name():
    with pytest.raises(common.Unclassified):
        common.show(pd.DataFrame({"requests": [50]}))


def test_a_ledger_line_needs_a_classification(monkeypatch):
    monkeypatch.setattr("b311.experiments.record", lambda *args, **kwargs: pytest.fail("an unclassified line reached the ledger"))
    with pytest.raises(common.Unclassified):
        common.record_run("an experiment nobody classified", {"snapshot_id": "none"}, {}, {"requests": 5}, 1.0)


# ---- the target-date study on invented requests ---------------------------------------------------------------------------------

def invented(rows) -> SimpleNamespace:
    """A stand-in for the prepared new-system table: one invented request per row."""
    frame = pd.DataFrame(rows, columns=["service", "department", "opened", "target", "time_days", "state", "follow_up_days"])
    opened, target = pd.to_datetime(frame["opened"]), pd.to_datetime(frame["target"])
    cases = pd.DataFrame({"service_raw": frame["service"], "department_raw": frame["department"], "opened_at": opened,
                          "opened_at_utc": opened.dt.tz_localize("America/New_York").dt.tz_convert("UTC"), "target_at": target})
    return SimpleNamespace(cases=cases, outcomes=frame[["time_days", "state", "follow_up_days"]].astype({"time_days": "float64", "follow_up_days": "float64"}))


ROWS = [
    # service, department, opened (Boston clock), target, days watched, how it ended, days it could be watched
    ("Litter", "PWD", "2026-07-06 09:00:00", "2026-07-09 09:00:00", 2.0, CLOSED, 40.0),          # closed a day before its 3-day target
    ("Litter", "PWD", "2026-07-06 09:00:10", "2026-07-07 09:01:00", 1.5, CLOSED, 40.0),          # target rounded up to the minute; closed half a day late
    ("Litter", "PWD", "2026-10-31 12:00:00", "2026-11-03 11:00:00", 9.0, STILL_OPEN, 9.0),       # the clocks went back in between: still exactly 72 hours
    ("Litter", None, "2026-07-06 09:00:00", None, 3.0, CLOSED, 40.0),                            # no target
    ("Signs", "BTD", "2026-07-06 16:20:00", "2026-07-20 14:00:00", 0.2, COMPETING, 40.0),        # handed off before its target, which is at a fixed time of day
    ("Signs", "BTD", "2026-11-22 10:00:00", "2026-11-23 10:00:00", 0.4, CLOSED, 0.58),           # closed, and its target moment is not inside the data yet
]


def test_a_target_is_measured_in_elapsed_time_and_met_only_by_a_closure_inside_it():
    r = target_dates.new_system_requests(invented(ROWS))
    assert r["target_days"].tolist()[:3] == [3.0, 1.0, 3.0] and np.isnan(r["target_days"].iloc[3])
    assert r["exact"].tolist() == [True, False, True, False, False, True]
    assert r["whole_days"].tolist() == [True, True, True, False, False, True]              # 50 seconds over is the rounding to a minute; 13 days 21:40 is not whole
    assert r["due"].tolist() == [True, True, True, False, True, False]
    assert r["met"].tolist() == [True, False, False, False, False, False]                  # late, still open, no target, handed off, not yet due
    assert r["department"].tolist()[3] == "unknown" and r["month"].tolist()[2] == "2026-10"
    assert r["working_days"].tolist()[4] == 10.0 and r["target_weekday"].tolist()[4] == 0   # a Monday, ten working days after a Monday
    assert r["target_hour_utc"].tolist()[4] == 18


def test_the_record_of_a_group_counts_only_requests_whose_target_has_passed():
    r = target_dates.new_system_requests(invented(ROWS))
    record = target_dates.target_record(r)
    assert record["_due"] == 4 and record["_met"] == 1 and record["met"] == 0.25 and record["share_due"] == pytest.approx(4 / 6)
    assert np.isnan(target_dates.target_record(r.iloc[[3]])["met"])


def test_closed_within_says_nothing_about_a_request_too_recent_to_tell():
    r = target_dates.new_system_requests(invented(ROWS))
    within = target_dates.closed_within(r, 7.0)
    assert within.tolist()[:5] == [1.0, 1.0, 0.0, 1.0, 0.0] and np.isnan(within.iloc[5])      # the hand-off is not a closure; the last one is 0.58 days old
    twice = target_dates.closed_within(r, 2.0 * r["target_after_days"])
    assert twice.tolist()[:3] == [1.0, 1.0, 0.0]
    assert target_dates.share_of(within) == {"n": 5, "k": 3, "share": 0.6}


def test_the_chance_of_closing_in_a_stretch_is_counted_among_those_still_open_at_its_start():
    rows = [("s", "d", "2026-07-01 09:00:00", None, 0.5, CLOSED, 30.0), ("s", "d", "2026-07-01 09:00:00", None, 2.0, CLOSED, 30.0),
            ("s", "d", "2026-07-01 09:00:00", None, 5.0, STILL_OPEN, 5.0), ("s", "d", "2026-07-01 09:00:00", None, 0.2, COMPETING, 30.0),
            ("s", "d", "2026-07-01 09:00:00", None, 2.0, STILL_OPEN, 2.0)]
    table = target_dates.chance_by_stretch(target_dates.new_system_requests(invented(rows)), [1.0, 3.0])
    assert table["_open"].tolist() == [5, 2] and table["_closed"].tolist() == [1, 1]         # the request watched for two days says nothing about days 1 to 3
    assert table["closed_in_it"].tolist() == [0.2, 0.5] and table["to_days"].tolist() == [1.0, 3.0]
    assert target_dates.stretch_label(0.0, 1 / 24) == "up to 1 hours" and target_dates.stretch_label(1.5, 2.0) == "1.5 days to 2 days"


def test_closures_around_a_mark_are_counted_before_and_after_it():
    make = lambda time_days, state, follow: ("s", "d", "2026-07-01 09:00:00", "2026-07-02 09:00:00", time_days, state, follow)
    rows = ([make(0.5, CLOSED, 30.0)] * 3 + [make(0.95, CLOSED, 30.0)] * 2 + [make(1.05, CLOSED, 30.0)] * 1 + [make(4.0, CLOSED, 30.0)] * 3 + [make(1.0, STILL_OPEN, 1.0)] * 5
            + [make(0.92, COMPETING, 30.0)] * 1)
    found = target_dates.around_a_mark(target_dates.new_system_requests(invented(rows)), 1.0)
    assert found["open_before"] == 7 and found["_closed_before"] == 2                        # the three early closures are gone; the five watched for a day cannot be used
    assert found["_open_at_the_mark"] == 4 and found["_closed_after"] == 1 and found["closed_in_the_tenth_after"] == 0.25


def test_a_second_share_is_held_back_where_one_of_a_split_is_too_small():
    parts = {"_a": "a", "_b": "b", "_c": "c"}
    row = target_dates.protect_a_split({"_a": 500, "_b": 40, "_c": 3, "a": 0.92, "b": 0.07, "c": 0.01}, parts)
    assert np.isnan(row["_b"]) and np.isnan(row["b"]) and row["_a"] == 500 and row["_c"] == 3          # the rule itself holds back the 3
    row = target_dates.protect_a_split({"_a": 500, "_b": 0, "_c": 3, "a": 0.99, "b": 0.0, "c": 0.01}, parts)
    assert np.isnan(row["_a"]) and row["b"] == 0.0                                                        # a part of nobody hides nothing, so the large one goes
    untouched = {"_a": 500, "_b": 40, "_c": 30, "a": 0.88, "b": 0.07, "c": 0.05}
    assert target_dates.protect_a_split(dict(untouched), parts) == untouched
    two = {"_a": 500, "_b": 4, "_c": 3, "a": 0.98, "b": 0.01, "c": 0.01}
    assert target_dates.protect_a_split(dict(two), parts) == two                                          # two are held back already


def test_a_moment_written_in_utc_is_brought_to_the_boston_clock():
    out = target_dates.boston_from_utc(pd.Series(["2026-07-01 16:00:00", "2026-01-15 16:00:00.250", None], dtype="string"))
    assert out.iloc[0] == pd.Timestamp("2026-07-01 12:00:00") and out.iloc[1] == pd.Timestamp("2026-01-15 11:00:00") and pd.isna(out.iloc[2])
