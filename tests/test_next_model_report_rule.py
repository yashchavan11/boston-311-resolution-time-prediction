"""The small-group rule at its edges, on invented tables, and this branch's own tables held to it.

Every number in the first part is made up. Those cases are the tests of the rule as they were written for
benchmarks/request_signals/report_fields.py on the branch research/request-signals (commit 2e47850), run here
against this branch's copy of the rule: no count from 1 to 10, no value from a group under 11, no share whose
numerator or complement is from 1 to 10, no percentile without 11 requests on each side, and nothing that gives
a held-back value away.

The second part is about this branch: every published table and every ledger line is classified and shows
nothing the rule forbids, a table or a ledger line can leave a script only through the rule, and a study prints
nothing.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.next_model import common
from benchmarks.next_model import report_rule as rf
from benchmarks.next_model.report_rule import COUNT, KEY, OTHER, SETTING, Table, count, follows, quantile, share, stat

REPORTS = Path(__file__).resolve().parents[1] / "reports" / "next_model"


def shown(frame: pd.DataFrame, column: str) -> list:
    return [None if (isinstance(v, float) and np.isnan(v)) else v for v in frame[column].tolist()]


# ---- single numbers ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("k, n, safe", [
    (1, 66, False), (65, 66, False),            # the two cases named in the instruction: one request, seen from either side
    (0, 66, True), (66, 66, True),              # nobody, and everybody: neither points at fewer than 11
    (10, 66, False), (11, 66, True), (55, 66, True), (56, 66, False),
    (11, 22, True), (11, 21, False), (10, 21, False),
    (5, 10, False), (0, 10, False), (10, 10, False), (0, 11, True), (11, 11, True),
])
def test_a_share_at_the_edges(k, n, safe):
    assert rf.share_is_safe(k, n) is safe


@pytest.mark.parametrize("value, safe", [(0, True), (1, False), (10, False), (11, True), (10.5, False), (250, True)])
def test_a_count_at_the_edges(value, safe):
    assert rf.count_is_safe(value) is safe


@pytest.mark.parametrize("n, q, safe", [(22, 0.5, True), (21, 0.5, False), (110, 0.9, True), (109, 0.9, False), (110, 0.1, True), (1100, 0.99, True), (1099, 0.99, False),
                                         (595, 0.99, False), (10, 0.5, False)])
def test_a_percentile_needs_eleven_requests_on_each_side(n, q, safe):
    assert rf.quantile_is_safe(n, q) is safe


def test_a_weighted_share_is_judged_by_every_plain_count_it_could_come_from():
    # With weights up to 2 to 1, a weighted 40% of 100 rows is between 25 and 57 rows, and its complement between 43 and 75: safe.
    low, high = rf.numerator_range(0.4, 100, 2.0)
    assert round(low, 1) == 25.0 and round(high, 1) == 57.1
    assert rf.weighted_share_is_safe(0.4, 100, 2.0)
    # A weighted 8% of 100 rows could be as few as 4 rows: not safe, though 8 of 100 unweighted would not be either.
    assert not rf.weighted_share_is_safe(0.08, 100, 2.0)
    # A weighted 25% of 100 rows could be 14 rows at the least: safe. With weights up to 4 to 1 it could be 7: not safe.
    assert rf.weighted_share_is_safe(0.25, 100, 2.0) and not rf.weighted_share_is_safe(0.25, 100, 4.0)
    # The complement is judged the same way.
    assert not rf.weighted_share_is_safe(0.92, 100, 2.0)
    # Nobody and everybody are safe whatever the weights, if the group is large enough.
    assert rf.weighted_share_is_safe(0.0, 100, 9.0) and rf.weighted_share_is_safe(1.0, 100, 9.0) and not rf.weighted_share_is_safe(1.0, 10, 9.0)


def test_with_equal_weights_the_range_is_the_number():
    for s, n in ((0.3, 200), (0.05, 400), (0.5, 22)):
        low, high = rf.numerator_range(s, n, 1.0)
        assert low == pytest.approx(s * n) and high == pytest.approx(s * n)


# ---- a table -------------------------------------------------------------------------------------------------------------------

TEAMS = Table({"team": KEY, "requests": COUNT, "closed_within_7_days": share("requests"), "score": stat("requests"), "median_days": quantile(0.5, "requests")})


def teams():
    return pd.DataFrame({"team": ["a", "b", "c", "d", "e", "f"], "requests": [66, 66, 66, 66, 8, 20],
                         "closed_within_7_days": [1 / 66, 65 / 66, 0.0, 33 / 66, 0.5, 0.5], "score": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                         "median_days": [3.0, 4.0, 5.0, 6.0, 7.0, 8.0]})


def test_one_of_66_and_65_of_66_are_both_held_back():
    out = rf.apply(TEAMS, teams())
    assert shown(out, "closed_within_7_days") == [None, None, 0.0, 0.5, None, None]      # 1/66, 65/66, the group of 8, and 10 of 20 with 10 left over
    assert shown(out, "requests") == [66, 66, 66, 66, "under 11", 20]
    assert shown(out, "score") == [0.1, 0.2, 0.3, 0.4, None, 0.6]                         # a score needs its group, not a numerator
    assert shown(out, "median_days") == [3.0, 4.0, 5.0, 6.0, None, None]                  # a median of 20 has 10 on each side


def test_a_table_that_breaks_the_rule_is_reported_by_column_and_never_by_value():
    found = rf.check("invented/teams.csv", teams(), {"invented/teams.csv": TEAMS})
    by_column = {b.column: (b.cells, b.rule) for b in found}
    assert by_column["closed_within_7_days"][0] == 4 and by_column["requests"][0] == 1 and by_column["score"][0] == 1 and by_column["median_days"][0] == 2
    assert all("0.015" not in b.rule and "0.98" not in b.rule for b in found)


def test_after_the_rule_is_applied_nothing_is_left_to_report():
    table = rf.apply(TEAMS, teams())
    assert rf.check("invented/teams.csv", table, {"invented/teams.csv": TEAMS}) == []
    assert rf.apply(TEAMS, table).astype(str).equals(table.astype(str))                    # applying it twice changes nothing


def test_a_percentage_is_a_share():
    spec = Table({"group": KEY, "requests": COUNT, "closed_pct": share("requests", pct=True)})
    out = rf.apply(spec, pd.DataFrame({"group": ["a", "b", "c"], "requests": [200, 200, 200], "closed_pct": [0.5, 99.5, 40.0]}))
    assert shown(out, "closed_pct") == [None, None, 40.0]


def test_a_table_without_a_classification_cannot_pass():
    (found,) = rf.check("invented/new_table.csv", teams(), {})
    assert found.rule == "the table is not classified"


def test_a_new_column_without_a_classification_cannot_pass():
    table = teams().assign(brand_new_count=[3, 4, 5, 6, 7, 8])
    (found,) = rf.check("invented/teams.csv", table, {"invented/teams.csv": TEAMS})
    assert found.column == "brand_new_count" and found.rule == "the column is not classified"
    with pytest.raises(KeyError, match="brand_new_count"):
        rf.apply(TEAMS, table)


def test_a_field_needs_its_group_or_a_reason():
    for make in (share, stat, lambda: quantile(0.5)):
        with pytest.raises(ValueError):
            make()
    assert share(certified="a reason in words").certified and stat(certified="a reason").of is None


# ---- counts that are part of other counts -------------------------------------------------------------------------------------------

def test_a_count_is_held_back_when_what_is_left_of_its_total_is_small():
    spec = Table({"service": KEY, "cases": COUNT, "inside": count(part_of="cases"), "share_inside": share("cases", k="inside")})
    out = rf.apply(spec, pd.DataFrame({"service": ["a", "b", "c", "d"], "cases": [66, 66, 66, 66], "inside": [65, 1, 30, 0], "share_inside": [65 / 66, 1 / 66, 30 / 66, 0.0]}))
    assert shown(out, "inside") == ["withheld", "under 11", 30, 0]                         # 65 of 66 leaves one: the count gives it away as much as the share
    assert shown(out, "share_inside") == [None, None, 30 / 66, 0.0]


def test_a_share_of_the_rest_is_checked_against_the_rest():
    spec = Table({"service": KEY, "cases": COUNT, "inside": count(part_of="cases"), "closed_outside": share("cases-inside"), "closed_inside": share("inside")})
    frame = pd.DataFrame({"service": ["a", "b"], "cases": [100, 100], "inside": [80, 30], "closed_outside": [0.5, 0.5], "closed_inside": [0.5, 0.5]})
    out = rf.apply(spec, frame)
    assert shown(out, "closed_outside") == [None, 0.5]                                     # half of the 20 outside is 10
    assert shown(out, "closed_inside") == [0.5, 0.5]


def test_a_value_computed_from_a_count_that_is_held_back_is_held_back_too():
    spec = Table({"service": KEY, "cases": COUNT, "inside": count(part_of="cases"), "closed_inside": share("inside"), "score_inside": stat("inside")})
    out = rf.apply(spec, pd.DataFrame({"service": ["a"], "cases": [40], "inside": [35], "closed_inside": [0.4], "score_inside": [0.2]}))
    assert shown(out, "inside") == ["withheld"] and shown(out, "closed_inside") == [None] and shown(out, "score_inside") == [None]


# ---- values that give other values away ----------------------------------------------------------------------------------------------

def test_a_difference_is_held_back_when_either_side_is():
    spec = Table({"service": KEY, "open": COUNT, "closed": COUNT, "missing_if_open": share("open"), "missing_if_closed": share("closed"),
                  "difference": follows("missing_if_open", "missing_if_closed")})
    frame = pd.DataFrame({"service": ["a", "b"], "open": [50, 500], "closed": [500, 500], "missing_if_open": [0.1, 0.1], "missing_if_closed": [0.1, 0.1], "difference": [0.0, 0.0]})
    out = rf.apply(spec, frame)
    assert shown(out, "missing_if_open") == [None, 0.1] and shown(out, "difference") == [None, 0.0]


def test_a_share_follows_the_count_beside_it():
    spec = Table({"language": KEY, "descriptions": COUNT, "share": follows("descriptions")})
    out = rf.apply(spec, pd.DataFrame({"language": ["a", "b"], "descriptions": [700, 4], "share": [0.994, 0.006]}))
    assert shown(out, "descriptions") == [700, "under 11"] and shown(out, "share") == [0.994, None]


# ---- recoverable by subtraction ----------------------------------------------------------------------------------------------------------

def test_one_held_back_row_of_a_split_takes_a_second_with_it():
    spec = Table({"language": KEY, "descriptions": COUNT, "share": follows("descriptions")}, rows_split=(("descriptions", ()),))
    frame = pd.DataFrame({"language": ["a", "b", "c", "d"], "descriptions": [700, 40, 25, 4], "share": [0.91, 0.052, 0.033, 0.005]})
    out = rf.apply(spec, frame)
    assert shown(out, "descriptions") == [700, 40, "withheld", "under 11"]                 # with the total known, 4 would be the total less the other three
    assert shown(out, "share") == [0.91, 0.052, None, None]
    assert rf.check("x", out, {"x": spec}) == []
    (found,) = [b for b in rf.check("x", frame.assign(descriptions=[700, 40, 25, "under 11"], share=[0.91, 0.052, 0.033, np.nan]), {"x": spec})]
    assert "other rows give away" in found.rule


def test_two_held_back_rows_need_no_third_and_a_zero_gives_nothing_away():
    spec = Table({"bucket": KEY, "channel": KEY, "photos": COUNT}, rows_split=(("photos", ("channel",)),))
    frame = pd.DataFrame({"channel": ["app", "app", "app", "phone", "phone", "phone"], "bucket": ["a", "b", "c", "a", "b", "c"], "photos": [500, 3, 5, 0, 60, 7]})
    out = rf.apply(spec, frame)
    assert shown(out, "photos") == [500, "under 11", "under 11", 0, "withheld", "under 11"]


def test_one_held_back_part_of_a_row_takes_a_second_with_it():
    spec = Table({"service": KEY, "all": COUNT, "open": count(part_of="all"), "closed": count(part_of="all")}, columns_split=(("all", ("open", "closed")),))
    out = rf.apply(spec, pd.DataFrame({"service": ["a", "b"], "all": [200, 200], "open": [5, 60], "closed": [195, 140]}))
    assert shown(out, "open") == ["under 11", 60] and shown(out, "closed") == ["withheld", 140] and shown(out, "all") == [200, 200]


# ---- a group known only as a range --------------------------------------------------------------------------------------------------------

def test_a_share_of_a_share_is_judged_on_the_smallest_group_it_could_have():
    spec = Table({"service": KEY, "cases": COUNT, "found": share("cases", weights=2.0), "described": share(through="found", weights=2.0),
                  "median_words": quantile(0.5, through="described")})
    frame = pd.DataFrame({"service": ["big", "middling", "small"], "cases": [4000, 300, 60], "found": [0.9, 0.9, 0.9], "described": [0.7, 0.7, 0.7], "median_words": [9, 9, 9]})
    out = rf.apply(spec, frame)
    assert shown(out, "found") == [0.9, 0.9, None]                    # 10% of 60 not found could be 3 requests
    assert shown(out, "described") == [0.7, 0.7, None]                # nothing rests on a group that is held back
    assert shown(out, "median_words") == [9, 9, None]


def test_a_share_of_an_unknown_part_of_a_group_is_always_held_back():
    spec = Table({"service": KEY, "requests": COUNT, "closed_if_open_today": share("requests", part=True)})
    out = rf.apply(spec, pd.DataFrame({"service": ["a"], "requests": [7000], "closed_if_open_today": [0.4]}))
    assert shown(out, "closed_if_open_today") == [None]


# ---- JSON summaries ---------------------------------------------------------------------------------------------------------------------------

def test_a_json_summary_is_one_row_of_dotted_paths():
    flat = rf.flatten({"a": 1, "b": {"c": 2, "d": [3, {"e": 4}]}})
    assert flat == {"a": 1, "b.c": 2, "b.d.0": 3, "b.d.1.e": 4}


def test_a_json_summary_is_held_to_the_same_rule():
    spec = Table({"found": COUNT, "agreement": share("found"), "sampled_days": OTHER, "by_service.*": stat(certified="invented"), "note": KEY})
    summary = {"found": 7734, "agreement": 7726 / 7734, "sampled_days": 14, "by_service": {"a": 1.5}, "note": "invented"}
    (breach,) = rf.check("x.json", rf.json_frame(summary), {"x.json": spec})
    assert breach.column == "agreement"                                                  # 8 requests disagree
    cleaned = rf.apply_json(spec, summary)
    assert cleaned["agreement"] is None and cleaned["found"] == 7734 and cleaned["by_service"] == {"a": 1.5} and cleaned["sampled_days"] == 14
    assert rf.check("x.json", rf.json_frame(cleaned), {"x.json": spec}) == []
    (breach,) = rf.check("x.json", rf.json_frame({**summary, "new_number": 3}), {"x.json": spec})
    assert breach.rule == "the column is not classified"


# ---- this branch's tables ------------------------------------------------------------------------------------------------------------------------

def published_tables():
    return sorted(path.relative_to(REPORTS).as_posix() for path in REPORTS.rglob("*.csv"))


def test_every_published_table_is_classified_and_every_classified_table_is_published():
    assert set(published_tables()) == set(rf.REGISTRY)


def test_every_published_table_is_classified_column_by_column():
    missing = []
    for name in published_tables():
        frame = pd.read_csv(REPORTS / name, dtype="object", keep_default_na=False, na_values=[""], nrows=3)
        missing += [f"{name}: {column}" for column in frame.columns if rf.REGISTRY[name].field_of(str(column)) is None]
    assert missing == []


def test_no_published_table_and_no_ledger_line_shows_what_the_rule_forbids():
    found = rf.scan(REPORTS)
    assert [(b.table, b.column, b.rule, b.cells) for b in found] == []


def test_every_ledger_line_belongs_to_a_classified_experiment():
    experiments = {json.loads(line)["experiment"] for line in (REPORTS / "ledger.jsonl").read_text(encoding="utf-8").splitlines()}
    assert experiments <= set(rf.LEDGER)


def test_every_reason_given_in_place_of_a_count_is_a_sentence():
    table = rf.certified_fields()
    assert len(table) >= 1 and (table["why_it_is_safe"].str.len() >= 25).all()


def test_fields_name_columns_that_their_table_has():
    for name, spec in rf.REGISTRY.items():
        for column, f in spec.fields.items():
            for other in ([f.k] if f.k else []) + ([f.through] if f.through else []) + (f.follows.split(",") if f.follows else []):
                assert spec.field_of(other) is not None, (name, column, other)


# ---- the only ways out of a script ------------------------------------------------------------------------------------------------------------------

def test_a_table_is_written_through_the_rule_and_comes_back_as_written(tmp_path, monkeypatch):
    spec = Table({"team": KEY, "requests": COUNT, "_closed": count(part_of="requests"), "closed_within_7_days": share("requests", k="_closed"), "score": stat("requests")})
    monkeypatch.setitem(rf.REGISTRY, "invented/teams.csv", spec)
    table = pd.DataFrame({"team": ["a", "b", "c"], "requests": [66, 66, 8], "_closed": [65, 33, 4], "closed_within_7_days": [65 / 66, 0.5, 0.5], "score": [0.1, 0.2, 0.3]})
    out = common.write(table, tmp_path / "invented", "teams")
    assert shown(out, "closed_within_7_days") == [None, 0.5, None] and shown(out, "requests") == [66, 66, "under 11"] and shown(out, "score") == [0.1, 0.2, None]
    assert "_closed" not in out.columns                                           # a helper column is checked against and never published
    on_disk = pd.read_csv(tmp_path / "invented" / "teams.csv", dtype="object")
    assert list(on_disk.columns) == ["team", "requests", "closed_within_7_days", "score"] and on_disk["requests"].tolist() == ["66", "66", "under 11"]


def test_a_table_or_a_column_that_is_not_classified_cannot_be_written(tmp_path, monkeypatch):
    with pytest.raises(common.Unclassified):
        common.write(pd.DataFrame({"requests": [3]}), tmp_path / "invented", "brand_new")
    monkeypatch.setitem(rf.REGISTRY, "invented/teams.csv", Table({"team": KEY, "requests": COUNT}))
    with pytest.raises(common.Unclassified, match="brand_new_count"):
        common.write(pd.DataFrame({"team": ["a"], "requests": [66], "brand_new_count": [3]}), tmp_path / "invented", "teams")
    assert not (tmp_path / "invented" / "teams.csv").exists() and not (tmp_path / "invented" / "brand_new.csv").exists()


def test_a_ledger_line_is_held_to_the_rule_and_an_unclassified_experiment_is_refused(monkeypatch):
    import b311.experiments
    recorded = []
    monkeypatch.setattr(b311.experiments, "record", lambda entry, ledger: recorded.append(entry))
    spec = Table({**rf.RUN, "results.requests": COUNT, "results.share_by_channel.*": share("results.requests"), "results.*": stat(certified="invented for this test only")})
    monkeypatch.setitem(rf.LEDGER, "invented", spec)
    common.record_run("invented", {"snapshot_id": "x"}, {"setting": 1}, {"requests": 95983, "share_by_channel": {"app": 0.66, "email": 1 / 95983}, "gain_pct": -1.2}, 3.0)
    (entry,) = recorded
    assert entry["results"]["share_by_channel"] == {"app": 0.66, "email": None} and entry["results"]["gain_pct"] == -1.2 and entry["results"]["requests"] == 95983
    with pytest.raises(common.Unclassified):
        common.record_run("never_classified", {}, {}, {"requests": 5}, 1.0)
    assert len(recorded) == 1


def test_a_study_prints_nothing_once_it_has_loaded_its_data(capsys):
    try:
        common.quiet()
        print("a closing share of a single day")                                  # what the studies used to do
        common.say("the study ran")
    finally:
        sys.stdout, common._TERMINAL = common._TERMINAL, None
    printed = capsys.readouterr().out
    assert "closing share" not in printed and "the study ran" in printed


def test_the_table_of_single_facts_checks_itself():
    from benchmarks.next_model.illegal_parking import timing_is_safe
    safe = dict(n_closed=7000, closed_within_a_day=6600, n_week_old=6000, week_old_closed_1d=5300, week_old_closed_7d=5600, n_open_after_a_day=700,
                later_closed=270, later_handed_off=60)
    timing_is_safe(**safe)
    for change in ({"later_handed_off": 4}, {"later_closed": 695}, {"n_closed": 100, "closed_within_a_day": 95}, {"n_open_after_a_day": 9, "later_closed": 0, "later_handed_off": 0}):
        with pytest.raises(common.SmallGroupFound):
            timing_is_safe(**{**safe, **change})
