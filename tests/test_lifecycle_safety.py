"""The observation reader cannot unlock results or turn a late copy into earlier knowledge."""
import csv
from pathlib import Path

import pandas as pd
import pytest

from benchmarks.new_modeling import lifecycle as lc
from tests.test_new_modeling_lifecycle import copy


START = pd.Timestamp("2027-03-08 08:30", tz=lc.ZONE)
HOUR = pd.Timedelta(hours=1)
HEADER = ["case_id", *lc.TRACKED]
ONE = ["invented-a", "Street repair", "Department", "Team 1", ""]


def sample(path, rows, header=HEADER):
    with path.open("w", newline="", encoding="utf-8") as stream:
        out = csv.writer(stream)
        out.writerow(header)
        out.writerows(rows)
    return path


def read(path):
    return lc.read_copy(path, START+HOUR, data_through=START, retrieved_at=START+2*HOUR)


@pytest.mark.parametrize("flag", [True, 1, 0, None, "", "false", [], object()])
def test_no_date_mode_or_arbitrary_folder_proves_winter_completion(tmp_path, flag, monkeypatch):
    def no_access(*_args, **_kwargs):
        pytest.fail("Any path access before refusal is unsafe")
    monkeypatch.setattr(Path, "open", no_access)
    monkeypatch.setattr(Path, "lstat", no_access)
    monkeypatch.setattr(Path, "exists", no_access)
    for stamp in (START - 30*lc.DAY, START + 90*lc.DAY):
        with pytest.raises(lc.OutcomesAreLocked) as refused:
            lc.read_copy(tmp_path / "private-file", stamp, outcomes=flag, evaluation=tmp_path / "private-folder")
        assert "private-" not in str(refused.value)
        with pytest.raises(lc.OutcomesAreLocked):
            lc.read_copy(None, stamp, outcomes=flag)
        with pytest.raises(lc.OutcomesAreLocked):
            lc.registered_evaluation_is_done(tmp_path)


def test_even_a_default_read_with_an_evaluation_argument_is_refused(tmp_path):
    with pytest.raises(lc.OutcomesAreLocked):
        lc.read_copy(tmp_path / "unused", START, evaluation=tmp_path)


def test_five_field_projection_preserves_literal_categories_without_outcomes(tmp_path):
    item = read(sample(tmp_path / "example.csv", [ONE, ["a"*64,"A","NA"," north ",""]]))
    assert item.available == START+2*HOUR and item.observed == START
    assert set(item.cases) == set(lc.FIELDS)
    assert item.cases.loc["a"*64, "department"] == "NA"
    assert item.cases.loc["a"*64, "team"] == "north"
    assert "invented-a" not in repr(item) and not set(lc.OUTCOMES).intersection(item.cases)


@pytest.mark.parametrize("rows,header", [
    ([ONE,ONE], HEADER), ([],HEADER), ([["", *ONE[1:]]], HEADER),
    ([["unapproved-token", *ONE[1:]]], HEADER), ([ONE[:-1]],HEADER),
    ([ONE+["extra"]],HEADER), ([ONE],HEADER[:-1]+[HEADER[1]]),
    ([ONE+["unused"]],HEADER+["case_status"]), ([ONE+["unused"]],HEADER+["unreviewed"]),
    ([["invented-b","Never log this\nline",*ONE[2:]]], HEADER),
])
def test_malformed_files_duplicates_and_unknown_columns_do_not_fall_back_to_a_best_guess(tmp_path, rows, header):
    path = sample(tmp_path / "sensitive-name.csv", rows, header)
    with pytest.raises(ValueError, match="Invalid change-only projection") as err:
        read(path)
    assert "sensitive" not in str(err.value) and "Never log" not in str(err.value)


def test_no_raw_or_remote_reader_or_ambiguous_cutoff(tmp_path):
    for p in ("https://example.invalid/not-a-source.csv", tmp_path / "no.xlsx", tmp_path / "none"):
        with pytest.raises(ValueError):
            read(p)
    with pytest.raises(ValueError, match="timezone"):
        lc.read_copy(tmp_path / "nonexistent.csv", START)
    with pytest.raises(ValueError, match="out of order"):
        lc.read_copy(tmp_path / "nonexistent.csv", START, retrieved_at=START+HOUR, data_through=START+2*HOUR)
    for when in ("2027-03-14 02:03", "2026-11-01 01:23"):
        with pytest.raises(ValueError):
            lc.as_known([copy(0, a="old")], pd.Timestamp(when))


def day(i, lag=2, **teams):
    clock = START + pd.DateOffset(days=i)
    return lc.Copy(clock + HOUR, copy(0, **teams).cases, retrieved_at=clock + lag*HOUR, data_through=clock)


def test_publication_and_delivery_are_distinct_and_future_rows_do_not_change_earlier_results():
    earlier = day(0, a="first", b="second")
    after = day(1, lag=6, a="third", b="second")
    at = after.published + HOUR
    then = lc.as_known([earlier], at)
    malformed = day(1, lag=6, a="unseen")
    malformed.cases["case_status"] = "unused"
    # Even a later duplicate with invalid fields must be invisible before receipt.
    pd.testing.assert_frame_equal(then, lc.as_known([after, malformed, earlier], at))
    assert then.loc["a","team_changes"] == 0
    now = lc.as_known([after, earlier], after.available)
    assert now.loc["a","team_changes"] == 1
    assert now.loc["a","days_since_team_change_at_least"] == .25
    assert now.loc["a","days_since_team_change_at_most"] == 1.25
    assert now.loc["a","days_watched"] == pytest.approx(28/24)
    transition, = lc.changes([after, earlier]).itertuples(index=False)
    assert (transition.after, transition.by, transition.known_at) == (earlier.observed, after.observed, after.available)


def test_missing_cases_and_blank_fields_are_not_confirmed_exits_or_movements():
    history = [day(0, a="first", b="same"), day(1, a="", b="same"), day(2, b="same"), day(3, a="third", b="same")]
    missing = lc.as_known(history, history[2].available)
    assert not missing.loc["a","in_latest_copy"]
    assert missing.loc["a","team_changes"] == 0
    movements = lc.changes(history)
    row, = movements[movements.field == "team"].itertuples(index=False)
    assert (row.after, row.by) == (history[0].observed,history[3].observed)


def test_spring_forward_uses_elapsed_hours():
    history = [day(5, a="1"), day(6, a="2")]
    at = history[-1].available
    observed = lc.as_known(history, at)
    assert observed.loc["a","days_watched"] == pytest.approx(23/24)
    assert observed.loc["a","days_since_team_change_at_most"] == pytest.approx(25/24)


def test_no_arbitrary_derived_fields_or_invalid_sequences():
    first, second = day(0, a="first"), day(1, a="next")
    for fields in (["team","team"], ["case_status"], [], ["other"]):
        with pytest.raises(ValueError):
            lc.as_known([first], first.available, fields)
    with pytest.raises(ValueError):
        lc.changes([first, lc.Copy(first.published, second.cases, second.available, first.observed)])
    second.cases["case_status"] = "unread"
    with pytest.raises(ValueError):
        lc.changes([first, second])
    with pytest.raises(ValueError):
        lc.changes([first, lc.Copy(first.published, first.cases, first.available)])


def test_old_power_table_is_never_read_or_overwritten(monkeypatch, capsys):
    monkeypatch.setattr(pd, "read_csv", lambda *_: pytest.fail("old rates are not a research input"))
    assert lc.main() == 0
    assert "locked" in capsys.readouterr().out
