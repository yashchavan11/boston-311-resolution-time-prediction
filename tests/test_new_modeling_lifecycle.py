"""The life of a request across daily copies, on invented copies: what changed, between which moments, and what may not be read yet."""
import pandas as pd
import pytest

from benchmarks.new_modeling import lifecycle as lc
from benchmarks.new_modeling.lifecycle import Copy, as_known, changes

DAY = pd.Timedelta(days=1)
START = pd.Timestamp("2027-01-04 08:30")


def copy(day: int, **teams) -> Copy:
    """An invented copy: case number -> team, everything else the same."""
    frame = pd.DataFrame({"service": "Pothole", "department": "PWD", "team": pd.Series(teams, dtype="object"), "target": "2027-01-10"})
    frame.index.name = "case_id"
    return Copy(START + day * DAY, frame)


def test_a_change_lies_between_the_last_copy_with_the_old_value_and_the_first_with_the_new():
    log = changes([copy(0, a="north", b="east"), copy(1, a="north", b="east"), copy(2, a="south", b="east")])
    assert len(log) == 1
    row = log.iloc[0]
    assert (row["case_id"], row["field"], row["old"], row["new"]) == ("a", "team", "north", "south")
    assert row["after"] == START + DAY and row["by"] == START + 2 * DAY


def test_a_missed_day_makes_the_interval_wider_and_never_guesses():
    log = changes([copy(0, a="north"), copy(3, a="south")])
    assert log.iloc[0]["after"] == START and log.iloc[0]["by"] == START + 3 * DAY
    known = as_known([copy(0, a="north"), copy(3, a="south")], START + 5 * DAY)
    assert known.loc["a", "days_since_team_change_at_least"] == 2.0 and known.loc["a", "days_since_team_change_at_most"] == 5.0


def test_a_case_that_leaves_the_file_and_comes_back_changed():
    copies = [copy(0, a="north", b="east"), copy(1, b="east"), copy(2, b="east"), copy(3, a="south", b="east")]
    log = changes(copies)
    gone, back, moved = (log[(log["field"] == f) & (log["new"] == n)].iloc[0] for f, n in (("in the file", "no"), ("in the file", "yes"), ("team", "south")))
    assert (gone["after"], gone["by"]) == (START, START + DAY)
    assert (back["after"], back["by"]) == (START + 2 * DAY, START + 3 * DAY)
    assert (moved["after"], moved["by"]) == (START, START + 3 * DAY)                        # its team was last seen on the first day


def test_later_copies_never_change_what_was_known():
    copies = [copy(0, a="north", b="east"), copy(1, a="south", b="east"), copy(2, a="south", b="west"), copy(3, a="north", b="west", c="new")]
    at = START + 1 * DAY + pd.Timedelta(hours=3)
    then, now = as_known(copies[:2], at), as_known(copies, at)
    pd.testing.assert_frame_equal(then, now)
    assert then.loc["a", "team_changes"] == 1 and then.loc["b", "team_changes"] == 0 and pd.isna(then.loc["b", "days_since_team_change_at_least"])
    assert then.loc["b", "days_watched"] == pytest.approx(1.125)
    later = as_known(copies, START + 3 * DAY)
    assert later.loc["a", "team_changes"] == 2 and later.loc["a", "days_since_team_change_at_least"] == 0.0 and later.loc["c", "days_watched"] == 0.0


def test_copies_may_come_in_any_order_but_not_twice():
    copies = [copy(2, a="south"), copy(0, a="north"), copy(1, a="north")]
    assert changes(copies).iloc[0]["after"] == START + DAY
    with pytest.raises(ValueError):
        changes([copy(0, a="north"), copy(0, a="south")])
    with pytest.raises(ValueError):
        as_known(copies, START - DAY)


def test_outcomes_cannot_be_read_before_the_registered_evaluation(tmp_path):
    path = tmp_path / "copy.csv"
    pd.DataFrame({"case_id": ["a", "b"], "service_name": ["Pothole", "Pothole"], "assigned_department": ["PWD", "PWD"], "assigned_team": [" north ", None], "target_close_date": ["2027-01-10", ""],
                  "case_status": ["Open", "Closed"], "close_date": [None, "2027-01-05"], "closure_reason": [None, "Resolved"], "on_time": ["ONTIME", "ONTIME"]}).to_csv(path, index=False)
    # Even a change-only read must reject an entire export with outcome fields.
    stamp = START.tz_localize("America/New_York")
    with pytest.raises(ValueError, match="Invalid change"):
        lc.read_copy(path, stamp, retrieved_at=stamp, data_through=stamp)
    from benchmarks.request_signals.prospective.evaluate import Log
    refused = lambda folder: pytest.raises(lc.OutcomesAreLocked, lc.read_copy, path, START, outcomes=True, evaluation=folder)
    refused(None)
    refused(tmp_path / "nothing here")
    for kind in ("a rehearsal on development requests", lc.THE_ONE_RUN):
        folder = tmp_path / kind.replace(" ", "_")
        folder.mkdir()
        log = Log(folder)
        run = log.start({"kind": kind})
        refused(folder)                                                                     # started is not finished
        (folder / "report.md").write_text("invented", encoding="utf-8")
        log.complete(run, ["report.md"], decision={}, checks=["invented"])
        refused(folder)   # No title, date or self-attested local completion authorizes access.
        (folder / "report.md").write_text("changed since", encoding="utf-8")
        refused(folder)                                                                     # a rehearsal, or a result that has been changed since


def test_how_many_requests_are_needed():
    assert 420 <= lc.requests_needed(0.16, 0.05) <= 470 and 110 <= lc.requests_needed(0.16, 0.10) <= 130
    low, high = lc.daily_range(14)
    assert low == pytest.approx(7.65, abs=0.05) and high == pytest.approx(23.49, abs=0.05) and lc.daily_range(0)[0] == 0.0
