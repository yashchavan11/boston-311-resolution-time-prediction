"""Regression tests for observation cutoffs.

The rule under test, everywhere: **a cutoff is exclusive**. An event (a
case being opened, a closure being recorded) is visible at a cutoff only
if it happened strictly before it. An event exactly at the cutoff is not
yet known.

There are two kinds of cutoff:

* a *global* one, the moment a view of the data is taken (``as_of``);
* an *individual* one, the moment observation of one case stopped, which
  can be earlier than the global one (a legacy file that stopped
  recording, for example).

The bug these tests were written for: ``observed_days`` trusted the
view's ``is_closed`` flag. A closure that the view showed, but that was
recorded after a case's individual ``observed_until``, was counted as an
observed event with its full duration.

Comparisons are made on the UTC timeline, so publication delays and
daylight-saving changes are measured in real elapsed time.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from b311.adapters import adapt_new_system
from datetime import time

from b311.asof import as_of, observed_days
from b311.features import PublicationSchedule, build_state, daily_cutoffs
from b311.raw_schema import NEW_SYSTEM_COLUMNS
from b311.target import CLOSED, COMPETING, STILL_OPEN, horizon_labels, outcome_frame, person_periods
from tests.test_adapters import new_row, write_csv

T = pd.Timestamp
OPENED = "2026-10-01 09:00:00"


def cases_from(tmp_path, rows, name="n.csv"):
    cases, _ = adapt_new_system(write_csv(tmp_path / name, NEW_SYSTEM_COLUMNS, rows))
    return cases


def one_case(tmp_path, closed="2026-10-05 09:00:00", reason="Resolved", opened=OPENED, name="one.csv"):
    return cases_from(tmp_path, [new_row("BCS-00000001", f"{opened}+00", f"{closed}+00" if closed else "", closure_reason=reason if closed else "")], name)


# ---------------------------------------------------------------------------
# Individual cutoff: the reported bug
# ---------------------------------------------------------------------------

class TestIndividualCutoff:
    """One case opened 1 Oct 09:00 and closed 5 Oct 09:00 (4 days). The view shows the closure."""

    def test_closure_before_the_individual_cutoff_is_an_event(self, tmp_path):
        out = observed_days(one_case(tmp_path), T("2026-10-05 09:00:01"))
        assert out["event"].iloc[0] == 1 and out["duration_days"].iloc[0] == pytest.approx(4.0)

    def test_closure_after_the_individual_cutoff_is_not_an_event(self, tmp_path):
        """The bug: observation of this case stopped on 3 Oct, two days before it closed."""
        out = observed_days(one_case(tmp_path), T("2026-10-03 09:00:00"))
        assert out["event"].iloc[0] == 0, "a closure after observation stopped must not count as observed"
        assert out["duration_days"].iloc[0] == pytest.approx(2.0), "the case is known to have lasted at least 2 days, nothing more"

    def test_closure_exactly_at_the_individual_cutoff_is_not_an_event(self, tmp_path):
        out = observed_days(one_case(tmp_path), T("2026-10-05 09:00:00"))
        assert out["event"].iloc[0] == 0 and out["duration_days"].iloc[0] == pytest.approx(4.0)

    def test_per_case_cutoffs_given_as_a_series(self, tmp_path):
        cases = cases_from(tmp_path, [
            new_row("BCS-00000001", f"{OPENED}+00", "2026-10-05 09:00:00+00"),   # cutoff before its closure
            new_row("BCS-00000002", f"{OPENED}+00", "2026-10-05 09:00:00+00"),   # cutoff exactly at its closure
            new_row("BCS-00000003", f"{OPENED}+00", "2026-10-05 09:00:00+00"),   # cutoff after its closure
            new_row("BCS-00000004", f"{OPENED}+00"),                              # never closed
            new_row("BCS-00000005", f"{OPENED}+00", "2026-10-05 09:00:00+00"),   # cutoff before it was even opened
        ])
        until = pd.Series(pd.to_datetime(["2026-10-03 09:00:00", "2026-10-05 09:00:00", "2026-10-06 09:00:00",
                                          "2026-10-04 09:00:00", "2026-09-30 09:00:00"]), index=cases.index)
        out = observed_days(cases, until)
        assert out["event"].tolist() == [0, 0, 1, 0, 0]
        assert out["duration_days"].tolist() == pytest.approx([2.0, 4.0, 4.0, 3.0, 0.0])

    def test_duration_never_exceeds_the_time_the_case_was_watched(self, tmp_path):
        rng = np.random.default_rng(0)
        rows = []
        for i in range(300):
            opened = pd.Timestamp("2026-09-01") + pd.Timedelta(hours=int(rng.integers(0, 24 * 40)))
            closed = opened + pd.Timedelta(hours=int(rng.integers(1, 24 * 30))) if rng.random() < 0.7 else None
            rows.append(new_row(f"BCS-{i:08d}", f"{opened}+00", f"{closed}+00" if closed is not None else "",
                                closure_reason="Transitioned" if (closed is not None and i % 9 == 0) else ("Resolved" if closed is not None else "")))
        cases = cases_from(tmp_path, rows)
        until = cases["opened_at"] + pd.to_timedelta(rng.integers(0, 24 * 35, len(cases)), unit="h")
        out = outcome_frame(cases, until)
        assert (out["time_days"] <= out["follow_up_days"] + 1e-9).all()
        ended = out["state"] != STILL_OPEN
        assert (out.loc[ended, "time_days"] < out.loc[ended, "follow_up_days"]).all(), "an observed ending is strictly before the cutoff"
        closed_at = cases["closed_at"]
        visible = cases["is_closed"].astype(bool) & (closed_at < until)
        assert (ended == visible).all()


# ---------------------------------------------------------------------------
# The same rule when the cutoff is one moment for the whole table
# ---------------------------------------------------------------------------

class TestGlobalCutoffPassedDirectly:
    """A caller may hand over a table that was *not* cut with as_of. The cutoff must still hold."""

    @pytest.mark.parametrize("until,event,duration", [
        ("2026-10-05 08:59:59", 0, 4.0 - 1 / 86400),
        ("2026-10-05 09:00:00", 0, 4.0),
        ("2026-10-05 09:00:01", 1, 4.0),
    ])
    def test_before_at_and_after(self, tmp_path, until, event, duration):
        out = observed_days(one_case(tmp_path), T(until))
        assert out["event"].iloc[0] == event and out["duration_days"].iloc[0] == pytest.approx(duration, abs=1e-9)

    def test_outcome_frame_agrees(self, tmp_path):
        case = one_case(tmp_path)
        assert outcome_frame(case, T("2026-10-03 09:00:00"))["state"].iloc[0] == STILL_OPEN
        assert outcome_frame(case, T("2026-10-05 09:00:00"))["state"].iloc[0] == STILL_OPEN
        assert outcome_frame(case, T("2026-10-05 09:00:01"))["state"].iloc[0] == CLOSED

    def test_a_transfer_after_the_cutoff_is_not_observed_either(self, tmp_path):
        case = one_case(tmp_path, reason="Transitioned")
        assert outcome_frame(case, T("2026-10-03 09:00:00"))["state"].iloc[0] == STILL_OPEN
        assert outcome_frame(case, T("2026-10-06 09:00:00"))["state"].iloc[0] == COMPETING

    def test_labels_and_intervals_follow(self, tmp_path):
        """Watched for 2 days, closure hidden: 'not closed' at 1 day, unknown at 3 days, and only intervals up to day 2."""
        out = outcome_frame(one_case(tmp_path), T("2026-10-03 09:00:00"))
        labels = horizon_labels(out, horizons=(1, 3, 7))
        assert labels["closed_within_1d"].iloc[0] == 0
        assert np.isnan(labels["closed_within_3d"].iloc[0]) and np.isnan(labels["closed_within_7d"].iloc[0])
        pp = person_periods(out)
        assert (pp["outcome"] == STILL_OPEN).all() and pp["bin"].max() == 7   # the interval ending at 2.0 days

    def test_as_of_then_observed_days_is_unchanged(self, tmp_path):
        """The ordinary path (cut the table, then measure at the same moment) gives the same answers as before."""
        case = one_case(tmp_path)
        for cut, event, duration in (("2026-10-03 09:00:00", 0, 2.0), ("2026-10-05 09:00:00", 0, 4.0), ("2026-10-07 09:00:00", 1, 4.0)):
            out = observed_days(as_of(case, T(cut)), T(cut))
            assert out["event"].iloc[0] == event and out["duration_days"].iloc[0] == pytest.approx(duration)


# ---------------------------------------------------------------------------
# as_of boundaries and publication delay
# ---------------------------------------------------------------------------

class TestViewBoundaries:
    def test_opened_before_at_and_after_the_cutoff(self, tmp_path):
        cases = cases_from(tmp_path, [
            new_row("BCS-00000001", "2026-10-01 08:59:59+00"),
            new_row("BCS-00000002", "2026-10-01 09:00:00+00"),
            new_row("BCS-00000003", "2026-10-01 09:00:01+00"),
        ])
        assert as_of(cases, T("2026-10-01 09:00:00"))["case_id"].tolist() == ["BCS-00000001"]

    def test_closed_before_at_and_after_the_cutoff(self, tmp_path):
        cases = cases_from(tmp_path, [
            new_row("BCS-00000001", "2026-09-30 09:00:00+00", "2026-10-01 08:59:59+00"),
            new_row("BCS-00000002", "2026-09-30 09:00:00+00", "2026-10-01 09:00:00+00"),
            new_row("BCS-00000003", "2026-09-30 09:00:00+00", "2026-10-01 09:00:01+00"),
        ])
        view = as_of(cases, T("2026-10-01 09:00:00")).set_index("case_id")
        assert view["is_closed"].tolist() == [True, False, False]

    def test_publication_delay_is_exclusive_too(self, tmp_path):
        cases = cases_from(tmp_path, [
            new_row("BCS-00000001", "2026-10-01 08:59:59+00"),     # one second older than the delay
            new_row("BCS-00000002", "2026-10-01 09:00:00+00"),     # exactly as old as the delay
            new_row("BCS-00000003", "2026-09-30 09:00:00+00", "2026-10-01 08:59:59+00"),
            new_row("BCS-00000004", "2026-09-30 09:00:00+00", "2026-10-01 09:00:00+00"),
        ])
        view = as_of(cases, T("2026-10-02 09:00:00"), publication_lag=pd.Timedelta(hours=24)).set_index("case_id")
        assert sorted(view.index) == ["BCS-00000001", "BCS-00000003", "BCS-00000004"]
        assert view.at["BCS-00000003", "is_closed"] and not view.at["BCS-00000004", "is_closed"]


# ---------------------------------------------------------------------------
# Daylight saving
# ---------------------------------------------------------------------------

class TestDaylightSaving:
    def test_delay_is_real_elapsed_time_when_clocks_go_forward(self, tmp_path):
        """Cutoff 8 March 2026, 09:00 (clocks went forward at 02:00). 24 real hours earlier is 7 March, 08:00."""
        cases = cases_from(tmp_path, [
            new_row("BCS-00000001", "2026-03-07 07:59:59+00"),     # 24 h and 1 s old: visible
            new_row("BCS-00000002", "2026-03-07 08:00:00+00"),     # exactly 24 h old: not yet
            new_row("BCS-00000003", "2026-03-07 08:30:00+00"),     # 23.5 h old: not visible. Naive clock arithmetic would show it.
        ])
        view = as_of(cases, T("2026-03-08 09:00:00"), publication_lag=pd.Timedelta(hours=24))
        assert view["case_id"].tolist() == ["BCS-00000001"]

    def test_delay_is_real_elapsed_time_when_clocks_go_back(self, tmp_path):
        """Cutoff 1 November 2026, 09:00 (clocks went back at 02:00). 24 real hours earlier is 31 October, 10:00."""
        cases = cases_from(tmp_path, [
            new_row("BCS-00000001", "2026-10-31 09:30:00+00"),     # 24.5 h old: visible. Naive clock arithmetic would hide it.
            new_row("BCS-00000002", "2026-10-31 09:59:59+00"),     # 24 h and 1 s old: visible
            new_row("BCS-00000003", "2026-10-31 10:00:00+00"),     # exactly 24 h old: not yet
        ])
        view = as_of(cases, T("2026-11-01 09:00:00"), publication_lag=pd.Timedelta(hours=24))
        assert view["case_id"].tolist() == ["BCS-00000001", "BCS-00000002"]

    def test_watched_time_across_a_clock_change(self, tmp_path):
        spring = one_case(tmp_path, closed=None, opened="2026-03-07 12:00:00", name="s.csv")
        fall = one_case(tmp_path, closed=None, opened="2026-10-31 12:00:00", name="f.csv")
        assert observed_days(spring, T("2026-03-08 12:00:00"))["duration_days"].iloc[0] == pytest.approx(23 / 24)
        assert observed_days(fall, T("2026-11-01 12:00:00"))["duration_days"].iloc[0] == pytest.approx(25 / 24)

    def test_cutoff_inside_the_repeated_hour(self, tmp_path):
        """01:30 on 1 November happens twice. Both the event and the cutoff are read as the first occurrence."""
        case = one_case(tmp_path, closed="2026-11-01 01:30:00", opened="2026-10-31 20:00:00")
        assert observed_days(case, T("2026-11-01 01:45:00"))["event"].iloc[0] == 1
        assert observed_days(case, T("2026-11-01 01:30:00"))["event"].iloc[0] == 0
        assert observed_days(case, T("2026-11-01 01:15:00"))["event"].iloc[0] == 0
        assert as_of(case, T("2026-11-01 01:30:00"))["is_closed"].iloc[0] == False   # noqa: E712
        assert as_of(case, T("2026-11-01 01:30:01"))["is_closed"].iloc[0] == True    # noqa: E712

    def test_closure_in_the_skipped_hour(self, tmp_path):
        """02:30 on 8 March does not exist. It is read as 03:00, so a 03:00 cutoff does not yet see it."""
        case = one_case(tmp_path, closed="2026-03-08 02:30:00", opened="2026-03-07 20:00:00")
        assert observed_days(case, T("2026-03-08 03:00:00"))["event"].iloc[0] == 0
        assert observed_days(case, T("2026-03-08 03:00:01"))["event"].iloc[0] == 1
        assert as_of(case, T("2026-03-08 03:00:00"))["is_closed"].iloc[0] == False   # noqa: E712
        assert as_of(case, T("2026-03-08 03:00:01"))["is_closed"].iloc[0] == True    # noqa: E712


# ---------------------------------------------------------------------------
# The state table follows the same rule
# ---------------------------------------------------------------------------

class TestStateTableAgreesWithViews:
    def test_counts_match_as_of_on_days_the_clocks_change(self, tmp_path):
        """Around both 2026 clock changes, with events placed in the skipped and the repeated hour."""
        rows = []
        k = 0
        for day in pd.date_range("2026-03-05", "2026-03-11").append(pd.date_range("2026-10-29", "2026-11-04")):
            for hh, mm in ((0, 30), (1, 30), (2, 30), (3, 30), (8, 29), (8, 30), (8, 31), (15, 0), (23, 30)):
                opened = day + pd.Timedelta(hours=hh, minutes=mm)
                closed = opened + pd.Timedelta(hours=[2, 26, 49][k % 3]) if k % 4 else None
                rows.append(new_row(f"BCS-{k:08d}", f"{opened}+00", f"{closed}+00" if closed is not None else "",
                                    closure_reason=("Transitioned" if k % 7 == 0 else "Resolved") if closed is not None else ""))
                k += 1
        cases = cases_from(tmp_path, rows)
        cutoffs = daily_cutoffs(pd.Timestamp("2026-03-06"), pd.Timestamp("2026-03-12")).append(
            daily_cutoffs(pd.Timestamp("2026-10-30"), pd.Timestamp("2026-11-05")))
        state = build_state(cases, cutoffs, valid_until=pd.Timestamp("2026-12-01"))
        for cutoff in cutoffs:
            view = as_of(cases, cutoff)
            row = state.overall.loc[cutoff]
            assert row["open_now"] == int((~view["is_closed"].astype(bool)).sum()), cutoff
            week = as_of(cases, cutoff - pd.Timedelta(days=7))
            assert row["opened_7d"] == len(view) - len(week), cutoff
            events = view["is_closed"].astype(bool) & view["closure_class"].astype(str).isin(["resolved", "noted", "unclassified"])
            earlier = week["is_closed"].astype(bool) & week["closure_class"].astype(str).isin(["resolved", "noted", "unclassified"])
            assert row["closed_7d"] == int(events.sum()) - int(earlier.sum()), cutoff

    def test_schedule_refuses_times_a_clock_change_can_touch(self):
        with pytest.raises(ValueError):
            PublicationSchedule(data_cutoff=time(2, 0), available_from=time(12, 0))
        with pytest.raises(ValueError):
            PublicationSchedule(data_cutoff=time(0, 30), available_from=time(1, 30))
        with pytest.raises(ValueError):
            PublicationSchedule(data_cutoff=time(9, 0), available_from=time(8, 0))
        PublicationSchedule(data_cutoff=time(6, 0), available_from=time(12, 0))
