"""Tests for the guards that stop a build when the City's timestamps change.

The pipeline reads timestamp digits as Boston wall-clock time. That is
correct for the files as verified. If the City later corrects its export
(real offsets, true UTC) or shifts it again, reading the digits the same
way would move every time by four or five hours without any error. These
tests check that each such change stops the build instead.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from b311.adapters import adapt_legacy, adapt_new_system
from b311.clock import (
    MIN_ROWS_FOR_PROFILE, TRUE_UTC, ClockError, check_clock_profile, check_note_agreement, check_offset_labels,
    clock_profile, note_agreement, utc_digits_to_local,
)
from b311.raw_schema import LEGACY_COLUMNS, NEW_SYSTEM_COLUMNS
from tests.test_adapters import legacy_row, new_row, write_csv


def realistic_hours(n, seed=0):
    """Opening hours shaped like real requests: busiest mid-morning, few overnight."""
    rng = np.random.default_rng(seed)
    weights = np.array([1, 1, 0.5, 0.5, 0.5, 1, 3, 6, 9, 9, 8, 7, 7, 6.5, 6, 6, 6, 5.5, 5, 4, 3, 2.5, 2, 1.5])
    return rng.choice(24, size=n, p=weights / weights.sum())


def new_file(tmp_path, hours, label="+00", name="new.csv", shift_hours=0):
    rows = []
    for i, hour in enumerate(hours):
        opened = pd.Timestamp("2026-10-01") + pd.Timedelta(days=i % 40, hours=int(hour), minutes=i % 60) + pd.Timedelta(hours=shift_hours)
        rows.append(new_row(f"BCS-{i:08d}", f"{opened}{label}"))
    return write_csv(tmp_path / name, NEW_SYSTEM_COLUMNS, rows)


# ---------------------------------------------------------------------------
# Offset labels
# ---------------------------------------------------------------------------

class TestOffsetLabels:
    def test_verified_formats_pass(self):
        assert check_offset_labels(pd.Series(["2026-10-01 09:00:00+00", "2026-10-01 10:00:00.123+00", None]), "new_system", "open_date") == {"+00": 2}
        assert check_offset_labels(pd.Series(["2026-10-01 09:00:00", "2026-10-01 10:00:00.5", ""]), "legacy", "open_dt") == {}

    @pytest.mark.parametrize("values", [
        ["2026-10-01 09:00:00-05", "2026-10-01 10:00:00-05"],          # the City starts writing real Boston offsets
        ["2026-10-01 09:00:00-04:00", "2026-10-01 10:00:00-04:00"],
        ["2026-10-01T14:00:00Z", "2026-10-01T15:00:00Z"],              # ISO UTC
        ["2026-10-01 09:00:00+00", "2026-10-01 10:00:00-05"],          # a mix
        ["2026-10-01 09:00:00+00", "2026-10-01 10:00:00"],             # some values lose the label
        ["2026-10-01 09:00:00", "2026-10-01 10:00:00"],                # all values lose the label
    ])
    def test_new_system_format_change_stops_the_build(self, values):
        with pytest.raises(ClockError, match="changed its timestamp format"):
            check_offset_labels(pd.Series(values), "new_system", "open_date")

    @pytest.mark.parametrize("values", [
        ["2026-10-01 09:00:00+00", "2026-10-01 10:00:00+00"],
        ["2026-10-01 09:00:00", "2026-10-01 10:00:00-05"],
    ])
    def test_legacy_file_gaining_a_label_stops_the_build(self, values):
        with pytest.raises(ClockError, match="unexpected offset labels"):
            check_offset_labels(pd.Series(values), "legacy", "open_dt")

    def test_adapter_refuses_a_new_system_file_with_real_offsets(self, tmp_path):
        path = new_file(tmp_path, [9, 10, 11], label="-05")
        with pytest.raises(ClockError):
            adapt_new_system(path)

    def test_adapter_refuses_a_legacy_file_with_labels(self, tmp_path):
        path = write_csv(tmp_path / "l.csv", LEGACY_COLUMNS, [legacy_row(101000000001, "2026-05-01 09:00:00+00")])
        with pytest.raises(ClockError):
            adapt_legacy(path, "legacy_2026")

    def test_every_timestamp_column_is_checked(self, tmp_path):
        row = new_row("BCS-00000001", "2026-10-01 09:00:00+00", "2026-10-02 09:00:00-05")   # only the close time changed format
        with pytest.raises(ClockError, match="close_date"):
            adapt_new_system(write_csv(tmp_path / "n.csv", NEW_SYSTEM_COLUMNS, [row]))


# ---------------------------------------------------------------------------
# Hour-of-day profile
# ---------------------------------------------------------------------------

class TestClockProfile:
    def test_local_time_passes(self):
        opened = pd.Series(pd.Timestamp("2026-10-01") + pd.to_timedelta(realistic_hours(MIN_ROWS_FOR_PROFILE + 500), unit="h"))
        profile = check_clock_profile(opened, "file")
        assert profile["checked"] and profile["overnight_share"] < 0.08 and 7 <= profile["busiest_hour"] <= 10
        assert profile["estimated_shift_hours"] == 0

    @pytest.mark.parametrize("shift", [-2, -1, 1, 2])
    def test_a_drift_of_an_hour_or_two_in_habits_is_tolerated(self, shift):
        """Over fifteen years the busiest hour moved from 10 am to 8 am. That is behaviour, not a clock fault."""
        hours = (realistic_hours(MIN_ROWS_FOR_PROFILE + 500) + shift) % 24
        opened = pd.Series(pd.Timestamp("2026-10-01") + pd.to_timedelta(hours, unit="h"))
        assert check_clock_profile(opened, "file")["estimated_shift_hours"] == shift

    @pytest.mark.parametrize("shift", [-5, -4, -3, 3, 4, 5, 12])
    def test_a_shift_of_three_hours_or_more_is_caught(self, shift):
        """What would happen if the City switched the file to true UTC (+4 or +5), or re-applied its old conversion (-4 or -5)."""
        hours = (realistic_hours(MIN_ROWS_FOR_PROFILE + 500) + shift) % 24
        opened = pd.Series(pd.Timestamp("2026-10-01") + pd.to_timedelta(hours, unit="h"))
        assert clock_profile(opened)["estimated_shift_hours"] == shift
        with pytest.raises(ClockError, match="different clock"):
            check_clock_profile(opened, "file")

    def test_small_files_are_not_judged(self):
        opened = pd.Series(pd.Timestamp("2026-10-01 03:00:00") + pd.to_timedelta(np.arange(50), unit="m"))
        assert check_clock_profile(opened, "file")["checked"] is False

    def test_adapter_stops_on_a_shifted_new_system_file(self, tmp_path):
        """Same labels as verified, but the digits are now five hours later: only the profile check can notice."""
        path = new_file(tmp_path, realistic_hours(MIN_ROWS_FOR_PROFILE + 200), shift_hours=5)
        with pytest.raises(ClockError, match="different clock"):
            adapt_new_system(path)
        ok = new_file(tmp_path, realistic_hours(MIN_ROWS_FOR_PROFILE + 200), name="ok.csv")
        cases, report = adapt_new_system(ok)
        assert report["clock_profile"]["checked"] and len(cases) == MIN_ROWS_FOR_PROFILE + 200

    def test_checks_can_be_turned_off_only_explicitly(self, tmp_path):
        path = new_file(tmp_path, realistic_hours(MIN_ROWS_FOR_PROFILE + 200), shift_hours=5)
        cases, report = adapt_new_system(path, enforce_clock_checks=False)
        assert report["clock_profile"]["overnight_share"] > 0.12 and len(cases) > 0


# ---------------------------------------------------------------------------
# Legacy closure notes
# ---------------------------------------------------------------------------

class TestNoteAgreement:
    def notes(self, n, shift_hours=0):
        closed = pd.Series(pd.Timestamp("2026-05-01 09:15:30") + pd.to_timedelta(np.arange(n) * 37, unit="m"))
        printed = closed + pd.Timedelta(hours=shift_hours)
        text = pd.Series([f"Case Closed. Closed date : {stamp:%a %b %d %H:%M:%S} EDT {stamp:%Y} Resolved" if i % 2 else
                          f"Case Closed. Closed date : {stamp:%Y-%m-%d %H:%M:%S}.57 Case Noted" for i, stamp in enumerate(printed)])
        return closed, text

    def test_agreeing_notes_pass(self):
        closed, text = self.notes(1500)
        result = check_note_agreement(closed, text, "legacy_2026")
        assert result["checked"] and result["agreement"] == 1.0 and result["notes_with_time"] == 1500

    def test_fraction_of_a_second_does_not_count_as_a_difference(self):
        closed, text = self.notes(1200)
        assert note_agreement(closed + pd.Timedelta(milliseconds=570), text)["agreement"] == 1.0

    @pytest.mark.parametrize("shift", [4, 5, -4, 1])
    def test_a_shifted_close_time_is_caught(self, shift):
        closed, text = self.notes(1500, shift_hours=shift)
        with pytest.raises(ClockError, match="clock has changed"):
            check_note_agreement(closed, text, "legacy_2026")

    def test_too_few_notes_are_not_judged(self):
        closed, text = self.notes(200, shift_hours=5)
        assert check_note_agreement(closed, text, "legacy_2026")["checked"] is False

    def test_adapter_stops_on_a_legacy_file_whose_close_times_moved(self, tmp_path):
        rows = []
        for i in range(1200):
            opened = pd.Timestamp("2026-05-01 08:00:00") + pd.Timedelta(minutes=i * 11)
            closed = opened + pd.Timedelta(hours=3)
            printed = closed + pd.Timedelta(hours=4)            # the note says a time four hours later than the field
            rows.append(legacy_row(101000000000 + i, str(opened), str(closed),
                                   closure_reason=f"Case Closed. Closed date : {printed:%Y-%m-%d %H:%M:%S} Case Resolved"))
        with pytest.raises(ClockError, match="clock has changed"):
            adapt_legacy(write_csv(tmp_path / "l.csv", LEGACY_COLUMNS, rows), "legacy_2026")


# ---------------------------------------------------------------------------
# The alternative reading, used only for the sensitivity analysis
# ---------------------------------------------------------------------------

class TestAlternativeReading:
    def test_utc_reading_converts_to_boston_time(self):
        local, instant, bad = utc_digits_to_local(pd.Series(["2026-07-01 13:00:00+00", "2026-01-15 14:00:00+00"]))
        assert bad == 0
        assert local.tolist() == [pd.Timestamp("2026-07-01 09:00:00"), pd.Timestamp("2026-01-15 09:00:00")]
        assert instant[0] == pd.Timestamp("2026-07-01 13:00:00", tz="UTC")

    def test_adapter_under_each_reading(self, tmp_path):
        path = write_csv(tmp_path / "n.csv", NEW_SYSTEM_COLUMNS, [new_row("BCS-00000001", "2026-11-20 08:15:00+00", "2026-11-21 09:15:00+00")])
        verified, _ = adapt_new_system(path)
        other, report = adapt_new_system(path, clock_reading=TRUE_UTC, enforce_clock_checks=False)
        assert verified["opened_at"].iloc[0] == pd.Timestamp("2026-11-20 08:15:00")
        assert other["opened_at"].iloc[0] == pd.Timestamp("2026-11-20 03:15:00") and report["clock_reading"] == "utc"
        assert other["opened_at_utc"].iloc[0] == pd.Timestamp("2026-11-20 08:15:00", tz="UTC")
        # The duration is the same under both readings: both ends move together.
        assert (verified["closed_at_utc"] - verified["opened_at_utc"]).iloc[0] == (other["closed_at_utc"] - other["opened_at_utc"]).iloc[0]

    def test_alternative_reading_cannot_be_used_with_checks_on(self, tmp_path):
        from b311.dataset import build_cases
        with pytest.raises(ValueError, match="fails the clock checks by design"):
            build_cases(snapshot_id="does-not-matter", new_system_clock=TRUE_UTC, store=None, out_root=tmp_path)
