"""Synthetic source-change tests. No operational or research records."""
import pandas as pd
import pytest

from b311 import clock
from b311.features import information_cutoff
from benchmarks.service import filing_clock as example


@pytest.mark.parametrize("season,shift", [("standard", 5), ("daylight", 4)])
def test_same_label_different_information_set(season, shift):
    result = example.compare(example.DATES[season])
    # An independent calculation on the invented 15-past schedule.
    # The previous-day edition changes when noon is crossed. Only the
    # filings before 08:30 can be assigned an outright future cutoff.
    counts = [20 * n for n in example.HOURLY_BLOCKS]
    assert result == {
        "generated_filings": sum(counts),
        "apparent_shift_hours": shift,
        "later_information_cutoff": sum(counts[12 - shift:12]),
        "cutoff_after_true_filing": sum(counts[12 - shift:9]),
        "corrected_cutoff_disagreements": 0,
    }


def test_false_noon_crossing_can_leak_information_despite_unchanged_elapsed_time():
    raw = pd.Series(["2025-01-14T12:15:00+00", "2025-01-14T13:15:00+00"])
    wrong, _ = clock.parse_wall_clock(raw)
    local, instants, bad = clock.utc_digits_to_local(raw)
    assert bad == 0
    assert wrong.diff().iat[1] == instants.diff().iat[1] == pd.Timedelta(hours=1)
    assert information_cutoff(local).iat[0] == pd.Timestamp("2025-01-13 08:30")
    assert information_cutoff(wrong).iat[0] == pd.Timestamp("2025-01-14 08:30")
    assert information_cutoff(local).iat[0] < local.iat[0] < information_cutoff(wrong).iat[0]


def test_elapsed_minutes_survive_both_clock_changes():
    assert example.boundary_examples() == {
        "spring": {"calendar_minutes": 120, "elapsed_minutes": 60},
        "fall": {"calendar_minutes": 0, "elapsed_minutes": 60},
    }


def test_wrong_constant_offset_can_change_access_at_noon_in_summer():
    text = pd.Series(["2025-07-15T16:00:00+00"])
    local, instant, bad = clock.utc_digits_to_local(text)
    assert bad == 0
    minus_five = instant.dt.tz_localize(None) - pd.Timedelta(hours=5)
    assert information_cutoff(local).iat[0] - information_cutoff(minus_five).iat[0] == pd.Timedelta(days=1)


def test_demo_cannot_succeed_if_the_profile_guard_is_not_exercised(monkeypatch):
    monkeypatch.setattr(clock, "MIN_ROWS_FOR_PROFILE", 1000000)
    with pytest.raises(ValueError, match="Generated clock check failed"):
        example.demo()


def test_demo_requires_the_wrong_interpretation_to_fail(monkeypatch):
    monkeypatch.setattr(clock, "check_clock_profile", lambda *args: {"checked": True})
    with pytest.raises(ValueError, match="wrong interpretation passed"):
        example.demo()
