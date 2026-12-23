"""Bounds on closing shares when the City's file leaves requests out. Every request here is invented."""
import numpy as np
import pandas as pd
import pytest

from b311.config import FINAL_HOLDOUT_START
from benchmarks.request_signals import common
from benchmarks.request_signals import missing_requests as mr


def times(*texts):
    return pd.Series([pd.Timestamp(text) for text in texts])


def test_the_three_readings_are_ordered_and_a_late_update_is_not_a_closure_within_the_horizon():
    requested = times("2026-10-01 12:00", "2026-10-01 12:00", "2026-10-01 12:00", "2026-10-01 12:00")
    status = pd.Series(["closed", "closed", "open", "closed"])
    updated = times("2026-10-01 18:00",      # closed six hours later
                    "2026-10-20 12:00",      # closed, last touched 19 days later
                    "2026-10-02 12:00",      # still open, touched the next day
                    "2026-10-08 12:00")      # closed exactly seven days later
    reading = mr.open311_readings(requested, status, updated, horizon_days=7.0)
    assert reading["pessimistic"].tolist() == [False, False, False, False]
    assert reading["point"].tolist() == [True, False, False, True]
    assert reading["optimistic"].tolist() == [True, True, False, True]
    assert (reading["pessimistic"] <= reading["point"]).all() and (reading["point"] <= reading["optimistic"]).all()
    assert mr.open311_readings(requested, status, updated, horizon_days=1.0)["point"].tolist() == [True, False, False, False]


def test_an_open_request_is_never_read_as_closed_whatever_its_last_update():
    reading = mr.open311_readings(times("2026-10-01 12:00"), pd.Series(["open"]), times("2026-10-01 12:05"), 30.0)
    assert not reading["point"][0] and not reading["optimistic"][0]


def test_follow_up_ends_at_midnight_in_boston_which_is_five_in_the_morning_utc_in_november():
    assert pd.Timestamp(FINAL_HOLDOUT_START) == pd.Timestamp("2026-11-23 00:00")
    assert mr.development_end_utc() == pd.Timestamp("2026-11-23 05:00")
    follow = mr.open311_follow_up_days(times("2026-11-16 05:00", "2026-11-16 05:00:01", "2026-10-24 04:00"))
    assert follow[0] == pytest.approx(7.0)
    assert follow[1] < 7.0                                   # one second short of seven days: it does not count for the 7-day answer
    # 24 October is still summer time: midnight in Boston is 04:00 UTC, and the clocks go back on 1 November, so 30 days and one hour
    assert follow[2] == pytest.approx(30.0 + 1 / 24)


def test_a_request_too_young_for_a_horizon_is_left_out_by_its_filing_time_alone():
    requested = times("2026-11-20 12:00", "2026-11-10 12:00")
    follow = mr.open311_follow_up_days(requested)
    assert (follow >= 7.0).tolist() == [False, True]         # nothing about how either ended decides this


def one_day(n_file, closed_file, n_missing, closed_missing, day="d1", weight=1.0):
    day_f = np.array([day] * n_file); w_f = np.full(n_file, weight)
    closed_f = np.array([1.0] * closed_file + [0.0] * (n_file - closed_file))
    day_m = np.array([day] * n_missing); w_m = np.full(n_missing, weight)
    point = np.array([True] * closed_missing + [False] * (n_missing - closed_missing))
    readings = {"pessimistic": np.zeros(n_missing, dtype=bool), "point": point, "optimistic": np.ones(n_missing, dtype=bool)}
    return day_f, w_f, closed_f, day_m, w_m, readings


def test_bounds_by_hand():
    # 90 requests in the file, 72 closed: 80%. 10 more exist that the file leaves out, 2 of them closed.
    row = mr.bounds_row(*one_day(90, 72, 10, 2), days=np.array(["d1"]), n_resamples=50)
    assert row["closed_share_file"] == pytest.approx(0.80)
    assert row["share_missing"] == pytest.approx(0.10)
    assert row["closed_share_missing_point"] == pytest.approx(0.20)
    assert row["closed_share_both_point"] == pytest.approx(74 / 100)
    assert row["closed_share_both_pessimistic"] == pytest.approx(72 / 100)
    assert row["closed_share_both_optimistic"] == pytest.approx(82 / 100)
    assert row["gap_points_point"] == pytest.approx(6.0)            # the file says 80%, the truth under this reading is 74%
    assert row["gap_points_pessimistic"] == pytest.approx(8.0)
    assert row["gap_points_optimistic"] == pytest.approx(-2.0)      # only if every missing request had been closed would the file be too low
    assert row["gap_points_pessimistic"] >= row["gap_points_point"] >= row["gap_points_optimistic"]


def test_no_missing_requests_means_no_gap():
    row = mr.bounds_row(*one_day(50, 30, 0, 0), days=np.array(["d1"]), n_resamples=20)
    assert row["share_missing"] == 0.0
    for reading in ("pessimistic", "point", "optimistic"):
        assert row[f"gap_points_{reading}"] == pytest.approx(0.0)


def test_weights_of_the_sample_design_are_used():
    # day a stands for 10 days and is all closed, day b stands for 1 day and is all open, in the file. Nothing is missing.
    day_f = np.array(["a"] * 5 + ["b"] * 5); w_f = np.array([10.0] * 5 + [1.0] * 5); closed_f = np.array([1.0] * 5 + [0.0] * 5)
    empty = {r: np.zeros(0, dtype=bool) for r in ("pessimistic", "point", "optimistic")}
    row = mr.bounds_row(day_f, w_f, closed_f, np.array([], dtype=object), np.array([]), empty, days=np.array(["a", "b"]), n_resamples=20)
    assert row["closed_share_file"] == pytest.approx(50 / 55)


def test_the_interval_comes_from_whole_days_and_contains_the_point_estimate():
    parts = [one_day(90, 72, 10, 2, day=f"d{i}") for i in range(7)] + [one_day(95, 80, 5, 4, day=f"e{i}") for i in range(7)]
    joined = [np.concatenate([p[k] for p in parts]) for k in range(5)]
    readings = {r: np.concatenate([p[5][r] for p in parts]) for r in ("pessimistic", "point", "optimistic")}
    days = np.array([f"d{i}" for i in range(7)] + [f"e{i}" for i in range(7)])
    row = mr.bounds_row(*joined, readings, days=days, n_resamples=500, seed=1)
    assert row["gap_low_point"] <= row["gap_points_point"] <= row["gap_high_point"]
    assert row["gap_low_point"] > 0                                 # every day has a positive gap, so no resample of days can remove it


def test_what_if_more_requests_exist_in_neither_source():
    assert mr.what_if_neither(0.74, 0.0, 0.0) == pytest.approx(0.74)
    assert mr.what_if_neither(0.74, 0.05, 0.0) == pytest.approx(0.703)          # five in a hundred unseen and never closed
    assert mr.what_if_neither(0.74, 0.05, 0.74) == pytest.approx(0.74)          # unseen requests that close like the rest change nothing
    assert mr.what_if_neither(0.74, 0.05, 0.0) < mr.what_if_neither(0.74, 0.02, 0.0)


def test_case_numbers_are_counted_and_a_gap_is_reported_as_a_gap():
    usage = mr.number_usage(np.array([100, 101, 105]), np.array([101, 103]))
    assert usage == {"numbers_spanned": 6, "in_file": 3, "in_open311_only": 1, "in_neither": 2, "share_in_neither": pytest.approx(2 / 6)}
    assert mr.number_usage(np.array([]), np.array([]))["numbers_spanned"] == 0


def test_the_script_reads_no_description_and_makes_no_call():
    source = open(mr.__file__, encoding="utf-8").read()
    assert "description_redacted" not in source
    assert "Open311Client" not in source and "open311 import" not in source


def test_how_a_request_looks_in_open311():
    requested = times("2026-10-01 12:00", "2026-10-01 12:00", "2026-10-01 12:00")
    status = pd.Series(["open", "closed", "closed"])
    updated = times("2026-10-05 12:00", "2026-10-02 12:00", "2026-10-20 12:00")
    assert mr.open311_look(requested, status, updated, 7.0).tolist() == [0, 1, 2]
    assert mr.open311_look(requested, status, updated, 30.0).tolist() == [0, 1, 1]


def test_the_calibrated_reading_takes_its_rates_from_requests_in_both_sources():
    # 40 requests look closed-in-time, the file says 30 of them were closed (the other 10 were hand-offs): 0.75
    # 40 look closed-later, the file says 10 were closed in time and touched again afterwards: 0.25
    # 40 are open today, none closed
    look = np.array([1] * 40 + [2] * 40 + [0] * 40)
    truth = np.array([True] * 30 + [False] * 10 + [True] * 10 + [False] * 30 + [False] * 40)
    rates = mr.calibrated_rates(look, truth, np.ones(120))
    assert rates.tolist() == pytest.approx([0.0, 0.75, 0.25])
    # the readings are then ordered: nothing closed, the calibrated share, everything closed today
    missing_look = np.array([0, 1, 2, 2])
    assert rates[missing_look].tolist() == pytest.approx([0.0, 0.75, 0.25, 0.25])


def test_a_service_with_too_few_requests_borrows_the_rate_of_all_services():
    pooled = np.array([0.01, 0.9, 0.3])
    look = np.array([1] * 40 + [2] * 5 + [0] * 3)
    truth = np.array([True] * 20 + [False] * 20 + [True] * 5 + [False] * 3)
    rates = mr.calibrated_rates(look, truth, np.ones(48), fallback=pooled)
    assert rates[1] == pytest.approx(0.5)              # 40 requests: the service's own rate
    assert rates[2] == pytest.approx(0.3)              # 5 requests: borrowed
    assert rates[0] == pytest.approx(0.01)             # 3 requests: borrowed


def test_the_floor_for_requests_in_neither_source():
    # The second list holds 900 of the first list's 1,000 requests, so it misses one in ten. The first list misses 50 of the
    # second list's 950. If the two gaps are unrelated, one in ten of those 50 is in neither: 100 * 50 / 900.
    assert mr.in_neither_if_independent(only_first=100, only_second=50, in_both=900) == pytest.approx(100 * 50 / 900)
    assert mr.in_neither_if_independent(0, 271, 5873) == 0.0                 # a list that misses nothing of the other implies nothing unseen
    assert np.isnan(mr.in_neither_if_independent(5, 5, 0))                   # no overlap: nothing can be said


def test_a_count_from_one_to_ten_is_not_written_and_zero_is():
    table = pd.DataFrame({"service": ["a", "b", "c"], "open311_only": [0, 3, 45], "share": [0.0, 0.02, 0.04]})
    masked = common.mask_small_counts(table, {"open311_only": ["share"]})
    assert masked["open311_only"].tolist() == [0, "under 11", 45]
    assert masked["share"].iloc[0] == 0.0 and np.isnan(masked["share"].iloc[1]) and masked["share"].iloc[2] == 0.04
    assert table["open311_only"].tolist() == [0, 3, 45]                      # the table it was given is left as it was
