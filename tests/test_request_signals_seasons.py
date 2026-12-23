"""The seasonal study: who is inside the window, which winter a request belongs to, and how far into it. Invented dates only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.request_signals import report_fields, seasons


def days(*texts):
    return pd.Series(pd.to_datetime(list(texts)))


def test_the_window_runs_from_15_november_to_31_march_both_included():
    opened = days("2023-11-14 23:59", "2023-11-15 00:00", "2023-12-31 12:00", "2024-01-01 00:00", "2024-02-29 08:00", "2024-03-31 23:59", "2024-04-01 00:00", "2024-07-04 10:00")
    assert seasons.in_window(opened).tolist() == [False, True, True, True, True, True, False, False]


def test_january_belongs_to_the_winter_that_began_the_year_before():
    opened = days("2023-11-20", "2024-01-10", "2024-03-31", "2024-06-01", "2024-07-01", "2024-11-15")
    assert seasons.winter_of(opened).tolist() == [2023, 2023, 2023, 2023, 2024, 2024]
    assert seasons.period_of(opened).tolist() == ["winter 2023 to 2024", "winter 2023 to 2024", "winter 2023 to 2024", "between the winters, 2024",
                                                 "between the winters, 2024", "winter 2024 to 2025"]


def test_weeks_are_counted_from_the_day_the_window_opened_that_winter():
    opened = days("2023-11-15 09:00", "2023-11-21 23:00", "2023-11-22 00:10", "2024-01-10 12:00", "2024-03-31 12:00", "2024-05-01 12:00")
    weeks = seasons.weeks_into_window(opened)
    assert weeks[:3].tolist() == [0.0, 0.0, 1.0] and weeks[3] == 8.0 and weeks[4] == 19.0 and np.isnan(weeks[5])
    bands = [label for low, high, label in seasons.WEEK_BANDS for week in (0, 1, 2, 3, 4, 7, 8, 19) if low <= week < high]
    assert bands == ["weeks 1 and 2"] * 2 + ["weeks 3 and 4"] * 2 + ["weeks 5 to 8"] * 2 + ["week 9 and later"] * 2


def test_the_monthly_table_counts_only_requests_watched_long_enough():
    from types import SimpleNamespace

    from b311.target import CLOSED, STILL_OPEN

    cases = pd.DataFrame({"service_raw": ["Illegal Graffiti"] * 4 + ["Pothole"], "opened_at": pd.to_datetime(["2023-01-05", "2023-01-06", "2023-01-07", "2023-07-01", "2023-01-05"])})
    outcomes = pd.DataFrame({"time_days": [2.0, 20.0, 5.0, 1.0, 1.0], "state": [CLOSED, CLOSED, STILL_OPEN, CLOSED, CLOSED], "follow_up_days": [400.0, 400.0, 5.0, 400.0, 400.0]})
    table = seasons.by_month(SimpleNamespace(cases=cases, outcomes=outcomes), ["Illegal Graffiti"]).set_index("month_opened")
    assert list(table.index) == [1, 7] and set(table["service"]) == {"Illegal Graffiti"}
    assert table.loc[1, "requests_watched_7_days"] == 2 and table.loc[1, "closed_within_7_days"] == 0.5          # the request watched for five days is not counted
    assert table.loc[1, "closed_within_30_days"] == 1.0 and table.loc[7, "closed_within_7_days"] == 1.0


@pytest.mark.parametrize("name", ["by_month", "scores", "by_winter", "start_of_window"])
def test_every_table_of_the_study_is_classified(name):
    assert f"seasons/{name}.csv" in report_fields.REGISTRY
    assert "seasons" in report_fields.LEDGER
