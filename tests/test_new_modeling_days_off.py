"""Days on which the City works at holiday pace: the named days, and the comparison with their neighbours, on invented counts."""
import numpy as np
import pandas as pd
import pytest

from benchmarks.new_modeling import days_off as do


def test_the_named_days_of_a_year():
    days = do.named_days(2026)
    assert days["Patriots' Day"] == [pd.Timestamp("2026-04-20")] and do.named_days(2027)["Patriots' Day"] == [pd.Timestamp("2027-04-19")]
    assert days["day after Thanksgiving"] == [pd.Timestamp("2026-11-27")] and days["Evacuation Day, 17 March"] == [pd.Timestamp("2026-03-17")]
    assert do.named_days(2024)["Evacuation Day, 17 March"] == []                               # a Sunday
    assert all(d.dayofweek < 5 for dates in days.values() for d in dates)
    federal = set(days["federal holidays (the yardstick)"])
    assert not any(d in federal for name, dates in days.items() if not name.startswith("federal") for d in dates)


def test_a_day_is_compared_on_its_own_mix_of_types():
    monday = pd.Timestamp("2026-04-20")
    rows = [(monday, "pothole", 10, 2), (monday, "sidewalk", 30, 3)]
    for k in do.NEIGHBOURS:
        rows += [(monday + pd.Timedelta(days=k), "pothole", 50, 40), (monday + pd.Timedelta(days=k), "sidewalk", 10, 1), (monday + pd.Timedelta(days=k), "only then", 99, 99)]
    per = pd.DataFrame(rows, columns=["date", "type", "n", "within_24h"]).set_index(["date", "type"])
    gap, n, usual, year = do.against_neighbours(per, [monday], set(), "within_24h")[0]
    assert n == 40 and usual == pytest.approx(10 * 0.8 + 30 * 0.1) and gap == pytest.approx((0.2 - 0.8) * 10 + 0.0) and year == 2026
    assert do.against_neighbours(per, [monday], {monday + pd.Timedelta(days=k) for k in do.NEIGHBOURS}, "within_24h") == []      # no ordinary neighbour, no comparison
