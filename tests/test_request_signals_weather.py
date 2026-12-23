"""The weather split reads only the day before a request, and a gap in the source is never a dry day."""
import numpy as np
import pandas as pd

from benchmarks.request_signals import weather


def rain_for(days: dict) -> pd.Series:
    return pd.Series(days, dtype="float64").rename(index=pd.Timestamp).sort_index()


BASE = {"2026-10-28": 0.0, "2026-10-29": 0.4, "2026-10-30": 0.0, "2026-10-31": 0.02, "2026-11-01": 0.0, "2026-11-02": 0.9, "2026-11-03": 0.0,
        "2026-11-04": 0.0, "2026-11-05": 0.3, "2026-11-06": 0.0, "2026-11-07": 0.0, "2026-11-08": 0.0}


def test_wet_yesterday_reads_the_day_before():
    opened = pd.to_datetime(["2026-10-30 09:00", "2026-10-31 09:00", "2026-11-01 09:00"])
    assert weather.wet_yesterday(rain_for(BASE), opened).tolist() == [1, 0, 0]      # 0.4 the day before, then 0.0, then 0.02 (below a tenth)


def test_nothing_from_the_day_of_the_request_or_later_changes_the_filing_time_split():
    opened = pd.to_datetime(["2026-10-30 00:05", "2026-10-30 23:55", "2026-11-03 12:00"])
    before = weather.wet_yesterday(rain_for(BASE), opened)
    later = dict(BASE)
    for day in ("2026-10-30", "2026-10-31", "2026-11-03", "2026-11-04", "2026-11-05"):      # the request days themselves and days after
        later[day] = 5.0
    assert weather.wet_yesterday(rain_for(later), opened).tolist() == before.tolist()
    earlier = dict(BASE)
    earlier["2026-10-29"] = 0.0                                                             # the day before the first two requests
    assert weather.wet_yesterday(rain_for(earlier), opened).tolist() == [0, 0, 1]


def test_the_ceilings_do_read_the_future_and_are_named_as_such():
    opened = pd.to_datetime(["2026-11-01 09:00"])
    assert weather.wet_next_day(rain_for(BASE), opened).tolist() == [1]                     # 0.9 inches falls the next day
    assert weather.wet_yesterday(rain_for(BASE), opened).tolist() == [0]
    assert "ORACLE" in weather.wet_next_day.__doc__ and "ORACLE" in weather.wet_week_ahead.__doc__
    assert "ORACLE" not in weather.wet_yesterday.__doc__


def test_week_ahead_counts_wet_days_in_three_classes():
    opened = pd.to_datetime(["2026-11-02 08:00", "2026-10-29 08:00"])
    # From 2 Nov: wet on the 2nd and the 5th, two wet days, the middle class. From 29 Oct: the 29th and 2 Nov, also two.
    assert weather.wet_week_ahead(rain_for(BASE), opened).tolist() == [1, 1]
    soaked = {day: 1.0 for day in BASE}
    assert weather.wet_week_ahead(rain_for(soaked), pd.to_datetime(["2026-10-29 08:00"])).tolist() == [2]
    dry = {day: 0.0 for day in BASE}
    assert weather.wet_week_ahead(rain_for(dry), pd.to_datetime(["2026-10-29 08:00"])).tolist() == [0]


def test_a_day_the_source_does_not_have_is_unknown_and_never_dry():
    gap = dict(BASE)
    del gap["2026-10-29"]
    opened = pd.to_datetime(["2026-10-30 09:00"])
    assert weather.wet_yesterday(rain_for(gap), opened).tolist() == [weather.UNKNOWN]
    assert weather.wet_next_day(rain_for(BASE), pd.to_datetime(["2026-11-08 09:00"])).tolist() == [weather.UNKNOWN]      # 9 Nov is past the file
    assert weather.wet_week_ahead(rain_for(BASE), pd.to_datetime(["2026-11-05 09:00"])).tolist() == [weather.UNKNOWN]
    assert weather.wet_yesterday(rain_for({}), opened).tolist() == [weather.UNKNOWN]                                      # the source is down


def test_the_unknown_class_is_counted_on_its_own():
    level = weather.as_level("wet yesterday", np.array([0, 1, weather.UNKNOWN, 1]), 2)
    assert level.code.tolist() == [0, 1, 2, 1] and level.size == 3


def test_the_hour_repeated_when_clocks_go_back_stays_on_its_calendar_day():
    # 1 November 2026: 01:30 happens twice in Boston. The request's wall-clock day is still 1 November, and the day before is 31 October.
    opened = pd.to_datetime(["2026-11-01 01:30", "2026-11-01 23:59", "2026-11-02 00:00"])
    assert weather.wet_yesterday(rain_for(BASE), opened).tolist() == [0, 0, 0]
    wet_eve = dict(BASE)
    wet_eve["2026-10-31"] = 0.5
    assert weather.wet_yesterday(rain_for(wet_eve), opened).tolist() == [1, 1, 0]


def test_a_reading_that_cannot_be_read_is_dropped_so_it_becomes_unknown(tmp_path):
    path = tmp_path / "daily.csv"
    path.write_text('"STATION","DATE","AWND","PRCP","SNOW","TMAX","TMIN"\n"X","2026-10-29","5.0","0.40","0.0","60","50"\n'
                    '"X","2026-10-30","5.0","","0.0","61","49"\n"X","2026-10-31","5.0","T","0.0","61","49"\n', encoding="utf-8")
    rain = weather.load_daily(path)
    assert list(rain.index.strftime("%Y-%m-%d")) == ["2026-10-29"]
    opened = pd.to_datetime(["2026-10-30 10:00", "2026-10-31 10:00"])
    assert weather.wet_yesterday(rain, opened).tolist() == [1, weather.UNKNOWN]
