"""Tests for the operations side of the request-signals research: recent pace, kinds of place, and changes between two copies of the City's file.

All cases, places and case numbers are invented.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b311.adapters import adapt_new_system
from b311.asof import cutoff_to_utc
from b311.raw_schema import NEW_SYSTEM_COLUMNS
from b311.target import CLOSED
from benchmarks.next_model.tracking import utc_ns
from benchmarks.request_signals import city_file_changes, operations, pace, place
from tests.test_adapters import new_row, write_csv
from tests.test_request_signals_counting import END, FIRST_TEST_DAY, build, make_rows
from tests.test_target_and_features import stamp

T = pd.Timestamp
HOUR = 3_600_000_000_000


@pytest.fixture(scope="module")
def prep(tmp_path_factory):
    return build(tmp_path_factory.mktemp("pace"), make_rows())


@pytest.fixture(scope="module")
def rows(prep):
    opened = prep.cases["opened_at"]
    return np.flatnonzero(((opened >= FIRST_TEST_DAY) & (opened < END)).to_numpy())


# ---------------------------------------------------------------------------
# Recent pace
# ---------------------------------------------------------------------------

def by_hand(prep, row: int, known_ns: int) -> dict:
    """The same numbers counted the slow and obvious way, for one request."""
    cases = prep.cases
    same = (cases["service_raw"] == cases["service_raw"].iloc[row]).to_numpy()
    opened = utc_ns(cases["opened_at_utc"])[same]
    state = prep.outcomes["state"].to_numpy()[same]
    lasted = np.rint(prep.outcomes["time_days"].to_numpy()[same] * 24 * HOUR).astype("int64")
    closed = np.where(state == CLOSED, np.maximum(utc_ns(cases["closed_at_utc"])[same], opened), np.iinfo("int64").max)
    out = {}
    for name, hours in pace.PACE_HORIZONS.items():
        window = (opened >= known_ns - hours * HOUR - 24 * HOUR) & (opened < known_ns - hours * HOUR)
        quick = window & (state == CLOSED) & (lasted <= hours * HOUR)
        out[name] = quick.sum() / window.sum() if window.sum() >= 5 else np.nan
    out["arrivals_4h"] = int(((opened >= known_ns - 4 * HOUR) & (opened < known_ns)).sum())
    out["arrivals_24h"] = int(((opened >= known_ns - 24 * HOUR) & (opened < known_ns)).sum())
    out["closures_4h"] = int(((closed >= known_ns - 4 * HOUR) & (closed < known_ns)).sum())
    out["closures_24h"] = int(((closed >= known_ns - 24 * HOUR) & (closed < known_ns)).sum())
    recent = (opened >= known_ns - 7 * 24 * HOUR) & (opened < known_ns)
    out["open_recent"] = int((recent & ~(closed < known_ns)).sum())
    return out


@pytest.mark.parametrize("clock", ["live", "city_file"])
def test_pace_equals_a_count_by_hand(prep, rows, clock):
    known = pace.known_at_live(prep, rows, 15) if clock == "live" else pace.known_at_city_file(prep, rows)
    table = pace.pace_features(prep, rows, known)
    assert list(table.columns) == pace.FEATURES and len(table) == len(rows)
    for i in list(range(0, len(rows), 37))[:40]:
        expected = by_hand(prep, rows[i], int(known[i]))
        for name, value in expected.items():
            got = table[name].iloc[i]
            assert (np.isnan(got) and np.isnan(value)) or got == pytest.approx(value), (name, i)
    assert table["pace_4h"].notna().mean() > 0.5 and table["pace_4h"].dropna().between(0, 1).all()


def test_the_city_file_clock_is_the_products_own_cutoff(prep, rows):
    known = pace.known_at_city_file(prep, rows)
    opened = prep.cases["opened_at"].iloc[rows].reset_index(drop=True)
    for i in (0, len(rows) // 2, len(rows) - 1):
        moment = opened.iloc[i]
        day = moment.normalize()
        expected = day + pd.Timedelta(hours=8, minutes=30) if moment >= day + pd.Timedelta(hours=12) else day - pd.Timedelta(days=1) + pd.Timedelta(hours=8, minutes=30)
        assert known[i] == cutoff_to_utc(expected).value
    assert (known < utc_ns(prep.cases["opened_at_utc"])[rows]).all()                 # every cutoff lies before the request
    late = pace.known_at_city_file(prep, rows, extra_days=1)
    assert ((known - late) // HOUR).min() >= 23 and ((known - late) // HOUR).max() <= 25   # a missed publication: one day older, 23 or 25 hours on clock-change days


def test_nothing_recorded_at_or_after_the_cutoff_can_change_a_pace_number(tmp_path, prep, rows):
    """Rewrite the world from a moment on. Every number whose cutoff lies at or before that moment must stay the same."""
    change = T("2026-10-05 08:30")
    other = build(tmp_path, make_rows(change_after=change))
    change_ns = cutoff_to_utc(change).value
    known = pace.known_at_live(prep, rows, 15)
    before = np.flatnonzero(known <= change_ns)
    keys = prep.cases["case_id"].iloc[rows[before]].tolist()
    position = {k: i for i, k in enumerate(other.cases["case_id"].tolist())}
    kept = [i for i, k in enumerate(keys) if k in position]
    assert len(kept) > 100
    mine = pace.pace_features(prep, rows[before][kept], known[before][kept])
    theirs = pace.pace_features(other, np.array([position[keys[i]] for i in kept]), known[before][kept])
    pd.testing.assert_frame_equal(mine, theirs)
    # and it is a real rewrite: a number computed after the change does differ
    after = np.flatnonzero(known > change_ns + 2 * 24 * HOUR)[:50]
    same_cases = [i for i in after if prep.cases["case_id"].iloc[rows[i]] in position]
    assert not same_cases                                                                    # those requests do not exist in the other world at all


def test_a_feed_outage_makes_the_numbers_older_not_wrong(prep, rows):
    """After a missed publication the numbers are those of the day before: still counted only from what was published."""
    known = pace.known_at_city_file(prep, rows, extra_days=1)
    stale = pace.pace_features(prep, rows, known)
    for i in list(range(0, len(rows), 53))[:20]:
        expected = by_hand(prep, rows[i], int(known[i]))
        for name, value in expected.items():
            got = stale[name].iloc[i]
            assert (np.isnan(got) and np.isnan(value)) or got == pytest.approx(value), (name, i)
    two_days = pace.known_at_city_file(prep, rows, extra_days=2)
    assert (two_days < known).all() and (known < pace.known_at_city_file(prep, rows)).all()


# ---------------------------------------------------------------------------
# Kinds of place
# ---------------------------------------------------------------------------

SQUARE = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]])
HOLE = np.array([[4.0, 4.0], [6.0, 4.0], [6.0, 6.0], [4.0, 6.0], [4.0, 4.0]])


def test_a_point_is_inside_a_ring_or_it_is_not():
    lon = np.array([5.0, 1.0, 11.0, -1.0, 5.0, 9.99]); lat = np.array([5.0, 9.0, 5.0, 5.0, 12.0, 0.01])
    assert place.inside_ring(lon, lat, SQUARE).tolist() == [True, True, False, False, False, True]
    assert place.inside_ring(lon, lat, HOLE).tolist() == [True, False, False, False, False, False]


def test_locating_points_respects_holes_missing_points_and_the_first_match():
    features = [{"properties": {"TypeLong": "Park"}, "geometry": {"type": "Polygon", "coordinates": [SQUARE.tolist(), HOLE.tolist()]}},
                {"properties": {"TypeLong": "Square"}, "geometry": {"type": "MultiPolygon", "coordinates": [[(SQUARE + 20).tolist()], [(SQUARE + 40).tolist()]]}},
                {"properties": {"TypeLong": "Line"}, "geometry": {"type": "LineString", "coordinates": [[0, 0], [1, 1]]}}]
    lon = np.array([1.0, 5.0, 25.0, 45.0, 100.0, np.nan]); lat = np.array([1.0, 5.0, 25.0, 45.0, 100.0, 1.0])
    got = place.locate(lon, lat, features, lambda f: f["properties"]["TypeLong"])
    assert got.tolist() == ["Park", None, "Square", "Square", None, None]              # the point in the hole is in no park


def test_collection_labels_are_read_as_weekdays():
    assert operations.collection_days("MTH") == [0, 3] and operations.collection_days("TF") == [1, 4]
    assert operations.collection_days("TH") == [3] and operations.collection_days("T") == [1] and operations.collection_days("W") == [2]
    assert operations.collection_days("TH5") == [3] and operations.collection_days("MF") == [0, 4]
    assert operations.collection_days(None) == [] and operations.collection_days("") == []


def test_days_until_collection_count_from_the_day_of_filing():
    opened = pd.Series(pd.to_datetime(["2026-11-16 09:00", "2026-11-17 09:00", "2026-11-18 23:00", "2026-11-20 09:00", "2026-11-22 09:00", "2026-11-16 09:00"]))
    labels = pd.Series(["MTH", "MTH", "MTH", "MTH", "TF", None])     # Monday, Tuesday, Wednesday, Friday, Sunday
    assert operations.days_until_collection(labels, opened).tolist() == [0, 2, 1, 3, 2, -1]


# ---------------------------------------------------------------------------
# Two copies of the City's file
# ---------------------------------------------------------------------------

def test_changes_between_two_copies_are_counted_field_by_field(tmp_path):
    def copy(name, rows):
        cases, _ = adapt_new_system(write_csv(tmp_path / name, NEW_SYSTEM_COLUMNS, rows), enforce_clock_checks=False)
        return cases
    filler = [new_row(f"BCS-{1000 + i:08d}", stamp(T("2026-12-01 09:00") + pd.Timedelta(hours=i)), stamp(T("2026-12-02 09:00") + pd.Timedelta(hours=i)),
                      service_name="Pothole", case_topic="Pothole") for i in range(30)]
    day1 = filler + [
        new_row("BCS-00000001", stamp("2026-12-21 10:00"), "", service_name="Other", case_topic="Other", assigned_team="Boston 311"),
        new_row("BCS-00000002", stamp("2026-12-21 11:00"), "", service_name="Litter & Debris", case_topic="Litter & Debris", assigned_team="PWD Highway (BEAM)"),
        new_row("BCS-00000003", stamp("2026-12-10 11:00"), "", service_name="Pothole", case_topic="Pothole"),
        new_row("BCS-00000004", stamp("2026-12-22 08:00"), "", service_name="Pothole", case_topic="Pothole"),
    ]
    day2 = filler + [
        new_row("BCS-00000001", stamp("2026-12-21 10:00"), "", service_name="Illegal Parking", case_topic="Illegal Parking", assigned_team="BTD Parking"),
        new_row("BCS-00000002", stamp("2026-12-21 11:00"), stamp("2026-12-22 15:00"), service_name="Litter & Debris", case_topic="Litter & Debris",
                assigned_team="PWD Highway (BEAM)"),
        new_row("BCS-00000004", stamp("2026-12-22 08:00"), "", service_name="Pothole", case_topic="Pothole"),
        new_row("BCS-00000005", stamp("2026-12-21 20:00"), "", service_name="Pothole", case_topic="Pothole"),     # should have been in the first copy
        new_row("BCS-00000006", stamp("2026-12-23 07:00"), "", service_name="Pothole", case_topic="Pothole"),     # simply new
    ]
    tables = city_file_changes.changes(copy("one.csv", day1), copy("two.csv", day2))
    presence = tables["presence"].set_index("what")["cases"]
    assert presence["in both"] == 33 and presence["in the earlier copy and gone from the later"] == 1
    assert presence["new in the later copy, opened before the earlier copy ends"] == 1
    assert presence["new in the later copy, opened after the earlier copy ends"] == 1
    assert presence["open on the earlier day, closed on the later"] == 1 and presence["closed on the earlier day, open on the later"] == 0
    fields = tables["fields"].set_index(["field", "cases"])
    assert fields.loc[("service", "all cases"), "changed"] == 1 and fields.loc[("team", "open on the earlier day"), "changed"] == 1
    # three cases were open and under a day old when the first copy ended: one of them changed its service
    assert fields.loc[("service", "open, under 1 day"), "n"] == 3 and fields.loc[("service", "open, under 1 day"), "changed"] == 1
    assert fields.loc[("service", "open, 1 to 3 days"), "changed"] == 0
    assert fields.loc[("channel", "all cases"), "changed"] == 0 and fields.loc[("opening time", "all cases"), "changed"] == 0
    moves = tables["service_moves"]
    assert moves[["from", "to", "cases"]].values.tolist() == [["Other", "Illegal Parking", 1]]
    assert tables["late_summary"]["late_arrivals"].iloc[0] == 1


# ---------------------------------------------------------------------------
# The description pilot's building blocks, on invented sentences
# ---------------------------------------------------------------------------

from benchmarks.request_signals import text_pilot


def test_a_rule_fires_on_the_fact_and_not_on_its_denial():
    text = pd.Series([
        "van parked in the bike lane again",
        "car is not blocking the hydrant but it is on the crosswalk",
        "no hydrant here, resident permit spot taken by a car without a sticker",
        "double-parked truck, please ticket",
        "",
    ])
    flags = text_pilot.keyword_flags(text, text_pilot.RULES["Illegal Parking"])
    assert flags["bike lane"].tolist() == [True, False, False, False, False]
    assert flags["hydrant"].tolist() == [False, False, False, False, False]          # both mentions are denials
    assert flags["crosswalk"].tolist() == [False, True, False, False, False]
    assert flags["resident permit"].tolist() == [False, False, True, False, False]
    assert flags["double parked"].tolist() == [False, False, False, True, False]
    assert flags["asks for a ticket or tow"].tolist() == [False, False, False, True, False]


def test_the_same_sentence_with_another_plate_is_the_same_text():
    a = text_pilot.normalise(pd.Series(["Vehicle in bike lane, plate [plate]. Report 12 of 40.", "vehicle in BIKE lane plate [plate] report 7 of 9", "something else"]))
    assert a.iloc[0] == a.iloc[1] and a.iloc[0] != a.iloc[2] and "plate" in a.iloc[0] and "[" not in a.iloc[0]


def test_a_model_that_saw_one_outcome_falls_back_to_its_share():
    x = np.arange(6, dtype=float).reshape(-1, 1)
    assert text_pilot.fit_predict(x, np.ones(6), x[:2]).tolist() == [1.0, 1.0]
    p = text_pilot.fit_predict(x, np.array([0, 0, 0, 1, 1, 1]), np.array([[0.0], [5.0]]))
    assert p[0] < 0.5 < p[1]


def test_the_day_block_interval_resamples_days_not_requests():
    day = np.repeat(np.arange(8), 50)
    rng = np.random.default_rng(0)
    diff = np.repeat(rng.normal(0.0, 1.0, 8), 50)             # every request of a day shares the day's difference
    low, high = text_pilot.day_block_interval(diff, day)
    naive = 1.96 * diff.std() / np.sqrt(len(diff))
    assert (high - low) / 2 > 3 * naive                       # far wider than an interval that treats 400 requests as independent
    assert np.isnan(text_pilot.day_block_interval(diff[:100], day[:100])[0])     # two days are too few to resample


# ---------------------------------------------------------------------------
# Repeat incidents, requests with no point, and when the daily file first shows a request
# ---------------------------------------------------------------------------

from benchmarks.request_signals import horizons


def test_a_second_report_of_the_same_spot_within_a_day_is_a_repeat():
    hour = 3_600_000_000_000
    service = np.array(["Illegal Parking", "Illegal Parking", "Illegal Parking", "Litter & Debris", "Illegal Parking", "Illegal Parking", "Illegal Parking"], dtype=object)
    opened = np.array([0, 2, 30, 3, 31, 4, 5]) * hour
    lon = np.array([-71.0600, -71.0601, -71.0600, -71.0600, -71.0600, -71.0700, np.nan])
    lat = np.array([42.3600, 42.3600, 42.3600, 42.3600, 42.3600, 42.3600, 42.3600])
    got = place.repeats(service, opened, lon, lat)
    # the first report is never a repeat; 10 metres away two hours later is; the same spot 30 hours later is not (but an hour after that it is);
    # another service at the same spot is not; 800 metres away is not; a request with no point is never one
    assert got.tolist() == [False, True, False, False, True, False, False]


def test_requests_are_judged_in_time_order_whatever_order_they_come_in():
    hour = 3_600_000_000_000
    service = np.array(["A", "A"], dtype=object)
    lon = np.array([-71.06, -71.06]); lat = np.array([42.36, 42.36])
    assert place.repeats(service, np.array([5, 1]) * hour, lon, lat).tolist() == [True, False]      # the later one is the repeat, though it is listed first


def test_the_daily_file_shows_a_request_at_the_next_publication_after_its_cutoff():
    opened = pd.Series(pd.to_datetime(["2026-11-17 08:29", "2026-11-17 08:31", "2026-11-17 23:00", "2026-11-18 00:10", "2026-11-17 09:48"]))
    got = horizons.hours_to_first_sight(opened)
    assert got == pytest.approx([1 + 19 / 60, 25 + 17 / 60, 10.8, 9 + 38 / 60, 24.0])
    assert (got > 0).all() and got.max() < 25.5                                                   # never before it was filed, never more than a day and a half


def test_the_day_by_day_table_is_what_the_collector_recorded_and_small_counts_are_held_back(tmp_path):
    from benchmarks.request_signals import common, report_fields
    from benchmarks.request_signals.prospective import data

    def entry(day, file, compared=None):
        return {"published_boston_date": day, "copy": {"file": file}, **({"compared_with_previous": compared} if compared else {})}

    changed = {"service_name": 0, "assigned_team": 14, "report_source": 0, "open_date": 3}
    manifest = [entry("2026-12-22", "a.csv.gz"),
                entry("2026-12-23", "b.csv.gz", {"previous_copy": "a.csv.gz", "cases_in_both": 9000, "cases_added": 600, "added_but_opened_before_the_earlier_copy_ended": 40,
                                                 "cases_gone": 18, "open_then_closed": 230, "closed_then_open": 0, "cases_with_a_changed_field": changed})]
    table = city_file_changes.by_day(data.Copies(tmp_path, manifest, []))
    assert len(table) == 1                                                           # the first copy has nothing before it
    row = table.iloc[0]
    assert row["copy_published"] == "2026-12-23" and row["compared_with"] == "2026-12-22" and row["cases_in_both"] == 9000
    assert row["cases_added"] == 600 and row["changed_assigned_team"] == 14 and row["changed_report_source"] == 0
    written = common.write(table, tmp_path, "by_day", spec=report_fields.REGISTRY["city_file_changes/by_day.csv"])
    assert written.loc[0, "changed_assigned_team"] == 14 and written.loc[0, "changed_report_source"] == 0
    assert str(written.loc[0, "changed_open_date"]) != "3"                           # three cases: held back, as everywhere
    assert city_file_changes.by_day(data.Copies(tmp_path, manifest[:1], [])).empty


def test_the_comparison_downloads_nothing():
    import inspect

    source = inspect.getsource(city_file_changes)
    assert "import requests" not in source and "download_resource" not in source and not hasattr(city_file_changes, "fetch")
