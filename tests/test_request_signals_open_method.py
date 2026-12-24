"""The method handed to the product: it counts what the study counts, reads what it counted, and shows the contract's screens. Invented requests only."""

import copy
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from b311.adapters import adapt_new_system
from b311.asof import as_of
from b311.experiments import prepare
from b311.raw_schema import NEW_SYSTEM_COLUMNS
from benchmarks.request_signals import open_method, open_request_cases, open_screens, open_wording
from benchmarks.request_signals.baselines import supportable_status
from benchmarks.request_signals.counting import Level, Replay
from tests.test_adapters import new_row, write_csv
from tests.test_target_and_features import stamp

T = pd.Timestamp
END, MORNING = T("2026-10-19 00:00"), T("2026-10-18 08:30")
TYPES = {"Pothole": 1.5, "Litter & Debris": 6.0, "Illegal Parking": 0.3, "Sidewalk Repair": 25.0}


def city_rows(until=END, extra=0, seed=5):
    """Four issue types with their own speeds, some requests handed on, some never closed. ``extra`` adds requests filed after the morning."""
    rng, rows, number = np.random.default_rng(seed), [], 0
    for name, typical in TYPES.items():
        for day in pd.date_range("2026-05-15", until, freq="D", inclusive="left"):
            for _ in range(int(rng.integers(4, 9)) + (extra if day >= MORNING.normalize() + pd.Timedelta(days=1) else 0)):
                opened = day + pd.Timedelta(minutes=int(rng.integers(0, 1440)))
                wait = pd.Timedelta(minutes=int(1 + rng.exponential(typical) * 1440))
                closed = opened + wait if rng.random() < 0.93 and opened + wait < until else None
                reason = "" if closed is None else ("Transitioned" if rng.random() < 0.08 else "Resolved")
                rows.append(new_row(f"BCS-{number:08d}", stamp(opened), "" if closed is None else stamp(closed), service_name=name, case_topic=name, closure_reason=reason))
                number += 1
    return rows


@pytest.fixture(scope="module")
def city(tmp_path_factory):
    cases, _ = adapt_new_system(write_csv(tmp_path_factory.mktemp("open_method") / "new.csv", NEW_SYSTEM_COLUMNS, city_rows()))
    return prepare(as_of(cases, END).reset_index(drop=True), development_end=END)


@pytest.fixture(scope="module")
def numbers(city):
    return open_method.build(city.cases, MORNING, types=list(TYPES))


# ---- it counts what the study counts ------------------------------------------------------------------------------------------

def test_every_curve_equals_the_replay_of_the_study(city, numbers):
    opened = pd.to_datetime(city.cases["opened_at"]).reset_index(drop=True)
    names, day = city.cases["service_raw"].astype(str).to_numpy(), opened.dt.dayofweek.to_numpy()
    rows = [int(np.flatnonzero((names == name) & (day == d))[0]) for name in TYPES for d in range(7)]
    replay = Replay(city, np.array(rows), pd.DatetimeIndex([MORNING]), forecast_at=pd.Series([MORNING + pd.Timedelta(hours=3, minutes=30)] * len(rows)))
    scales = dict(recent_half_life=28.0, recent_strength=200.0, with_exits=True)
    by_type, by_weekday = replay.nested([], **scales), replay.nested([Level("weekday", day.astype("int64"), 7)], **scales)
    for i, row in enumerate(rows):
        entry = numbers["types"][names[row]]
        for got, expected in ((entry["curve"], by_type), (entry["weekday"][day[row]], by_weekday)):
            assert np.allclose(got["closed"], expected[0][i], atol=2e-9) and np.allclose(got["handed_off"], expected[1][i], atol=2e-9)
    assert max(entry["curve"]["handed_off"][-1] for entry in numbers["types"].values()) > 0.02            # the invented city does hand requests on


def test_the_two_ratios_equal_the_study_s(city):
    fold = SimpleNamespace(train_cutoff=END - pd.Timedelta(days=1))
    everyone = np.ones(len(city.cases), dtype=bool)
    numbers = open_method.build(city.cases, fold.train_cutoff, types=[])
    moments = open_wording.Moments(city, tuple(sorted(open_method.A_DAY_OR_MORE + open_method.LESS_THAN_A_DAY)), fold.train_cutoff - pd.Timedelta(days=70), everyone)
    use = (supportable_status(city) == "supported")[moments.row]
    young = moments.age < 1
    assert numbers["ratio"]["a_day_or_more"] == pytest.approx(open_wording.ratios(moments, [fold], ~young & use)[0], abs=1e-9)
    assert numbers["ratio"]["less_than_a_day"] == pytest.approx(open_wording.ratios(moments, [fold], young & use)[0], abs=1e-9)
    assert min(numbers["ratio_seen"].values()) >= open_method.RATIO_MIN                                    # neither fell back to 1


def test_nothing_that_happens_after_the_morning_changes_a_number(tmp_path, numbers):
    rows = []
    for row in city_rows(extra=40):
        row = dict(row)
        if row["close_date"] and T(row["close_date"][:-3]) >= MORNING:                                      # everything the morning could not know ends otherwise
            row.update({"close_date": "", "case_status": "In progress", "closure_reason": ""})
        rows.append(row)
    cases, _ = adapt_new_system(write_csv(tmp_path / "other.csv", NEW_SYSTEM_COLUMNS, rows))
    other = open_method.build(cases, MORNING, types=list(TYPES))
    assert {k: v for k, v in other.items() if k != "types"} == {k: v for k, v in numbers.items() if k != "types"}
    assert other["types"] == numbers["types"]


def test_counts_and_first_days_are_what_their_names_say(city, numbers):
    opened = pd.to_datetime(city.cases["opened_at"]).reset_index(drop=True)
    names = city.cases["service_raw"].astype(str).to_numpy()
    for name in TYPES:
        mine = np.sort(opened[(names == name) & (opened < MORNING).to_numpy()].to_numpy())
        entry = numbers["types"][name]
        assert entry["filed_at_least_days_ago"][0] == len(mine) and entry["filed_at_least_days_ago"][7] == int((mine <= np.datetime64(MORNING - pd.Timedelta(days=7))).sum())
        assert entry["on_record_since"] == str(pd.Timestamp(mine[19]).date())


def test_an_issue_type_answered_with_counts_only_is_left_out(city):
    made = open_method.build(city.cases, MORNING, types=list(TYPES), without_estimate=("Pothole",))
    assert sorted(made["types"]) == sorted(set(TYPES) - {"Pothole"})
    assert set(open_method.build(city.cases, MORNING)["types"]) == set(TYPES)                               # left to the release's own support rule


# ---- it reads what it counted -------------------------------------------------------------------------------------------------

def test_a_reading_is_the_formula_of_the_contract(numbers):
    method = open_method.OpenMethod(copy.deepcopy(numbers))
    filed = datetime(2026, 10, 11, 9, 0, tzinfo=open_method.BOSTON)                                         # a Sunday
    one = method.read("Pothole", filed, filed + timedelta(days=3))
    entry, at = numbers["types"]["Pothole"], [i for i, e in enumerate(open_method.EDGES) if e in (3.0, 10.0)]
    day = entry["weekday"][6]
    closed_3, closed_10 = (day["closed"][i] for i in at)
    still = 1 - closed_3 - day["handed_off"][at[0]]
    assert one.age == 3.0 and one.week == pytest.approx((closed_10 - closed_3) / still * numbers["ratio"]["a_day_or_more"], abs=1e-9)
    assert one.still_open == pytest.approx(1 - entry["curve"]["closed"][at[0]] - entry["curve"]["handed_off"][at[0]], abs=1e-9)
    assert one.stayed_open == pytest.approx(entry["filed_at_least_days_ago"][3] * one.still_open, abs=1e-6)
    young = method.read("Pothole", filed, filed + timedelta(hours=12))
    assert method.ratio(young.age) == numbers["ratio"]["less_than_a_day"]


def test_age_is_elapsed_time_whatever_the_clocks_did(numbers):
    method = open_method.OpenMethod(copy.deepcopy(numbers))
    before, after = datetime(2026, 10, 31, 12, 0), datetime(2026, 11, 1, 12, 0)                             # Boston wall clock, without a time zone
    assert method.read("Pothole", before, after).age == pytest.approx(25 / 24)
    assert method.read("Pothole", before.replace(tzinfo=open_method.BOSTON).astimezone(timezone.utc), after).age == pytest.approx(25 / 24)
    with pytest.raises(ValueError):
        method.read("Pothole", after, before)


def test_whole_curves_come_in_the_shape_a_page_can_read(numbers):
    method = open_method.OpenMethod(copy.deepcopy(numbers))
    one = method.shares("Litter & Debris", 2)
    assert one["edges"][0] == 0.0 and one["open"][0] == 1.0 and len({len(v) for v in one.values()}) == 1
    assert np.allclose(np.array(one["open"]) + one["closed"] + one["left"], 1.0)
    assert method.shares("Litter & Debris")["closed"][1:] == numbers["types"]["Litter & Debris"]["curve"]["closed"]


@pytest.mark.parametrize("damage", [
    lambda n: n.update(format=2), lambda n: n.update(method="another"), lambda n: n.update(contract="0.3"), lambda n: n["ratio"].update(a_day_or_more=1.9),
    lambda n: n["types"]["Pothole"]["curve"]["closed"].pop(), lambda n: n["types"]["Pothole"]["curve"]["closed"].__setitem__(5, 0.0),
    lambda n: n["types"]["Pothole"]["weekday"][3]["closed"].__setitem__(19, float("nan")), lambda n: n["types"]["Pothole"]["weekday"][3]["handed_off"].__setitem__(19, 0.99)])
def test_damaged_numbers_or_another_version_are_refused(numbers, damage):
    broken = copy.deepcopy(numbers)
    damage(broken)
    with pytest.raises(ValueError):
        open_method.OpenMethod(broken)


# ---- it shows the contract's screens ------------------------------------------------------------------------------------------

def test_the_invented_cases_on_file_are_what_the_code_gives():
    on_file = json.loads(open_request_cases.OUT.read_text(encoding="utf-8"))
    assert on_file == json.loads(json.dumps(open_request_cases.everything())), "run benchmarks/request_signals/open_request_cases.py and look at what changed"
    assert {case["screen"]["rule"] for case in on_file["cases"]} == set(range(1, 11))
    assert on_file["contract"] == open_screens.VERSION


def test_the_invented_cases_name_no_real_issue_type():
    on_file = open_request_cases.OUT.read_text(encoding="utf-8")
    assert all(name.startswith("Invented") for name in json.loads(on_file)["numbers"]["types"])
    assert "BCS-" not in on_file


def test_an_issue_type_without_numbers_gets_rule_3_and_still_says_how_long(numbers):
    method = open_method.OpenMethod(copy.deepcopy(numbers))
    filed = datetime(2026, 10, 9, 14, 0, tzinfo=open_method.BOSTON)
    shown = method.screen("Illegal Graffiti", filed, filed + timedelta(days=9, hours=2))
    assert (shown["rule"], shown["status"], shown["primary"], shown["weekly"]) == (3, "Open for 9 days", None, None)


def test_a_wait_beyond_thirty_days_that_is_unusual_is_explained_as_one():
    case = {c["name"]: c["screen"] for c in open_request_cases.everything()["cases"]}
    shown = case["Invented quick, open 45 days"]
    assert shown["rule"] == 6 and shown["explanation"] == open_screens.UNUSUAL_WHY
    assert case["Invented slow, open 45 days"]["rule"] == 5 and case["Invented slow, open 45 days"]["explanation"] is None
