"""Team and department workload: counted by the product's own arithmetic, from the past only. Every case here is invented."""
import numpy as np
import pandas as pd
import pytest

from b311.features import information_cutoff
from benchmarks.request_signals import department_state as ds
from tests.test_adapters import new_row
from tests.test_request_signals_counting import build
from tests.test_target_and_features import stamp

T = pd.Timestamp
START = T("2026-06-01")
END = T("2026-09-01 00:00")
DAYS = 92


def make_rows(change_after=None, late_team=None):
    """Two trash services that one team handles, and a parking service with a team of its own.

    ``late_team`` renames the team on every case of "Trash B" after its first 40: the usual team must not follow it.
    ``change_after`` rewrites everything from that moment on.
    """
    rows, number = [], 0
    for d in range(DAYS):
        for service, team, department, per_day, hour in (("Trash A", "Code Enforcement", "Public Works", 4, 8), ("Trash B", "Code Enforcement", "Public Works", 3, 9),
                                                           ("Parking", "Parking", "Transportation", 5, 7)):
            for i in range(per_day):
                number += 1
                opened = START + pd.Timedelta(days=d, hours=hour + 2 * i, minutes=7 * i)
                lasting = (d + i) % 5 == 0                                       # one in five stays open for three weeks
                closed = opened + (pd.Timedelta(days=21) if lasting else pd.Timedelta(hours=6 + i))
                if change_after is not None:
                    if opened >= change_after:
                        continue
                    if closed >= change_after:
                        closed = change_after + pd.Timedelta(minutes=1)
                seen = d * 3 + i
                named = late_team if (late_team and service == "Trash B" and seen >= 40) else team
                rows.append(new_row(f"BCS-{number:08d}", stamp(opened), stamp(closed) if closed < END + pd.Timedelta(days=60) else "",
                                    service_name=service, case_topic=service, assigned_team=named, assigned_department=department))
    return rows


@pytest.fixture(scope="module")
def prep(tmp_path_factory):
    return build(tmp_path_factory.mktemp("department"), make_rows(), end=END)


def test_the_usual_team_comes_from_the_first_thirty_cases_and_nothing_later(tmp_path, prep):
    units = ds.usual_unit(prep.cases, "team_raw")
    assert units.loc["Trash A", "unit"] == "Code Enforcement" and units.loc["Parking", "unit"] == "Parking"
    opened = prep.cases[prep.cases["service_raw"] == "Trash A"]["opened_at"].sort_values()
    assert units.loc["Trash A", "known_from"] == opened.iloc[29]
    renamed = build(tmp_path, make_rows(late_team="A New Team"), end=END)
    later = ds.usual_unit(renamed.cases, "team_raw")
    assert later.loc["Trash B", "unit"] == "Code Enforcement"                       # most of its cases now name another team, and it does not matter
    assert (renamed.cases.loc[renamed.cases["service_raw"] == "Trash B", "team_raw"] == "A New Team").mean() > 0.5


def test_a_service_with_fewer_cases_than_that_has_no_usual_team(prep):
    few = prep.cases[(prep.cases["service_raw"] != "Parking") | (prep.cases["opened_at"] < START + pd.Timedelta(days=3))]
    units = ds.usual_unit(few, "team_raw")
    assert "Parking" not in units.index and "Trash A" in units.index


def test_a_tie_is_broken_by_name_and_not_by_the_order_of_rows():
    cases = pd.DataFrame({"service_raw": ["S"] * 30, "team_raw": ["Beta"] * 15 + ["Alpha"] * 15,
                          "opened_at": pd.date_range("2026-06-01", periods=30, freq="h")})
    assert ds.usual_unit(cases, "team_raw").loc["S", "unit"] == "Alpha"
    assert ds.usual_unit(cases.iloc[::-1], "team_raw").loc["S", "unit"] == "Alpha"


def test_the_team_s_numbers_are_the_sum_of_its_services_numbers_at_the_same_cutoff(prep):
    extra = ds.new_inputs(prep)
    cases, features = prep.cases, prep.features
    cutoff = information_cutoff(cases["opened_at"])
    day = T("2026-08-10 08:30")
    a = np.flatnonzero(((cases["service_raw"] == "Trash A") & (cutoff == day)).to_numpy())[0]
    b = np.flatnonzero(((cases["service_raw"] == "Trash B") & (cutoff == day)).to_numpy())[0]
    p = np.flatnonzero(((cases["service_raw"] == "Parking") & (cutoff == day)).to_numpy())[0]
    for column in ("open_now", "opened_7d", "opened_28d", "closed_7d", "closed_28d"):
        both = features[f"svc_{column}"].iloc[a] + features[f"svc_{column}"].iloc[b]
        assert extra[f"team_{column}"].iloc[a] == pytest.approx(both)
        assert extra[f"team_{column}"].iloc[b] == pytest.approx(both)               # the two services share one team, so they see the same team
        assert extra[f"team_{column}"].iloc[p] == pytest.approx(features[f"svc_{column}"].iloc[p])      # a team with one service is that service
    assert extra["svc_share_of_team_open"].iloc[a] == pytest.approx(features["svc_open_now"].iloc[a] / (features["svc_open_now"].iloc[a] + features["svc_open_now"].iloc[b]))
    assert extra["team_days_of_backlog"].iloc[a] == pytest.approx(extra["team_open_now"].iloc[a] / (extra["team_closed_7d"].iloc[a] / 7.0))
    # the department of the two trash services holds nothing else here, so it equals their team
    assert extra["dept_open_now"].iloc[a] == pytest.approx(extra["team_open_now"].iloc[a])


def test_the_numbers_are_missing_until_the_first_thirty_cases_are_on_record(prep):
    extra = ds.new_inputs(prep)
    cases = prep.cases
    units = ds.usual_unit(cases, "team_raw")
    cutoff = information_cutoff(cases["opened_at"])
    known_from = cases["service_raw"].map(units["known_from"])
    early = (cutoff <= known_from).to_numpy()
    assert early.sum() > 0 and (~early).sum() > 0
    assert extra.loc[early, "team_open_now"].isna().all()
    assert extra.loc[~early, "team_open_now"].notna().all()


def test_nothing_after_a_request_s_cutoff_can_change_its_numbers(tmp_path, prep):
    moment = T("2026-08-05 12:00")
    other = build(tmp_path, make_rows(change_after=moment), end=END)
    first, second = ds.new_inputs(prep), ds.new_inputs(other)
    before = (information_cutoff(prep.cases["opened_at"]) <= moment).to_numpy() & (prep.cases["opened_at"] < moment).to_numpy()
    same = prep.cases.loc[before, "case_id"].astype(str).to_numpy()
    assert (other.cases["case_id"].astype(str).iloc[: len(same)].to_numpy() == same).all()
    a = first.loc[before].reset_index(drop=True); b = second.iloc[: len(same)].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    assert before.sum() > 500


def test_load_classes():
    code = ds.load_class(np.array([10, 30, 60, 5, np.nan, 7]), np.array([100, 100, 100, 0, 100, np.nan]))
    assert code.tolist() == [0, 1, 2, 3, 3, 3]          # 10 against 25 a week is low, 30 is usual, 60 is high, and nothing known is its own class


def test_the_list_of_new_inputs_is_the_one_documented():
    assert len(ds.NEW_COLUMNS) == 24
    assert "team_history_days" not in ds.NEW_COLUMNS and "team_rate_7d" in ds.NEW_COLUMNS and "dept_mean_log_days_28d" in ds.NEW_COLUMNS
