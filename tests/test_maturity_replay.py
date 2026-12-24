"""Independent, invented controls for both competing-risk accounting rules."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from b311.asof import as_of
from b311.clock import local_to_utc
from b311.closure import NOT_CLOSED, NOTED, RESOLVED, TRANSFERRED
from b311.features import calendar_features
from b311.models import EmpiricalCurve, StratifiedCurve
from b311.target import BIN_EDGES_DAYS, CLOSED, COMPETING, STILL_OPEN, outcome_frame
from b311.training import counting_inputs
from benchmarks.new_modeling import maturity_replay as replay
from benchmarks.new_modeling.maturity_data import END, END_UTC
from benchmarks.request_signals.counting import Replay

INDICES = [list(BIN_EDGES_DAYS).index(h / 24) for h in replay.HOURS]


def invented(rows):
    """Rows give Boston opening, elapsed hours to exit, category, service and area."""
    rows = sorted(rows, key=lambda row: pd.Timestamp(row[0]))
    opened = pd.Series([pd.Timestamp(t[0]) for t in rows], dtype="datetime64[ns]")
    utc = local_to_utc(opened)
    hours = np.array([t[1] for t in rows], dtype=float)
    closed = utc + pd.to_timedelta(hours, unit="h")
    closed = closed.where(closed < END_UTC)
    return pd.DataFrame({
        "source_system": "new_system", "service_raw": [r[3] for r in rows], "neighborhood": [r[4] for r in rows],
        "opened_at": opened, "opened_at_utc": utc,
        "closed_at": closed.dt.tz_convert("America/New_York").dt.tz_localize(None),
        "closed_at_utc": closed, "is_closed": closed.notna(),
        "closure_class": np.where(closed.notna(), [r[2] for r in rows], NOT_CLOSED),
    })


def world():
    opens = pd.date_range("2026-06-01 08:17", "2026-08-18", freq="6h")
    return invented([(t, [0, 1, 3, 8, 12, 21, 36, 72, 180, 240, 350, 625, None][i % 13],
                      (RESOLVED, NOTED, TRANSFERRED)[i % 3], "AB"[i % 2], ["North", "South", None][i % 3])
                     for i, t in enumerate(opens)])


def synthetic_grid(opened, elapsed, states, cutoffs):
    time = pd.Series(pd.to_datetime([opened] * len(elapsed))).astype("datetime64[ns]")
    starts = replay._ns(local_to_utc(time))
    ends = starts + np.rint(np.array(elapsed) * replay.HOUR).astype("int64")
    mornings = replay._ns(local_to_utc(pd.Series(pd.to_datetime(cutoffs)).astype("datetime64[ns]")))
    view = SimpleNamespace(opened=starts, stopped=ends, state=np.array(states))
    return view, replay.Schedule(mornings, np.arange(len(mornings)))


def test_partial_interval_can_add_only_exits_until_everyone_is_old_enough():
    view, grid = synthetic_grid("2026-08-01 08:30", [180, 184, 300, 500],
                                [CLOSED, COMPETING, CLOSED, STILL_OPEN],
                                ["2026-08-09 08:30", "2026-08-11 08:30", "2026-08-12 08:30"])
    control, mature = [replay.eligible_from(view, grid, 7 * replay.DAY, 10 * replay.DAY, flag) for flag in (False, True)]
    assert control.risk.tolist() == [0, 0, 1, 1]
    assert mature.risk.tolist() == [2, 2, 2, 2]
    assert control.closed.tolist() == [0, 3, 3, 3]
    assert mature.closed.tolist() == [2, 3, 3, 3]
    assert control.competing.tolist() == [3, 0, 3, 3]
    assert mature.competing.tolist() == [3, 2, 3, 3]


def test_closure_exactly_at_both_cutoff_and_bin_edge_is_not_a_known_event():
    view, grid = synthetic_grid("2026-08-02 08:30", [24, 24, 23, 0],
                                [CLOSED, STILL_OPEN, COMPETING, CLOSED],
                                ["2026-08-03 08:30", "2026-08-04 08:30"])
    control, mature = [replay.eligible_from(view, grid, 12 * replay.HOUR, replay.DAY, flag) for flag in (False, True)]
    assert control.risk.tolist() == [0, 0, 0, 2]
    assert control.closed.tolist() == [1, 2, 2, 2]
    assert mature.risk.tolist() == [1, 1, 1, 2]
    assert mature.closed.tolist() == [1, 2, 2, 2]
    assert mature.competing.tolist() == [2, 2, 1, 2]
    first = replay.eligible_from(view, grid, 0, replay.HOUR, True)
    assert first.closed[-1] == 0


@pytest.mark.parametrize("opened, first, next_day, ready", [
    ("2026-03-07 08:00", "2026-03-08 08:30", "2026-03-09 08:30", 1),
    ("2026-10-31 09:00", "2026-11-01 08:30", "2026-11-02 08:30", 0),
])
def test_bin_maturity_is_elapsed_not_wall_time(opened, first, next_day, ready):
    view, grid = synthetic_grid(opened, [24], [CLOSED], [first, next_day])
    entry = replay.eligible_from(view, grid, 12 * replay.HOUR, replay.DAY, True)
    assert entry.risk[0] == entry.closed[0] == ready


def test_day_late_uses_preceding_boston_morning_even_across_dst():
    cases = invented([("2026-11-01 11:59", None, NOT_CLOSED, "A", None),
                      ("2026-11-01 12:00", None, NOT_CLOSED, "A", None)])
    view = replay.prepare(cases)
    now, late = view.schedule(), view.schedule(days_late=1)
    assert view.cutoffs.tolist() == [pd.Timestamp("2026-10-31 08:30"), pd.Timestamp("2026-11-01 08:30")]
    assert (now.mornings - late.mornings).tolist() == [24 * replay.HOUR, 25 * replay.HOUR]


def test_control_matches_slow_release_code_including_equal_timestamps():
    cases = invented([
        ("2026-07-16 08:30", 0, RESOLVED, "A", "North"), ("2026-07-17 09:00", 6, TRANSFERRED, "B", "South"),
        ("2026-08-02 08:30", 24, RESOLVED, "A", "North"), ("2026-08-02 08:31", 6, TRANSFERRED, "A", "North"),
        ("2026-08-03 08:30", 0, RESOLVED, "B", "South"), ("2026-08-03 11:59", None, NOT_CLOSED, "A", None),
        ("2026-08-03 12:00", None, NOT_CLOSED, "A", "South"), ("2026-08-04 14:15", None, NOT_CLOSED, "B", "North"),
    ])
    view = replay.prepare(cases)
    control = replay.predict(view, mature=False)
    for cutoff in view.cutoffs.unique():
        history = as_of(cases, cutoff)
        outcomes = outcome_frame(history, cutoff)
        here = (view.cutoffs == cutoff).to_numpy()
        for method, model in [("service", EmpiricalCurve()), ("slot", StratifiedCurve())]:
            model.fit(counting_inputs(history), outcomes)
            expected = model.predict_cif(counting_inputs(cases.iloc[view.rows[here]]))[:, INDICES]
            np.testing.assert_allclose(control[method][here], expected, atol=1e-13)


def test_all_six_control_hierarchies_match_previous_implementation_without_edge_ties():
    cases = world()
    view = replay.prepare(cases)
    control = replay.predict(view, mature=False)
    prepared = SimpleNamespace(cases=cases, outcomes=outcome_frame(cases, END), features=calendar_features(cases["opened_at"]))
    reference = Replay(prepared, view.rows, mornings=pd.DatetimeIndex(view.cutoffs.unique()))
    area = reference.column_level("neighborhood", cases["neighborhood"])
    slot = reference.slot_level()
    schemes = {"service": [], "service_recent": [], "slot": [slot], "slot_neighborhood": [slot, area],
               "slot_neighborhood_recent": [slot, area],
               "day_kind_part_neighborhood": [reference.day_kind_level(), reference.part_of_day_level(), area]}
    assert set(control) == set(schemes)
    for name, levels in schemes.items():
        expected = reference.nested(levels, recent_half_life=28 if name.endswith("_recent") else None)
        np.testing.assert_allclose(control[name], expected[:, INDICES], atol=1e-13)


def test_mature_service_curve_matches_direct_calendar_eligible_person_period_counts():
    cases = world()
    view = replay.prepare(cases)
    mature = replay.predict(view, mature=True)
    for row in (0, len(view.rows) - 1):
        source_row = view.rows[row]
        morning = view.schedule().mornings[view.schedule().index[row]]
        survival, summed, edge = 1.0, 0.0, 0
        for end in replay.EDGES:
            at_risk = (view.opened + end < morning) & ((view.stopped > view.opened + edge) | (edge == 0))
            active = at_risk & (view.groups["service"] == view.groups["service"][source_row])
            chances = []
            for category in (CLOSED, COMPETING):
                exit_before = (view.state == category) & (view.stopped <= view.opened + end)
                overall = (at_risk & exit_before).sum() / max(1, at_risk.sum())
                chances.append(((active & exit_before).sum() + 20 * overall) / (active.sum() + 20))
            summed += survival * chances[0]
            survival *= 1 - sum(chances)
            if end // replay.HOUR in replay.HOURS:
                assert mature["service"][row, replay.HOURS.index(end // replay.HOUR)] == pytest.approx(summed)
            edge = end


@pytest.mark.parametrize("mature", [False, True])
def test_changing_future_outcomes_and_categories_cannot_change_any_earlier_prediction(mature):
    cases = world()
    view = replay.prepare(cases)
    future = cases["opened_at"] > "2026-08-09"
    changed = cases.copy()
    changed.loc[future, "service_raw"] = "Later new category"
    changed.loc[future, "neighborhood"] = "Later new area"
    hidden = (changed["closed_at"] >= "2026-08-09") | future
    changed.loc[hidden, ["closed_at", "closed_at_utc"]] = pd.NaT
    changed.loc[hidden, "closure_class"] = NOT_CLOSED
    changed.loc[hidden, "is_closed"] = False
    altered = replay.prepare(changed)
    before = view.dates.lt("2026-08-09").to_numpy()
    original = replay.predict(view, mature=mature)
    other = replay.predict(altered, mature=mature)
    for method in original:
        np.testing.assert_allclose(original[method][before], other[method][before], atol=1e-13)
        assert (np.diff(original[method], axis=1) >= 0).all()


def test_support_and_release_eligibility_only_use_openings():
    rows = []
    for service in ("A", "Illegal Graffiti", "Young"):
        for day in pd.date_range("2026-09-06" if service != "Young" else "2026-10-05", "2026-11-10"):
            rows.extend((day + pd.Timedelta(hours=h), None, NOT_CLOSED, service, None) for h in range(10, 15))
    cases = invented(rows)
    view = replay.prepare(cases)
    names = cases.iloc[view.rows]["service_raw"].to_numpy()
    just_before = view.dates.between("2026-11-10 10:00", "2026-11-10 11:59").to_numpy()
    assert np.array_equal(view.supported[just_before], names[just_before] != "Young")
    at_end = (view.dates >= "2026-11-10 12:00").to_numpy()
    assert view.supported[at_end].all()
    assert np.array_equal(view.allowed[at_end], names[at_end] != "Illegal Graffiti")
    assert np.array_equal(view.offered_month[at_end], names[at_end] == "A")


def test_scoring_requires_a_strictly_observed_horizon_and_handoffs_are_negative():
    cases = invented([("2026-11-11 00:00", 168, RESOLVED, "A", None), ("2026-11-11 00:00", 20, TRANSFERRED, "A", None),
                      ("2026-11-16 00:00", 4, RESOLVED, "A", None), ("2026-11-16 00:00", None, NOT_CLOSED, "A", None)])
    view = replay.prepare(cases)
    assert view.labels[0, 3] == 1 and view.labels[1, 3] == 0
    assert np.isnan(view.labels[2:, 3]).all()
