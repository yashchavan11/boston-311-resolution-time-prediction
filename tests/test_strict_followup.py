"""Timing and competing-event checks on invented episodes only."""
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from b311 import closure, target
from b311.config import HORIZON_DAYS
from benchmarks.strict_followup import FollowUp

OPENED = pd.Timestamp("2025-06-09 08:30", tz="America/New_York")
NS = pd.Timedelta(nanoseconds=1)
DAY = pd.Timedelta(days=1)


def examples(delays, competing=(), *, start=OPENED):
    close = [start + delta if delta is not None else pd.NaT for delta in delays]
    return pd.DataFrame({
        "opened_at_utc": pd.DatetimeIndex([start] * len(close), tz="UTC"),
        "closed_at_utc": pd.DatetimeIndex(close, tz="UTC"),
        "is_closed": [x is not None for x in delays],
        "closure_class": [closure.NOT_CLOSED if x is None else
                          closure.TRANSFERRED if i in competing else closure.RESOLVED
                          for i, x in enumerate(delays)],
    }, index=np.arange(len(close)) * 3 + 5)


@pytest.mark.parametrize("horizon", HORIZON_DAYS)
def test_no_result_until_strictly_past_inclusive_deadline(horizon):
    h = DAY * horizon
    frame = examples([h - NS, h, h + NS, h, None, timedelta(0)], competing=[3])
    for delta in (-NS, timedelta(0)):
        result = FollowUp(frame, OPENED + h + delta)
        assert result.states_at(h).isna().all()
        assert result.horizon_labels([horizon], common=True).isna().all().all()
        assert result.person_periods([horizon]).empty

    result = FollowUp(frame, OPENED + h + NS)
    expected = [target.CLOSED, target.CLOSED, target.STILL_OPEN,
                target.COMPETING, target.STILL_OPEN, target.CLOSED]
    assert result.states_at(h).tolist() == expected
    assert result.person_periods([horizon])["outcome"].tolist() == expected
    assert result.horizon_labels([horizon], common=True).iloc[:, 0].tolist() == [1, 1, 0, 0, 0, 1]


def test_shared_horizons_cannot_select_fast_cases_from_an_immature_cohort():
    frame = examples([DAY, None, None, DAY])
    end = pd.Series([OPENED + d for d in (2*DAY, 2*DAY, 7*DAY, 7*DAY + NS)], index=frame.index)
    follow = FollowUp(frame, end)
    separate = follow.horizon_labels((1, 3, 7), common=False)
    joint = follow.horizon_labels((1, 3, 7), common=True)
    assert separate.notna().sum().tolist() == [4, 2, 1]
    assert joint.notna().sum().tolist() == [1, 1, 1]
    assert joint.iloc[-1].tolist() == [1., 1., 1.]
    assert joint.index.equals(frame.index)
    assert joint.columns.tolist() == ["closed_within_1d", "closed_within_3d", "closed_within_7d"]


def test_at_day_seven_require_uninterrupted_survival_and_a_second_complete_week():
    frame = examples([DAY, 7*DAY, 7*DAY + NS, 14*DAY, 14*DAY, 14*DAY + NS, None], competing=[1, 4])
    early = FollowUp(frame, OPENED + 14*DAY, age=7*DAY)
    assert early.states_at(7*DAY).isna().all()
    follow = FollowUp(frame, OPENED + 14*DAY + NS, age=7*DAY)
    state = follow.states_at(7*DAY)
    assert state.iloc[:2].isna().all()
    assert state.iloc[2:].tolist() == [target.CLOSED, target.CLOSED, target.COMPETING,
                                      target.STILL_OPEN, target.STILL_OPEN]
    assert follow.person_periods([7])["row"].tolist() == [2, 3, 4, 5, 6]
    assert follow.horizon_labels([7], common=True).iloc[2:, 0].tolist() == [1., 1., 0., 0., 0.]


def test_a_confirmed_open_report_at_zero_is_different_from_filing():
    frame = examples([timedelta(0), timedelta(0), NS, None], competing=[1])
    end = OPENED + DAY + NS
    filing = FollowUp(frame, end)
    active = FollowUp(frame, end, age=timedelta(0))
    assert filing.states_at(DAY).tolist() == [1, 2, 1, 0]
    assert active.states_at(DAY).isna().tolist() == [True, True, False, False]
    assert active.person_periods([1])["row"].tolist() == [2, 3]


def test_incomplete_day_cannot_add_only_early_exits():
    hour = pd.Timedelta(hours=1)
    cohort = [14*hour] * 10 + [22*hour] * 10 + [None] * 80
    frame = examples(cohort * 2)
    for hours, expected in ((18, 100), (24, 100), (25, 200)):
        end = pd.Series([OPENED + 25*hour] * 100 + [OPENED + hours*hour] * 100, index=frame.index)
        periods = FollowUp(frame, end).person_periods([.5, 1.])
        assert (periods["bin"] == 0).sum() == 200
        second = periods[periods["bin"] == 1]
        assert len(second) == expected
        assert (second["outcome"] == target.CLOSED).mean() == .20


def test_exit_on_shared_edge_is_never_counted_twice():
    hour = pd.Timedelta(hours=1)
    frame = examples([timedelta(0), hour, hour + NS, 2*hour, None], competing=[2])
    follow = FollowUp(frame, OPENED + 4*hour + NS)
    periods = follow.person_periods([1/24, 2/24, 4/24])
    assert periods["row"].tolist() == [0, 1, 2, 3, 4, 2, 3, 4, 4]
    assert periods["outcome"].tolist() == [1, 1, 0, 0, 0, 2, 1, 0, 0]
    assert len(FollowUp(frame, OPENED + hour).person_periods([1/24])) == 0
    assert len(FollowUp(frame, OPENED + hour + NS).person_periods([1/24])) == 5


def test_matches_existing_target_when_every_endpoint_is_strictly_mature():
    frame = examples([timedelta(0), DAY, 3*DAY, 7*DAY, 16*DAY, 45*DAY, None], competing=[2, 4])
    end = OPENED + 91*DAY
    earlier = target.outcome_frame(frame, end)
    strict = FollowUp(frame, end)
    pd.testing.assert_frame_equal(strict.horizon_labels(common=True), target.horizon_labels(earlier))
    pd.testing.assert_frame_equal(strict.person_periods(), target.person_periods(earlier))


@pytest.mark.parametrize("date", ["2027-03-13 12:00", "2027-11-06 12:00"])
def test_a_day_is_24_elapsed_hours_across_clock_changes(date):
    start = pd.Timestamp(date, tz="America/New_York")
    frame = examples([DAY, DAY + NS], start=start)
    deadline = start + DAY
    assert deadline.hour != start.hour
    assert FollowUp(frame, deadline).states_at(DAY).isna().all()
    assert FollowUp(frame, deadline + NS).states_at(DAY).tolist() == [1, 0]


def test_hidden_future_exit_class_cannot_influence_an_earlier_label():
    frame = examples([4*DAY, 6*DAY, None])
    after = OPENED + 4*DAY
    old = FollowUp(frame, after)
    changed = frame.copy()
    changed["closure_class"] = "unavailable-at-check"
    changed.iloc[1, changed.columns.get_loc("closed_at_utc")] = (OPENED + 40*DAY).tz_convert("UTC")
    new = FollowUp(changed, after)
    pd.testing.assert_frame_equal(old.person_periods(), new.person_periods())
    pd.testing.assert_frame_equal(old.horizon_labels(common=False), new.horizon_labels(common=False))
    with pytest.raises(ValueError):
        FollowUp(changed, after + NS)


@pytest.mark.parametrize("edge", [[], [0], [np.nan], [True], [-1], [.5, .5], [3., 1.]])
def test_invalid_edges_refused(edge):
    with pytest.raises(ValueError):
        FollowUp(examples([DAY]), OPENED + 2*DAY).person_periods(edge)


def test_reject_ambiguous_or_inconsistent_data():
    frame = examples([DAY, None])
    cut = OPENED + 2*DAY
    with pytest.raises(ValueError):
        FollowUp(frame, cut.tz_localize(None))
    with pytest.raises(ValueError):
        FollowUp(frame, pd.Series([cut, cut], index=frame.index[::-1]))
    with pytest.raises(ValueError):
        FollowUp(frame.assign(is_closed=False), cut)
    with pytest.raises(ValueError):
        FollowUp(examples([-NS]), cut)
    with pytest.raises(ValueError):
        FollowUp(frame, cut, age=-NS)
    with pytest.raises(ValueError):
        FollowUp(frame, cut).horizon_labels([.5], common=False)
    with pytest.raises(ValueError):
        FollowUp(frame, cut).states_at(timedelta(0))
    assert FollowUp(frame, OPENED).person_periods().empty


def test_randomized_literal_oracle_keeps_whole_intervals_for_every_observation():
    rng = np.random.default_rng(417)
    exit_at = rng.integers(0, 30, 400)
    censor_at = rng.integers(0, 31, len(exit_at))
    kind = rng.integers(0, 3, len(exit_at))
    frame = examples([int(d)*DAY if k else None for d, k in zip(exit_at, kind)],
                     competing=set(np.flatnonzero(kind == 2)))
    end = pd.Series([OPENED + int(d)*DAY for d in censor_at], index=frame.index)
    for age in (0, 7, 14):
        view = FollowUp(frame, end, age=age*DAY if age else None)
        observed = view.person_periods([1, 3, 7])
        expected = []
        for j, (left, right) in enumerate(((0, 1), (1, 3), (3, 7))):
            for i, (exit_day, stop, state) in enumerate(zip(exit_at, censor_at, kind)):
                if stop <= age + right:
                    continue
                if state and (age or left) and exit_day <= age + left:
                    continue
                expected.append((i, j, state if state and exit_day <= age + right else target.STILL_OPEN))
        assert list(observed.itertuples(index=False, name=None)) == expected


@pytest.mark.parametrize("category", sorted(target.EVENT_CLASSES | target.COMPETING_CLASSES))
def test_every_canonical_end_keeps_its_original_meaning(category):
    frame = examples([DAY]).assign(closure_class=category)
    state = target.CLOSED if category in target.EVENT_CLASSES else target.COMPETING
    follow = FollowUp(frame, OPENED + DAY + NS)
    assert follow.states_at(DAY).iloc[0] == state
    assert follow.person_periods([1]).iloc[0]["outcome"] == state
    assert follow.horizon_labels([1], common=True).iloc[0, 0] == float(state == target.CLOSED)


def test_unknown_and_unobserved_are_distinct_from_zero():
    frame = examples([None, DAY])
    ends = pd.Series([OPENED + DAY + NS, OPENED + DAY], index=frame.index)
    state = FollowUp(frame, ends).states_at(DAY)
    assert state.iloc[0] == target.STILL_OPEN and pd.isna(state.iloc[1])
    with pytest.raises(ValueError):
        FollowUp(frame, ends.where(ends != OPENED + DAY))
    with pytest.raises(ValueError):
        FollowUp(frame.assign(closure_class="unmapped"), OPENED + 3*DAY)


def test_nanoseconds_survive_even_when_day_fractions_would_compare_equal():
    # At 90 days a float in day units can lose a one-nanosecond difference.
    edge = 90*DAY
    frame = examples([edge - NS, edge, edge + NS], competing=[1])
    follow = FollowUp(frame, OPENED + edge + 2*NS)
    assert follow.states_at(edge).tolist() == [target.CLOSED, target.COMPETING, target.STILL_OPEN]
    assert follow.person_periods([90])["outcome"].tolist() == [1, 2, 0]
    assert follow.horizon_labels([90], common=True).iloc[:, 0].tolist() == [1., 0., 0.]


def test_mixed_datetime_resolution_and_zone_produce_the_same_duration():
    frame = examples([DAY, None])
    frame["opened_at_utc"] = frame["opened_at_utc"].dt.as_unit("us")
    frame["closed_at_utc"] = frame["closed_at_utc"].dt.as_unit("ms")
    end = pd.Series([OPENED + DAY, OPENED + DAY + NS], index=frame.index)
    a = FollowUp(frame, end)
    b = FollowUp(frame, end.dt.tz_convert("UTC"))
    pd.testing.assert_frame_equal(a.horizon_labels([1], common=True), b.horizon_labels([1], common=True))
    assert a.states_at(DAY).isna().tolist() == [True, False]
