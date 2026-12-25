"""Invented D4 service windows and sealed request partitions. No cache or real case reads."""
from __future__ import annotations

from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd
import pytest

from b311.asof import as_of
from b311.closure import NOT_CLOSED, RESOLVED, TRANSFERRED
from b311.features import build_state
from benchmarks.resident_display import beta_coverage as d4, beta_coverage_source as admission
from benchmarks.resident_display import beta_coverage_run as runner, bounds as b, reference, replay
from tests.test_time_exposure import invented

T = pd.Timestamp
AT = T("2026-08-03 08:30")


@pytest.fixture(scope="module")
def target():
    # Frozen public source blobs only. No server, model, receipt or historical loader.
    return admission.check_sources()


@pytest.fixture(autouse=True)
def no_data(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("Unexpected data or report access")
    monkeypatch.setattr(replay.source, "load_development", deny)
    monkeypatch.setattr(replay, "_read_cache", deny)
    monkeypatch.setattr(replay, "inputs", deny)
    monkeypatch.setattr(admission, "previous", deny)


def history(closed, total=100, old=100, name="Pothole"):
    return invented([(AT - pd.Timedelta(days=40 if i < old else 10),
                      12 if i < closed else 6, RESOLVED if i < closed else TRANSFERRED, name, None)
                     for i in range(total)])


@pytest.mark.parametrize("closed,total,month,allowed", [
    (11, 100, 30, True), (10, 100, 30, False), (89, 100, 30, True), (90, 100, 30, False),
    (40, 99, 30, False), (40, 100, 29, False), (100, 100, 100, False),
])
def test_frozen_release_counting_policy_and_guard_agree(target, closed, total, month, allowed):
    cases = history(closed, total, month)
    state = build_state(as_of(cases, AT), [AT], valid_until=AT)
    rows = target.service_options(state, AT)
    service, = target.apply_policy(rows, target.policy)
    n, k = d4.opening_statistics(cases, AT)
    assert n == {"1": total, "3": total, "7": total, "30": month}
    assert k == {"1": closed, "3": closed, "7": closed}
    assert all(service["recent_cases_old_enough"][h] == value for h, value in n.items())
    assert all(service["recent_cases_closed"][h] == value for h, value in k.items())
    assert target.eligible(service) is allowed
    held, = target.apply_policy([{**rows[0], "name": reference.WITHHELD}], target.policy)
    assert not target.eligible(held)


def test_a_single_failed_horizon_cannot_be_averaged_away(target):
    for key in ("1", "3", "7"):
        for unsafe in (10, 90):
            item = {"status": "supported", "horizons": [1, 3, 7],
                    "recent_cases_old_enough": dict.fromkeys(("1", "3", "7", "30"), 100),
                    "recent_cases_closed": {**dict.fromkeys(("1", "3", "7"), 50), key: unsafe}}
            assert not target.eligible(item)


@pytest.mark.parametrize("stamp", ["2026-03-08 08:30", "2026-11-01 08:30", "2026-09-07 08:30"])
def test_boston_support_and_elapsed_outcomes_match_the_frozen_as_of_state(stamp, target):
    cutoff, second = T(stamp), pd.Timedelta(seconds=1)
    cases = invented([(t, duration, cause, "Pothole", None) for t, duration, cause in [
        (cutoff - pd.Timedelta(days=57) - second, 6, RESOLVED),
        (cutoff - pd.Timedelta(days=57), 24, RESOLVED),
        (cutoff - pd.Timedelta(days=4), 72, RESOLVED),
        (cutoff - pd.Timedelta(days=1) - second, 24, RESOLVED),
        (cutoff - pd.Timedelta(days=1), 0, RESOLVED),
        (cutoff, 0, RESOLVED), (cutoff + second, None, NOT_CLOSED)]])
    observed = as_of(cases, cutoff)
    row, = target.service_options(build_state(observed, [cutoff], valid_until=cutoff), cutoff)
    n, k = d4.opening_statistics(cases, cutoff)
    assert n["1"] == 3
    assert all(n[h] == row["recent_cases_old_enough"][h] for h in n)
    assert all(k[h] == row["recent_cases_closed"][h] for h in k)


def test_spring_closures_at_and_after_the_cutoff_are_invisible():
    # From Saturday 08:15 to Sunday 08:30 on this weekend is only 23.25 elapsed hours.
    cases = invented([("2026-03-07 08:15", age, RESOLVED, "Pothole", None) for age in (23., 23.25, 23.75)])
    n, k = d4.opening_statistics(cases, T("2026-03-08 08:30"))
    assert n["1"] == 3 and k["1"] == 1


def test_noon_switch_updates_the_whole_service_without_a_neighborhood_or_new_forecast(target):
    rows = [(AT - pd.Timedelta(days=35), 12. if i < 10 else 48. if i < 50 else None,
             RESOLVED if i < 50 else NOT_CLOSED, "Pothole", None) for i in range(100)]
    rows.append(("2026-08-02 08:29", 0., RESOLVED, "Pothole", "east"))
    for stamp in ("2026-08-03 11:59:59", "2026-08-03 12:00:00"):
        rows.extend((stamp, None, NOT_CLOSED, "Pothole", None) for _ in range(20))
    frame = invented(rows)
    view = replay.prepare(frame)
    cases = replay.cohort(frame, view)
    guard = d4.ServiceGuard(frame, view, cases, target)
    lost = guard(np.arange(len(view.rows)))
    np.testing.assert_array_equal(lost, view.dates.lt(T("2026-08-03 12:00")))
    altered = frame.assign(neighborhood="west")
    other = d4.ServiceGuard(altered, view, cases, target)
    np.testing.assert_array_equal(other(np.arange(len(view.rows))), lost)
    with pytest.raises(reference.GuardError):
        d4.ServiceGuard(frame, replace(view, cutoffs=view.cutoffs + pd.Timedelta(days=1)), cases, target)


def test_missing_median_and_unchecked_median_have_an_available_week(target):
    ui = target.display.display
    for median in (None, 20.):
        points = [{"days": h, "probability": .3} for h in (1, 3, 7)]
        points.append({"days": 30, "probability": .8, "validation": "Pending"})
        estimate = {"closed_within": points, "typical_days": median}
        answer = ui.new_request_answer(estimate, "supported", show=ui.DURATION)
        assert answer["stated"]["within_days"] == 7
        points[2]["validation"] = "Pending"
        assert ui.new_request_answer(estimate, "supported", show=ui.DURATION)["kind"] == "no_estimate"


def synthetic(n=1000):
    cases = replay.Cases(np.full(n, "Pothole", object), np.full(n, "supported", object),
                         np.ones((n, 5), bool), np.full(n, 2.), np.full(n, 240.),
                         np.zeros(n, bool), np.zeros(n, int))
    shown = replay.Shown(np.full(n, replay.FREQUENCY), np.ones(n), np.zeros(n, bool), np.full(n, 7),
                         np.full(n, 3), np.zeros(n), np.ones(n))
    return cases, shown


def packet(rows, kind="F", *, sealed=False):
    return b.Block(np.asarray(rows), frozenset(kind), sealed)


def test_unscored_duration_side_is_kept_but_small_outcome_descendants_stay_opaque():
    cases, shown = synthetic()
    shown.mode[:] = replay.DURATION
    shown.hours[:100] = 100
    cases.closed_hours[100:500] = .75
    cases.closed_hours[500:505] = 1.5
    cases.closed_hours[505:700] = 2.5
    cases.closed_hours[700:] = 5
    rows = np.arange(1000)
    leaves = list(d4.duration_leaves(cases, shown, rows))
    np.testing.assert_array_equal(np.sort(np.concatenate([leaf.rows for leaf in leaves])), rows)
    np.testing.assert_array_equal(leaves[0].rows, np.arange(100, 505))
    assert leaves[0].sealed
    assert any(leaf.flags == (False,) and not leaf.sealed for leaf in leaves)
    assert [(len(leaf.rows), leaf.flags) for leaf in leaves if leaf.flags[0] is not False] == list(
        b.scored_blocks(cases, shown, rows, d4.QUESTIONS))


def test_sealed_coverage_and_duration_parents_never_reach_guard(monkeypatch):
    cases, five = synthetic()
    six = replace(five, mode=five.mode.copy())
    six.mode[100:400] = replay.DURATION
    cases.closed_hours[100:105] = .75
    cases.closed_hours[105:400] = 2.5
    blocks = [packet(np.arange(100), "DXFN", sealed=True), packet(np.arange(100, 400), "X"),
              packet(np.arange(400, 1000))]
    calls = []
    def guard(rows):
        assert (rows >= 400).all()
        calls.append(True)
        return rows < 450
    monkeypatch.setattr(b, "ALL", 1000)
    monkeypatch.setattr(b, "INITIAL", 1000)
    assert d4.assess(cases, five, six, blocks, guard, {b.Range(0, 5)}) is None
    assert calls == [True]


def test_exhaustive_hidden_assignments_and_a_small_guard_split(monkeypatch):
    cases, five = synthetic()
    monkeypatch.setattr(b, "ALL", 1000)
    monkeypatch.setattr(b, "INITIAL", 1000)
    blocks = [packet(np.arange(5), "XF", sealed=True), packet(np.arange(5, 17)), packet(np.arange(17, 1000))]
    allowed = frozenset((b.Range(0, 5), b.Range(0, 10), b.Range(5, 10)))
    def guard(rows):
        assert rows.min() >= 5
        return ((rows >= 17) & (rows < 57)) | (rows == 5)
    band = d4.assess(cases, five, five, blocks, guard, allowed)
    assert band == b.Range(0, 10)
    # Independently enumerate every binary outcome of both opaque parents.
    for hidden in product((0, 1), repeat=17):
        assert band.lo < (40 + sum(hidden)) / 10 < band.hi
    assert d4.assess(cases, five, five, blocks, guard, frozenset()) is None
    assert d4.assess(cases, five, five, [packet(np.arange(1000))], lambda r: r < 10, allowed) is None
    assert d4.assess(cases, five, five, [packet(np.arange(1000))], lambda r: r < 11, allowed) == b.Range(0, 5)
    for bad in (blocks[:-1], blocks + [blocks[-1]], [packet(np.arange(1000), "XF")]):
        with pytest.raises(reference.GuardError):
            d4.assess(cases, five, five, bad, guard, allowed)


def test_synthetic_cohort_cannot_pose_as_the_original_prior_control():
    cases, shown = synthetic()
    with pytest.raises(reference.GuardError):
        runner.protected(cases, shown, shown)
