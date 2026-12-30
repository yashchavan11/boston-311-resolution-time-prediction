"""All histories, times and outcomes are generated here."""
import numpy as np
import pytest

from benchmarks.landmark_models import Chronology, WEEK
from benchmarks.late_support import HOUR, DAY, Support
from benchmarks import wait_direction as wd


def test_directions_require_strict_separation_and_cannot_mask_existing_answers():
    lo = np.array([.1, .1, .60, .61, .4, .2, .7, .1, .1])
    hi = np.array([.39, .4, .9, .79, .6, .3, .8, .2, .2])
    counts = np.full(9, 100)
    counts[5] = 99
    admissible = np.ones(9, bool)
    admissible[6] = False
    history = Support((lo + hi) / 2, lo, hi, admissible)
    eligible = np.ones(9, bool)
    eligible[7] = False
    shown = np.arange(9) == 8
    assert wd.direction(history, counts, eligible, shown).tolist() == [-1, 0, 0, 1, 0, 0, 0, 0, 0]
    with pytest.raises(ValueError):
        wd.direction(history, counts, eligible.astype(int), shown)


def test_transfer_is_not_closure_and_equality_at_the_cutoff_is_immature():
    opened = np.r_[np.zeros(100, np.int64), DAY]
    stopped = opened + 4 * DAY
    service = np.ones(len(opened), int)
    closure = np.arange(len(opened)) < 12
    # Every other report leaves the queue without recorded closure.
    checked = np.full(2, DAY, np.int64)
    cutoff = 9 * DAY + HOUR + np.arange(2, dtype=np.int64)
    hist, n = wd.history_at(opened, stopped, closure, service, np.ones(2, int), cutoff, checked)
    np.testing.assert_array_equal(n, [100, 101])
    np.testing.assert_allclose(hist.probability, [.12, 12. / 101])
    np.testing.assert_array_equal(wd.direction(hist, n, np.ones(2, bool), np.zeros(2, bool)), [-1, -1])


def test_maximum_age_requires_survival_past_the_exact_boundary():
    opened = np.zeros(105, np.int64)
    stopped = np.r_[np.full(5, 30 * DAY), np.full(100, 33 * DAY)]
    closure = np.arange(len(opened)) >= 23
    hist, n = wd.history_at(opened, stopped, closure, opened, np.array([0, 0]),
                            np.full(2, 38 * DAY), np.array([30 * DAY - 1, 30 * DAY]))
    np.testing.assert_array_equal(n, [100, 100])
    # The halfway point includes the five cases exiting exactly at the upper edge.
    # Require the conservative *lower* bound for the entire band to clear 60%.
    np.testing.assert_allclose(hist.probability, 82. / 105)
    assert np.all(hist.lower > .60)
    # A different service with no history cannot borrow this majority.
    absent, count = wd.history_at(opened, stopped, closure, opened, np.ones(1, int),
                                  np.array([38 * DAY]), np.array([30 * DAY]))
    assert not count.any() and not absent.admissible.any()


def test_earlier_majority_never_uses_current_or_immature_outcomes():
    f = np.repeat([-1, 0, 1], 140)
    observed = np.repeat([WEEK, 4 * WEEK, 8 * WEEK], 140).astype(np.int64)
    observed[100:140] = 2 * WEEK
    c = Chronology(np.arange(len(f)), observed, observed - 1, f, (3 * WEEK, 7 * WEEK))
    active = np.ones(len(f), bool)
    closed = np.arange(len(f)) >= 50
    baseline = wd.constant(c, active, closed)
    assert np.all(baseline[f == 0] == -1) and np.all(baseline[f == 1] == 1)
    closed[f == 1] = False
    np.testing.assert_array_equal(wd.constant(c, active, closed), baseline)
    active[1] = False
    assert np.all(wd.constant(c, active, closed)[f == 0] == 0)


def test_both_resampling_clocks_require_a_stable_majority():
    week = np.repeat(np.arange(15), 60)
    pos = np.tile(np.arange(60), 15)
    assert wd.evidence(pos < 48, week)
    assert not wd.evidence(pos < 36, week)
    assert not wd.evidence((pos < 42) & (week > 1), week)
    assert not wd.evidence(pos[:450] < 48, week[:450])
    assert not wd.evidence((pos < 48)[60:], week[60:])
