"""The late-support experiment uses generated histories with closed and competing exits."""
import numpy as np
import pytest

from benchmarks.late_support import HOUR, DAY, Support, estimate, wilson


def test_wilson_including_empty_group_and_complements():
    n = np.array([0, 10, 20, 20])
    pos = np.array([0, 5, 3, 17])
    lo, hi = wilson(pos, n)
    assert lo[0] == 0 and hi[0] == 1
    assert lo[1] == pytest.approx(.236593, abs=1.e-6)
    assert hi[2] == pytest.approx(1 - lo[3])


def test_hours_work_with_and_without_a_large_surviving_share():
    # The first group includes many early closures. Among survivors the
    # underlying histories for the two issue types are identical.
    duration = np.array([HOUR] * 2000 + ([2 * DAY] * 60 + [12 * DAY] * 140) * 2)
    values = np.r_[np.ones(2200, int), np.full(200, 2)]
    zero = np.zeros(len(duration), np.int64)
    event = np.ones(len(duration), bool)
    active = np.array([1, 2, 3])
    result = estimate(zero, duration, event, values, active, np.full(3, 11 * DAY), np.full(3, DAY))
    assert result.admissible.tolist() == [True, True, False]
    np.testing.assert_allclose(result.probability, [.30, .30, 0.])


def test_later_postings_and_nonqualifying_exits_do_not_leak_into_counts():
    starts = np.r_[np.zeros(200, np.int64), np.full(40, DAY)]
    duration = np.array([3 * DAY] * 80 + [20 * DAY] * 120 + [4 * DAY] * 40)
    groups = np.zeros(len(starts), int)
    event = np.ones(len(starts), bool)
    event[:20] = False
    until = np.array([9 * DAY + HOUR, 9 * DAY + HOUR + 1])
    age = np.full(2, DAY)
    result = estimate(starts, starts + duration, event, groups, np.zeros(2, int), until, age)
    np.testing.assert_allclose(result.probability, [.3, 100. / 240.])
    # Move every exit after the cutoff. No earlier label can change.
    later = starts + duration
    later[later > until[-1]] += DAY
    other = estimate(starts, later, event, groups, np.zeros(2, int), until, age)
    np.testing.assert_array_equal(result.probability, other.probability)


def test_uncertain_band_does_not_pass_and_no_display_is_clipped():
    duration = np.full(300, DAY + HOUR // 2)
    t = np.zeros(len(duration), np.int64)
    result = estimate(t, duration, np.ones(len(t), bool), t, np.zeros(1, int),
                      np.array([20 * DAY]), np.array([DAY]))
    assert not result.admissible.any()
    policy = Support(np.array([.01, .01, .4, .3]), np.zeros(4), np.array([.08, .11, .5, .4]), np.ones(4, bool))
    numbers, broad = policy.classify(np.full(4, 4 * DAY))
    assert numbers.tolist() == [0, 0, 0, 3]
    assert broad.tolist() == [True, False, False, False]
    with pytest.raises(ValueError):
        policy.classify(np.full(4, 31 * DAY))
