"""Generated checks of optional recalibration, never a live threshold update."""
import numpy as np
import pytest

from benchmarks.landmark_models import Chronology, WEEK
from benchmarks.weekly_calibration import fit, replay
from b311.resident_lab.adjustment import weekly


def test_adjustment_is_identity_for_sparse_or_single_class_training():
    np.testing.assert_array_equal(fit(np.full(1200, .8), np.zeros(1200)), [0., 1.])
    np.testing.assert_array_equal(fit(np.full(200, .8), np.arange(200) % 2), [0., 1.])
    x = np.array([[0., .5, 1.], [.05, .11, .16]])
    np.testing.assert_array_equal(weekly(x, np.array([0., 1.])), x)
    with pytest.raises(ValueError):
        weekly(x, np.array([0., -.5]))


def test_a_shorter_deadline_cannot_move_even_if_the_week_would_fall_below_it():
    original = np.array([[.4, .43, .43], [.2, .55, .55]])
    adjusted = weekly(original, np.array([-1., 1.]))
    np.testing.assert_array_equal(adjusted[:, :2], original[:, :2])
    np.testing.assert_array_equal(adjusted[:, 2], adjusted[:, 1])


def test_only_mature_noninitial_forecasts_can_change_calibration():
    fold = np.repeat(np.arange(4), 1200)
    n = len(fold)
    at = (fold + 1) * 3 * WEEK
    chronology = Chronology(np.arange(n), at, at - 2, fold, tuple(k * 3 * WEEK - 3 for k in range(1, 5)))
    y = np.tile([0., 0., 1.], (n, 1))
    y[::3] = 0.
    p = np.tile([.2, .45, .87], (n, 1))
    use = np.arange(n) % 4 != 0
    before, params = replay(chronology, y, p, use, use)
    np.testing.assert_array_equal(before[fold < 2], p[fold < 2])
    np.testing.assert_array_equal(before[~use], p[~use])
    assert before[(fold == 2) & use, 2].mean() < .87
    y[(fold == 0) | (fold == 3)] = 0.
    after, following = replay(chronology, y, p, use, use)
    np.testing.assert_array_equal(params, following)
    np.testing.assert_array_equal(before, after)
