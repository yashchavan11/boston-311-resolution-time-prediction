"""Synthetic checks of timing, exclusion and matched evidence."""
from dataclasses import replace

import numpy as np
import pytest

from benchmarks.landmark_models import Chronology, WEEK
from benchmarks.visual_gate import available, combine


def test_only_available_at_or_before_question():
    lag = np.array([-1, 0, 121, 300, 301, 1800, 3601, 60])
    age = np.array([300, 300, 120, 300, 300, 3600, 7200, 300])
    ok = np.ones(len(lag), bool)
    ok[-1] = False
    np.testing.assert_array_equal(available(ok, lag, age), [False, True, False, True, False, True, False, False])
    with pytest.raises(ValueError):
        available(ok, lag, age.astype(float))


def setup():
    fold = np.repeat([0, 1, 2], 800)
    service = np.tile(np.repeat([1, 2, 3], [360, 360, 80]), 3)
    clock = Chronology(np.arange(len(fold)), (fold + 1) * 3 * WEEK, (fold + 1) * 3 * WEEK - 1,
                       fold, (2 * WEEK, 5 * WEEK, 8 * WEEK))
    y = np.repeat((service == 1)[:, None], 3, axis=1).astype(float)
    base = np.tile([.25, .3, .35], (len(fold), 1))
    candidate = np.tile([.75, .8, .85], (len(fold), 1))
    use = np.ones(len(fold), dtype=bool)
    return clock, service, y, base, candidate, use


def test_gate_learns_on_just_the_earlier_fold_and_shrinks_sparse_service():
    c, s, y, base, other, ok = setup()
    p, weights = combine(c, s, y, base, other, ok)
    assert np.all(weights[c.fold == 0] == 0)
    at = (c.fold == 1)
    local = [weights[at & (s == k)][0] for k in (1, 2, 3)]
    assert local[0] > local[2] >= local[1]
    # One pooled weight for the small service, with neither large service at a pure endpoint.
    assert 0. < local[0] < 1.
    assert np.all(np.diff(p, axis=1) >= 0)
    y[at] = 0.
    p2, weights2 = combine(c, s, y, base, other, ok)
    np.testing.assert_array_equal(weights[at], weights2[at])
    np.testing.assert_array_equal(p[at], p2[at])


def test_missing_channels_are_exactly_the_base_and_cannot_train_the_gate():
    c, s, y, base, other, ok = setup()
    ok[s == 2] = False
    other[~ok] = np.nan
    p, weights = combine(c, s, y, base, other, ok, weekly=True)
    np.testing.assert_array_equal(p[~ok], base[~ok])
    y[~ok] = 1.
    np.testing.assert_array_equal(combine(c, s, y, base, other, ok, weekly=True)[1], weights)
    assert np.all(weights[~ok] == 0)
    ok[:] = False
    np.testing.assert_array_equal(combine(c, s, y, base, other, ok)[0], base)


def test_training_deadline_equality_cannot_influence_later_weight():
    c, s, y, base, other, ok = setup()
    t = c.observed.copy()
    t[c.fold == 0] = c.publications[1] - WEEK
    delayed = replace(c, observed=t)
    _, weights = combine(delayed, s, y, base, other, ok)
    assert np.all(weights[c.fold == 1] == 0)
    with pytest.raises(ValueError):
        combine(c, s, y, base, other, ok.astype(int))
