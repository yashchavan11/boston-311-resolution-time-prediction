"""Independent checks on a numerical example. No pretrained model required."""
from dataclasses import replace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from benchmarks import mini_training as demo


@pytest.mark.parametrize("task", ["intake", "remaining"])
def test_future_outcomes_cannot_change_earlier_parameters(task):
    panel = demo.population(later=task == "remaining")
    until = demo.reference.PUBLICATIONS[3]
    train = np.flatnonzero(panel.clock.observed + 7 * demo.ensemble.DAY_NS < until)
    future = panel.clock.observed + 7 * demo.ensemble.DAY_NS >= until
    labels = panel.y.copy()
    vectors = panel.vectors.copy()
    labels[future] = 0.
    vectors[future] *= -1.
    with threadpool_limits(limits=1):
        expected = demo.fit_parameters(panel, train, task)
        changed = demo.fit_parameters(replace(panel, y=labels, vectors=vectors), train, task)
    for key in expected:
        np.testing.assert_array_equal(expected[key], changed[key])


def test_both_heads_reproduce_deployed_arithmetic_for_invented_signals():
    with threadpool_limits(limits=1):
        for task in demo.mf.CLOCKS:
            panel = demo.population(task == "remaining")
            out, weights = demo.walk(panel, task)
            stay = ~panel.clock.usable | ~panel.present | (panel.clock.fold <= 0)
            np.testing.assert_array_equal(out[stay], panel.incumbent[stay])
            np.testing.assert_allclose(weights.sum(axis=1), 1.)
            assert np.isfinite(out).all()
            assert np.max(abs(out - panel.incumbent)) > .01
