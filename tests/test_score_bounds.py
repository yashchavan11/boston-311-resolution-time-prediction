"""Generated checks for the paired difference when some records or labels are absent."""
from itertools import product

import numpy as np
import pytest

from benchmarks.score_bounds import Bounds, missing_reports, paired_bounds


def brute(a, b, observed):
    n, h = observed.shape
    values = []
    for k in product(range(h + 1), repeat=n):
        y = (np.arange(h) >= np.array(k)[:, None]).astype(int)
        if np.all(np.isnan(observed) | (observed == y)):
            values.append(np.mean((b - y)**2 - (a - y)**2))
    return min(values), max(values)


def test_unknown_deadlines_agree_with_complete_enumeration():
    rng = np.random.default_rng(311)
    for _ in range(35):
        a = np.sort(rng.random((3, 3)), axis=1)
        b = np.sort(rng.random((3, 3)), axis=1)
        observed = (np.arange(3) >= rng.integers(4, size=(3, 1))).astype(float)
        observed[rng.random(observed.shape) < .6] = np.nan
        expected = brute(a, b, observed)
        result = paired_bounds(a, b, observed)
        np.testing.assert_allclose([result.low, result.high], expected, atol=1e-13)
        flip = paired_bounds(b, a, observed)
        np.testing.assert_allclose([flip.low, flip.high], [-result.high, -result.low], atol=1e-13)


def test_no_impossible_history_in_worst_case():
    # Opposite errors across two horizons. Maximizing each independently
    # would allow [1, 0], which a cumulative event cannot realize.
    result = paired_bounds([[.4, .6]], [[.1, .9]], [[np.nan, np.nan]])
    paths = [[0, 0], [0, 1], [1, 1]]
    a, b = np.array([.4, .6]), np.array([.1, .9])
    possible = [np.mean((b-y)**2-(a-y)**2) for y in map(np.array, paths)]
    impossible = np.array([1, 0])
    assert np.mean((b-impossible)**2-(a-impossible)**2) > result.high
    assert result.high == pytest.approx(max(possible))


def test_transfer_is_zero_through_all_questions():
    values = paired_bounds([[.1, .3, .9]], [[0., 0., 0.]], [[0, 0, 0]])
    assert values.high == values.low == pytest.approx(-.91 / 3)


def test_missing_rows_widen_the_answer_but_are_not_imputed():
    seen = Bounds(-.015, -.005)
    assert missing_reports(seen, 0.) == seen
    assert missing_reports(seen, 1.) == Bounds(-1., 1.)
    case = missing_reports(seen, .1, unseen=Bounds(.02, .03))
    assert case.low == pytest.approx(-.0115)
    assert case.high == pytest.approx(-.0015)
    assert missing_reports(seen, .1).high > 0


@pytest.mark.parametrize("value", [-.01, 1.1, True, None, np.nan, "0.4", np.inf])
def test_bad_fractions(value):
    with pytest.raises(ValueError):
        missing_reports(Bounds(-.4, .3), value)


@pytest.mark.parametrize("low, high", [(-1.01, 0), (0, 1.01), (.4, -.5), (0, np.nan), (True, 1)])
def test_bad_bounds(low, high):
    with pytest.raises(ValueError):
        Bounds(low, high)


@pytest.mark.parametrize("a, b, y", [
    ([[.4]], [[.3]], [[.2]]),
    ([[.4]], [[]], [[0]]),
    ([[.4]], [[np.nan]], [[1]]),
    ([[.4, .2]], [[.3, .5]], [[0, 0]]),
    ([[.4, .6]], [[.3, .5]], [[1, 0]]),
    ([[.4]], [[1.01]], [[0]]),
    ([[.4]], [[".1"]], [[0]]),
    ([], [], []),
])
def test_misaligned_or_invalid_predictions(a, b, y):
    with pytest.raises(ValueError):
        paired_bounds(a, b, y)
