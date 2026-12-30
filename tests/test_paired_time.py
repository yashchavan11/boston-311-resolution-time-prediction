"""Paired resampling and displayed calibration with synthetic binary outcomes."""
import numpy as np
import pytest

from benchmarks.paired_time import compare, displayed, DRAWS, draws, SEED


def test_resampling_matches_direct_draws_for_unequal_periods():
    rng = np.random.default_rng(85)
    weeks = np.repeat(np.arange(15), np.arange(31, 46))
    n = len(weeks)
    y = (rng.random((n, 1)) < [.3, .5, .9]).astype(float)
    a = np.broadcast_to([.1, .45, .7], y.shape)
    b = np.broadcast_to([.3, .49, .82], y.shape)
    result = compare(y, a, b, weeks)
    assert result.control == pytest.approx(np.mean((a - y) ** 2))
    assert result.candidate == pytest.approx(np.mean((b - y) ** 2))
    generator = np.random.default_rng(SEED)
    for size, group, band in ((15, weeks, result.week), (8, weeks // 2, result.window)):
        query = generator.integers(0, size, (DRAWS, size))
        scores = []
        for p in (a, b):
            blocks = np.array([np.sum((p[group == i] - y[group == i]) ** 2) for i in range(size)])
            scores.append(blocks[query].sum(axis=1))
        x = (1 - scores[1] / scores[0]) * 100.
        np.testing.assert_allclose(np.quantile(x, [.025 / 20, 1 - .025 / 20]), band)
    assert all(not a.flags.writeable for a in draws())


def test_identical_prediction_is_neither_a_win_nor_a_gain():
    weeks = np.repeat(np.arange(15), 20)
    y = (np.arange(len(weeks)) % 2)[:, None]
    p = np.full(y.shape, .5)
    result = compare(y, p, p.copy(), weeks)
    assert result.ties == 8 and result.wins == 0
    assert not result.supported() and result.improvement == 0


def test_opposite_display_errors_do_not_disappear_inside_bins():
    weeks = np.repeat(np.arange(15), 20)
    y = np.arange(len(weeks)) % 2
    show = np.where(y == 1, 8, 2)
    cal = displayed(y, show, weeks)
    assert cal.gap == pytest.approx(0.)
    assert cal.brier == pytest.approx(.04)
    assert cal.absolute_gap == pytest.approx(20.)


def test_missing_period_and_invalid_outcomes_fail_closed():
    y = (np.arange(100) % 2)[:, None]
    p = np.ones_like(y, float) / 2
    with pytest.raises(ValueError):
        compare(y, p, p, np.arange(100) % 14)
    with pytest.raises(ValueError):
        compare(y + 1, p, p, np.arange(100) % 15)
    with pytest.raises(ValueError):
        displayed(y[:, 0], np.ones(100, float), np.arange(100) % 15)
