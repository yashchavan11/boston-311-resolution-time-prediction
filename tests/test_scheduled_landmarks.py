"""Only synthetic timestamps. Exercise exact clocks, embargoes and missing visits."""
import numpy as np
import pytest

from benchmarks.scheduled_landmarks import HOURS, HOUR, WEEK, Panel, scheduled_mass, select


def sample():
    opened = np.array([0, 0, HOUR, 32 * 24 * HOUR, 1200 * HOUR], dtype=np.int64)
    source = np.repeat([0, 1, 2], len(HOURS))
    tags = np.tile(np.arange(len(HOURS)), 3)
    dense = Panel(source, opened[source] + HOURS[tags] * HOUR)
    checks = Panel(np.arange(5), opened + 2 * HOUR)
    return opened, dense, tags, checks


def test_clock_tie_and_no_double_counting():
    opened, dense, tags, checks = sample()
    publication = 37 * 24 * HOUR + HOUR
    result = select(opened, dense, tags, checks, np.array([4]), publication)
    # Case 2 hits the exact latest-label boundary, so only its early visit is used.
    np.testing.assert_array_equal(np.unique(dense.source[result.grid]), [0, 1])
    np.testing.assert_array_equal(result.individual, [2])
    np.testing.assert_allclose(result.mass.sum(), 3.)


def test_a_later_visit_cannot_affect_the_weight_of_an_earlier_age():
    opened, grid, tags, checks = sample()
    choose = np.array([4])
    at = 37 * 24 * HOUR + 2 * HOUR
    complete = select(opened, grid, tags, checks, choose, at)
    keep = (grid.source > 0) | (tags == 0)
    partial = select(opened, Panel(grid.source[keep], grid.at[keep]), tags[keep], checks, choose, at)
    assert complete.mass[0] == partial.mass[0] == scheduled_mass()[0]
    assert partial.mass[0] < 1.
    assert partial.mass.sum() < complete.mass.sum()


def test_immature_observation_and_invalid_joins():
    opened, dense, tags, checks = sample()
    start = checks.at[3] + WEEK
    selected = select(opened, dense, tags, checks, np.array([4]), start)
    assert 3 not in selected.individual
    with pytest.raises(ValueError):
        select(opened, dense, tags, checks, np.array([1]), start)
    with pytest.raises(ValueError):
        select(opened, dense, tags[::-1], checks, np.array([4]), start)
    bad = Panel(np.r_[dense.source, 0], np.r_[dense.at, HOUR])
    with pytest.raises(ValueError):
        select(opened, bad, np.r_[tags, 0], checks, np.array([4]), start)
