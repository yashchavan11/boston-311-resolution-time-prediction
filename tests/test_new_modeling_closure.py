"""What a closure means: the spot before and after it, on invented places and times."""
import numpy as np
import pandas as pd
import pytest

from benchmarks.new_modeling import closure_meaning as cm


def test_distances_are_in_metres():
    a = cm.metres(np.array([42.3300, 42.3300 + 30 / cm.METRES_PER_DEGREE]), np.array([-71.06, -71.06]))
    assert np.hypot(*(a[1] - a[0])) == pytest.approx(30.0, abs=1e-6)
    east = cm.metres(np.array([42.33, 42.33]), np.array([-71.06, -71.06 + 0.001]))
    assert np.hypot(*(east[1] - east[0])) == pytest.approx(82.3, abs=0.2)                  # a thousandth of a degree of longitude in Boston


def test_a_spot_is_looked_at_before_the_filing_and_after_the_closing_and_not_in_between():
    #                 the request | 5 days before | while it was open | 3 days after it closed | 20 days after | 3 days after, 50 metres away
    points = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 5.0], [0.0, 20.0], [5.0, 5.0], [50.0, 0.0]])
    opened = np.array([100.0, 95.0, 101.0, 106.0, 123.0, 106.0]); closed = np.array([103.0, 96.0, np.inf, np.inf, np.inf, np.inf])
    before, after = cm.reported_around(points, opened, closed, np.array([0]))
    assert before.tolist() == [True] and after.tolist() == [True]
    before, after = cm.reported_around(points[[0, 2, 4, 5]], opened[[0, 2, 4, 5]], closed[[0, 2, 4, 5]], np.array([0]))
    assert before.tolist() == [False] and after.tolist() == [False]                         # filed while open, too late, or too far


def test_two_kinds_are_compared_on_the_same_mix_of_services():
    share = pd.Series({"quick": 0.10, "slow": 0.50})
    assert cm.same_mix(share, pd.Series({"quick": 100, "slow": 100})) == pytest.approx(0.30)
    assert cm.same_mix(share, pd.Series({"quick": 300, "slow": 100, "absent": 999})) == pytest.approx(0.20)


def test_the_closing_notes_of_staff_are_not_read():
    import inspect
    source = inspect.getsource(cm.main)
    assert "closure_reason" not in source and "case_title" not in source and "location" not in source
