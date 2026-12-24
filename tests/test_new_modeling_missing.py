"""What the file does not say: two ends for a share, on invented requests."""
import numpy as np
import pandas as pd
import pytest

from benchmarks.new_modeling import missing_outcomes as mo


def test_the_truth_lies_between_two_ends():
    closed, handed = np.array([1, 1, 0, 0, 0], dtype=bool), np.array([0, 0, 1, 0, 0], dtype=bool)
    low, high = mo.ends(closed, handed)
    assert low == pytest.approx(0.4) and high == pytest.approx(0.6)
    assert mo.ends(closed, np.zeros(5, dtype=bool)) == (0.4, 0.4)


def test_groups_are_compared_on_the_same_types():
    share = pd.Series({"pothole": 0.9, "sidewalk": 0.1})
    assert mo.same_types(share, pd.Series({"pothole": 10, "sidewalk": 30})) == pytest.approx(0.3)


def test_nothing_is_corrected_and_the_header_says_so():
    text = " ".join(mo.__doc__.split())
    assert "It corrects nothing" in text and "Descriptive: nothing is fitted" in text
