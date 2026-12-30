"""Deadline selection changes the question. It must never inflate a chance."""
import itertools

import numpy as np
import pytest

from b311.resident_lab.deadlines import Deadline, batch, ceiling, select
from b311.resident_lab.conditional import frequency


@pytest.mark.parametrize("seconds,expected", [(0, 9), (86399, 9), (86400, 6),
                                               (259200, 6), (259201, 3), (2592000, 3)])
def test_working_age_limits(seconds, expected):
    assert ceiling(seconds) == expected
    for p in np.linspace(0., 1., 201):
        weekly = frequency(p, seconds / 3600.)
        assert select((0., 0., p), (True,) * 3, seconds) == (Deadline(7, weekly) if weekly else None)


def test_priority_and_support():
    all_three = (True,) * 3
    assert select((.25, .55, .91), all_three, 300) == Deadline(7, 9)
    assert select((.25, .55, .95), all_three, 300) == Deadline(3, 6)
    assert select((.25, .55, .95), (True, False, True), 300) == Deadline(1, 3)
    assert select((.25, .55, .95), (True, True, False), 300) is None
    assert select((.25, .55, .95), all_three, 259201) == Deadline(1, 3)
    assert select((.45, .55, .95), all_three, 259201) is None
    assert select((.01, .02, .049), all_three, 300) is None
    assert select((.04, .99, 1.), all_three, 300) is None


def test_batch_matches_independent_resident_selector():
    rng = np.random.default_rng(8443)
    age = rng.integers(300, 2592001, 2400)
    scores = np.sort(rng.choice(np.linspace(0, 1, 101), size=(len(age), 3)), axis=1)
    for flags in itertools.product([False, True], repeat=3):
        allowed = np.tile(flags, (len(age), 1))
        for p in (scores, scores.astype("f4")):
            days, values = batch(p, allowed, age)
            for i, (vector, elapsed) in enumerate(zip(p, age)):
                answer = select(tuple(vector), flags, int(elapsed))
                assert days[i] == (answer.days if answer else 0)
                assert values[i] == (answer.tenth if answer else 0)


@pytest.mark.parametrize("p,gate,age", [
    ((.1, .5, .4), (True,) * 3, 45),
    ((.1, .5, np.nan), (True,) * 3, 30),
    ((.1, .5, float("inf")), (True,) * 3, 30),
    ((True, 1., 1.), (True,) * 3, 21),
    ((.1, .5, .8), (True, 1, True), 60),
    ((.1, .5, .8), (True,) * 3, -1),
    ((.1, .5, .8), (True,) * 3, True),
    ((.1, .5, .8), (True,) * 3, 2592001),
])
def test_malformed_questions_fail_closed(p, gate, age):
    with pytest.raises(ValueError):
        select(p, gate, age)


def test_bad_batch_cannot_change_or_infer_support():
    allowed = np.ones((1, 3), bool)
    with pytest.raises(ValueError):
        batch(np.ones((1, 2)), allowed, np.array([300]))
    with pytest.raises(ValueError):
        batch(np.ones((1, 3)), allowed.astype(int), np.array([300]))
    with pytest.raises(ValueError):
        batch(np.ones((1, 3)), allowed, np.array([True]))
