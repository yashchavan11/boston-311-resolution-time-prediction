"""Synthetic implementation tests for the optional visual-input design."""
from dataclasses import replace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from benchmarks import photo_replay as demo
from benchmarks.landmark_models import WEEK


@pytest.mark.parametrize("later", [False, True])
def test_unobservable_vectors_cannot_influence_either_side_of_a_fit(later):
    data = demo.generate(later)
    panel = data.panel
    rows, ask, designs = demo.designs(data, 2)
    time = data.timeline()
    assert np.all(time.observed[rows] + WEEK < time.publications[2])
    assert np.all(time.fold[ask] == 2)
    allowed = data.available()
    assert np.any(~allowed[rows]) and np.any(~allowed[ask])
    image = data.image.copy()
    image[~allowed] = np.nan
    _, _, changed = demo.designs(replace(data, image=image), 2)
    for key in designs:
        for a, b in zip(designs[key], changed[key]):
            np.testing.assert_array_equal(a, b)
    assert np.any(data.decoded & panel.clock.usable & (data.delay > data.age_for_image) & ~allowed)
    assert not allowed[~panel.clock.usable].any()


def test_only_earlier_images_are_shuffled_and_the_flag_control_is_exact():
    data = demo.generate()
    rows, _, designs = demo.designs(data, 5)
    x, test = designs["pixels"]
    shuffled, sh_test = designs["shuffled"]
    np.testing.assert_array_equal(test, sh_test)
    for full, flag in zip(designs["pixels"], designs["flag"]):
        np.testing.assert_array_equal(full[:, :-demo.WIDTH], flag)
        assert np.all(full[flag[:, -1] == 0, -demo.WIDTH:] == 0)
    mask = data.available()[rows]
    np.testing.assert_array_equal(x[~mask], shuffled[~mask])
    np.testing.assert_array_equal(x[:, :-demo.WIDTH], shuffled[:, :-demo.WIDTH])
    assert np.any(x[mask] != shuffled[mask])
    group = data.panel.service[rows] * 2 + data.panel.present[rows]
    week = data.timeline().observed[rows] // WEEK
    order = demo.permute(group, week, mask, demo.ref.SEED + 105)
    np.testing.assert_array_equal(x[order, -demo.WIDTH:], shuffled[:, -demo.WIDTH:])
    np.testing.assert_array_equal(week, week[order])
    np.testing.assert_array_equal(group, group[order])
    np.testing.assert_array_equal(order[~mask], np.flatnonzero(~mask))


def test_held_out_pixels_cannot_change_training_center_or_control():
    data = demo.generate()
    _, ask, designs = demo.designs(data, 3)
    image = data.image.copy()
    image[ask] *= -1
    _, _, changed = demo.designs(replace(data, image=image), 3)
    for key in designs:
        np.testing.assert_array_equal(designs[key][0], changed[key][0])
    np.testing.assert_array_equal(designs["flag"][1], changed["flag"][1])
    assert np.any(designs["pixels"][1] != changed["pixels"][1])


def test_wait_until_there_are_enough_observations_to_center():
    values = np.eye(43, dtype=np.float32)
    use = np.ones(len(values), bool)
    use[0] = False
    weak = demo.project_block(values, use, np.arange(32), np.arange(43))
    assert not weak.any()
    ready = demo.project_block(values, use, np.arange(33), np.arange(43))
    assert not ready[0].any()
    np.testing.assert_allclose(np.linalg.norm(ready[1:], axis=1), 3.25, rtol=1.e-6)
    with pytest.raises(ValueError):
        demo.project_block(values, use.astype(int), np.arange(33), np.arange(43))


def test_future_outcomes_do_not_change_current_predictions():
    data = demo.generate()
    changed = data.panel.y.copy()
    pending = data.timeline().observed + WEEK >= data.timeline().publications[0]
    changed[pending] = 1. - changed[pending, ::-1]
    with threadpool_limits(limits=1):
        _, before = demo.issue(data, 0)
        _, after = demo.issue(replace(data, panel=replace(data.panel, y=changed)), 0)
    for key in before:
        np.testing.assert_array_equal(before[key], after[key])
        assert np.isfinite(before[key]).all() and np.all(np.diff(before[key], axis=1) >= 0)
