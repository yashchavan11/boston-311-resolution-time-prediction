"""Software properties on invented signals. These are not Boston outcome checks."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import check_grad
from threadpoolctl import threadpool_limits

from benchmarks import after_filing as demo


def test_head_derivative_and_group_pooling():
    rng = np.random.default_rng(44)
    x = rng.normal(size=(32, 4))
    origin = rng.normal(size=(32, 3))
    y = (rng.random(size=(32, 1)) < [.1, .35, .75]).astype(float)
    scale = np.array([.20, .14, .10, .13])
    def objective(w):
        return demo.loss_gradient(w, x, origin, y, scale)
    err = check_grad(lambda w: objective(w)[0], lambda w: objective(w)[1], rng.normal(size=12))
    assert err < .0001
    service = np.repeat(np.arange(4), [20, 19, 20, 21])
    assert demo.group_map(service, 5).tolist() == [0, 0, 1, 2, 0]
    with pytest.raises(ValueError):
        demo.group_map(np.array([-1, 0, 2]), 3)


def test_zero_coordinates_and_nonsensical_targets():
    d = demo.generate()
    rows = slice(0, 120)
    x = np.column_stack((np.ones(120), np.zeros(120)))
    parts = d.service[rows], d.prior[rows], d.y[rows]
    fit = demo.fit_head(x, *parts, demo.SERVICES)
    assert np.all(fit["beta"][:, 1] == 0)
    with pytest.raises(ValueError):
        demo.fit_head(x, *parts[:2], np.tile([1, 0, 1], (120, 1)), demo.SERVICES)
    with pytest.raises(ValueError):
        demo.fit_head(x * np.nan, *parts, demo.SERVICES)


def test_unavailable_or_immature_labels_do_not_affect_current_head():
    d = demo.generate()
    block = 4
    future = d.clock.observed + 7 * demo.DAY >= demo.PUBLICATIONS[block]
    assert np.any(future & (d.clock.fold < block))
    y = d.y.copy()
    y[future] = 1 - y[future, ::-1]
    with threadpool_limits(limits=1):
        ask, before = demo.issue(d, block)
        later, after = demo.issue(replace(d, y=y), block)
    np.testing.assert_array_equal(ask, later)
    for name in before:
        np.testing.assert_array_equal(before[name], after[name])
    missing = ~d.present[ask]
    assert missing.any()
    np.testing.assert_array_equal(before["bert"][missing], before["presence"][missing])


def test_only_the_late_content_changes():
    stable = demo.generate()
    drift = demo.generate(shift=True)
    for field in ("y", "service", "present", "x", "prior", "incumbent"):
        np.testing.assert_array_equal(getattr(stable, field), getattr(drift, field))
    clock = stable.clock
    early = (clock.fold >= 0) & (clock.fold < 6)
    late = clock.fold >= 6
    np.testing.assert_array_equal(stable.vectors[early], drift.vectors[early])
    first, second = demo.walk(stable), demo.walk(drift)
    group = demo.stack.PRIMARY
    mixture, weights = demo.stack.compose(first, group, stable.y, clock, demo.PUBLICATIONS)
    assert weights.shape == (demo.BLOCKS, len(group))
    for k, vector in enumerate(weights):
        selected = (clock.fold == k) & clock.usable
        components = np.stack([first[name][selected] for name in group], axis=-1)
        np.testing.assert_allclose(mixture[selected], components @ vector, atol=1.e-12, rtol=0.)
    for key in ("structured_mix", "availability_mix", "adaptive"):
        np.testing.assert_array_equal(first[key][early], second[key][early])
    for key in ("structured_mix", "availability_mix"):
        np.testing.assert_array_equal(first[key][late], second[key][late])
    fixed = (clock.fold >= 0) & (~clock.usable | (clock.fold == 0))
    for values in (first, second):
        np.testing.assert_array_equal(values["adaptive"][fixed], stable.incumbent[fixed])
        demo.stack.probabilities(values["adaptive"][late])
    # The generator intentionally makes hidden severity useful, then flips it.
    def loss(p):
        return np.mean((p[late] - stable.y[late]) ** 2)
    assert loss(first["adaptive"]) < loss(stable.incumbent) < loss(second["adaptive"])
