"""Independent checks of the historical reference plus image residual design."""
import numpy as np
import pytest
from scipy.optimize import check_grad
from threadpoolctl import threadpool_limits

from benchmarks import photo_offset as model
from benchmarks import photo_replay as fixture


def test_offset_gradient_at_interior_and_immutable_endpoints():
    x = np.array([[1., .75], [1., .1], [1., -.85]])
    p = np.array([[0., .6, 1.], [.2, .4, .8], [.1, .1, .15]])
    y = np.array([[1., 1., 1.], [0., 1., 1.], [0., 0., 1.]])
    prior, use = model.logits(p)
    f = lambda b: model.objective(b, x, prior, use, y)
    z = np.array([.2, -.12, .3, -.7, .4, -.6])
    assert check_grad(lambda v: f(v)[0], lambda v: f(v)[1], z) < 3.e-6
    adjusted = model.corrected(p, x, z.reshape(2, 3))
    assert adjusted[0, 0] == 0. and adjusted[0, 2] == 1.
    assert (np.diff(adjusted, axis=1) >= 0).all()
    np.testing.assert_allclose(model.corrected(p, x, np.zeros((2, 3))), p, atol=1.e-15)


def test_earlier_mature_forecasts_are_required():
    items = model.MIN_PAIRED - 1
    with pytest.raises(ValueError):
        model.fit(np.ones((items, 1)), np.full((items, 3), .5), np.zeros((items, 3)))
    n = items + 1
    x = np.ones((n, 1))
    theta = model.fit(x, np.full((n, 3), .5), np.tile([0., 1., 1.], (n, 1)))
    assert theta[0, 0] < 0. < theta[0, 1]
    assert theta[0, 1] == pytest.approx(theta[0, 2])


def evaluate(sample, word, y, x):
    c, p = sample.timeline(), sample.panel
    with threadpool_limits(limits=1):
        return model.walk(c, p.service, c.observed // fixture.WEEK, y, p.incumbent,
                          sample.available(), word, x)


def test_only_past_issued_predictions_can_fit_the_correction():
    data = fixture.generate(True)
    c, p = data.timeline(), data.panel
    before = evaluate(data, p.present, p.y, data.image)
    off = ~data.available() | (c.fold < 0)
    x = data.image.copy()
    x[off] = np.nan
    y = p.y.copy()
    y[off | (c.fold == 7)] = 1. - y[off | (c.fold == 7), ::-1]
    after = evaluate(data, p.present, y, x)
    for arm in model.ARMS:
        np.testing.assert_array_equal(before[arm], after[arm])
        unchanged = off | (c.fold <= 1)
        np.testing.assert_array_equal(before[arm][unchanged], p.incumbent[unchanged])
    assert np.any(before["pixels"] != before["flag"])
    assert np.any(before["pixels"] != before["shuffled"])


def test_constant_image_and_missing_channels_have_exact_controls():
    data = fixture.generate()
    p = data.panel
    out = evaluate(data, p.present, p.y, np.zeros_like(data.image))
    for arm in ("pixels", "shuffled"):
        np.testing.assert_array_equal(out["flag"], out[arm])
    data.decoded[:] = False
    base = evaluate(data, p.present, p.y, np.full_like(data.image, np.nan))
    for arm in model.ARMS:
        np.testing.assert_array_equal(base[arm], p.incumbent)
