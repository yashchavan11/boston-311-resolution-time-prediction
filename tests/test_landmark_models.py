"""Generated treatment of the clock, offsets, paired membership and stacking."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.special import expit

from benchmarks.landmark_models import Chronology, Residual, WEEK, bias, mix, paired_trees
from b311.resident_lab.ensemble import project


def sample():
    rng = np.random.default_rng(98031)
    fold = np.repeat(np.arange(-1, 2), 900)
    n = len(fold)
    times = (fold + 2) * 3 * WEEK
    clock = Chronology(np.arange(n), times, times - 1, fold, (5 * WEEK, 8 * WEEK))
    x = np.column_stack([rng.integers(0, 5, n), rng.integers(0, 2, n), rng.normal(size=n)])
    area = rng.integers(0, 4, (n, 1))
    area[-32:] = 17
    p = expit(x[:, 2, None] + np.array([-1., .25, 1.]))
    y = (rng.random((n, 1)) < p).astype(float)
    prior = np.broadcast_to([.25, .55, .75], (n, 3)).copy()
    return clock, x, area, y, prior


def test_binary_head_reinstates_offset_once():
    _, x, _, y, prior = sample()
    model = Residual.fit(x, y, prior)
    ask = x[:24]
    baseline = prior[:24]
    scores = model.predict(ask, baseline)
    raw = np.stack([head.predict(ask, raw_score=True, num_threads=2) for head in model.heads], axis=1)
    np.testing.assert_allclose(scores, project(expit(raw + bias(baseline))))
    alternative = model.predict(ask, baseline / 2)
    assert np.all(alternative <= scores) and (alternative < scores).any()


def test_paired_unknown_area_exact_fallback_and_future_labels():
    clock, x, area, y, prior = sample()
    enabled = area[:, 0] != 0
    ordinary, local, routed = paired_trees(clock, y, x, prior, area, enabled)
    test = clock.fold >= 0
    assert routed.any() and not routed[~enabled].any() and not routed[-32:].any()
    np.testing.assert_array_equal(ordinary[test & ~routed], local[test & ~routed])
    changed = y.copy()
    changed[clock.fold >= 0] = 0
    other, other_geo, _ = paired_trees(clock, changed, x, prior, area, enabled)
    initial = clock.fold == 0
    np.testing.assert_array_equal(ordinary[initial], other[initial])
    np.testing.assert_array_equal(local[initial], other_geo[initial])


def test_strict_calendar_no_reused_case_or_outcome_ties():
    clock, _, _, _, _ = sample()
    clock.validate()
    tie = clock.observed.copy()
    tie[2] = clock.publications[0] - WEEK
    fit, ask = replace(clock, observed=tie).split(0)
    assert 2 not in fit and 2 not in ask
    with pytest.raises(ValueError):
        replace(clock, source=np.zeros_like(clock.source)).validate()
    with pytest.raises(ValueError):
        replace(clock, cutoff=clock.observed.copy()).validate()


@pytest.mark.parametrize("weekly", [False, True])
def test_mixture_uses_only_released_and_fully_mature_predictions(weekly):
    clock, _, _, y, p = sample()
    other = np.zeros_like(y) + .1
    enabled = np.arange(len(y)) % 2 == 0
    out, weights = mix(clock, y, [p, other], enabled, weekly=weekly)
    np.testing.assert_array_equal(weights[0], [1., 0.])
    np.testing.assert_array_equal(out[~enabled], p[~enabled])
    changed = y.copy()
    changed[clock.fold != 0] = 1
    second, w2 = mix(clock, changed, [p, other], enabled, weekly=weekly)
    np.testing.assert_array_equal(second, out)
    np.testing.assert_array_equal(w2, weights)


def test_no_events_preserves_prior():
    _, x, _, y, p = sample()
    model = Residual.fit(x, np.zeros_like(y), p)
    np.testing.assert_array_equal(model.predict(x[:3], p[:3]), p[:3])
