"""Alternate image test holding a prior out-of-time forecast fixed.

The earlier visual gate compares whole prediction heads. Here three
corrections share an unmodified reference on the log-odds scale. The input
is a matrix of frozen numeric features, never images or media references.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from b311.resident_lab.ensemble import check, probabilities, project
from benchmarks import after_filing as ref
from benchmarks.photo_replay import WIDTH, ARMS, permute, project_block


MIN_PAIRED = 500


def logits(p):
    """Return offsets only for interior entries. Certainties are fixed separately."""
    probabilities(p)
    interior = (p > 0.) & (p < 1.)
    raw = np.zeros_like(p, dtype=np.float64)
    raw[interior] = np.log(p[interior]) - np.log1p(-p[interior])
    return raw, interior


def objective(beta, x, offset, active, y):
    v = beta.reshape(x.shape[1], 3)
    z = offset + x @ v
    # Constant terms at zero and one cannot affect the minimizer.
    loss = np.sum((np.logaddexp(0., z) - y * z) * active)
    gradient = x.T @ ((expit(z) - y) * active)
    return (float(loss + .5 * ref.PENALTY * np.sum(v * v)),
            (gradient + ref.PENALTY * v).ravel())


def fit(x, p, y):
    """Fit one intercept per deadline and, where supplied, the image residual."""
    check(p.shape == y.shape == (len(x), 3) and len(x) >= MIN_PAIRED)
    check(x.ndim == 2 and x.shape[1] >= 1 and np.isfinite(x).all() and (x[:, 0] == 1.).all())
    check(np.isin(y, [0., 1.]).all())
    probabilities(y)
    prior, active = logits(p)
    args = (x, prior, active, y)
    zeros = np.zeros(x.shape[1] * 3)
    result = minimize(objective, zeros, args=args, method="L-BFGS-B", jac=True,
                      options={"ftol": 1.e-12, "gtol": 1.e-7, "maxiter": 500})
    check(result.success and np.isfinite(result.x).all() and np.isfinite(result.fun))
    check(result.fun <= objective(zeros, *args)[0] + 1.e-8)
    return result.x.reshape(-1, 3)


def corrected(base, x, params):
    raw, active = logits(base)
    check(x.shape == (len(base), len(params)) and params.shape == (len(params), 3))
    check(np.isfinite(x).all() and np.isfinite(params).all())
    adjusted = np.where(active, expit(raw + x @ params), base)
    result = project(adjusted)
    check(np.array_equal(result[~active], base[~active]))
    return result


def walk(clock, service, week, y, base, available, words, features):
    """Fit only to earlier forecasts already issued with the full label horizon."""
    clock.validate()
    test = clock.fold >= 0
    n = len(test)
    check(available.shape == service.shape == week.shape == words.shape == (n,))
    check(available.dtype == words.dtype == bool and service.dtype.kind in "iu" and week.dtype.kind in "iu")
    check(np.all((0 <= service) & (service <= 255)) and np.all(week[test] >= 0))
    check(base.shape == y.shape == (n, 3) and features.shape == (n, WIDTH))
    check(np.issubdtype(base.dtype, np.floating) and np.isin(y[test], [0., 1.]).all())
    probabilities(base[test])
    probabilities(y[test])
    eligible = test & available
    prior = {arm: base.copy() for arm in ARMS}
    issued = np.zeros(n, bool)
    for j in range(len(clock.publications)):
        earlier, current = clock.split(j)
        train = earlier[eligible[earlier]]
        ask = current[eligible[current]]
        check(issued[train].all() and not issued[ask].any())
        issued[ask] = True
        if len(train) < MIN_PAIRED or not len(ask):
            continue
        v = project_block(features, eligible, train, train)
        z = project_block(features, eligible, train, ask)
        g = 2 * service[train].astype(np.int64) + words[train]
        order = permute(g, week[train], eligible[train], ref.SEED + 100 + j)
        col = np.ones((len(train), 1))
        intercept = np.ones((len(ask), 1))
        full = np.column_stack((intercept, z))
        # Inactive synthetic dimensions have zero coefficient under the penalty.
        nonzero = np.any(v != 0., axis=0)
        v = v[:, nonzero]
        full = full[:, np.r_[True, nonzero]]
        for arm, x, a in (("flag", col, intercept),
                          ("pixels", np.column_stack((col, v)), full),
                          ("shuffled", np.column_stack((col, v[order])), full)):
            coef = fit(x, base[train], y[train])
            prior[arm][ask] = corrected(base[ask], a, coef)
    check(np.array_equal(issued, eligible))
    for forecast in prior.values():
        probabilities(forecast[test])
        check(np.array_equal(forecast[test & ~eligible], base[test & ~eligible]))
    return prior
