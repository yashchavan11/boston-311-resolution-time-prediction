"""Fit a monotone two-parameter weekly adjustment on earlier forecasts."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from b311.resident_lab.adjustment import weekly
from b311.resident_lab.ensemble import check, probabilities


def fit(p, y):
    check(p.ndim == 1 and p.shape == y.shape and np.isin(y, (0, 1)).all())
    check(np.isfinite(p).all() and np.all((p >= 0.) & (p <= 1.)))
    center = np.array([0., 1.])
    if len(y) < 500 or min(y.sum(), len(y) - y.sum()) < 11:
        return center
    design = np.column_stack((np.ones(len(p)), logit(np.clip(p, .00001, .99999))))
    precision = np.array([.15, .10]) ** -2

    def loss(beta):
        z = design @ beta
        penalty = (beta - center) * precision
        value = np.sum(np.logaddexp(0., z) - y * z) + .5 * penalty @ (beta - center)
        gradient = design.T @ (expit(z) - y) + penalty
        return value, gradient

    solution = minimize(loss, center, method="L-BFGS-B", jac=True, bounds=((-1., 1.), (.5, 1.5)),
                        options={"ftol": 1.e-13, "gtol": 1.e-8})
    check(solution.success and np.isfinite(solution.x).all())
    check(loss(solution.x)[0] <= loss(center)[0] + 1.e-8)
    return solution.x


def replay(chronology, labels, forecasts, training, apply):
    chronology.validate()
    test = chronology.fold >= 0
    check(training.dtype == apply.dtype == bool and training.shape == apply.shape == test.shape)
    check(labels.shape == forecasts.shape == (len(test), 3))
    check(np.isin(labels, (0, 1)).all())
    probabilities(forecasts[test])
    result = forecasts.copy()
    params = []
    for j in range(len(chronology.publications)):
        earlier, today = chronology.split(j)
        # The first window carries the unchanged structured prior.
        fit_rows = earlier[training[earlier] & (chronology.fold[earlier] > 0)]
        coeff = fit(forecasts[fit_rows, 2], labels[fit_rows, 2])
        params.append(coeff)
        mask = today[apply[today]]
        result[mask] = weekly(forecasts[mask], coeff)
    check(np.array_equal(forecasts[test, :2], result[test, :2]))
    check(np.array_equal(forecasts[test & ~apply], result[test & ~apply]))
    probabilities(result[test])
    return result, np.stack(params)
