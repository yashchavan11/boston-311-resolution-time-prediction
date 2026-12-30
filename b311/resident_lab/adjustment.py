"""An optional, fixed weekly probability adjustment for a signed release."""
from __future__ import annotations

import numpy as np

from .ensemble import check, probabilities


def weekly(curves, coefficients):
    """Leave the shorter filing deadlines unchanged and preserve monotonicity."""
    probabilities(curves)
    check(curves.shape[1] == 3 and coefficients.shape == (2,))
    a, b = coefficients
    check(-1. <= a <= 1. and .5 <= b <= 1.5)
    out = curves.astype(np.float64, copy=True)
    if a == 0 and b == 1:
        return out
    p = np.clip(out[:, 2], .00001, .99999)
    log_odds = np.log(p) - np.log1p(-p)
    z = 1. / (1. + np.exp(-a - b * log_odds))
    out[:, 2] = np.maximum(out[:, 1], z)
    probabilities(out)
    return out
