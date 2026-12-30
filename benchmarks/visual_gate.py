"""Earlier-only, partially pooled gate for an optional, time-stamped feature.

The caller supplies matched forecasts, never media, timestamps from a later
update, URLs or a reason for missingness. A service earns a separate weight
only after sufficient paired, fully observed forecasts.
"""
from __future__ import annotations

import numpy as np

from b311.resident_lab.ensemble import check, probabilities, stack_weights


LOCAL_SUPPORT = 200
PRIOR_STRENGTH = 200.


def available(decoded, lag_seconds, age_seconds):
    """A missing or future upload is indistinguishable from no usable image."""
    check(decoded.ndim == 1 and decoded.dtype == bool)
    for v in (lag_seconds, age_seconds):
        check(v.shape == decoded.shape and v.dtype.kind in "iu")
    check((age_seconds >= 0).all())
    return decoded & (lag_seconds >= 0) & (lag_seconds <= 3600) & (lag_seconds <= age_seconds)


def combine(chronology, service, y, base, alternative, enabled, *, weekly=False):
    """Blend at a shared weight across deadlines so predictions stay ordered."""
    chronology.validate()
    full = chronology.fold >= 0
    check(service.shape == enabled.shape == full.shape and enabled.dtype == bool)
    check(service.dtype.kind in "iu" and np.all(service >= 0))
    check(y.shape == base.shape == alternative.shape == (len(full), 3))
    check(np.isin(y, (0, 1)).all() and np.all(np.diff(y.astype(float), axis=1) >= 0))
    probabilities(base[full])
    probabilities(alternative[enabled & full])
    h = slice(2, 3) if weekly else slice(None)
    chosen = np.zeros(len(full), float)
    answered = np.zeros(len(full), bool)
    result = base.copy()

    def weight(rows):
        z = np.stack([base[rows, h], alternative[rows, h]], axis=2)
        return stack_weights(z, y[rows, h])[1]

    for j in range(len(chronology.publications)):
        past, today = chronology.split(j)
        known = past[full[past] & enabled[past]]
        ask = today[enabled[today]]
        check(answered[known].all() and not answered[ask].any())
        overall = weight(known)
        chosen[ask] = overall
        for s in np.unique(service[ask]):
            grouped = known[service[known] == s]
            if len(grouped) >= LOCAL_SUPPORT:
                local = weight(grouped)
                chosen[ask[service[ask] == s]] = (
                    len(grouped) * local + PRIOR_STRENGTH * overall
                ) / (len(grouped) + PRIOR_STRENGTH)
        answered[ask] = True
    check(np.array_equal(full & enabled, answered))
    check(np.isfinite(chosen).all() and np.all((chosen >= 0) & (chosen <= 1)))
    use = full & (chosen > 0.)
    w = chosen[use, None]
    result[use] = np.clip((1. - w) * base[use] + w * alternative[use], 0., 1.)
    probabilities(result[full])
    check(np.array_equal(result[full & ~enabled], base[full & ~enabled]))
    return result, chosen
