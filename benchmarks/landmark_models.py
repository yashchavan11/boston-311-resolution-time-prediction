"""Reproducible probability heads and chronological stacking for landmark questions.

The first two design columns code service and family. Any optional geography
matrix starts with a coarse neighborhood code. The rest are earlier counts,
calendar features, priors and elapsed age. No free-text fields enter the trees.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit

from b311.resident_lab.ensemble import check, probabilities, project, stack_weights


WEEK = 7 * 86_400_000_000_000
ROUNDS = 160
OPTIONS = {
    "objective": "binary",
    "learning_rate": .045,
    "num_leaves": 15,
    "max_depth": 6,
    "min_data_in_leaf": 160,
    "lambda_l2": 16.,
    "seed": 31127031,
    "deterministic": True,
    "force_col_wise": True,
    "boost_from_average": False,
    "verbosity": -1,
}


def bias(prior: np.ndarray) -> np.ndarray:
    probabilities(prior)
    return logit(np.clip(prior, .005, .995))


@dataclass(frozen=True)
class Residual:
    heads: tuple
    width: int

    @classmethod
    def fit(cls, x, y, prior, categorical=(0, 1), *, threads=2):
        import lightgbm as lgb

        check(x.ndim == 2 and np.isfinite(x).all() and len(x) >= 100)
        check(y.shape == prior.shape == (len(x), 3))
        check(np.isin(y, (0, 1)).all() and np.all(np.diff(y.astype(float), axis=1) >= 0))
        check(type(threads) is int and 1 <= threads <= 8)
        check(all(0 <= i < x.shape[1] for i in categorical))
        for i in categorical:
            check((x[:, i] >= 0).all() and np.all(x[:, i] == np.floor(x[:, i])))
        offsets = bias(prior)
        models = []
        for j in range(3):
            if y[:, j].min() == y[:, j].max():
                models.append(None)
                continue
            data = lgb.Dataset(x, label=np.ascontiguousarray(y[:, j]), categorical_feature=list(categorical),
                               init_score=np.ascontiguousarray(offsets[:, j]), free_raw_data=True)
            models.append(lgb.train({**OPTIONS, "num_threads": threads}, data, num_boost_round=ROUNDS))
        return cls(tuple(models), x.shape[1])

    def predict(self, x, prior, *, threads=2):
        check(x.shape == (len(prior), self.width) and np.isfinite(x).all())
        check(type(threads) is int and 1 <= threads <= 8)
        prior_logit = bias(prior)
        out = prior.copy().astype(float)
        for j, model in enumerate(self.heads):
            if model is not None:
                # LightGBM does not include the per-row training offset at inference.
                change = model.predict(x, raw_score=True, num_threads=threads)
                out[:, j] = expit(prior_logit[:, j] + change)
        return project(out)


@dataclass(frozen=True)
class Chronology:
    source: np.ndarray
    observed: np.ndarray
    cutoff: np.ndarray
    fold: np.ndarray
    publications: tuple[int, ...]

    def validate(self):
        check(self.source.ndim == 1 and self.source.dtype.kind in "iu")
        check(len(np.unique(self.source)) == len(self.source))
        check(all(x.shape == self.source.shape and x.dtype.kind in "iu"
                  for x in (self.observed, self.cutoff, self.fold)))
        check(self.observed.dtype == self.cutoff.dtype == np.dtype("int64"))
        check(len(self.publications) >= 2 and all(b > a for a, b in zip(self.publications, self.publications[1:])))
        check(np.isin(self.fold, np.arange(-1, len(self.publications))).all())
        check((self.cutoff < self.observed).all())
        for j, pub in enumerate(self.publications):
            mask = self.fold == j
            check(mask.any() and (self.cutoff[mask] >= pub).all())

    def split(self, j):
        check(0 <= j < len(self.publications))
        fit = (self.fold < j) & (self.observed + WEEK < self.publications[j])
        pred = self.fold == j
        check(not (fit & pred).any())
        return np.flatnonzero(fit), np.flatnonzero(pred)


def mix(clock, y, models, enabled, *, weekly=False):
    """Stack already issued forecasts only. No updating from the current block."""
    clock.validate()
    check(1 <= len(models) <= 5 and y.shape == (len(clock.fold), 3))
    check(enabled.dtype == bool and enabled.shape == clock.fold.shape)
    check(np.isin(y, (0, 1)).all() and (np.diff(y.astype(float), axis=1) >= 0).all())
    test = clock.fold >= 0
    for p in models:
        check(p.shape == y.shape)
        probabilities(p[test])
    issued = np.zeros_like(test)
    out = models[0].copy()
    weights = []
    h = slice(2, 3) if weekly else slice(None)
    for j in range(len(clock.publications)):
        past, today = clock.split(j)
        known = past[enabled[past] & test[past]]
        query = today[enabled[today]]
        check(issued[known].all() and not issued[query].any())
        stack = np.stack([p[known, h] for p in models], axis=2)
        w = stack_weights(stack, y[known, h])
        lookup = np.stack([p[query] for p in models], axis=2)
        out[query] = np.clip(lookup @ w, 0., 1.)
        weights.append(w)
        issued[query] = True
    check(np.array_equal(issued, enabled & test))
    check(np.array_equal(out[test & ~enabled], models[0][test & ~enabled]))
    probabilities(out[test])
    return out, np.stack(weights)


def paired_trees(clock, y, x, prior, geo, has_area, *, threads=2):
    """Fit two matched heads. The geographic arm falls back exactly on unknown areas."""
    clock.validate()
    check(has_area.shape == clock.fold.shape and has_area.dtype == bool)
    check(len(x) == len(geo) == len(clock.fold) and np.isfinite(geo).all())
    check(np.array_equal(geo[:, 0] > 0, has_area))
    out = np.full(y.shape, np.nan)
    local = np.full_like(out, np.nan)
    routed = np.zeros_like(has_area)
    combined = np.column_stack((x, geo))
    for j in range(len(clock.publications)):
        fit, ask = clock.split(j)
        check(not np.intersect1d(clock.source[fit], clock.source[ask]).size)
        base = Residual.fit(x[fit], y[fit], prior[fit], threads=threads)
        out[ask] = base.predict(x[ask], prior[ask], threads=threads)
        local[ask] = out[ask]
        seen = np.unique(geo[fit, 0][has_area[fit]])
        take = ask[has_area[ask] & np.isin(geo[ask, 0], seen)]
        if len(take):
            enriched = Residual.fit(combined[fit], y[fit], prior[fit], (0, 1, x.shape[1]), threads=threads)
            local[take] = enriched.predict(combined[take], prior[take], threads=threads)
            routed[take] = True
    test = clock.fold >= 0
    check(np.array_equal(local[test & ~routed], out[test & ~routed]))
    probabilities(out[test])
    probabilities(local[test])
    return out, local, routed
