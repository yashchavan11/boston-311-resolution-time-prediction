"""From visible features to conditional hazards. No access to simulator truth."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

import settings as cfg
from generator import Visible, check, labels, unpack


def structured(cells):
    check(cells.ndim == 1 and cells.size > 0 and np.all((0 <= cells) & (cells < cfg.N_CELLS)),
          "Invalid public context")
    return np.eye(cfg.N_CELLS)[cells]


def vocabulary(visible):
    return tuple(int(code) for code in np.unique(visible.glyphs[visible.text]) if code > 0)


def internal_design(arm, cells, visible, known):
    check(arm in ("flags", "tokens", "pixels", "both"), "Invalid internal arm")
    mt, mi = visible.text, visible.image
    columns = [structured(cells), mt, mi, mt & mi]
    if arm in ("tokens", "both"):
        columns.extend(mt & (visible.glyphs == code).any(axis=1) for code in known)
    if arm in ("pixels", "both"):
        base = visible.tiles.min(axis=(1, 2))
        area = (visible.tiles > base[:, None, None]).sum(axis=(1, 2))
        columns.extend([mi & (area > np.mean(np.square(cfg.WIDTHS))), mi & (base > np.mean(cfg.BACKGROUNDS))])
    return np.column_stack(columns)


def class_targets(events, soft=None, eligible=None):
    """A unit of target mass per observed interval, zero after exit."""
    labels(events)
    at_risk = events >= 0
    hard = np.eye(3)[np.maximum(events, 0)]
    if soft is not None:
        check(soft.shape == hard.shape and eligible is not None
              and eligible.shape == (len(events),) and eligible.dtype == bool, "Soft label shape mismatch")
        q = soft[eligible]
        check(len(q) and np.isfinite(q).all() and np.all((q >= 0) & (q <= 1))
              and np.allclose(q.sum(axis=2), 1, rtol=0, atol=1e-10), "Invalid teacher distribution")
        hard[eligible] = (1 - cfg.SOFT_WEIGHT) * hard[eligible] + cfg.SOFT_WEIGHT * q
    target = hard * at_risk[..., None]
    check(np.allclose(target.sum(axis=2), at_risk.astype(float), atol=1e-10, rtol=0),
          "Conditional risk set changed")
    return target


def grouped(features, target):
    """Lossless grouping of binary patterns avoids expanding fractional labels."""
    check(features.ndim == 2 and 0 < features.shape[1] <= 52 and len(features) == len(target)
          and np.all((features == 0) | (features == 1)), "Expected a binary design")
    binary = np.exp2(np.arange(features.shape[1], dtype=float))
    key = features @ binary
    _, first, group = np.unique(key, return_index=True, return_inverse=True)
    summed = np.zeros((len(first), len(cfg.HORIZONS), 3))
    np.add.at(summed, group, target)
    return features[first], summed


def loss_and_gradient(flat, x, weights):
    """Survival is the reference class. The intercepts are the public cell indicators."""
    beta = flat.reshape(x.shape[1], 2)
    logits = x @ beta
    normalization = np.logaddexp(0., np.logaddexp(logits[:, 0], logits[:, 1]))
    count = weights.sum(axis=1)
    loss = count @ normalization - np.sum(logits * weights[:, 1:]) + cfg.RIDGE * .5 * (flat @ flat)
    prob = np.exp(logits - normalization[:, None])
    gradient = x.T @ (count[:, None] * prob - weights[:, 1:]) + cfg.RIDGE * beta
    return float(loss), gradient.ravel()


def _coefficients(features, target):
    x, grouped_weights = grouped(features, target)
    coefficients = []
    for j in range(len(cfg.HORIZONS)):
        weights = grouped_weights[:, j]
        check((weights.sum(axis=0) > 0).all(), "A training outcome is absent")
        solution = minimize(loss_and_gradient, np.zeros(x.shape[1] * 2), args=(x, weights),
                            jac=True, method="L-BFGS-B", options=cfg.OPT)
        check(solution.success and np.isfinite(solution.x).all(), "Hazard fit failed")
        coefficients.append(solution.x.reshape(x.shape[1], 2))
    return np.stack(coefficients)


def _predict(features, coefficients):
    eta = np.stack([features @ beta for beta in coefficients], axis=1)
    return softmax(np.concatenate([np.zeros_like(eta[..., :1]), eta], axis=2), axis=2)


@dataclass(frozen=True)
class PublicModel:
    coefficients: np.ndarray

    def predict(self, cells):
        return _predict(structured(cells), self.coefficients)


@dataclass(frozen=True)
class InternalModel:
    arm: str
    known: tuple[int, ...]
    coefficients: np.ndarray

    def predict(self, cells, visible, fallback):
        design = internal_design(self.arm, cells, visible, self.known)
        result = _predict(design, self.coefficients)
        empty = ~(visible.text | visible.image)
        result[empty] = fallback[empty]
        return result


def fit_public(cells, events, soft=None, eligible=None):
    return PublicModel(_coefficients(structured(cells), class_targets(events, soft, eligible)))


def fit_internal(arm, cells, visible, events):
    known = vocabulary(visible) if arm in ("both", "tokens") else ()
    design = internal_design(arm, cells, visible, known)
    return InternalModel(arm, known, _coefficients(design, class_targets(events)))


def partitions(cells):
    service, late, weekend, _ = unpack(cells)
    return service, service * 3 + np.where(weekend, 2, late)


def count_curve(cells, events, queries):
    """Common mature histories yield monotone empirical curves at the three deadlines."""
    observed = labels(events)
    service, strata = partitions(cells)
    _, query_strata = partitions(queries)

    def shrink(group, length, strength, parent):
        n = np.bincount(group, minlength=length)
        totals = np.zeros((length, len(cfg.HORIZONS)))
        np.add.at(totals, group, observed)
        return (totals + strength * parent) / (n[:, None] + strength)

    broad = shrink(service, 3, cfg.SERVICE_STRENGTH, observed.mean(axis=0))
    narrow = shrink(strata, 9, cfg.SLOT_STRENGTH, np.repeat(broad, 3, axis=0))
    return narrow[query_strata]


def shuffled(cells, visible, rng):
    """Destroy pairing within the same observed context and availability pattern."""
    key = 4 * cells + 2 * visible.text + visible.image
    text, pixels = visible.glyphs.copy(), visible.tiles.copy()
    for group in np.unique(key):
        index = np.flatnonzero(key == group)
        text[index] = visible.glyphs[rng.permutation(index)]
        pixels[index] = visible.tiles[rng.permutation(index)]
    return Visible(visible.text, visible.image, text, pixels)
