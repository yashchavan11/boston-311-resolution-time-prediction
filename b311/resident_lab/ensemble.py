"""Time-ordered probability stacking for one forecast moment at a time.

No model reads a case identifier, geography, media field or attachment indicator.
The input is a panel of forecasts issued before the corresponding labels matured.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


DAY_NS = 86_400_000_000_000
INCUMBENT = "incumbent"
STRUCTURED = (INCUMBENT, "daypart", "clock")
AVAILABLE = (*STRUCTURED, "presence")
PRIMARY = (*AVAILABLE, "bert")
ARM_SETS = {
    "adaptive": PRIMARY,
    "structured_mix": STRUCTURED,
    "availability_mix": AVAILABLE,
    "bert_pair": (INCUMBENT, "bert"),
    "permuted_mix": (*AVAILABLE, "permuted"),
}


def check(condition: bool) -> None:
    if not condition:
        raise ValueError("Invalid forecast panel")


def probabilities(p: np.ndarray) -> None:
    check(p.ndim == 2 and p.shape[1] in (1, 3))
    check(np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all())
    check((np.diff(p, axis=1) >= -1e-10).all())


def project(p: np.ndarray) -> np.ndarray:
    """Equal-weight least-squares isotonic projection for three cumulative deadlines."""
    check(p.ndim == 2 and p.shape[1] == 3 and np.isfinite(p).all())
    raw = np.asarray(p, dtype=np.float64)
    first, mid, last = raw.T
    left = (first + mid) / 2
    right = (mid + last) / 2
    pool = (first + mid + last) / 3
    lo = np.minimum(np.minimum(first, left), pool)
    hi = np.maximum(np.maximum(last, right), pool)
    center = np.maximum(lo, np.minimum(hi, mid))
    out = np.clip(np.column_stack((lo, center, hi)), 0.0, 1.0)
    probabilities(out)
    return out


def stack_weights(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact small-simplex search with one unit of shrinkage to the incumbent.

    Solve each nonempty face of the simplex. The largest model has five
    experts, so this requires at most 31 small linear systems. The first-order
    vertex check catches changes to the constraints or numerical objective.
    """
    check(pred.ndim == 3 and pred.shape[:2] == y.shape)
    check(1 <= pred.shape[2] <= 5 and y.shape[1] in (1, 3))
    check(np.isfinite(pred).all() and ((pred >= 0) & (pred <= 1)).all())
    check(np.isin(y, (0, 1)).all())
    n = pred.shape[-1]
    prior = np.eye(n, dtype=float)[0]
    if len(y) < 100:
        return prior
    x = pred.reshape(-1, n).astype(np.float64)
    h = y.shape[1]
    gram = x.T @ x / h + np.eye(n)
    linear = x.T @ y.reshape(-1).astype(float) / h + prior
    best, value = prior, float("inf")
    for mask in range(1, 1 << n):
        ix = np.flatnonzero(mask & (1 << np.arange(n)))
        matrix = gram[np.ix_(ix, ix)]
        rhs = np.column_stack((linear[ix], np.ones(len(ix))))
        a, b = np.linalg.solve(matrix, rhs).T
        w = a - b * ((a.sum() - 1) / b.sum())
        if w.min() < -1e-10:
            continue
        candidate = np.zeros(n)
        candidate[ix] = np.maximum(w, 0.0)
        candidate /= candidate.sum()
        objective = candidate @ gram @ candidate - 2 * candidate @ linear
        if objective < value:
            best, value = candidate, objective
    grad = gram @ best - linear
    check(best.min() >= 0 and abs(best.sum() - 1) < 1e-10)
    check(float(best @ grad - grad.min()) < 1e-6)
    return best


@dataclass(frozen=True)
class ForecastClock:
    observed: np.ndarray
    cutoff: np.ndarray
    fold: np.ndarray
    usable: np.ndarray

    def earlier(self, current: int, publication: int) -> np.ndarray:
        known = self.observed + 7 * DAY_NS < publication
        return (self.fold >= 0) & (self.fold < current) & self.usable & known


def compose(
    predictions: Mapping[str, np.ndarray],
    experts: tuple[str, ...],
    labels: np.ndarray,
    clock: ForecastClock,
    publications: tuple[int, ...],
    *,
    weekly: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    check(experts[0] == INCUMBENT and len(set(experts)) == len(experts))
    n = len(labels)
    check(labels.shape == (n, 3) and clock.usable.dtype == bool)
    check(all(np.shape(x) == (n,) for x in vars(clock).values()))
    check(len(publications) > 1 and all(a < b for a, b in zip(publications, publications[1:])))
    check(np.isin(clock.fold, np.arange(-1, len(publications))).all())
    check(all(predictions[k].shape == labels.shape for k in experts))
    ans = predictions[INCUMBENT].copy()
    issued = np.zeros(n, dtype=bool)
    weights = []
    column = slice(2, 3) if weekly else slice(0, 3)
    for j, until in enumerate(publications):
        test = (clock.fold == j) & clock.usable
        train = clock.earlier(j, until)
        check(issued[train].all() and not (issued & test).any())
        check((clock.observed[test] > until).all() and (clock.cutoff[test] < clock.observed[test]).all())
        check((clock.cutoff[test] >= until).all())
        x = np.stack([predictions[k][train, column] for k in experts], axis=-1)
        w = stack_weights(x, labels[train, column])
        check(j != 0 or w[0] == 1)
        query = np.stack([predictions[k][test] for k in experts], axis=-1)
        check(np.isfinite(query).all())
        ans[test] = np.clip(query @ w, 0, 1)
        weights.append(w)
        issued |= test
    untouched = (clock.fold >= 0) & (~clock.usable | (clock.fold == 0))
    check(np.array_equal(issued, (clock.fold >= 0) & clock.usable))
    check(np.array_equal(ans[untouched], predictions[INCUMBENT][untouched]))
    probabilities(ans[clock.fold >= 0])
    return ans, np.stack(weights)


def final_weights(
    predictions: Mapping[str, np.ndarray],
    labels: np.ndarray,
    clock: ForecastClock,
    until: int,
    experts: tuple[str, ...],
    *,
    weekly: bool,
) -> np.ndarray:
    """Refit only after evaluation. Take no later or in-sample predictions."""
    known = clock.earlier(int(clock.fold.max()) + 1, until)
    check(known.sum() >= 100)
    h = slice(2, 3) if weekly else slice(0, 3)
    return stack_weights(np.stack([predictions[k][known, h] for k in experts], axis=-1), labels[known, h])
