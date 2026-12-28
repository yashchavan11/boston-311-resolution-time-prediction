"""Rehearse the post-filing ensemble with entirely generated inputs on a CPU.

The two structured forecasts are generated stand-ins. The 768 feature slots
contain artificial numeric signals. This program never downloads a model,
accepts a case, or uses a Boston record. No experiment output is persisted.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b311.resident_lab import ensemble as stack, inputs as features


PENALTY = 32.
DAY = stack.DAY_NS
SEED = 31127031
SERVICES = 6
BLOCKS = 8
PUBLICATIONS = tuple((56 + 14 * k) * DAY for k in range(BLOCKS))


def group_map(service, total):
    """Sparse and unknown services share a deviation. The first index is unknown."""
    stack.check(service.ndim == 1 and service.dtype.kind in "iu" and 1 <= total <= 255)
    stack.check(np.all((0 <= service) & (service < total)))
    counts = np.bincount(service.astype(np.int64), minlength=total)
    warm = np.flatnonzero((counts >= 20) & (np.arange(total) != 0))
    codes = np.zeros(total, dtype=np.int32)
    codes[warm] = np.arange(1, len(warm) + 1)
    return codes


def loss_gradient(flat, design, bias, labels, scale):
    """Logistic loss at three deadlines and ridge penalty before group scaling."""
    theta = flat.reshape(len(scale), 3)
    coef = scale[:, None] * theta
    z = design @ coef + bias
    loss = np.sum(np.logaddexp(0., z) - labels * z) + .5 * PENALTY * np.sum(coef**2)
    gradient = (design.T @ (expit(z) - labels) + PENALTY * coef) * scale[:, None]
    return float(loss), gradient.ravel()


def fit_head(x, service, prior, labels, total):
    """CPU reference for the partially pooled objective used with the text encoder.

    The private GPU implementation buckets groups by size to avoid storing the
    expanded matrix. Here small invented examples let us show that matrix directly.
    Both implementations share a global coefficient and one service deviation.
    """
    stack.check(x.ndim == 2 and len(x) == len(service) >= 32 and x.shape[1] > 0)
    stack.check(prior.shape == labels.shape == (len(x), 3))
    stack.probabilities(prior)
    stack.probabilities(labels)
    stack.check(np.isin(labels, (0, 1)).all() and np.isfinite(x).all() and np.all(x[:, 0] == 1))
    codes = group_map(service, total)
    groups = codes[service]
    # An all-zero coordinate has optimum zero for a positive ridge penalty.
    # Remove only those coordinates while fitting the synthetic demonstration.
    keep = np.any(x != 0, axis=0)
    core = x[:, keep].astype(np.float64)
    multiplier = np.full((2 + int(codes.max()), core.shape[1]), .85)
    multiplier[:, 0] = 2.
    multiplier[0] = 1.
    matrix = [core] + [core * (groups == g)[:, None] * multiplier[g + 1]
                       for g in range(len(multiplier) - 1)]
    design = np.column_stack(matrix)
    scale = 1. / np.sqrt(PENALTY + .18 * np.sum(design**2, axis=0))
    bias = logit(np.clip(prior, .005, .995))
    zero = np.zeros(3 * len(scale))
    args = design, bias, labels, scale
    start, _ = loss_gradient(zero, *args)
    result = minimize(loss_gradient, zero, args=args, method="L-BFGS-B", jac=True,
                      options={"maxiter": 525, "maxcor": 12, "ftol": 1.e-12, "gtol": 1.e-6})
    stack.check(result.success and np.isfinite(result.x).all() and result.fun <= start + 1.e-6)
    raw = (result.x.reshape(-1, 3) * scale[:, None]).reshape(*multiplier.shape, 3)
    beta = np.zeros((len(multiplier), x.shape[1], 3))
    beta[:, keep] = raw * multiplier[:, :, None]
    return {"map": codes, "beta": beta}


@dataclass(frozen=True)
class Invented:
    clock: stack.ForecastClock
    service: np.ndarray
    x: np.ndarray
    prior: np.ndarray
    incumbent: np.ndarray
    present: np.ndarray
    vectors: np.ndarray
    y: np.ndarray


def generate(*, shift=False, seed=SEED):
    """Use the same labels in both scenarios. Only the late signal changes."""
    rng = np.random.default_rng(seed)
    # A warm-up history followed by eight consecutive two-week scoring blocks.
    days = np.repeat(np.arange(56 + 14 * BLOCKS), 24)
    n = len(days)
    minutes = rng.integers(1, 288, size=n) * 5
    observed = days * DAY + minutes * (DAY // 1440)
    folds = np.where(days < 56, -1, (days - 56) // 14)
    service = rng.choice(np.arange(1, SERVICES), size=n, p=[.31, .27, .23, .15, .04])
    weekday = days % 7
    kind = np.select([weekday == 6, weekday == 5, weekday == 4], [3, 2, 1], default=0)
    load = np.zeros((n, 11), dtype=float)
    load[:, 0] = np.sin(2 * np.pi * days / 31)
    base = .35 * (service - 3.) - .45 * (weekday >= 5) - .15 * (minutes > 1020)
    horizon = np.array([-1.2, -.22, .64])
    prior = expit(base[:, None] + horizon)
    incumbent = expit((base + .15 * load[:, 0])[:, None] + horizon)
    x = features.clock_features(weekday, kind, minutes, prior, load)
    latent = rng.normal(size=n)
    present = rng.random(n) < expit(.55 + .2 * latent)
    vectors = np.zeros((n, 768), dtype=np.float32)
    vectors[:, :16] = rng.normal(size=(n, 16))
    vectors[:, 0] = latent + .35 * vectors[:, 0]
    if shift:
        vectors[folds >= 6, 0] *= -1
    vectors[~present] = 0.
    vectors /= np.maximum(1.e-7, np.linalg.norm(vectors, axis=1, keepdims=True))
    truth = expit((base + .22 * load[:, 0] + .9 * latent)[:, None] + horizon)
    # A single draw enforces nested events across the three deadlines.
    labels = (rng.random((n, 1)) < truth).astype(float)
    # A sparse service has no intervention. Keep it in the evaluated denominator.
    clock = stack.ForecastClock(observed, days * DAY, folds, service != SERVICES - 1)
    return Invented(clock, service, x, prior, incumbent, present, vectors, labels)


def issue(d, which):
    until = PUBLICATIONS[which]
    past = np.flatnonzero(d.clock.observed + 7 * DAY < until)
    ask = np.flatnonzero(d.clock.fold == which)
    stack.check(ask.size > 0 and past.size >= 100 and d.clock.observed[ask].min() > until)
    stack.check(np.all(d.clock.fold[past] < which))
    state = features.TextState.learn(d.vectors, d.present, past)
    v = state.transform(d.vectors[past], d.present[past])
    x, ok = d.x[past], d.present[past]
    designs = {"clock": x, "presence": features.matrix(x, ok), "bert": features.matrix(x, ok, v)}
    models = {name: fit_head(design, d.service[past], d.prior[past], d.y[past], SERVICES)
              for name, design in designs.items()}
    # 'bert' names the production interface slot. The fixture contains no BERT data.
    return ask, features.predict_experts(models, state, d.x[ask], d.present[ask],
                                         d.vectors[ask], d.service[ask], d.prior[ask])


def walk(d):
    forecasts = {"incumbent": d.incumbent, "daypart": d.prior}
    for name in ("clock", "presence", "bert"):
        forecasts[name] = np.full_like(d.y, np.nan)
    with threadpool_limits(limits=1):
        for block in range(BLOCKS):
            rows, values = issue(d, block)
            for name, prediction in values.items():
                forecasts[name][rows] = prediction
        for name in ("structured_mix", "availability_mix", "adaptive"):
            forecasts[name], _ = stack.compose(forecasts, stack.ARM_SETS[name], d.y, d.clock, PUBLICATIONS)
    unchanged = (d.clock.fold >= 0) & ((d.clock.fold == 0) | ~d.clock.usable)
    stack.check(np.array_equal(forecasts["adaptive"][unchanged], d.incumbent[unchanged]))
    return forecasts


def report(shift):
    data = generate(shift=shift)
    pred = walk(data)
    rows = data.clock.fold >= 0
    late = data.clock.fold >= 6
    print("Late signal reversal" if shift else "Stable signal")
    print(f"{'Method':<24}{'All blocks':>13}{'Last two':>13}")
    for name in ("incumbent", "structured_mix", "availability_mix", "adaptive"):
        losses = (pred[name] - data.y)**2
        print(f"{name:<24}{losses[rows].mean():>13.6f}{losses[late].mean():>13.6f}")


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("This demonstration accepts no inputs.")
    print("Generated data only. Mean Brier loss across three deadlines. Lower is better.")
    report(False)
    report(True)
