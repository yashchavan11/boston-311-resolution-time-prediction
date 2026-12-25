"""M9. A self-contained generated example of pooling across services and deadlines.

No data source, credentials, file names, estimator exports or outcome searches.
From a research checkout, run python -I -B benchmarks/new_modeling/calendar_pool_example.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import math
import sys
from zoneinfo import ZoneInfo

import numpy as np
from scipy.special import expit

BOSTON = ZoneInfo("America/New_York")
UTC = timezone.utc
HOURS = (8, 24, 72, 168)
REPLICATES = tuple(range(311, 319))
WEIGHTS = (2, 3, 4, 5, 6, 7, 8, 2, 3, 4, 5, 0)
SERVICES = len(WEIGHTS)
METHODS = ("counts", "independent", "pooled")


def require(ok):
    if not ok:
        raise ValueError("Invalid generated exercise")


def moment(day, hour=0, minute=0):
    return datetime(2026, 8, day, hour, minute, tzinfo=BOSTON)


def utc(time):
    require(isinstance(time, datetime) and time.utcoffset() is not None)
    instant = time.astimezone(UTC)
    require(instant.astimezone(time.tzinfo).replace(tzinfo=None) == time.replace(tzinfo=None))
    return instant


def valid_clock(cutoff, received, question):
    start, seen, asked = map(utc, (cutoff, received, question))
    require(start <= seen <= asked < start + timedelta(hours=36))
    return start


def clock(when):
    """Cyclic filing features at the start of a five-minute local step."""
    local = utc(when).astimezone(BOSTON)
    require(local.replace(fold=0).utcoffset() == local.replace(fold=1).utcoffset())
    minute = local.hour * 60 + local.minute // 5 * 5
    phase, weekly = math.tau * minute / 1440, math.tau * local.weekday() / 7
    return (math.sin(phase), math.cos(phase), math.sin(weekly), math.cos(weekly))


def last_release(question):
    local = utc(question).astimezone(BOSTON)
    date = local.date() - timedelta(days=int(local.hour < 12))
    cutoff = datetime(date.year, date.month, date.day, 8, 30, tzinfo=BOSTON)
    seen = cutoff.replace(hour=12, minute=0)
    return valid_clock(cutoff, seen, question)


@dataclass(frozen=True)
class Context:
    service: int
    opened: datetime


@dataclass(frozen=True)
class Batch:
    """Exclusive outcomes in four closure intervals, hand-off and continued observation."""
    context: Context
    exits: tuple[int, ...]


@dataclass(frozen=True, repr=False)
class Training:
    rows: tuple[Context, ...]
    sizes: np.ndarray
    closures: np.ndarray
    fitted_at: datetime


def contexts(start):
    return tuple(Context(s, moment(start + day, hour)) for s in range(SERVICES)
                 for day in range(7) for hour in range(0, 24, 3))


def probability(context, signal):
    """The known simulated cumulative incidence, independent of the training draw."""
    require(signal in (-1, 0, 1) and 0 <= context.service < SERVICES)
    phase = math.tau * context.service / SERVICES
    beta = (.8, -.55 + .2 * math.sin(phase), .35, -.45)
    calendar = sum(x * b for x, b in zip(clock(context.opened), beta))
    return expit(np.array([-1.7, -.65, .25, 1.1]) + .6 * math.cos(phase) + signal * calendar)


def generate(seed, signal):
    require(seed in REPLICATES and signal in (0, 1))
    rng = np.random.default_rng(seed)
    result = []
    for entry in contexts(3):
        n = WEIGHTS[entry.service]
        if n:
            q = probability(entry, signal)
            handoff = (1 - q[-1]) / 3
            probs = np.r_[np.diff(np.r_[0., q]), handoff, 2 * handoff]
            result.append(Batch(entry, tuple(map(int, rng.multinomial(n, probs)))))
    return result


def mature(batches, *, cutoff, received, fit_at):
    """Even an entirely closed batch waits for everyone's full seven days."""
    end = valid_clock(cutoff, received, fit_at)
    seen = set()
    available = []
    for batch in batches:
        entry = batch.context
        opened = utc(entry.opened)
        if opened + timedelta(hours=HOURS[-1]) >= end:
            continue
        key = (entry.service, opened)
        require(type(entry.service) is int and 0 <= entry.service < SERVICES and key not in seen)
        seen.add(key)
        parts = batch.exits
        require(type(parts) is tuple and len(parts) == 6 and all(type(v) is int and v >= 0 for v in parts)
                and sum(parts) > 0)
        # A hand-off and an open filing contribute to every denominator.
        available.append((entry, sum(parts), tuple(np.cumsum(parts[:4]))))
    require(available)
    rows, size, counts = zip(*available)
    return Training(rows, np.asarray(size, dtype=float), np.asarray(counts, dtype=float), utc(fit_at))


def objective(w, x, y, n, penalty):
    z = x @ w
    return float(np.sum(n * np.logaddexp(0., z) - y * z) + .5 * np.dot(penalty * w, w))


def derivatives(w, x, y, n, penalty):
    p = expit(x @ w)
    gradient = x.T @ (n * p - y) + penalty * w
    hessian = x.T @ ((n * p * (1 - p))[:, None] * x) + np.diag(penalty)
    return gradient, hessian


def fit(x, y, n, penalty):
    """Ridge binomial regression by Newton steps with a descent check."""
    require(x.ndim == 2 and y.shape == n.shape == (len(x),) and penalty.shape == (x.shape[1],)
            and len(x) and x.shape[1] and np.isfinite(x).all() and np.isfinite(n).all()
            and np.isfinite(penalty).all() and (penalty > 0).all()
            and (n > 0).all() and ((y >= 0) & (y <= n)).all())
    w = np.zeros(x.shape[1])
    for _ in range(35):
        g, h = derivatives(w, x, y, n, penalty)
        if np.max(np.abs(g)) <= 1e-7:
            return w
        step = np.linalg.solve(h, g)
        current = objective(w, x, y, n, penalty)
        for power in range(24):
            proposal = w - step / (2 ** power)
            if objective(proposal, x, y, n, penalty) <= current + 1e-12:
                w = proposal
                break
        else:
            raise ValueError("No numerically valid descent step")
    raise ValueError("Iteration limit reached")


def features(rows):
    require(rows and all(type(r.service) is int and 0 <= r.service < SERVICES for r in rows))
    return np.array([r.service for r in rows]), np.array([clock(r.opened) for r in rows])


def design(ids, codes, horizons):
    """Rows alternate deadlines within filing context. No duplicated deadline harmonics."""
    services = np.eye(SERVICES)[ids]
    intercept = np.tile(np.eye(horizons), (len(ids), 1))
    s = np.repeat(services, horizons, axis=0)
    x = np.repeat(codes, horizons, axis=0)

    def by_service(a):
        return (s[:, :, None] * a[:, None, :]).reshape(len(a), -1)

    return (np.column_stack([intercept, by_service(intercept), x, by_service(x)]),
            np.repeat([.25, 4., 2., 40.], [horizons, SERVICES * horizons, x.shape[1], SERVICES * x.shape[1]]))


def primary_first(values):
    """Equal-weight isotonic regression on the primary vector. Then cap the auxiliary estimate."""
    p = np.asarray(values, dtype=float).copy()
    require(p.ndim == 2 and p.shape[1] == 4 and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all())
    for v in p:
        a, b, c = v[1:]
        if a > b:
            avg = (a + b) / 2
            if avg > c:
                v[1:] = (a + b + c) / 3
            else:
                v[1:3] = avg
        elif b > c:
            avg = (b + c) / 2
            if a > avg:
                v[1:] = (a + b + c) / 3
            else:
                v[2:] = avg
        v[0] = min(v[0], v[1])
    return p


def predict(training, future):
    require(isinstance(training, Training) and all(training.fitted_at <= utc(q.opened) for q in future))
    rows, totals, counts = training.rows, training.sizes, training.closures
    require(totals.shape == (len(rows),) and counts.shape == (len(rows), 4)
            and np.isfinite(totals).all() and (totals > 0).all()
            and np.isfinite(counts).all() and (np.diff(counts, axis=1) >= 0).all()
            and (counts >= 0).all() and (counts <= totals[:, None]).all())
    ids, codes = features(rows)
    group, ask = features(future)
    x = np.column_stack([np.ones(len(rows)), codes])
    q = np.column_stack([np.ones(len(future)), ask])
    result = {key: np.full((len(group), 4), np.nan) for key in METHODS}
    for service in np.unique(group):
        take, query = ids == service, group == service
        if not take.any():
            take = np.ones(len(ids), bool)
        result["counts"][query] = (1 + counts[take].sum(axis=0)) / (2 + totals[take].sum())
        for h in range(4):
            beta = fit(x[take], counts[take, h], totals[take], np.array([.25, 2., 2., 2., 2.]))
            result["independent"][query, h] = expit(q[query] @ beta)
    # Separate optimization keeps the auxiliary loss out of primary coefficients.
    for cols in ([1, 2, 3], [0]):
        mat, penalty = design(ids, codes, len(cols))
        new, _ = design(group, ask, len(cols))
        beta = fit(mat, counts[:, cols].ravel(), np.repeat(totals, len(cols)), penalty)
        result["pooled"][:, cols] = expit(new @ beta).reshape(len(future), len(cols))
    return {name: primary_first(p) for name, p in result.items()}


def expected_brier(p, truth):
    require(p.shape == truth.shape and p.ndim == 2 and p.shape[1] == 4 and len(p))
    for x in (p, truth):
        require(np.isfinite(x).all() and ((0 <= x) & (x <= 1)).all() and (np.diff(x, axis=1) >= 0).all())
    risk = truth * (1 - truth) + (p - truth) ** 2
    return np.array([risk[:, 1:].mean(), risk[:, 0].mean()])


def run():
    questions = contexts(24)
    require(len(questions) == SERVICES * 56 and all(last_release(x.opened) < utc(x.opened) for x in questions))
    truth = {k: np.stack([probability(x, signal) for x in questions])
             for k, signal in (("shared", 1), ("null", 0), ("reversed", -1))}
    totals = {name: {method: np.zeros(2) for method in METHODS} for name in truth}
    for seed in REPLICATES:
        for signal in (1, 0):
            training = mature(generate(seed, signal), cutoff=moment(17, 8, 30),
                              received=moment(17, 12), fit_at=moment(17, 12))
            require(len(training.rows) == (SERVICES - 1) * 56)
            predictions = predict(training, questions)
            for scenario in (("shared", "reversed") if signal else ("null",)):
                for method in METHODS:
                    totals[scenario][method] += expected_brier(predictions[method], truth[scenario]) / len(REPLICATES)
    return {"scope": "Generated probabilities only", "horizons": ["primary", "eight_hours"],
            "mean_expected_brier": {scenario: {m: [round(float(x), 6) for x in scores]
                                              for m, scores in panel.items()} for scenario, panel in totals.items()}}


def main(args):
    if args:
        print("The generated illustration accepts no arguments.")
        return 2
    try:
        print(json.dumps(run(), sort_keys=True, indent=2, allow_nan=False))
    except Exception:
        print("Generated exercise failed verification.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
