"""Train both opt-in heads on invented numbers and run the actual CPU forecast math.

No model files or resident inputs are accepted or written. A latent signal in
a few synthetic dimensions stands in for a frozen text representation. The
example checks the objective, chronological weights, and opt-out behavior.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks import after_filing as reference
from b311.resident_lab import ensemble, inputs, mini_forecast as mf


def population(later=False):
    panel = reference.generate(seed=311803 + int(later))
    # Only the leading generated coordinates can have nonzero components.
    vec = panel.vectors[:, :mf.WIDTH].copy().astype(np.float16)
    if not later:
        return replace(panel, vectors=vec)
    # Simulate the conditional population at the check itself. Each row is
    # already open. Nothing here estimates the chance of arriving at this age.
    rng = np.random.default_rng(806)
    n = len(vec)
    age = np.exp(rng.uniform(0., np.log(720.), n))
    survival = (1. + age / 6.) ** -.35
    day = panel.clock.observed // ensemble.DAY_NS
    check_minute = ((panel.clock.observed % ensemble.DAY_NS) * 1440 // ensemble.DAY_NS)
    opened = panel.clock.observed - np.rint(age * ensemble.DAY_NS / 24).astype(np.int64)
    minute = (opened % ensemble.DAY_NS) * 1440 // ensemble.DAY_NS // 5 * 5
    kind = np.where(day % 7 == 6, 3, np.where(day % 7 == 5, 2, np.where(day % 7 == 4, 1, 0)))
    log_odds = logit(panel.prior) - .18 * np.log1p(age[:, None])
    prior = expit(log_odds)
    clock = inputs.clock_features(opened // ensemble.DAY_NS % 7, kind, minute, prior, np.zeros((n, 11)))
    x = inputs.waiting_features(clock, age, survival, day % 7, check_minute)
    truth = expit(log_odds + 2.7 * vec[:, :1].astype(float))
    labels = (rng.random((n, 1)) < truth).astype(float)
    return replace(panel, vectors=vec, x=x, prior=prior, incumbent=prior, y=labels)


def fit_parameters(panel, earlier, task):
    """Use only mature earlier observations for all centering and coefficient fitting."""
    ensemble.check(len(earlier) >= 100)
    terms = panel.present[earlier]
    x = panel.x[earlier]
    vectors = panel.vectors[earlier]
    ensemble.check(terms.sum() >= 32)
    center = vectors[terms].mean(axis=0, dtype=np.float64).astype(np.float32)
    embedded = mf.transform(vectors, center, terms)
    out = {task + "_center": center}
    matrices = (x, inputs.matrix(x, terms), inputs.matrix(x, terms, embedded))
    for arm, design in zip(mf.EXPERTS, matrices):
        coeff = reference.fit_head(design, panel.service[earlier], panel.prior[earlier],
                                   panel.y[earlier], reference.SERVICES)
        tag = task + "_" + arm
        out[tag + "_map"] = coeff["map"]
        out[tag + "_beta"] = coeff["beta"].astype(np.float32)
    return out


def experts(panel, params, task, rows):
    present = panel.present[rows]
    x = panel.x[rows]
    v = mf.transform(panel.vectors[rows], params[task + "_center"], present)
    predictions = {}
    for arm, z in zip(mf.EXPERTS, (x, inputs.matrix(x, present), inputs.matrix(x, present, v))):
        model = {k: params[task + "_" + arm + "_" + k] for k in ("beta", "map")}
        predictions[arm] = inputs.correction(model, z, panel.service[rows], panel.prior[rows])
    predictions["mini"][~present] = predictions["presence"][~present]
    return predictions


def walk(panel, task):
    ensemble.check(task in mf.CLOCKS)
    later = task == "remaining"
    clock = panel.clock
    forecast = {"incumbent": panel.incumbent}
    if not later:
        forecast["daypart"] = panel.prior
    forecast.update({name: np.full_like(panel.y, np.nan) for name in mf.EXPERTS})
    fits = []
    for j, pub in enumerate(reference.PUBLICATIONS):
        train = np.flatnonzero(clock.observed + 7 * ensemble.DAY_NS < pub)
        ask = np.flatnonzero(clock.fold == j)
        ensemble.check(np.all(clock.fold[train] < j))
        param = fit_parameters(panel, train, task)
        fits.append(param)
        for arm, p in experts(panel, param, task, ask).items():
            forecast[arm][ask] = p

    mixed, weights = ensemble.compose(forecast, tuple(forecast), panel.y, clock,
                                      reference.PUBLICATIONS, weekly=later)
    use = clock.usable & panel.present & (clock.fold >= 0)
    # Simulate the browser's no-usable-words fallback independently.
    result = panel.incumbent.copy()
    for j, params in enumerate(fits):
        members = np.flatnonzero(use & (clock.fold == j))
        params["allowed"] = np.arange(reference.SERVICES) != reference.SERVICES - 1
        params[task + "_weights"] = weights[j]
        result[members] = mf.forecast_heads(params, task, panel.x[members], panel.prior[members],
                                            panel.service[members], panel.incumbent[members], panel.vectors[members])
    ensemble.check(np.array_equal(result[~use], panel.incumbent[~use]))
    ensemble.check(np.allclose(result[use], mixed[use], atol=2.e-7, rtol=0.))
    return result, weights


def main():
    with threadpool_limits(limits=1):
        for task in mf.CLOCKS:
            data = population(later=task == "remaining")
            answer, weights = walk(data, task)
            choose = data.clock.fold >= 0
            h = slice(2, 3) if task == "remaining" else slice(None)
            a = np.mean((data.incumbent[choose, h] - data.y[choose, h])**2)
            b = np.mean((answer[choose, h] - data.y[choose, h])**2)
            print(f"Synthetic {task} with {len(weights)} time blocks. "
                  f"Reference Brier {a:.6f}, opt-in Brier {b:.6f}.")
    print("Generated features only. No historical estimate of accuracy.")


if __name__ == "__main__":
    main()
