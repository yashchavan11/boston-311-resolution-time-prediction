"""Opt-in MiniLM probability corrections for the two open-report clocks.

The original historical snapshot provides all structured priors, service
indices and support checks. Only aggregated parameters enter the optional
heads. A deployment must independently authenticate both artifacts.
"""
from __future__ import annotations

from datetime import timezone

import numpy as np
import pandas as pd

from .conditional import historical_gate
from .domain import BOSTON
from .ensemble import check, probabilities
from .inputs import bands, clock_features, correction, matrix, waiting_features
from .mini import WIDTH
from .predict import day_kind


CLOCKS = ("intake", "remaining")
EXPERTS = ("clock", "presence", "mini")
FEATURES = {"intake": 47, "remaining": 67}
LIMIT = 30 * 86400
SCALE = np.float32(3.25)


def expected_keys():
    keys = {"allowed", "first_day"}
    for task in CLOCKS:
        keys.update((task + "_center", task + "_weights"))
        for name in EXPERTS:
            keys.update((task + "_" + name + "_beta", task + "_" + name + "_map"))
    return keys


def validate(arrays, roster):
    """Reject surplus fields, unbounded shapes, inconsistent groups and hidden payloads."""
    check(type(arrays) is dict and set(arrays) == expected_keys())
    check(all(isinstance(x, np.ndarray) and x.dtype.kind in "bifu" and not x.dtype.hasobject
              and np.isfinite(x).all() for x in arrays.values()))
    allowed = arrays["allowed"]
    check(allowed.ndim == 1 and allowed.dtype == bool and 1 <= len(allowed) <= 255)
    check(arrays["first_day"].shape == allowed.shape and arrays["first_day"].dtype == bool)
    check(not (arrays["first_day"] & ~allowed).any())
    check(sorted(roster) == np.flatnonzero(allowed).tolist())
    for task in CLOCKS:
        width = FEATURES[task]
        weights, center = arrays[task + "_weights"], arrays[task + "_center"]
        check(weights.shape == (5 if task == "intake" else 4,) and weights.dtype == np.float64)
        check(np.all(weights >= 0.) and abs(weights.sum() - 1.) <= 1.e-9 and weights[-1] > 1.e-8)
        check(center.dtype == np.float32 and center.shape == (WIDTH,) and np.linalg.norm(center) <= 1.003)
        for name, n in zip(EXPERTS, (width, width + 1, width + 1 + WIDTH)):
            key = task + "_" + name
            ids, beta = arrays[key + "_map"], arrays[key + "_beta"]
            check(ids.dtype == np.int32 and ids.shape == allowed.shape and ids[0] == 0)
            check(ids.min() == 0 and ids.max() <= len(ids) and
                  np.array_equal(np.unique(ids), np.arange(int(ids.max()) + 1)))
            check(np.array_equal(ids, arrays[task + "_clock_map"]))
            check(beta.dtype == np.float32 and beta.shape == (int(ids.max()) + 2, n, 3))
    return True


def transform(embedding, center, present):
    """Center only with the mean of eligible earlier training features."""
    check(embedding.shape == (len(present), WIDTH) and center.shape == (WIDTH,))
    check(np.isfinite(embedding).all() and present.dtype == bool and present.ndim == 1)
    features = embedding.astype(np.float32) - center.astype(np.float32)
    features[~present] = 0.
    return features / np.maximum(1.e-6, np.linalg.norm(features, axis=1, keepdims=True)) * SCALE


def forecast_heads(arrays, task, clock, prior, service, baseline, vector):
    """Only called for a nonempty, filtered sequence at the actual observation time."""
    check(task in CLOCKS and clock.shape == (len(service), FEATURES[task]))
    check(service.ndim == 1 and service.dtype.kind in "iu")
    check(((service >= 0) & (service < len(arrays["allowed"]))).all() and arrays["allowed"][service].all())
    check(prior.shape == baseline.shape == (len(service), 3))
    probabilities(prior)
    probabilities(baseline)
    present = np.ones(len(service), bool)
    features = transform(vector, arrays[task + "_center"], present)
    values = [baseline, prior] if task == "intake" else [baseline]
    for name, x in zip(EXPERTS, (clock, matrix(clock, present), matrix(clock, present, features))):
        key = task + "_" + name
        params = {"beta": arrays[key + "_beta"], "map": arrays[key + "_map"]}
        values.append(correction(params, x, service, prior))
    raw = np.stack(values, axis=2) @ arrays[task + "_weights"]
    out = np.clip(raw, 0., 1.)
    probabilities(out)
    return out


def clock_at(reference, obs, age, area):
    """Return the corresponding earlier prior and workload, or abstain before encoding."""
    check(type(age) is int and 0 <= age <= LIMIT)
    check(obs.state == "open" and obs.filed.tzinfo is not None and obs.checked.tzinfo is not None)
    dt = obs.checked.astimezone(timezone.utc) - obs.filed.astimezone(timezone.utc)
    check(dt.total_seconds() == age)
    if obs.service not in reference.ref.roster:
        return None
    i = reference.ref.roster[obs.service]
    start = obs.filed.astimezone(BOSTON)
    wall = pd.Timestamp(start.replace(tzinfo=None)).floor("5min")
    idx = np.array([i])
    day = np.array([start.weekday()])
    minute = np.array([start.hour * 60 + start.minute // 5 * 5])
    if age < 3600:
        kind = np.array([day_kind(wall)])
        prior = reference.daypart[idx, kind, bands(minute)]
        base = reference.ref.forecast(obs.service, wall, neighborhood=area)
        x = clock_features(day, kind, minute, prior, reference.workload[idx])
        return "intake", idx, base, prior, x
    check(area is None)
    status, mean, survival = historical_gate(i, start.weekday(), age / 3600., reference.history)
    if status != "ready":
        return None
    now = obs.checked.astimezone(BOSTON)
    kind = np.array([day_kind(pd.Timestamp(now.replace(tzinfo=None)))])
    prior = mean[None, :]
    x = clock_features(day, kind, minute, prior, reference.history["final_pressure"][idx])
    x = waiting_features(x, np.array([age / 3600.]), np.array([survival]), np.array([now.weekday()]),
                         np.array([now.hour * 60 + now.minute // 5 * 5]))
    return "remaining", idx, prior, prior, x


class MiniForecast:
    """A private numerical component. The HTTP worker owns the output projection."""

    def __init__(self, reference, arrays, encoder, services):
        validate(arrays, [reference.ref.roster[k] for k in services])
        self.reference = reference
        self.arrays = arrays
        self.encoder = encoder
        self.services = frozenset(services)

    def predict(self, obs, age, *, use_words=False, area=None):
        check(type(use_words) is bool and (use_words or not obs.words))
        if obs.service not in self.services or obs.state != "open":
            return None
        with self.reference.lock:
            query = clock_at(self.reference, obs, age, area)
            if query is None:
                return None
            task, idx, baseline, prior, clock = query
            used = bool(use_words and obs.words)
            if used:
                values = self.encoder([obs.words])
                curve = forecast_heads(self.arrays, task, clock, prior, idx, baseline, values)
            else:
                curve = baseline
            probabilities(curve)
            local = bool(area is not None and (not used or self.arrays[task + "_weights"][0] > 1.e-8))
            return {"probabilities": tuple(map(float, curve[0])), "used_area": local, "used_text": used,
                    "first_day": bool(task == "intake" and self.arrays["first_day"][idx[0]])}
