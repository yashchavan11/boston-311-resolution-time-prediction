"""Numerical inputs shared by the frozen replay and the private resident tool."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ensemble import check, project


def indicators(codes: np.ndarray, width: int) -> np.ndarray:
    check(codes.ndim == 1 and codes.dtype.kind in "iu")
    check(((codes >= 0) & (codes < width)).all())
    return np.eye(width, dtype=np.float32)[codes]


def bands(minute: np.ndarray) -> np.ndarray:
    return np.searchsorted([360, 540, 720, 900, 1080], minute, side="right")


def clock_features(weekday, kind, minute, prior, workload):
    check(((minute >= 0) & (minute < 1440) & (minute % 5 == 0)).all())
    check(prior.shape == (len(minute), 3) and workload.shape == (len(minute), 11))
    t = minute * (2 * np.pi / 1440)
    w = weekday * (2 * np.pi / 7)
    shift = np.searchsorted([390, 510, 630, 750, 870, 990, 1110, 1320], minute, side="right")
    values = np.column_stack([
        np.ones(len(minute)), indicators(weekday, 7), indicators(kind, 4), indicators(bands(minute), 6),
        indicators(shift, 9), np.sin(t), np.cos(t), np.sin(2 * t), np.cos(2 * t),
        np.sin(w), np.cos(w), np.clip(prior - .5, -.5, .5), workload,
    ])
    check(np.isfinite(values).all() and values.shape == (len(minute), 47))
    return np.ascontiguousarray(values, dtype=np.float32)


def waiting_features(clock, age_hours, survival, observed_day, observed_minute):
    """Age is elapsed UTC time. The two calendar clocks use Boston wall time."""
    check(((age_hours >= 1) & (age_hours <= 720)).all())
    check(((survival >= 0) & (survival <= 1)).all())
    t = observed_minute * (2 * np.pi / 1440)
    return np.ascontiguousarray(np.column_stack([
        clock, indicators(observed_day, 7), np.sin(t), np.cos(t), np.log1p(age_hours) / 4,
        survival, indicators(np.searchsorted([6, 12, 24, 48, 72, 120, 168, 336], age_hours, side="right"), 9),
    ]), dtype=np.float32)


@dataclass(frozen=True)
class TextState:
    center: np.ndarray
    enabled: bool

    @classmethod
    def learn(cls, bert, usable, rows):
        selected = rows[usable[rows]]
        if len(selected) < 32:
            return cls(np.zeros(768, dtype=np.float32), False)
        return cls(bert[selected].mean(0, dtype=np.float64).astype(np.float32), True)

    def transform(self, bert, usable):
        check(bert.shape == (len(usable), 768) and usable.dtype == bool)
        x = bert.astype(np.float32) - self.center
        x[~usable] = 0
        if not self.enabled:
            return np.zeros_like(x)
        norm = np.maximum(1e-6, np.linalg.norm(x, axis=1, keepdims=True))
        return x / norm * np.float32(3.25)


def matrix(clock, present, representation=None):
    check(present.shape == (len(clock),) and present.dtype == bool)
    blocks = [clock, present[:, None]]
    if representation is not None:
        blocks.append(representation)
    return np.ascontiguousarray(np.column_stack(blocks), dtype=np.float32)


def correction(parameters, design, services, prior):
    """CPU implementation of the fitted partial-pooling model, without a training runtime."""
    beta = parameters["beta"]
    groups = parameters["map"][services]
    check(design.shape == (len(services), beta.shape[1]) and prior.shape == (len(services), 3))
    change = np.empty_like(prior, dtype=np.float64)
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        change[rows] = design[rows] @ (beta[0] + beta[group + 1])
    p = np.clip(prior, .005, .995)
    logits = np.log(p) - np.log1p(-p) + change
    return project(1 / (1 + np.exp(-np.clip(logits, -80., 80.))))


def predict_experts(models, state, clock, present, bert, services, prior, *, shuffled=False):
    base = correction(models["clock"], clock, services, prior)
    flags = correction(models["presence"], matrix(clock, present), services, prior)
    x = matrix(clock, present, state.transform(bert, present))
    out = {"clock": base, "presence": flags}
    for name in (("bert", "permuted") if shuffled else ("bert",)):
        prediction = correction(models[name], x, services, prior)
        out[name] = np.where((present & state.enabled)[:, None], prediction, flags)
    return out
