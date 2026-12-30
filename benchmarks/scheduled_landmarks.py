"""Training weights for repeated historical waits and a distinct evaluation panel.

Weights belong to scheduled ages, before it is known which visits would
survive. Redistributing the weights after observing an early closure would
change the risk set at every preceding age.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


HOUR = 3_600_000_000_000
WEEK = 168 * HOUR
HOURS = np.array([1, 4, 12, 24, 48, 72, 168, 336, 720], dtype=np.int64)


def _check(valid):
    if not valid:
        raise ValueError("Invalid training landmark schedule")


def scheduled_mass():
    """Quadrature for uniform log age between one hour and thirty days."""
    points = np.log(HOURS)
    edges = np.r_[points[0], .5 * (points[1:] + points[:-1]), points[-1]]
    mass = np.diff(edges) / (points[-1] - points[0])
    _check((mass > 0).all() and np.isclose(mass.sum(), 1.))
    return mass


@dataclass(frozen=True)
class Panel:
    source: np.ndarray
    at: np.ndarray

    def validate(self, opened):
        _check(self.source.ndim == 1 and self.source.dtype.kind in "iu")
        _check(self.at.shape == self.source.shape and self.at.dtype == np.dtype("int64"))
        _check(((self.source >= 0) & (self.source < len(opened))).all())
        lag = self.at - opened[self.source]
        _check(((lag >= HOUR) & (lag <= HOURS[-1] * HOUR)).all())


@dataclass(frozen=True)
class Training:
    grid: np.ndarray
    individual: np.ndarray
    mass: np.ndarray


def select(opened, grid, tags, individual, test_rows, publication):
    """Choose training rows based only on clocks and planned membership.

    Older filings contribute at eligible grid ages. Recent filings with a
    mature assigned visit can contribute only that one visit. The two cohorts
    cannot share a source. Each evaluation filing is completely excluded.
    """
    _check(opened.ndim == 1 and opened.dtype == np.dtype("int64"))
    grid.validate(opened)
    individual.validate(opened)
    _check(tags.shape == grid.source.shape and tags.dtype.kind in "iu")
    _check(np.isin(tags, np.arange(len(HOURS))).all())
    _check(np.array_equal(grid.at, opened[grid.source] + HOURS[tags] * HOUR))
    pair = grid.source.astype(np.int64) * len(HOURS) + tags
    _check(len(pair) == len(np.unique(pair)))
    _check(len(np.unique(individual.source)) == len(individual.source))
    _check(test_rows.ndim == 1 and test_rows.dtype.kind in "iu")
    _check(((test_rows >= 0) & (test_rows < len(individual.at))).all())
    _check(len(test_rows) == len(np.unique(test_rows)) and len(test_rows) > 0)
    _check((individual.at[test_rows] > publication).all())
    old = opened + HOURS[-1] * HOUR + WEEK < publication
    a = np.flatnonzero(old[grid.source])
    b = np.flatnonzero(~old[individual.source] & (individual.at + WEEK < publication))
    _check(len(a) + len(b) > 0)
    _check(np.all(grid.at[a] + WEEK < publication))
    source = np.r_[grid.source[a], individual.source[b]]
    _check(not np.intersect1d(individual.source[test_rows], source).size)
    _check(not np.intersect1d(grid.source[a], individual.source[b]).size)
    mass = np.r_[scheduled_mass()[tags[a]], np.ones(len(b))]
    mass_by_origin = np.bincount(source.astype(np.int64), weights=mass, minlength=len(opened))
    _check((mass_by_origin <= 1. + 1e-12).all())
    return Training(a, b, mass)
