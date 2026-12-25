"""Interpolate a duration from a cumulative incidence curve."""
from typing import Sequence

import numpy as np

from b311.target import BIN_EDGES_DAYS


def quantile_days(cif: np.ndarray, q: float, edges: Sequence[float] = BIN_EDGES_DAYS) -> np.ndarray:
    """Time by which a share ``q`` of cases is expected to be closed (missing if never reached)."""
    cif = np.asarray(cif, dtype="float64"); edges = np.asarray(edges, dtype="float64")
    starts = np.concatenate([[0.0], edges[:-1]])
    reached = cif >= q
    j = reached.argmax(axis=1); rows = np.arange(cif.shape[0])
    upper = cif[rows, j]; lower = np.where(j > 0, cif[rows, np.maximum(j - 1, 0)], 0.0)
    span = np.where(upper > lower, upper - lower, 1.0)
    value = starts[j] + np.clip((q - lower) / span, 0.0, 1.0) * (edges[j] - starts[j])
    return np.where(reached.any(axis=1), value, np.nan)
