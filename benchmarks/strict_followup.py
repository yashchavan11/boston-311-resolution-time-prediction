"""Opt-in cohort construction for future experiments using an exclusive cutoff.

An outcome on an inclusive deadline is visible only when the observation
cutoff is strictly later. Apply this rule to potential follow-up even for
early exits. Preserve the registered release and its original definitions.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from math import isfinite
from numbers import Real
from typing import Iterable

import numpy as np
import pandas as pd

from b311 import target
from b311.config import HORIZON_DAYS

_DAY = pd.Timedelta(days=1).value


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError("Invalid event or observation boundary")


def _instants(values: pd.Series, *, nullable: bool = False) -> pd.DatetimeIndex:
    _require(isinstance(values.dtype, pd.DatetimeTZDtype))
    times = pd.DatetimeIndex(values).tz_convert("UTC").as_unit("ns")
    _require(nullable or not times.hasnans)
    return times


def _cutoffs(index: pd.Index, end: pd.Timestamp | pd.Series) -> pd.DatetimeIndex:
    if isinstance(end, pd.Series):
        _require(index.is_unique and end.index.equals(index))
        return _instants(end)
    _require(isinstance(end, datetime) and end.tzinfo is not None and pd.notna(end))
    return pd.DatetimeIndex([end]).tz_convert("UTC").as_unit("ns").repeat(len(index))


def _edges(days: Iterable[float], *, whole: bool = False) -> tuple[int, ...]:
    """Represent the existing day-based intervals on an integer nanosecond clock."""
    result = []
    for day in days:
        _require(isinstance(day, Real) and not isinstance(day, bool))
        value = float(day)
        _require(isfinite(value) and 0 < value < np.iinfo(np.int64).max / _DAY)
        _require(not whole or value.is_integer())
        edge = round(value * _DAY)
        _require(edge > (result[-1] if result else 0))
        result.append(edge)
    _require(0 < len(result) <= np.iinfo(np.int16).max)
    return tuple(result)


class FollowUp:
    """Build future labels and complete training intervals from the same clock.

    Pass timezone-aware opening and closing columns and an exclusive scalar
    cutoff or a timezone-aware Series aligned exactly with the frame. Supply
    already validated source records. A timestamp alone cannot establish
    when an edited field actually became available.

    The default origin is filing, including closures at elapsed time zero.
    Passing an age, even zero, means the report was still open through that
    age. Horizons are then measured from that check.
    """

    def __init__(self, view: pd.DataFrame, observed_until: pd.Timestamp | pd.Series,
                 *, age: timedelta | None = None):
        _require(isinstance(view, pd.DataFrame) and view.columns.is_unique)
        _require({"opened_at_utc", "closed_at_utc", "is_closed", "closure_class"} <= set(view))
        lag = 0
        if age is not None:
            _require(isinstance(age, timedelta) and pd.notna(age) and age >= timedelta(0))
            lag = pd.Timedelta(age).value
        opening = _instants(view["opened_at_utc"])
        closing = _instants(view["closed_at_utc"], nullable=True)
        cutoff = _cutoffs(view.index, observed_until)
        closed = view["is_closed"]
        _require(pd.api.types.is_bool_dtype(closed) and not closed.isna().any())
        _require(np.array_equal(closed.to_numpy(dtype=bool), closing.notna()))
        _require(not (closing < opening).any())

        # Compare timestamps before doing any duration arithmetic. A closure
        # on the cutoff remains censored. Unobserved classes play no role.
        seen = closing < cutoff
        kinds = view["closure_class"].iloc[np.flatnonzero(seen)]
        qualifies = kinds.isin(target.EVENT_CLASSES).to_numpy(dtype=bool)
        competes = kinds.isin(target.COMPETING_CLASSES).to_numpy(dtype=bool)
        _require(np.all(qualifies ^ competes))
        state = np.full(len(view), target.STILL_OPEN, dtype=np.int8)
        state[seen] = np.where(qualifies, target.CLOSED, target.COMPETING)

        observed = (cutoff - opening).asi8
        elapsed = (closing.where(seen, cutoff) - opening).asi8
        entered = observed > lag
        if age is not None:
            entered &= elapsed > lag
        self._index = view.index.copy()
        self._state = state
        # An ineligible row contributes no intervals and no labels.
        self._follow_up = np.where(entered, observed, lag) - lag
        self._time = np.where(entered, elapsed, lag) - lag

    def states_at(self, horizon: timedelta) -> pd.Series:
        """Terminal state by a deadline, missing outside the mature risk set."""
        _require(isinstance(horizon, timedelta) and pd.notna(horizon) and horizon > timedelta(0))
        end = pd.Timedelta(horizon).value
        state = np.where(self._time <= end, self._state, target.STILL_OPEN)
        return pd.Series(state, index=self._index, dtype="Int8").where(self._follow_up > end)

    def horizon_labels(self, horizons: Iterable[int] = HORIZON_DAYS, *, common: bool) -> pd.DataFrame:
        """Use one shared cohort for a joint score or per-deadline eligibility for a single task."""
        _require(type(common) is bool)
        edges = _edges(horizons, whole=True)
        values = {}
        for end in edges:
            mature = self._follow_up > (edges[-1] if common else end)
            qualifies = (self._state == target.CLOSED) & (self._time <= end)
            values[f"closed_within_{end // _DAY}d"] = np.where(mature, qualifies.astype(float), np.nan)
        return pd.DataFrame(values, index=self._index)

    def person_periods(self, edges: Iterable[float] = target.BIN_EDGES_DAYS) -> pd.DataFrame:
        """Keep an entered bin only if its full potential observation period was available.

        The first interval includes time zero. Later intervals are open on
        the left and closed on the right. Positions refer to the input order.
        """
        positions = np.arange(len(self._index))
        rows, bins, outcomes = [], [], []
        start = 0
        for j, end in enumerate(_edges(edges)):
            keep = self._follow_up > end
            if j:
                keep &= self._time > start
            idx = positions[keep]
            rows.append(idx)
            bins.append(np.full(len(idx), j, dtype=np.int16))
            outcomes.append(np.where(self._time[idx] <= end, self._state[idx], target.STILL_OPEN))
            start = end
        return pd.DataFrame({"row": np.concatenate(rows), "bin": np.concatenate(bins),
                             "outcome": np.concatenate(outcomes).astype(np.int8)})
