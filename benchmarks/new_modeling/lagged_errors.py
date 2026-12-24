"""M6. Replay the M5 filing curve and two lagged, within-service corrections.

No files are read or written here. Reference probabilities are issued once,
using the information available at each reference filing. Only their 24-hour
values are needed when the observation windows later mature.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from b311.clock import local_to_utc
from b311.features import information_cutoff
from b311.target import CLOSED
from benchmarks.new_modeling import clock_blend as cb, optional_area as m5
from benchmarks.new_modeling.maturity_replay import HOUR, Study, require

WARMUP_DAYS = 14
STALE_DAYS = 7
LOOKBACK = 48 * HOUR
ENDPOINT = 24 * HOUR
SHRINKAGE = 50


def _morning(cutoffs: pd.Series, days_back: int) -> np.ndarray:
    # Shift Boston calendar dates before converting to elapsed time. The stale
    # publication can be 169 hours earlier when daylight saving time ends.
    local = cutoffs - pd.Timedelta(days=days_back)
    return pd.DatetimeIndex(local_to_utc(local)).as_unit("ns").asi8


def _change(view: Study, issued: np.ndarray, endpoints: np.ndarray, historical: np.ndarray,
            upper: int, ask: np.ndarray) -> np.ndarray:
    """Use all same-service filings with a mature endpoint in [upper-48h, upper)."""
    start, stop = np.searchsorted(endpoints, [upper - LOOKBACK, upper], side="left")
    rows = slice(start, stop)
    require(np.isfinite(historical[rows]).all() and (issued[rows] < upper).all(),
            "Missing or late reference forecast")
    # Read outcomes only inside the mature slice. Open and competing cases
    # both count in n, even when the latter exit long before the endpoint.
    y = (view.state[rows] == CLOSED) & (view.stopped[rows] <= endpoints[rows])
    service = view.groups["service"]
    n = np.bincount(service[rows], minlength=int(service.max()) + 1)
    errors = np.bincount(service[rows], weights=y - historical[rows], minlength=len(n))
    return (errors / (n + SHRINKAGE))[service[ask]]


def replay(cases: pd.DataFrame, view: Study, late: int = 0) -> dict[str, np.ndarray]:
    """Return baseline, recent and stale curves in the original view.rows order."""
    require(type(late) is int and late in (0, 1), "Unknown publication delay")
    groups = m5.exposure.Groups.from_cases(cases, view)
    require(len(view.rows) > 0 and (np.diff(view.opened) >= 0).all(),
            "Missing queries or unordered history")
    query = m5.five_minutes(cases)
    minutes = ((cases.opened_at - cases.opened_at.dt.normalize()).dt.total_seconds() / 60).to_numpy()
    step = (query.opened_at.dt.hour * 60 + query.opened_at.dt.minute).to_numpy()

    # A pilot can contain only the first fold. Forecast every reference within
    # its span, including services omitted from evaluation and the extra days.
    dates = cases.opened_at.iloc[view.rows]
    start = dates.min().normalize() - pd.Timedelta(days=WARMUP_DAYS)
    references = np.flatnonzero(cases.opened_at.between(start, dates.max()).to_numpy())
    cutoffs = information_cutoff(cases.opened_at)
    issued = _morning(cutoffs, late)
    stale = _morning(cutoffs, late + STALE_DAYS)
    schedule = view.schedule(late)
    require(np.array_equal(issued[view.rows], schedule.mornings[schedule.index])
            and (issued[references] < view.opened[references]).all()
            and (stale[references] < issued[references]).all(), "Publication schedule mismatch")

    predictions = np.full((len(cases), 4), np.nan)
    historical = predictions[:, cb.Q_HOURS.index(24)]
    endpoints = view.opened + ENDPOINT
    result = {key: np.full((len(view.rows), 4), np.nan) for key in ("baseline", "recent", "stale")}
    # Group by issue time rather than fold, so references always use the
    # delayed schedule too. The adjustment never feeds back into itself.
    for upper in np.unique(issued[references]):
        rows = references[issued[references] == upper]
        predictions[rows] = m5.smooth_day(view, groups, minutes, step, upper, rows)[2]
        selected = np.flatnonzero(issued[view.rows] == upper)
        if not len(selected):
            continue
        ask = view.rows[selected]
        baseline = predictions[ask]
        result["baseline"][selected] = baseline
        for key, cutoff in (("recent", upper), ("stale", stale[ask[0]])):
            delta = _change(view, issued, endpoints, historical, cutoff, ask)
            result[key][selected] = np.clip(baseline + delta[:, None], 0, 1)
    for values in result.values():
        cb.check_curves(values)
    return result
