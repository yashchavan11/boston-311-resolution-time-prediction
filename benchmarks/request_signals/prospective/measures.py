"""The protocol's measures: who is scored, the paired comparison over calendar weeks, and the correction for many tests.

Sections 4 to 7 of docs/product/request_signals_protocol.md, as functions. Nothing here knows which window it is
given.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from b311.config import SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, SUPPORT_MONTH_OLD_CASES
from b311.evaluate import ece
from b311.experiments import Prepared
from b311.features import daily_cutoffs, information_cutoff, support_status, support_table
from b311.stats import week_blocks
from b311.target import CLOSED, STILL_OPEN
from benchmarks.request_signals.counting import EDGES, Replay, labels_at

PRIMARY = (1.0, 3.0, 7.0)
RESAMPLES = 2000
ALPHA = 0.05
STILL_OPEN_PAIRS = ((1.0, 3.0), (3.0, 7.0), (5.0, 7.0), (7.0, 14.0), (14.0, 30.0))
FLOOR = 0.02


def status_at_filing(prep: Prepared, end: pd.Timestamp, month_old: bool) -> np.ndarray:
    """Whether a service had enough history on the day of each request. Opening times only.

    ``month_old`` False is the protocol's "supportable" (the released rule without its month-old requirement),
    True is the released rule itself ("answered").
    """
    cases = prep.cases
    service = cases["service_raw"].astype("object").fillna("unknown")
    support = support_table(cases.assign(service_raw=service), daily_cutoffs(cases["opened_at"].min(), end))
    at_request = support.reindex(pd.MultiIndex.from_arrays([information_cutoff(cases["opened_at"]), service])).fillna(0.0)
    at_request.index = cases.index
    return support_status(at_request, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, month_old_cases=SUPPORT_MONTH_OLD_CASES if month_old else 0).to_numpy()


def loss(curve: np.ndarray, prep: Prepared, rows: np.ndarray, horizon_days: Optional[float]) -> np.ndarray:
    """Per-request loss: the squared gap at one horizon, or with no horizon the mean over 1, 3 and 7 days. Missing where a request is too young."""
    if horizon_days is None:
        return np.mean([loss(curve, prep, rows, h) for h in PRIMARY], axis=0)
    return (curve[:, EDGES.index(float(horizon_days))] - labels_at(prep, rows, float(horizon_days))) ** 2


def resampled(loss_a: np.ndarray, loss_b: np.ndarray, opened: pd.Series, n_resamples: int = RESAMPLES, seed: int = 0) -> Tuple[float, float, np.ndarray, int]:
    """The difference of two mean losses on the same requests, the comparator's mean, and the difference in each resample of whole calendar weeks."""
    a = np.asarray(loss_a, dtype="float64"); b = np.asarray(loss_b, dtype="float64")
    frame = pd.DataFrame({"d": a - b, "b": b, "block": week_blocks(pd.Series(pd.to_datetime(opened)).reset_index(drop=True))})
    per = frame.groupby("block", sort=True).agg(d=("d", "sum"), b=("b", "sum"), n=("d", "size"))
    d, n = per["d"].to_numpy(), per["n"].to_numpy()
    picks = np.random.default_rng(seed).integers(0, len(per), size=(n_resamples, len(per)))
    diffs = d[picks].sum(axis=1) / np.maximum(n[picks].sum(axis=1), 1)
    return float(d.sum() / n.sum()), float(per["b"].sum() / n.sum()), diffs, int(len(per))


def paired(loss_a: np.ndarray, loss_b: np.ndarray, opened: pd.Series, n_resamples: int = RESAMPLES, seed: int = 0) -> Dict[str, float]:
    """A paired comparison as a row of numbers: difference, percent of the comparator, the 95% interval, and how often the challenger was not better."""
    point, reference, diffs, blocks = resampled(loss_a, loss_b, opened, n_resamples, seed)
    low, high = np.percentile(diffs, [2.5, 97.5])
    scale = 100.0 / reference if reference else np.nan
    return {"comparator_score": reference, "challenger_score": reference + point, "difference": point, "difference_pct": point * scale, "ci_low_pct": float(low) * scale,
            "ci_high_pct": float(high) * scale, "share_of_resamples_not_better": float((diffs >= 0).mean()), "weeks": blocks}


def holm(resampled_differences: Dict[str, Optional[np.ndarray]], alpha: float = ALPHA) -> Dict[str, Dict[str, object]]:
    """Holm's method for a family of tests, on intervals.

    The protocol's rule for one test is that the 95% interval of the difference lies entirely below zero. For a
    family of m tests the tests are ordered by the share of resamples in which the challenger was not better. The
    test of rank r is given a wider interval, the central one that covers 1 - alpha / (m - r + 1), and it passes
    when that interval lies entirely below zero and every test before it passed. The last test in the order gets
    the plain 95% interval, and the first of nine gets one that covers 99.4%.

    A test that could not be run is given as None. It stays in the family, so the others are held to the bar for
    all m tests. It is ordered last, cannot pass, and does not stop the tests before it.
    """
    share = {name: (float((d >= 0).mean()) if d is not None else np.inf) for name, d in resampled_differences.items()}
    order = sorted(share, key=lambda name: (share[name], name))
    out, alive = {}, True
    for rank, name in enumerate(order, start=1):
        level = alpha / (len(order) - rank + 1)
        diffs = resampled_differences[name]
        if diffs is None:
            alive = False
            out[name] = {"holm_rank": rank, "interval_coverage_after_correction": 1.0 - level, "corrected_low": np.nan, "corrected_high": np.nan, "passes": False}
            continue
        low, high = np.percentile(diffs, [100.0 * level / 2.0, 100.0 * (1.0 - level / 2.0)])
        alive = alive and bool(high < 0)
        out[name] = {"holm_rank": rank, "interval_coverage_after_correction": 1.0 - level, "corrected_low": float(low), "corrected_high": float(high), "passes": bool(alive)}
    return out


def calibration(curve: np.ndarray, prep: Prepared, rows: np.ndarray, horizon_days: float, mask: np.ndarray) -> Dict[str, float]:
    """The average forecast against the share closed at one horizon, and the gap across ten bands, over the requests of ``mask`` old enough."""
    y = labels_at(prep, rows, float(horizon_days))
    p = curve[:, EDGES.index(float(horizon_days))]
    use = mask & ~np.isnan(y)
    if not use.any():
        return {"requests": 0, "_closed": 0, "share_closed": np.nan, "average_forecast": np.nan, "gap": np.nan, "band_gap": np.nan}
    return {"requests": int(use.sum()), "_closed": int(y[use].sum()), "share_closed": float(y[use].mean()), "average_forecast": float(p[use].mean()),
            "gap": float(p[use].mean() - y[use].mean()), "band_gap": float(ece(p[use], y[use]))}


def still_open(prep: Prepared, rows: np.ndarray, mask: np.ndarray, mornings: pd.DatetimeIndex, pairs: Sequence[Tuple[float, float]] = STILL_OPEN_PAIRS) -> pd.DataFrame:
    """For requests still open at an age, the chance of being closed by a later day, from the service curve of the day asked.

    (closed by later - closed by age) / (still open at age), with hand-offs counted as no longer open and the
    denominator never taken below 0.02, as the protocol says.
    """
    outcomes = prep.outcomes.iloc[rows]
    time = outcomes["time_days"].to_numpy(); state = outcomes["state"].to_numpy(); follow = outcomes["follow_up_days"].to_numpy()
    opened = pd.to_datetime(prep.cases["opened_at"].iloc[rows]).reset_index(drop=True)
    out = []
    for age, until in pairs:
        open_then = ((state == STILL_OPEN) & (follow >= age)) | ((state != STILL_OPEN) & (time > age))
        cohort = np.flatnonzero(open_then & (follow >= until) & mask)
        if len(cohort) == 0:
            out.append({"still_open_after_days": age, "closed_by_day": until, "requests": 0, "_closed": 0, "share_closed": np.nan, "average_forecast": np.nan, "gap": np.nan})
            continue
        y = ((state[cohort] == CLOSED) & (time[cohort] <= until)).astype("float64")
        asked = opened.iloc[cohort] + pd.Timedelta(days=age)
        closed, exits = Replay(prep, rows[cohort], mornings, forecast_at=asked).nested([], with_exits=True)
        a, b = EDGES.index(float(age)), EDGES.index(float(until))
        p = np.clip((closed[:, b] - closed[:, a]) / np.maximum(1.0 - closed[:, a] - exits[:, a], FLOOR), 0.0, 1.0)
        out.append({"still_open_after_days": age, "closed_by_day": until, "requests": int(len(cohort)), "_closed": int(y.sum()), "share_closed": float(y.mean()),
                    "average_forecast": float(p.mean()), "gap": float(p.mean() - y.mean())})
    return pd.DataFrame(out)


def moved_and_confident(challenger: np.ndarray, comparator: np.ndarray, prep: Prepared, rows: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    """How often an answer changes something: the share of requests whose 1-day chance moves by 10 points or more, and among
    forecasts of 90% or more or 10% or less, the share that were wrong."""
    one = EDGES.index(1.0)
    y = labels_at(prep, rows, 1.0)
    use = mask & ~np.isnan(y)
    p, q = challenger[use, one], comparator[use, one]
    out = {"requests": int(use.sum()), "_moved": int((np.abs(p - q) >= 0.10).sum()), "share_moved_10_points": float((np.abs(p - q) >= 0.10).mean()) if use.any() else np.nan}
    for name, values in (("challenger", p), ("comparator", q)):
        sure = (values >= 0.9) | (values <= 0.1)
        wrong = ((values >= 0.9) & (y[use] == 0)) | ((values <= 0.1) & (y[use] == 1))
        out[f"{name}_confident_forecasts"] = int(sure.sum())
        out[f"_{name}_confident_wrong"] = int((sure & wrong).sum())
        out[f"{name}_share_confident_wrong"] = float((sure & wrong).sum() / sure.sum()) if sure.any() else np.nan
    return out


CUTOFF_AT, PUBLISHED_AT = pd.Timedelta(hours=8, minutes=30), pd.Timedelta(hours=9, minutes=48)       # as in the development study (horizons.py)


def hours_to_first_sight(opened: pd.Series) -> np.ndarray:
    """Hours from filing until the City's daily file first shows a request, by the definition the development figures used.

    The file written at 09:48 holds requests opened up to 08:30 that morning. A request opened at 08:29 is in
    that day's file, 1.3 hours later. One opened at 08:31 waits for the next day's, 25.3 hours later. On the
    Boston wall clock. The same lines as ``horizons.hours_to_first_sight``, and a test holds the two together.
    """
    opened = pd.to_datetime(pd.Series(opened)).reset_index(drop=True)
    day = opened.dt.normalize()
    cutoff = (day + CUTOFF_AT).where(opened < day + CUTOFF_AT, day + pd.Timedelta(days=1) + CUTOFF_AT)
    return ((cutoff + (PUBLISHED_AT - CUTOFF_AT)) - opened).dt.total_seconds().to_numpy() / 3600.0


def weeks_of(opened: pd.Series) -> np.ndarray:
    return week_blocks(pd.Series(pd.to_datetime(opened)).reset_index(drop=True))


def subgroup_labels(prep: Prepared, rows: np.ndarray, where: np.ndarray) -> Dict[str, np.ndarray]:
    """The groups the protocol reports without testing: service, app or phone, kind of day, place, and week."""
    cases = prep.cases.iloc[rows]
    opened = pd.to_datetime(cases["opened_at"]).reset_index(drop=True)
    kinds = np.array(["Monday to Thursday", "Friday or the eve of a holiday", "Saturday", "Sunday or a holiday"], dtype=object)
    from benchmarks.request_signals.prospective.recipes import APP_CHANNEL
    replay = Replay(prep, rows[:1], daily_cutoffs(opened.min() - pd.Timedelta(days=2), opened.max() + pd.Timedelta(days=1)))
    return {"service": cases["service_raw"].astype("object").fillna("unknown").to_numpy(),
            "channel": np.where(cases["channel_raw"].astype(str).to_numpy() == APP_CHANNEL, "filed in the app", "phoned in or other"),
            "kind of day": kinds[replay.day_kind_level().code[rows]],
            "place": np.array(["on a street or sidewalk", "in an open space", "no point"], dtype=object)[np.asarray(where)[rows]],
            "week": weeks_of(opened)}
