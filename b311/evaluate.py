"""Scoring rules for closing-curve forecasts.

Brier score
    For a yes/no question, the squared gap between the stated probability
    and what happened (1 or 0), averaged over cases. 0 is perfect. Always
    answering 50% scores 0.25. It rewards being both right and honest
    about uncertainty.

Calibration
    Of all the times the model said "70%", did about 70% happen? The
    calibration table groups forecasts into bands and compares the average
    forecast with the observed share. ``ece`` (expected calibration error)
    is the average gap, weighted by how many cases fall in each band.
    ``slope`` is 1 when forecasts are neither too extreme nor too timid:
    below 1 means overconfident, above 1 underconfident.

Restricted error
    A duration is only known for closed cases, and scoring those alone
    flatters any model. Instead every case watched for at least ``tau``
    days is scored on min(duration, tau): a case that took 40 days and a
    case still open both count as "tau or more". Every case is included.

All functions take only cases whose answer is already known.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from b311.config import HORIZON_DAYS
from b311.target import BIN_EDGES_DAYS, CLOSED, COMPETING

EPS = 1e-6


def brier(probability: np.ndarray, outcome: np.ndarray) -> float:
    return float(np.mean((np.asarray(probability, dtype="float64") - np.asarray(outcome, dtype="float64")) ** 2))


def log_loss(probability: np.ndarray, outcome: np.ndarray) -> float:
    p = np.clip(np.asarray(probability, dtype="float64"), EPS, 1 - EPS)
    y = np.asarray(outcome, dtype="float64")
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def calibration_table(probability: np.ndarray, outcome: np.ndarray, bands: int = 10) -> pd.DataFrame:
    p = np.asarray(probability, dtype="float64"); y = np.asarray(outcome, dtype="float64")
    edges = np.linspace(0.0, 1.0, bands + 1)
    band = np.clip(np.digitize(p, edges[1:-1]), 0, bands - 1)
    frame = pd.DataFrame({"band": band, "p": p, "y": y})
    table = frame.groupby("band").agg(cases=("y", "size"), mean_forecast=("p", "mean"), observed_share=("y", "mean")).reset_index()
    table["band_from"] = edges[table["band"].to_numpy()]
    table["band_to"] = edges[table["band"].to_numpy() + 1]
    table["gap"] = table["mean_forecast"] - table["observed_share"]
    return table[["band_from", "band_to", "cases", "mean_forecast", "observed_share", "gap"]]


def ece(probability: np.ndarray, outcome: np.ndarray, bands: int = 10) -> float:
    table = calibration_table(probability, outcome, bands)
    return float((table["cases"] * table["gap"].abs()).sum() / table["cases"].sum())


def calibration_slope_intercept(probability: np.ndarray, outcome: np.ndarray) -> Dict[str, float]:
    """Fit outcome ~ sigmoid(intercept + slope * logit(forecast)).

    A slope of 1 with an intercept of 0 means the forecasts can be taken at
    face value. The fit is an ordinary logistic regression with one input.
    It is undefined when every forecast is the same number or every outcome
    is the same, and returns missing values then.
    """
    from sklearn.linear_model import LogisticRegression

    p = np.clip(np.asarray(probability, dtype="float64"), 1e-4, 1 - 1e-4)
    y = np.asarray(outcome, dtype="float64")
    x = np.log(p / (1 - p))
    if len(np.unique(y)) < 2 or np.ptp(x) < 1e-9:
        return {"slope": float("nan"), "intercept": float("nan")}
    fit = LogisticRegression(C=1e6, solver="lbfgs", max_iter=200).fit(x.reshape(-1, 1), y.astype(int))
    return {"slope": float(fit.coef_[0, 0]), "intercept": float(fit.intercept_[0])}


def horizon_scores(pred: pd.DataFrame, labels: pd.DataFrame, horizons: Iterable[float] = HORIZON_DAYS) -> pd.DataFrame:
    """Score each horizon on the cases whose answer is known."""
    rows = []
    for h in horizons:
        name = f"closed_within_{int(h)}d"
        y = labels[name].to_numpy(); p = pred[name].to_numpy()
        known = ~np.isnan(y) & ~np.isnan(p)
        if known.sum() == 0:
            rows.append({"horizon_days": int(h), "cases": 0}); continue
        fit = calibration_slope_intercept(p[known], y[known])
        rows.append({
            "horizon_days": int(h), "cases": int(known.sum()), "pending": int((np.isnan(y) & ~np.isnan(p)).sum()),
            "observed_share": float(y[known].mean()), "mean_forecast": float(p[known].mean()),
            "brier": brier(p[known], y[known]), "log_loss": log_loss(p[known], y[known]),
            "ece": ece(p[known], y[known]), "calibration_slope": fit["slope"], "calibration_intercept": fit["intercept"],
        })
    return pd.DataFrame(rows)


def per_case_brier(pred: pd.DataFrame, labels: pd.DataFrame, horizons: Iterable[float]) -> np.ndarray:
    """Average squared error over the given horizons, per case (missing if any answer is unknown)."""
    parts = [(pred[f"closed_within_{int(h)}d"].to_numpy() - labels[f"closed_within_{int(h)}d"].to_numpy()) ** 2 for h in horizons]
    return np.mean(np.column_stack(parts), axis=1)


# ---------------------------------------------------------------------------
# Durations
# ---------------------------------------------------------------------------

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


def restricted_duration_scores(pred_days: np.ndarray, outcomes: pd.DataFrame, tau: float) -> Dict[str, float]:
    """Error on min(duration, tau), over every case watched for at least tau days.

    A case not closed within tau days, whatever the reason, has restricted
    duration tau. A forecast with no typical duration (fewer than half
    expected to close) is also read as "tau or more".
    """
    time = outcomes["time_days"].to_numpy(); state = outcomes["state"].to_numpy()
    closed_in_time = (state == CLOSED) & (time <= tau)
    known = outcomes["follow_up_days"].to_numpy() >= tau  # by calendar alone, never by outcome
    actual = np.where(closed_in_time, time, tau)
    forecast = np.where(np.isnan(pred_days), tau, np.minimum(pred_days, tau))
    err = forecast[known] - actual[known]
    if known.sum() == 0:
        return {"cases": 0}
    a = np.abs(err)
    return {
        "tau_days": float(tau), "cases": int(known.sum()), "share_not_closed_within_tau": float(1 - closed_in_time[known].mean()),
        "mae": float(a.mean()), "median_ae": float(np.median(a)), "rmse": float(np.sqrt(np.mean(err ** 2))),
        "bias": float(err.mean()), "p90_abs_error": float(np.percentile(a, 90)), "p95_abs_error": float(np.percentile(a, 95)),
        "within_1d": float((a <= 1).mean()), "within_3d": float((a <= 3).mean()), "within_7d": float((a <= 7).mean()),
    }


def closed_only_duration_scores(pred_days: np.ndarray, outcomes: pd.DataFrame) -> Dict[str, float]:
    """The original study's kind of score: error among cases that did close.

    Reported for comparison only. It leaves out every case that has not
    closed, so it must never be presented as live accuracy.
    """
    closed = (outcomes["state"].to_numpy() == CLOSED) & ~np.isnan(pred_days)
    if closed.sum() == 0:
        return {"cases": 0}
    err = pred_days[closed] - outcomes["time_days"].to_numpy()[closed]
    a = np.abs(err)
    return {
        "cases": int(closed.sum()), "share_of_all_cases": float(closed.mean()),
        "mae": float(a.mean()), "median_ae": float(np.median(a)), "rmse": float(np.sqrt(np.mean(err ** 2))),
        "bias": float(err.mean()), "p90_abs_error": float(np.percentile(a, 90)), "p95_abs_error": float(np.percentile(a, 95)),
        "within_1d": float((a <= 1).mean()), "within_3d": float((a <= 3).mean()), "within_7d": float((a <= 7).mean()),
    }


def interval_scores(cif: np.ndarray, outcomes: pd.DataFrame, tau: float, low: float = 0.1, high: float = 0.9) -> Dict[str, float]:
    """Coverage and width of the range between two quantiles, within tau days.

    The range says: "``high - low`` of cases like this close between
    ``q_low`` and ``q_high``". A case counts as covered when its closing
    time falls inside. A case not closed within tau days is covered when
    the upper end of the range also lies beyond tau.
    """
    time = outcomes["time_days"].to_numpy(); state = outcomes["state"].to_numpy()
    closed_in_time = (state == CLOSED) & (time <= tau)
    known = outcomes["follow_up_days"].to_numpy() >= tau  # by calendar alone, never by outcome
    lo = quantile_days(cif, low); hi = quantile_days(cif, high)
    lo_beyond = np.isnan(lo) | (lo > tau)
    hi_beyond = np.isnan(hi) | (hi > tau)
    lo_r = np.where(lo_beyond, tau, lo)
    hi_r = np.where(hi_beyond, tau, hi)
    covered = np.where(closed_in_time, ~lo_beyond & (time >= lo_r) & ((time <= hi_r) | hi_beyond), hi_beyond)
    # What the range promises: `high - low` when both ends fall within tau, and at least
    # `1 - low` when the upper end lies beyond tau (the range then runs to "tau or more").
    promised = np.where(hi_beyond, 1.0 - low, high - low)
    if known.sum() == 0:
        return {"cases": 0}
    return {
        "tau_days": float(tau), "cases": int(known.sum()),
        "coverage": float(covered[known].mean()), "promised_coverage": float(promised[known].mean()),
        "mean_width_days": float((hi_r - lo_r)[known].mean()),
        "share_upper_end_beyond_tau": float(hi_beyond[known].mean()),
    }
