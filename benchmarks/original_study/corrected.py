"""Leak-free versions of the original study's outcome-derived features.

Nothing in ``src/`` is changed. The original pipeline is run as published,
and this module can then replace any feature group with a corrected
version, one at a time or together, so that the effect of each correction
can be measured on the same test cases.

Two kinds of correction are provided for the category statistics, because
they answer different questions.

*Out of fold* (``oof_columns``) removes exactly the leak and nothing else.
The study computes one number per category from the whole training set and
writes it onto the same training rows, so each row's own outcome is inside
its own feature. Here the training rows are cut into five random parts and
each part gets statistics fitted on the other four. Validation and test
rows keep the study's values, which were never leaking: a statistic fitted
on the training set is something a deployed model really has.

*As of* (``corrected_columns``) rebuilds the statistic in strict time
order: a row sees only cases that had closed before the first day of its
opening month. This is what a system that refreshes its statistics monthly
would hold. It also changes the design, since the value now moves over
time, and early training rows have little history behind them.

Group         What the original does                    Corrected version
-----------   ---------------------------------------   ------------------------------------------
target_enc    category average of the target over the   out of fold, or as of the opening month
              whole training set, applied to the same
              rows
history       mean, median, spread and quartiles of     out of fold, or as of the opening month
              duration by category, same construction
velocity      rolling mean of durations grouped by      mean duration of cases *closed* in the 7,
              opening date, written back misaligned;    14 or 30 days before the row's opening day
              one constant per category in test         (refreshed daily, also in test)
backlog       all of a day's openings, only cases       cases opened before the row's own opening
              that survived the outcome filters         time and not yet closed, from *all* cases
                                                        (optionally only those opened in the last
                                                        90 days, see ``open_cases_before``)
workload      previous day/week counts of cases that    previous day/week counts of *all* arrivals
              survived the outcome filters

``frozen`` (as-of target_enc and history only): test and validation rows
use the statistics as they stood at the end of the training period, while
training rows are still protected from their own outcome. This separates
"the leak is gone" from "the statistics are fresher".

A category with no closed case yet falls back to the all-category value
at that time. Smoothing toward the overall mean uses the original's
constant of 10.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

SMOOTHING = 10.0
TE_COLUMNS = ["REASON", "TYPE", "SUBJECT", "Department", "Source", "QUEUE", "neighborhood", "fire_district", "pwd_district",
              "city_council_district", "police_district", "ward", "LOCATION_ZIPCODE"]
HIST_COLUMNS = ["TYPE", "REASON", "Department", "neighborhood", "Source"]
SLA_COLUMNS = ["TYPE", "REASON"]
VELOCITY_COLUMNS = ["TYPE", "Department"]
VELOCITY_WINDOWS = (7, 14, 30)

BACKLOG_WINDOW_DAYS = 90
GROUPS = ("target_enc", "history", "velocity", "backlog", "workload")
GROUP_FEATURES = {
    "target_enc": [f"{c}_target_enc" for c in TE_COLUMNS],
    "history": [f"hist_{s}_{c}" for c in HIST_COLUMNS for s in ("mean", "median", "std")] + [f"sla_{s}_{c}" for c in SLA_COLUMNS for s in ("p25", "p75", "iqr")],
    "velocity": [f"velocity_{c}_{w}d" for c in VELOCITY_COLUMNS for w in VELOCITY_WINDOWS],
    "backlog": ["open_cases_in_district", "open_cases_in_dept"],
    "workload": ["requests_prev_day", "requests_prev_week"],
}
DERIVED = ["type_dept_interaction", "type_nbhd_interaction", "hist_mean_x_weekend", "log_hist_mean_TYPE", "log_hist_mean_REASON",
           "velocity_x_backlog", "velocity_x_monday", "backlog_ratio", "velocity_deviation", "velocity_ratio"]


def _ns(series: pd.Series) -> np.ndarray:
    return series.to_numpy(dtype="datetime64[ns]").astype("int64")


def month_grid(first: pd.Timestamp, last: pd.Timestamp) -> np.ndarray:
    """First instant of every month from ``first`` to ``last`` (as integer nanoseconds)."""
    months = pd.date_range(pd.Timestamp(first).normalize().replace(day=1), pd.Timestamp(last).normalize().replace(day=1), freq="MS")
    return months.to_numpy(dtype="datetime64[ns]").astype("int64")


def month_index(opened_ns: np.ndarray, grid: np.ndarray, freeze_ns: Optional[np.ndarray] = None) -> np.ndarray:
    """Index of the month whose first day is the latest one not after each row's opening (or its freeze time)."""
    moment = opened_ns if freeze_ns is None else np.minimum(opened_ns, freeze_ns)
    return np.clip(np.searchsorted(grid, moment, side="right") - 1, 0, len(grid) - 1)


def prefix_stats(close_ns: np.ndarray, values: np.ndarray, grid: np.ndarray, quantiles: Sequence[float] = ()) -> Dict[str, np.ndarray]:
    """Statistics of ``values`` over cases closed strictly before each grid point.

    ``close_ns`` need not be sorted. Returns arrays of length ``len(grid)``:
    count, mean, std (sample), and one array per requested quantile.
    """
    order = np.argsort(close_ns, kind="stable")
    close, v = close_ns[order], values[order].astype("float64")
    k = np.searchsorted(close, grid, side="left")                # cases closed strictly before the grid point
    csum = np.concatenate([[0.0], np.cumsum(v)]); csq = np.concatenate([[0.0], np.cumsum(v * v)])
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(k > 0, csum[k] / np.maximum(k, 1), np.nan)
        var = np.where(k > 1, (csq[k] - k * mean * mean) / np.maximum(k - 1, 1), np.nan)
    out = {"count": k.astype("float64"), "mean": mean, "std": np.sqrt(np.clip(var, 0.0, None))}
    for q in quantiles:
        res = np.full(len(grid), np.nan)
        last_k, last_val = -1, np.nan
        for i, n in enumerate(k):
            if n == 0:
                continue
            if n != last_k:
                last_val = float(np.quantile(v[:n], q)); last_k = n
            res[i] = last_val
        out[f"q{int(round(q * 100))}"] = res
    return out


def asof_category_stats(labels: pd.DataFrame, rows: pd.DataFrame, column: str, value_column: str, grid: np.ndarray,
                        freeze_ns: Optional[np.ndarray] = None, quantiles: Sequence[float] = ()) -> Dict[str, np.ndarray]:
    """For each row, statistics of ``value_column`` among same-category cases closed before its opening month.

    ``labels`` holds every case of the modelling population with ``CLOSED_DT``;
    ``rows`` are the cases to compute features for. A row whose category has
    no closed case yet gets the all-category statistic at that time.
    """
    row_month = month_index(_ns(rows["OPEN_DT"]), grid, freeze_ns)
    overall = prefix_stats(_ns(labels["CLOSED_DT"]), labels[value_column].to_numpy(), grid, quantiles)
    names = ["count", "mean", "std"] + [f"q{int(round(q * 100))}" for q in quantiles]
    result = {name: np.full(len(rows), np.nan) for name in names}
    result["count"][:] = 0.0                                   # a row with a missing category has no history: fallbacks apply
    row_key = rows[column].astype("object").to_numpy()
    label_key = labels[column].astype("object").to_numpy()
    label_close = _ns(labels["CLOSED_DT"]); label_value = labels[value_column].to_numpy()
    row_positions = pd.Series(np.arange(len(rows))).groupby(row_key).indices
    label_positions = pd.Series(np.arange(len(labels))).groupby(label_key).indices
    for key, positions in row_positions.items():
        months = row_month[positions]
        if key in label_positions:
            idx = label_positions[key]
            stats = prefix_stats(label_close[idx], label_value[idx], grid, quantiles)
            for name in names:
                result[name][positions] = stats[name][months]
        else:
            result["count"][positions] = 0.0
    result["overall_mean"] = overall["mean"][row_month]
    result["overall_std"] = overall["std"][row_month]
    for q in quantiles:
        name = f"q{int(round(q * 100))}"
        result[f"overall_{name}"] = overall[name][row_month]
    return result


def smoothed_mean(stats: Dict[str, np.ndarray]) -> np.ndarray:
    """The original's smoothing: (n * category mean + 10 * overall mean) / (n + 10)."""
    n = stats["count"]; mean = np.where(n > 0, stats["mean"], 0.0)
    return (n * mean + SMOOTHING * stats["overall_mean"]) / (n + SMOOTHING)


def window_mean_before_day(labels: pd.DataFrame, rows: pd.DataFrame, column: str, value_column: str, windows: Iterable[int]) -> Dict[int, np.ndarray]:
    """Mean of ``value_column`` over same-category cases closed in the ``w`` days before each row's opening day."""
    day_ns = _ns(rows["OPEN_DT"].dt.normalize())
    out = {w: np.full(len(rows), np.nan) for w in windows}
    row_positions = pd.Series(np.arange(len(rows))).groupby(rows[column].astype("object").to_numpy()).indices
    label_positions = pd.Series(np.arange(len(labels))).groupby(labels[column].astype("object").to_numpy()).indices
    label_close = _ns(labels["CLOSED_DT"]); label_value = labels[value_column].to_numpy(dtype="float64")
    for key, positions in row_positions.items():
        if key not in label_positions:
            continue
        idx = label_positions[key]
        order = np.argsort(label_close[idx], kind="stable")
        close = label_close[idx][order]; csum = np.concatenate([[0.0], np.cumsum(label_value[idx][order])])
        hi = np.searchsorted(close, day_ns[positions], side="left")
        for w in windows:
            lo = np.searchsorted(close, day_ns[positions] - np.int64(w) * 86_400_000_000_000, side="left")
            n = hi - lo
            with np.errstate(invalid="ignore", divide="ignore"):
                out[w][positions] = np.where(n > 0, (csum[hi] - csum[lo]) / np.maximum(n, 1), np.nan)
    return out


def open_cases_before(all_cases: pd.DataFrame, rows: pd.DataFrame, column: str, window_days: Optional[int] = None) -> np.ndarray:
    """Cases of the same category opened before each row's own opening time and not closed before it. All cases count.

    Cases that never close stay in this count for ever, so it grows year after
    year. ``window_days`` limits it to cases opened in the last so many days,
    which keeps the number comparable across years.
    """
    out = np.zeros(len(rows))
    row_open = _ns(rows["OPEN_DT"])
    row_positions = pd.Series(np.arange(len(rows))).groupby(rows[column].astype("object").to_numpy()).indices
    all_positions = pd.Series(np.arange(len(all_cases))).groupby(all_cases[column].astype("object").to_numpy()).indices
    all_open = _ns(all_cases["OPEN_DT"]); closed = all_cases["CLOSED_DT"]
    has_close = closed.notna().to_numpy()
    all_close = np.where(has_close, closed.to_numpy(dtype="datetime64[ns]").astype("int64"), np.iinfo("int64").max)
    window_ns = None if window_days is None else np.int64(window_days) * 86_400_000_000_000
    for key, positions in row_positions.items():
        if key not in all_positions:
            continue
        idx = all_positions[key]
        moment = row_open[positions]
        opened = all_open[idx]; closed_ok = has_close[idx]
        closes = np.maximum(all_close[idx], opened)            # a close time before the opening time is a recording error
        count = np.searchsorted(np.sort(opened), moment, side="left") - np.searchsorted(np.sort(closes[closed_ok]), moment, side="left")
        if window_ns is not None:
            # Take away the cases opened before the window that are still open. Only a case that stays open longer than
            # the window can be one of those. It joins that group when it turns `window` old and leaves when it closes.
            long_case = ~closed_ok | (closes - opened > window_ns)
            turned_old = np.sort(opened[long_case] + window_ns)
            long_closed = np.sort(closes[long_case & closed_ok])
            count = count - (np.searchsorted(turned_old, moment, side="left") - np.searchsorted(long_closed, moment, side="left"))
        out[positions] = count
    return out


def arrivals_before(all_cases: pd.DataFrame, rows: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """All arrivals on the previous calendar day and in the previous ISO week."""
    days = all_cases["OPEN_DT"].dt.normalize()
    per_day = days.value_counts()
    prev_day = (rows["OPEN_DT"].dt.normalize() - pd.Timedelta(days=1)).map(per_day).fillna(0.0).to_numpy()
    week_start = days - pd.to_timedelta(days.dt.dayofweek, unit="D")
    per_week = week_start.value_counts()
    row_week = rows["OPEN_DT"].dt.normalize() - pd.to_timedelta(rows["OPEN_DT"].dt.dayofweek, unit="D")
    prev_week = (row_week - pd.Timedelta(days=7)).map(per_week).fillna(0.0).to_numpy()
    return prev_day, prev_week


def corrected_columns(rows: pd.DataFrame, labels: pd.DataFrame, all_cases: pd.DataFrame, groups: Iterable[str], grid: np.ndarray,
                      freeze_ns: Optional[np.ndarray] = None) -> pd.DataFrame:
    """Corrected values of the requested feature groups for ``rows`` (same order)."""
    out: Dict[str, np.ndarray] = {}
    groups = set(groups)
    if "target_enc" in groups:
        for column in TE_COLUMNS:
            stats = asof_category_stats(labels, rows, column, "resolution_days_log", grid, freeze_ns)
            out[f"{column}_target_enc"] = smoothed_mean(stats)
    if "history" in groups:
        for column in HIST_COLUMNS:
            stats = asof_category_stats(labels, rows, column, "resolution_days", grid, freeze_ns, quantiles=(0.5,))
            out[f"hist_mean_{column}"] = smoothed_mean(stats)
            out[f"hist_median_{column}"] = np.where(stats["count"] > 0, stats["q50"], stats["overall_q50"])
            out[f"hist_std_{column}"] = np.where(stats["count"] > 1, stats["std"], stats["overall_std"])
        for column in SLA_COLUMNS:
            stats = asof_category_stats(labels, rows, column, "resolution_days", grid, freeze_ns, quantiles=(0.25, 0.75))
            p25 = np.where(stats["count"] > 0, stats["q25"], stats["overall_q25"]); p75 = np.where(stats["count"] > 0, stats["q75"], stats["overall_q75"])
            out[f"sla_p25_{column}"] = p25; out[f"sla_p75_{column}"] = p75; out[f"sla_iqr_{column}"] = p75 - p25
    if "velocity" in groups:
        overall = asof_category_stats(labels, rows, "TYPE", "resolution_days", grid)   # monthly as-of mean, used as fallback
        fallback = np.where(overall["count"] > 0, overall["mean"], overall["overall_mean"])
        for column in VELOCITY_COLUMNS:
            means = window_mean_before_day(labels, rows, column, "resolution_days", VELOCITY_WINDOWS)
            for w in VELOCITY_WINDOWS:
                out[f"velocity_{column}_{w}d"] = np.where(np.isnan(means[w]), fallback, means[w])
    if "backlog" in groups or "backlog90" in groups:
        window = BACKLOG_WINDOW_DAYS if "backlog90" in groups else None
        out["open_cases_in_district"] = open_cases_before(all_cases, rows, "neighborhood", window)
        out["open_cases_in_dept"] = open_cases_before(all_cases, rows, "Department", window)
    if "workload" in groups:
        out["requests_prev_day"], out["requests_prev_week"] = arrivals_before(all_cases, rows)
    return pd.DataFrame(out, index=rows.index)


# ---------------------------------------------------------------------------
# Out-of-fold versions: the study's own formulas, minus the row's own outcome
# ---------------------------------------------------------------------------

def study_statistics(labels: pd.DataFrame, group: str) -> Dict[str, Tuple[pd.Series, float]]:
    """The study's fitted statistics for one group, as {feature name: (value per category, fallback)}.

    Reproduces ``TargetEncoder.fit``, ``add_rolling_features_simple`` and
    ``add_sla_baseline_features`` in ``src/features.py``, including their
    fallbacks for a category that is not in ``labels``.
    """
    out: Dict[str, Tuple[pd.Series, float]] = {}
    if group == "target_enc":
        target = labels["resolution_days_log"]; overall = float(target.mean())
        for column in TE_COLUMNS:
            stats = target.groupby(labels[column].to_numpy()).agg(["mean", "count"])
            weight = stats["count"] / (stats["count"] + SMOOTHING)
            out[f"{column}_target_enc"] = (weight * stats["mean"] + (1 - weight) * overall, overall)
    elif group == "history":
        target = labels["resolution_days"]
        overall_mean, overall_median, overall_std = float(target.mean()), float(target.median()), float(target.std())
        for column in HIST_COLUMNS:
            stats = target.groupby(labels[column].to_numpy()).agg(["mean", "median", "std", "count"])
            weight = stats["count"] / (stats["count"] + SMOOTHING)
            out[f"hist_mean_{column}"] = (weight * stats["mean"] + (1 - weight) * overall_mean, overall_mean)
            out[f"hist_median_{column}"] = (stats["median"], overall_median)
            out[f"hist_std_{column}"] = (stats["std"], overall_std)
        p25_all, p75_all = float(target.quantile(0.25)), float(target.quantile(0.75))
        for column in SLA_COLUMNS:
            grouped = target.groupby(labels[column].to_numpy())
            p25, p75 = grouped.quantile(0.25), grouped.quantile(0.75)
            out[f"sla_p25_{column}"] = (p25, p25_all); out[f"sla_p75_{column}"] = (p75, p75_all)
            out[f"sla_iqr_{column}"] = (p75 - p25, p75_all - p25_all)
    else:
        raise ValueError(f"no study statistics for group {group!r}")
    return out


def apply_statistics(rows: pd.DataFrame, statistics: Dict[str, Tuple[pd.Series, float]]) -> pd.DataFrame:
    out = {}
    for name, (values, fallback) in statistics.items():
        column = name.split("_target_enc")[0] if name.endswith("_target_enc") else name.split("_", 2)[2]
        out[name] = rows[column].map(values).fillna(fallback).to_numpy(dtype="float64")
    return pd.DataFrame(out, index=rows.index)


def oof_columns(rows: pd.DataFrame, is_train: np.ndarray, label_known: np.ndarray, group: str, n_folds: int = 5, seed: int = 0) -> pd.DataFrame:
    """Out-of-fold statistics for training rows; training-set statistics for everyone else.

    ``label_known`` marks the training rows whose outcome may be used to fit
    a statistic (all of them, unless labels are cut off at the training
    date). With ``n_folds=1`` nothing is held out and the result is the
    study's own in-sample value, which is how the reproduction is checked.
    """
    is_train = np.asarray(is_train, dtype=bool); label_known = np.asarray(label_known, dtype=bool) & is_train
    result = apply_statistics(rows, study_statistics(rows[label_known], group))
    if n_folds > 1:
        fold = np.full(len(rows), -1)
        fold[is_train] = np.random.default_rng(seed).integers(0, n_folds, int(is_train.sum()))
        for k in range(n_folds):
            held_out = fold == k
            part = apply_statistics(rows[held_out], study_statistics(rows[label_known & ~held_out], group))
            result.loc[rows.index[held_out], :] = part.to_numpy()
    return result


def recompute_derived(frame: pd.DataFrame) -> pd.DataFrame:
    """The original's interaction features, recomputed from whatever parent columns the frame now holds."""
    f = frame
    f["type_dept_interaction"] = f["TYPE_target_enc"] * f["Department_target_enc"]
    f["type_nbhd_interaction"] = f["TYPE_target_enc"] * f["neighborhood_target_enc"]
    f["hist_mean_x_weekend"] = f["hist_mean_TYPE"] * f["is_weekend"]
    f["log_hist_mean_TYPE"] = np.log1p(f["hist_mean_TYPE"].clip(lower=0))
    f["log_hist_mean_REASON"] = np.log1p(f["hist_mean_REASON"].clip(lower=0))
    f["velocity_x_backlog"] = f["velocity_TYPE_7d"] * np.log1p(f["open_cases_in_district"])
    f["velocity_x_monday"] = f["velocity_TYPE_30d"] * f["is_monday"]
    f["backlog_ratio"] = f["open_cases_in_district"] / (f["open_cases_in_dept"] + 1)
    f["velocity_deviation"] = f["velocity_TYPE_7d"] - f["hist_mean_TYPE"]
    f["velocity_ratio"] = f["velocity_TYPE_7d"] / (f["hist_mean_TYPE"] + 0.01)
    return f
