"""Private operational scoring. Project reports through b311.ops.disclosure.

A data end is the latest *included* event of the observed City file, unlike
the exclusive as-of cutoffs used to construct training and filing features.
Retrieval can occur later. A status outside either clock, a missing record
or a contradictory chronology supplies no label, even on a mature request.
The first observed closure remains the endpoint through later revisions.

Forecasts assigned after an outcome appeared and those assigned before it
describe very different populations. Report their selection separately,
but monitor both together. Historical replays never enter live alerts.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from b311.asof import cutoff_to_utc
from b311.clock import BOSTON_TZ, elapsed_days, local_to_utc
from b311.closure import NOT_CLOSED
from b311.config import HEADLINE_HORIZONS, HORIZON_DAYS
from b311.ops.predictions import AFTER_OUTCOME, BEFORE_OUTCOME, REPLAY
from b311.target import BIN_EDGES_DAYS, COMPETING_CLASSES, EVENT_CLASSES

SUPPORTED = "supported"
WINDOW_OLDEST_DAYS = 35
WINDOW_NEWEST_DAYS = 7
SERVICE_MIN_CASES = 200
MONITORED = (BEFORE_OUTCOME, AFTER_OUTCOME)


def event_clock(moment) -> pd.Timestamp:
    """Return the included Boston event bound in UTC, without echoing bad input."""
    try:
        stamp = cutoff_to_utc(moment)
        if pd.notna(stamp):
            return stamp
    except (ValueError, TypeError, OverflowError):
        pass
    raise ValueError("Invalid monitoring event clock")


def shift_boston(moment, *, days: int) -> pd.Timestamp:
    """Move a Boston time by an exact number of elapsed 24-hour days."""
    return (event_clock(moment) + pd.Timedelta(days=days)).tz_convert(BOSTON_TZ).tz_localize(None)


def _boston_utc(values: pd.Series) -> pd.Series:
    """Use the verified Boston wall clock for naive times. Preserve aware instants."""
    try:
        times = pd.to_datetime(values, errors="coerce", format="ISO8601")
        if isinstance(times.dtype, pd.DatetimeTZDtype):
            return times.dt.tz_convert("UTC")
        return local_to_utc(times)
    except (ValueError, TypeError, OverflowError, AttributeError):
        raise ValueError("Invalid Boston time in monitoring data") from None


def _utc(values: pd.Series) -> pd.Series:
    """Fields bearing an explicit UTC name are UTC even if serialized without an offset."""
    return pd.to_datetime(values, errors="coerce", format="ISO8601", utc=True)


def _utc_stamp(value) -> pd.Timestamp:
    try:
        stamp = pd.Timestamp(value)
        if pd.notna(stamp):
            return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
    except (ValueError, TypeError, OverflowError):
        pass
    raise ValueError("Invalid monitoring observation clock")


def with_labels(forecasts: pd.DataFrame, registry: Optional[pd.DataFrame], data_end: pd.Timestamp,
                horizons: Sequence[float] = HORIZON_DAYS, *, observed_at_utc: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """Attach labels in forecast order. Observation time may follow the file's newest event.

    Omitted observation time defaults to the event clock, conservatively.
    Pass the source retrieval time for a real current snapshot. Never treat
    a later arrival, an absent key or a disappeared case as a negative.
    """
    end = event_clock(data_end)
    observed = end if observed_at_utc is None else _utc_stamp(observed_at_utc)
    if end > observed:
        raise ValueError("Monitoring requires a valid event and observation clock")
    out = forecasts.reset_index(drop=True).copy()
    if len(out) and not {"match_key", "opened_at"} <= set(out):
        raise ValueError("Monitoring forecast fields are incomplete")
    if not len(out):
        for column in ("match_key", "opened_at", "status", "kind", "service"):
            if column not in out:
                out[column] = pd.Series(dtype="object")
    required = ["match_key", "first_closure_at", "first_closure_class", "open_at_first_seen",
                "opened_at_first", "first_seen_at_utc", "first_closure_seen_at_utc", "missing_since_snapshot"]
    optional = ["times_reopened", "times_closure_changed", "latest_is_closed"]
    if registry is None or not set(required) <= set(registry):
        registry = pd.DataFrame(columns=required + optional)
    # Never let a null key match another null key. Drop *all* copies of an
    # ambiguous key, without a merge exception that might quote the key.
    keys = registry["match_key"]
    unique = keys.notna() & ~keys.duplicated(keep=False) & keys.astype("string").str.strip().ne("")
    eligible = registry.loc[unique].reindex(columns=required + optional).set_index("match_key")
    aligned = eligible.reindex(out["match_key"]).reset_index(drop=True)
    matched = out["match_key"].isin(eligible.index)
    missing = aligned["missing_since_snapshot"].notna()
    opened = _boston_utc(out["opened_at"])
    closed = _boston_utc(aligned["first_closure_at"])
    seen = _utc(aligned["first_seen_at_utc"])
    closure_seen = _utc(aligned["first_closure_seen_at_utc"])
    kind = aligned["first_closure_class"]
    initially_open = aligned["open_at_first_seen"]
    chronology = (opened.notna() & opened.eq(_boston_utc(aligned["opened_at_first"])) & opened.le(end)
                  & seen.ge(opened) & seen.le(observed) & initially_open.isin([True, False]))
    if "first_seen_at_utc" in out:
        chronology &= _utc(out["first_seen_at_utc"]).eq(seen)
    if "first_seen_data_end" in out:
        first_end = _boston_utc(out["first_seen_data_end"])
        chronology &= (out["first_seen_data_end"].isna() |
                       (first_end.ge(opened) & first_end.le(end) & first_end.le(seen)))
    # The first observed closure is immutable even after a reopening. A
    # malformed, future or not-yet-ingested closure is not proof of survival.
    no_exit = (aligned["first_closure_at"].isna() & aligned["first_closure_seen_at_utc"].isna()
               & (kind.isna() | kind.eq(NOT_CLOSED)) & initially_open.eq(True))
    if "latest_is_closed" in registry:
        no_exit &= aligned["latest_is_closed"].eq(False)
    exit_known = (closed.ge(opened) & closed.le(end) & closure_seen.ge(closed)
                  & closure_seen.ge(seen) & closure_seen.le(observed)
                  & (initially_open.eq(True) | closure_seen.eq(seen))
                  & kind.isin(EVENT_CLASSES | COMPETING_CLASSES))
    valid = (matched & ~missing & chronology & (no_exit | exit_known)).fillna(False).astype(bool)
    out["label_status"] = np.select(
        [~matched.to_numpy(dtype=bool), missing.to_numpy(dtype=bool), ~valid.to_numpy(dtype=bool)],
        ["unmatched", "missing", "unverified"], default="observed")
    for column in ("first_closure_at", "first_closure_class", "open_at_first_seen", "times_reopened", "times_closure_changed"):
        out[column] = aligned[column].where(valid)
    follow = (end - opened).dt.total_seconds() / 86400
    event = valid & exit_known & kind.isin(EVENT_CLASSES)
    days = elapsed_days(opened, closed)
    out["follow_up_days"] = follow.where(valid)
    out["event_days"] = days.where(event, np.inf).where(valid)
    for h in horizons:
        out[f"label_{int(h)}d"] = out["event_days"].le(h).astype(float).where(valid & follow.ge(h))
    return out
    return frame


def _vector(frame: pd.DataFrame, column: str, *, binary: bool = False) -> np.ndarray:
    if column not in frame:
        return np.full(len(frame), np.nan)
    try:
        values = frame[column].to_numpy(dtype="float64", na_value=np.nan)
    except (TypeError, ValueError):
        raise ValueError("Invalid monitoring score input") from None
    present = values[~np.isnan(values)]
    if (present < 0).any() or (present > 1).any() or (binary and not np.isin(present, (0, 1)).all()):
        raise ValueError("Monitoring probability or outcome outside its domain")
    return values


def scorecard(labelled: pd.DataFrame, by: Sequence[str], horizons: Sequence[float] = HORIZON_DAYS, answered_only: bool = True) -> pd.DataFrame:
    """Private, unrounded error and calibration by horizon, including missing labels."""
    columns = [*by, "horizon_days", "forecasts", "scored", "pending", "not_offered_at_this_horizon",
               "observed_share", "mean_forecast", "gap", "brier", "ece"]
    if labelled.empty and by:
        return pd.DataFrame(columns=columns)
    frame = labelled[labelled["status"] == SUPPORTED] if answered_only and len(labelled) else labelled
    rows: List[Dict[str, Any]] = []
    groups = [((), frame)] if not by else frame.groupby(list(by), sort=True, dropna=False, observed=True)
    for key, part in groups:
        key = key if isinstance(key, tuple) else (key,)
        for h in horizons:
            y = _vector(part, f"label_{int(h)}d", binary=True)
            p = _vector(part, f"closed_within_{int(h)}d")
            known = np.isfinite(y) & np.isfinite(p)
            row = {**dict(zip(by, key)), "horizon_days": int(h), "forecasts": len(part), "scored": int(known.sum()),
                   "pending": int((np.isnan(y) & np.isfinite(p)).sum()), "not_offered_at_this_horizon": int(np.isnan(p).sum())}
            if known.any():
                residual = p[known] - y[known]
                band = np.digitize(p[known], np.linspace(0.0, 1.0, 11)[1:-1])
                # ECE = sum over bands of absolute grouped residuals, divided by
                # all observations. No per-band counts or shares are emitted.
                row.update(observed_share=float(y[known].mean()), mean_forecast=float(p[known].mean()),
                           gap=float(residual.mean()), brier=float(np.mean(residual ** 2)),
                           ece=float(np.abs(np.bincount(band, weights=residual)).sum() / len(residual)))
            rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def primary_metric(labelled: pd.DataFrame, columns_prefix: str = "closed_within") -> Dict[str, Any]:
    """Brier loss on the same supported cases at all three primary horizons."""
    frame = labelled[labelled["status"] == SUPPORTED] if len(labelled) else labelled
    loss = np.mean([(_vector(frame, f"{columns_prefix}_{int(h)}d") -
                     _vector(frame, f"label_{int(h)}d", binary=True)) ** 2 for h in HEADLINE_HORIZONS], axis=0)
    known = np.isfinite(loss)
    return {"cases": int(known.sum()), "pending": int((~known).sum()), "primary_brier": float(loss[known].mean()) if known.any() else None}


def conditional_check(labelled: pd.DataFrame, horizons: Sequence[float] = HORIZON_DAYS) -> Dict[str, Any]:
    """Check the original filing forecast conditional on no qualifying closure at first sight.

    This diagnostic includes already transferred cases and differs from the
    resident's question conditional on still being open. It assumes the
    observed event clock is reliable. Missing cases, backdated changes or
    selective publication can still bias it.
    """
    required = {"closing_curve", "first_seen_data_end", "open_at_first_seen", "first_closure_class", "kind", "status", "opened_at"}
    if labelled.empty or not required <= set(labelled):
        return {"cases": 0, "by_horizon": []}
    eligible = ((labelled["status"] == SUPPORTED) & labelled["kind"].isin(MONITORED)
                & labelled["open_at_first_seen"].isin([True, False])
                & labelled["closing_curve"].map(lambda c: isinstance(c, (list, tuple, np.ndarray))))
    if "label_status" in labelled:
        eligible &= labelled["label_status"].eq("observed")
    seen_age = elapsed_days(_boston_utc(labelled["opened_at"]), _boston_utc(labelled["first_seen_data_end"]))
    eligible &= seen_age.ge(0)
    eligible &= labelled["open_at_first_seen"].eq(True) | labelled["first_closure_class"].isin(COMPETING_CLASSES)
    if "event_days" in labelled:
        # A later backdate can place a closure before the recorded open
        # status. Such a pair cannot answer the conditional question.
        eligible &= labelled["event_days"].gt(seen_age)
    frame = labelled[eligible]
    if frame.empty:
        return {"cases": 0, "by_horizon": []}
    still_open = frame["open_at_first_seen"].astype(bool)
    edges = np.concatenate([[0.0], np.asarray(BIN_EDGES_DAYS, dtype="float64")])
    try:
        matrix = np.stack(frame["closing_curve"].to_numpy()).astype("float64")
    except (TypeError, ValueError):
        raise ValueError("Invalid stored curve shape") from None
    if (matrix.shape != (len(frame), len(edges) - 1) or not np.isfinite(matrix).all()
            or (matrix < 0).any() or (matrix > 1).any() or (np.diff(matrix, axis=1) < -1e-7).any()):
        raise ValueError("Invalid stored closing curve")
    curves = np.column_stack([np.zeros(len(frame)), matrix])
    age = seen_age[eligible].to_numpy(dtype="float64")
    # The original check interpolates the log of the share not yet done
    # between grid points. This is an approximation inside a time bin.
    right = np.clip(np.searchsorted(edges, age, side="right"), 1, len(edges) - 1)
    left = right - 1
    share = np.clip((age - edges[left]) / (edges[right] - edges[left]), 0, 1)
    rows_index = np.arange(len(frame))
    not_done_left = np.clip(1.0 - curves[rows_index, left], 1e-12, 1.0)
    not_done_right = np.clip(1.0 - curves[rows_index, right], 1e-12, 1.0)
    at_age = 1.0 - np.exp((1.0 - share) * np.log(not_done_left) + share * np.log(not_done_right))
    by_horizon: List[Dict[str, Any]] = []
    for h in horizons:
        offered = np.isfinite(_vector(frame, f"closed_within_{int(h)}d"))
        asked = offered & (age < float(h)) & ((1.0 - at_age) > 1e-9)
        at_horizon = curves[:, int(np.flatnonzero(np.isclose(edges, float(h)))[0])]
        forecast = np.clip((at_horizon - at_age) / np.maximum(1.0 - at_age, 1e-9), 0.0, 1.0)
        answer = _vector(frame, f"label_{int(h)}d", binary=True)
        known = asked & ~np.isnan(answer)
        entry: Dict[str, Any] = {"horizon_days": int(h), "asked": int(asked.sum()), "scored": int(known.sum()), "pending": int((asked & np.isnan(answer)).sum())}
        if known.any():
            entry.update(observed_share=float(answer[known].mean()), mean_forecast=float(forecast[known].mean()),
                         gap=float(forecast[known].mean() - answer[known].mean()), brier=float(np.mean((forecast[known] - answer[known]) ** 2)))
        by_horizon.append(entry)
    return {"cases": int(len(frame)), "share_still_open_when_first_seen": float(still_open.mean()),
            "median_age_days_when_first_seen": float(np.median(age)), "by_horizon": by_horizon}


def recent_window(labelled: pd.DataFrame, data_end: pd.Timestamp) -> pd.DataFrame:
    """Use the elapsed-time interval [end minus 35 days, end minus 7 days)."""
    if labelled.empty:
        return labelled.copy()
    end = event_clock(data_end)
    opened = _boston_utc(labelled["opened_at"])
    return labelled[opened.ge(end - pd.Timedelta(days=WINDOW_OLDEST_DAYS))
                    & opened.lt(end - pd.Timedelta(days=WINDOW_NEWEST_DAYS))]


def monitoring_rows(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Monitor one actual service forecast per filing. Do not choose among conflicting copies."""
    live = forecasts[forecasts["kind"].isin(MONITORED)] if "kind" in forecasts else forecasts
    if "match_key" in live and (live["match_key"].isna().any() or not live["match_key"].is_unique):
        raise ValueError("Ambiguous live forecast membership")
    return live


def _weekly_stability(window: pd.DataFrame, data_end: pd.Timestamp) -> Dict[str, Any]:
    """Compare two nonoverlapping mature weeks, separate from the 28-day promotion window."""
    end = event_clock(data_end)
    opened = _boston_utc(window["opened_at"])

    def measure(age: int) -> dict:
        part = window[opened.ge(end - pd.Timedelta(days=age + 7)) & opened.lt(end - pd.Timedelta(days=age))]
        row = scorecard(part, by=[], horizons=(7,)).iloc[0]
        scored = int(row.scored)
        return {"scored": scored, "gap": float(row.gap) if scored else None, "ece": float(row.ece) if scored else None}

    latest, previous = measure(7), measure(14)
    enough = min(latest["scored"], previous["scored"]) >= 1000
    return {"latest": latest, "previous": previous,
            "change_in_gap": latest["gap"] - previous["gap"] if enough else None,
            "review_rollback": (abs(latest["gap"]) > 0.08) if latest["scored"] >= 1000 else None}


def quality_summary(labelled: pd.DataFrame, data_end: pd.Timestamp) -> Dict[str, Any]:
    """Private monitoring window. Missing evidence is never presented as good performance."""
    recent = recent_window(labelled, data_end)
    if recent.empty:
        recent = recent.reindex(columns=list(dict.fromkeys([*recent.columns, "opened_at", "status", "service", "kind"])))
    window = monitoring_rows(recent)
    answered = window[window["status"] == SUPPORTED]
    summary: Dict[str, Any] = {
        "window": {"from": str(shift_boston(data_end, days=-WINDOW_OLDEST_DAYS)),
                   "to": str(shift_boston(data_end, days=-WINDOW_NEWEST_DAYS))},
        "requests": len(window), "answered": len(answered),
        "share_answered": float(len(answered) / len(window)) if len(window) else None,
        "by_status": {str(k): int(v) for k, v in window["status"].value_counts().items()},
        "by_kind": {str(k): int(v) for k, v in window["kind"].value_counts().items()},
        "primary": primary_metric(window),
        "weekly_calibration": _weekly_stability(window, data_end),
    }
    if "label_status" in answered:
        summary["label_availability"] = {str(k): int(v) for k, v in answered["label_status"].value_counts().items()}
    card = scorecard(window, by=[])
    summary["by_horizon"] = card.astype(object).where(card.notna(), None).to_dict("records")
    gaps = card[card["horizon_days"].isin(HEADLINE_HORIZONS)]
    summary["largest_gap"] = float(gaps["gap"].abs().max()) if gaps["gap"].notna().all() else None
    by_kind = {}
    for kind in (*MONITORED, REPLAY):
        part = recent[recent["kind"] == kind]
        if len(part):
            by_kind[kind] = {"requests": len(part), **primary_metric(part)}
    summary["primary_by_kind"] = by_kind
    summary["conditional_check"] = conditional_check(window)
    per_service = scorecard(window, by=["service"], horizons=(7,))
    per_service = per_service[per_service["scored"] >= SERVICE_MIN_CASES]
    summary["services_checked"] = len(per_service)
    summary["largest_service_gap"] = float(per_service["gap"].abs().max()) if len(per_service) else None
    summary["services_over_limit"] = [{"service": r["service"], "scored": int(r["scored"]), "gap": float(r["gap"])}
                                      for _, r in per_service.iterrows() if abs(r["gap"]) > 0.10]
    return summary


def observation_summary(registry: Optional[pd.DataFrame], since: Optional[pd.Timestamp] = None,
                        exclude_snapshot: Optional[str] = None, *, observed_at_utc: Optional[pd.Timestamp] = None) -> Dict[str, Any]:
    """Private receipt delays in real hours. Exclude startup backfill and invalid chronology."""
    if registry is None or registry.empty:
        return {"cases": 0}
    opened = _boston_utc(registry["opened_at_first"])
    seen = _utc(registry["first_seen_at_utc"])
    use = seen.ge(opened) & registry["open_at_first_seen"].isin([True, False])
    if since is not None:
        use &= opened.ge(event_clock(since))
    if observed_at_utc is not None:
        use &= seen.le(_utc_stamp(observed_at_utc))
    if exclude_snapshot is not None:
        use &= registry["first_seen_snapshot"].ne(exclude_snapshot)
    frame = registry[use]
    if frame.empty:
        return {"cases": 0}
    delay_hours = (seen[use] - opened[use]).dt.total_seconds() / 3600.0
    closed_first = ~frame["open_at_first_seen"].astype(bool)
    return {"cases": len(frame), "already_closed_when_first_seen": int(closed_first.sum()),
            "share_already_closed_when_first_seen": float(closed_first.mean()),
            "median_hours_from_opening_to_first_seen": float(delay_hours.median()) if len(frame) >= 22 else None,
            "p90_hours_from_opening_to_first_seen": float(delay_hours.quantile(0.9)) if len(frame) >= 110 else None,
            "reopened_later": int((frame["times_reopened"] > 0).sum()),
            "closure_rewritten_later": int((frame["times_closure_changed"] > 0).sum()),
            "currently_missing_from_feed": int(frame["missing_since_snapshot"].notna().sum())}
