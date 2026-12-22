"""Score stored forecasts against what the City later recorded.

Three rules keep these numbers honest.

1. **Only mature answers.** A forecast of "closed within 7 days" is scored
   only for cases opened at least 7 days before the data ends, whatever
   happened to them. Cases too young for a horizon are counted as pending
   and shown as such.
2. **The first closure counts.** The registry keeps the first closure the
   pipeline ever saw for a case. A later reopening or rewritten closure
   does not change a score that has already been computed.
3. **Kinds stay apart.** Forecasts written before the outcome could be
   known, forecasts for cases already closed when first seen, and replays
   are reported separately as well as together.

How to read the kinds. The City publishes once a day, so a case is first
seen many hours after it was opened and more than half are closed by then.
Cases still open at first sight are the slow ones, and cases already closed
are the quick ones. Scored apart, the first kind looks far too optimistic
and the second far too cautious. Both are effects of splitting on something
that depends on the outcome, and neither is the model's accuracy. The
combined figure is the fair one, because every forecast comes from the
bundle that was in service when the case was opened, and that bundle's hash
is stored with the forecast. The split is kept because it measures the
selection, and because a forecast written after its outcome was published
must never be presented as a live prediction. Alerts use the combined
figure.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from b311.clock import elapsed_days, local_to_utc
from b311.config import HEADLINE_HORIZONS, HORIZON_DAYS
from b311.ops.predictions import AFTER_OUTCOME, BEFORE_OUTCOME, PROBABILITY_COLUMNS, REPLAY
from b311.target import EVENT_CLASSES

SUPPORTED = "supported"
WINDOW_OLDEST_DAYS = 35
WINDOW_NEWEST_DAYS = 7
SERVICE_MIN_CASES = 200


def with_labels(forecasts: pd.DataFrame, registry: pd.DataFrame, data_end: pd.Timestamp, horizons: Sequence[float] = HORIZON_DAYS) -> pd.DataFrame:
    """Attach to every forecast the answer to each horizon question, or missing where it is not yet known."""
    frame = forecasts.merge(registry[["match_key", "first_closure_at", "first_closure_class", "open_at_first_seen", "times_reopened", "times_closure_changed"]],
                            on="match_key", how="left", validate="many_to_one")
    opened_utc = local_to_utc(pd.to_datetime(frame["opened_at"]))
    follow_up = elapsed_days(opened_utc, pd.Series(local_to_utc(pd.Series([pd.Timestamp(data_end)])).iloc[0], index=frame.index))
    is_event = frame["first_closure_at"].notna() & frame["first_closure_class"].isin(EVENT_CLASSES)
    days = elapsed_days(opened_utc, local_to_utc(pd.to_datetime(frame["first_closure_at"])))
    frame["follow_up_days"] = follow_up.to_numpy()
    frame["event_days"] = np.where(is_event, days, np.inf)
    for h in horizons:
        answer = (frame["event_days"].to_numpy() <= h).astype("float64")
        answer[follow_up.to_numpy() < h] = np.nan
        frame[f"label_{int(h)}d"] = answer
    return frame


def scorecard(labelled: pd.DataFrame, by: Sequence[str], horizons: Sequence[float] = HORIZON_DAYS, answered_only: bool = True) -> pd.DataFrame:
    """Forecast against outcome by group and horizon, with pending counts."""
    frame = labelled[labelled["status"] == SUPPORTED] if answered_only else labelled
    rows: List[Dict[str, Any]] = []
    groups = [((), frame)] if not by else frame.groupby(list(by), sort=True, dropna=False)
    for key, part in groups:
        key = key if isinstance(key, tuple) else (key,)
        for h in horizons:
            y = part[f"label_{int(h)}d"].to_numpy(dtype="float64"); p = part[f"closed_within_{int(h)}d"].to_numpy(dtype="float64")
            known = ~np.isnan(y) & ~np.isnan(p)
            row = {**dict(zip(by, key)), "horizon_days": int(h), "forecasts": int(len(part)), "scored": int(known.sum()),
                   "pending": int((np.isnan(y) & ~np.isnan(p)).sum()), "not_offered_at_this_horizon": int(np.isnan(p).sum())}
            if known.any():
                row.update(observed_share=float(y[known].mean()), mean_forecast=float(p[known].mean()), gap=float(p[known].mean() - y[known].mean()),
                           brier=float(np.mean((p[known] - y[known]) ** 2)))
            rows.append(row)
    return pd.DataFrame(rows)


def primary_metric(labelled: pd.DataFrame, columns_prefix: str = "closed_within") -> Dict[str, Any]:
    """Mean Brier score over the headline horizons, on answered requests whose answers are all known."""
    frame = labelled[labelled["status"] == SUPPORTED]
    losses = []
    for h in HEADLINE_HORIZONS:
        losses.append((frame[f"{columns_prefix}_{int(h)}d"].to_numpy(dtype="float64") - frame[f"label_{int(h)}d"].to_numpy(dtype="float64")) ** 2)
    loss = np.mean(losses, axis=0) if losses else np.array([])
    known = ~np.isnan(loss)
    return {"cases": int(known.sum()), "pending": int((~known).sum()), "primary_brier": float(loss[known].mean()) if known.any() else None}


def recent_window(labelled: pd.DataFrame, data_end: pd.Timestamp) -> pd.DataFrame:
    """Requests opened between 35 and 7 days before the data ends: the freshest ones whose 7-day answer is known."""
    opened = pd.to_datetime(labelled["opened_at"])
    return labelled[(opened >= data_end - pd.Timedelta(days=WINDOW_OLDEST_DAYS)) & (opened < data_end - pd.Timedelta(days=WINDOW_NEWEST_DAYS))]


def quality_summary(labelled: pd.DataFrame, data_end: pd.Timestamp) -> Dict[str, Any]:
    """Everything the operator summary and the promotion checks need, for the recent window."""
    window = recent_window(labelled, data_end)
    answered = window[window["status"] == SUPPORTED]
    summary: Dict[str, Any] = {
        "window": {"from": str(data_end - pd.Timedelta(days=WINDOW_OLDEST_DAYS)), "to": str(data_end - pd.Timedelta(days=WINDOW_NEWEST_DAYS))},
        "requests": int(len(window)), "answered": int(len(answered)),
        "share_answered": float(len(answered) / len(window)) if len(window) else None,
        "by_status": {str(k): int(v) for k, v in window["status"].value_counts().items()},
        "by_kind": {str(k): int(v) for k, v in window["kind"].value_counts().items()},
        "primary": primary_metric(window),
    }
    card = scorecard(window, by=[])
    summary["by_horizon"] = card.to_dict("records")
    gaps = card[card["horizon_days"].isin([int(h) for h in HEADLINE_HORIZONS])]
    summary["largest_gap"] = float(gaps["gap"].abs().max()) if "gap" in gaps and gaps["gap"].notna().any() else None
    by_kind = {}
    for kind in (BEFORE_OUTCOME, AFTER_OUTCOME, REPLAY):
        part = window[window["kind"] == kind]
        if len(part):
            by_kind[kind] = {"requests": int(len(part)), **primary_metric(part)}
    summary["primary_by_kind"] = by_kind
    per_service = scorecard(window, by=["service"], horizons=(7,))
    per_service = per_service[per_service["scored"] >= SERVICE_MIN_CASES] if len(per_service) else per_service
    summary["services_checked"] = int(len(per_service))
    summary["largest_service_gap"] = float(per_service["gap"].abs().max()) if len(per_service) else None
    summary["services_over_limit"] = [{"service": r["service"], "scored": int(r["scored"]), "gap": round(float(r["gap"]), 4)}
                                      for _, r in per_service.iterrows() if abs(r["gap"]) > 0.10] if len(per_service) else []
    return summary


def observation_summary(registry: pd.DataFrame, since: Optional[pd.Timestamp] = None, exclude_snapshot: Optional[str] = None) -> Dict[str, Any]:
    """How late the feed shows a case, and how many are already closed by then (the selection problem).

    Cases registered when monitoring started are left out (``exclude_snapshot``):
    they were weeks old when first seen, which says nothing about the feed.
    """
    frame = registry if since is None else registry[registry["opened_at_first"] >= since]
    if exclude_snapshot is not None:
        frame = frame[frame["first_seen_snapshot"] != exclude_snapshot]
    if len(frame) == 0:
        return {"cases": 0}
    seen_local = frame["first_seen_at_utc"].dt.tz_localize("UTC").dt.tz_convert("America/New_York").dt.tz_localize(None)
    delay_hours = (seen_local - frame["opened_at_first"]).dt.total_seconds() / 3600.0
    closed_first = ~frame["open_at_first_seen"].astype(bool)
    return {"cases": int(len(frame)), "already_closed_when_first_seen": int(closed_first.sum()), "share_already_closed_when_first_seen": float(closed_first.mean()),
            "median_hours_from_opening_to_first_seen": float(delay_hours.median()), "p90_hours_from_opening_to_first_seen": float(delay_hours.quantile(0.9)),
            "reopened_later": int((frame["times_reopened"] > 0).sum()), "closure_rewritten_later": int((frame["times_closure_changed"] > 0).sum()),
            "currently_missing_from_feed": int(frame["missing_since_snapshot"].notna().sum())}
