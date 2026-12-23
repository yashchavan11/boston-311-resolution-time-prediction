"""Checks on the incoming data and on the forecasts, and the alerts they raise.

Every rule has a threshold, a minimum count below which it stays silent,
and a stated action. A rule that fires on ten cases teaches an operator
to ignore alerts, so nothing fires without enough cases behind it.

An alert is a reason to look. No alert replaces a model: that needs a
comparison report and approval (docs/product/evaluation_plan.md).
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from b311.ops.store import OpsStore, iso

CRITICAL, WARNING = "critical", "warning"

RULES: Dict[str, Dict[str, Any]] = {
    "source_stale": {"severity": CRITICAL, "threshold": 48.0, "unit": "hours since the newest event in the City's file", "min_count": 0,
                     "action": "Check the Analyze Boston page for an outage. Forecasts carry a stale-data notice after 48 hours and stop after 96."},
    "job_failed": {"severity": CRITICAL, "threshold": 1, "unit": "failed runs of a scheduled job in a row", "min_count": 0,
                   "action": "Read the run record under runs/ in the store. The service keeps running on the last good bundle."},
    "refresh_rejected": {"severity": CRITICAL, "threshold": 1, "unit": "snapshots that failed validation", "min_count": 0,
                         "action": "The download was incomplete or the City changed the file layout or clock. Nothing was replaced. Compare the header and the clock checks."},
    "release_check_failed": {"severity": CRITICAL, "threshold": 1, "unit": "bundles that failed their release check", "min_count": 0,
                             "action": "The new bundle was not put in service. The previous one is still serving."},
    "calibration_off": {"severity": CRITICAL, "threshold": 0.08, "unit": "largest distance between average forecast and share closed, at 1, 3 or 7 days", "min_count": 1000,
                        "action": "Review the weekly quality report by service. Consider returning to the previous bundle (needs approval)."},
    "calibration_drifting": {"severity": WARNING, "threshold": 0.05, "unit": "largest distance between average forecast and share closed, at 1, 3 or 7 days", "min_count": 1000,
                             "action": "Look for a service whose closing speed changed. No automatic action."},
    "service_off": {"severity": WARNING, "threshold": 0.10, "unit": "distance between a service's average 7-day forecast and the share closed", "min_count": 200,
                    "action": "Consider marking the service as limited until it settles."},
    "forecast_drift": {"severity": WARNING, "threshold": 0.25, "unit": "population stability index of 7-day forecasts, last 7 days against the 28 before", "min_count": 500,
                       "action": "The mix of requests or the state of the system has shifted. Check new services and seasonal change."},
    "coverage_drop": {"severity": WARNING, "threshold": 0.80, "unit": "share of the last 7 days' requests that got a forecast (alert when below)", "min_count": 500,
                      "action": "A service probably moved or a new one appeared. See the list of new categories."},
    "new_categories": {"severity": WARNING, "threshold": 20, "unit": "cases in the last 7 days under a service name never seen before", "min_count": 20,
                       "action": "Confirm the name is a new service, not a renaming, and add it to the mapping if it has a legacy counterpart."},
    "missing_fields": {"severity": WARNING, "threshold": 0.05, "unit": "share of the last 7 days' cases without a service or a neighborhood", "min_count": 500,
                       "action": "Check whether the City changed a column."},
    "outcomes_rewritten": {"severity": WARNING, "threshold": 0.02, "unit": "share of cases closed in the last 28 days whose closure was later changed or reopened", "min_count": 500,
                           "action": "Scores use the first closure seen. A rising share means recorded closures are getting less final."},
    "service_unreachable": {"severity": CRITICAL, "threshold": 1, "unit": "failed health checks of the public site", "min_count": 0,
                            "action": "Open the host's dashboard and restart the service. If a new bundle was just published, roll back."},
    "service_behind": {"severity": CRITICAL, "threshold": 36.0, "unit": "hours of age of the data the public site is answering from", "min_count": 0,
                       "action": "The site did not load the last published bundle. Open its operator page for the reason (a signing key that differs, or a failed check). "
                                 "Residents see a stale-data notice after 48 hours."},
    "service_slow": {"severity": WARNING, "threshold": 250.0, "unit": "95th percentile of prediction time in milliseconds", "min_count": 200,
                     "action": "Check the host's CPU limits and the bundle size."},
    "service_errors": {"severity": WARNING, "threshold": 0.02, "unit": "share of API requests answered with a server error", "min_count": 200,
                       "action": "Read the service log for the failing route."},
}


def population_stability(reference: np.ndarray, current: np.ndarray, bands: int = 10) -> float:
    """How different two sets of forecasts are: 0 when identical, above 0.25 usually called a real shift."""
    edges = np.linspace(0.0, 1.0, bands + 1)
    a = np.histogram(reference, edges)[0] / max(len(reference), 1)
    b = np.histogram(current, edges)[0] / max(len(current), 1)
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)
    return float(np.sum((b - a) * np.log(b / a)))


def data_checks(cases: pd.DataFrame, data_end: pd.Timestamp, known_services: Optional[List[str]] = None) -> Dict[str, Any]:
    """Facts about the newest snapshot that do not need any outcome."""
    recent = cases[cases["opened_at"] >= data_end - pd.Timedelta(days=7)]
    service = recent["service_raw"].astype("object")
    out: Dict[str, Any] = {
        "cases_total": int(len(cases)), "cases_last_7_days": int(len(recent)),
        "newest_opening": str(cases["opened_at"].max()), "newest_event": str(data_end),
        "missing_service_share": float(service.isna().mean()) if len(recent) else None,
        "missing_neighborhood_share": float(recent["neighborhood"].isna().mean()) if len(recent) else None,
    }
    if known_services is not None and len(recent):
        counts = service.dropna()[~service.dropna().isin(set(known_services))].value_counts()
        out["new_services"] = {str(k): int(v) for k, v in counts.items()}
    return out


def drift_checks(forecasts: pd.DataFrame, data_end: pd.Timestamp) -> Dict[str, Any]:
    opened = pd.to_datetime(forecasts["opened_at"]) if len(forecasts) else pd.Series(dtype="datetime64[ns]")
    last = forecasts[opened >= data_end - pd.Timedelta(days=7)] if len(forecasts) else forecasts
    before = forecasts[(opened < data_end - pd.Timedelta(days=7)) & (opened >= data_end - pd.Timedelta(days=35))] if len(forecasts) else forecasts
    out: Dict[str, Any] = {"requests_last_7_days": int(len(last)), "requests_28_days_before": int(len(before))}
    if len(last):
        out["share_answered_last_7_days"] = float((last["status"] == "supported").mean())
        out["by_status_last_7_days"] = {str(k): int(v) for k, v in last["status"].value_counts().items()}
    a = before["closed_within_7d"].dropna().to_numpy() if len(before) else np.array([])
    b = last["closed_within_7d"].dropna().to_numpy() if len(last) else np.array([])
    out["forecasts_compared"] = {"last_7_days": int(len(b)), "before": int(len(a))}
    # A reference period of a day or two is a different mix of weekdays, not a different world.
    out["days_in_reference_period"] = int(pd.to_datetime(before["opened_at"]).dt.normalize().nunique()) if len(before) else 0
    if len(a) and len(b):
        out["forecast_stability_index"] = population_stability(a, b)
        out["mean_7_day_forecast"] = {"last_7_days": float(b.mean()), "before": float(a.mean())}
    return out


def evaluate_rules(facts: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Turn measured facts into alerts. ``facts`` maps a rule id to {"value": ..., "count": ..., "detail": ...}."""
    alerts = []
    for rule_id, fact in facts.items():
        rule = RULES[rule_id]
        value, count = fact.get("value"), fact.get("count", 0)
        if value is None or count < rule["min_count"]:
            continue
        breached = value < rule["threshold"] if rule_id == "coverage_drop" else value >= rule["threshold"]
        if rule_id in ("calibration_off", "calibration_drifting", "service_off", "forecast_drift", "missing_fields", "outcomes_rewritten", "service_slow",
                       "service_errors", "source_stale", "service_behind"):
            breached = value > rule["threshold"]
        if breached:
            alerts.append({"id": rule_id, "severity": rule["severity"], "value": value, "threshold": rule["threshold"], "unit": rule["unit"], "count": count,
                           "detail": fact.get("detail", ""), "action": rule["action"]})
    # The stronger calibration alert makes the weaker one redundant.
    if any(a["id"] == "calibration_off" for a in alerts):
        alerts = [a for a in alerts if a["id"] != "calibration_drifting"]
    return alerts


def update_alerts(store: OpsStore, alerts: List[Dict[str, Any]], run_id: str) -> Dict[str, Any]:
    """Keep the list of open alerts current: new ones are raised once, cleared ones are closed."""
    now = iso(store.clock())
    open_before = {a["id"]: a for a in store.read_json("alerts/open.json", [])}
    open_now, raised, cleared = [], [], []
    for alert in alerts:
        previous = open_before.get(alert["id"])
        record = {**alert, "first_raised_at_utc": previous["first_raised_at_utc"] if previous else now, "last_seen_at_utc": now, "run_id": run_id}
        open_now.append(record)
        if previous is None:
            raised.append(record)
    for alert_id, previous in open_before.items():
        if alert_id not in {a["id"] for a in alerts}:
            cleared.append({**previous, "cleared_at_utc": now})
            store.append_line("alerts/history.jsonl", {**previous, "cleared_at_utc": now})
    store.write_json("alerts/open.json", open_now)
    return {"open": open_now, "raised": raised, "cleared": cleared}


def format_alert(alert: Dict[str, Any], test: bool = False) -> str:
    label = "TEST ALERT, no action needed. " if test else ""
    return (f"{label}[{alert['severity']}] {alert['id']}: {alert['value']} against a limit of {alert['threshold']} ({alert['unit']}; {alert.get('count', 0)} cases). "
            f"{alert.get('detail', '')} What to do: {alert['action']}").strip()


def deliver(store: OpsStore, alerts: List[Dict[str, Any]], test: bool = False, webhook_url: Optional[str] = None) -> Dict[str, Any]:
    """Send newly raised alerts to the operator.

    Two channels. The outbox file in the store is always written, and the
    scheduled job fails when it holds a critical alert, which makes the
    scheduler's own failure notice the first channel. If a webhook
    address is configured (environment variable ``B311_ALERT_WEBHOOK``,
    kept in the host's secret store) each alert is also posted there.
    """
    webhook_url = webhook_url if webhook_url is not None else os.environ.get("B311_ALERT_WEBHOOK") or None
    delivered = []
    for alert in alerts:
        text = format_alert(alert, test)
        record = {"sent_at_utc": iso(store.clock()), "test": test, "text": text, "alert": alert, "webhook": None}
        if webhook_url:
            try:
                request = urllib.request.Request(webhook_url, data=json.dumps({"text": text}).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(request, timeout=15) as response:  # noqa: S310 - the address comes from the operator's own secret store
                    record["webhook"] = f"delivered, status {response.status}"
            except Exception as exc:  # noqa: BLE001 - a broken webhook must not break the job
                record["webhook"] = f"failed: {type(exc).__name__}"
        store.append_line("alerts/outbox.jsonl", record)
        delivered.append(record)
    return {"sent": len(delivered), "webhook_configured": bool(webhook_url), "records": delivered}
