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

from b311.ops import scoring
from b311.ops.disclosure import ERROR_RATE, LATENCY, safe_alert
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
    "calibration_off": {"severity": CRITICAL, "threshold": 0.08, "unit": "absolute seven-day calibration gap for the latest mature week of openings", "min_count": 1000,
                        "action": "Review the latest mature week. Returning to the previous bundle needs approval."},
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


def population_stability(reference: np.ndarray, current: np.ndarray, bands: int = 10) -> Optional[float]:
    """PSI for probability histograms. No estimate when either side is missing."""
    values = [np.asarray(x, dtype=float) for x in (reference, current)]
    if any(not len(p) for p in values):
        return None
    if bands <= 0 or any(p.ndim != 1 or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() for p in values):
        raise ValueError("Invalid forecast distribution")
    edges = np.linspace(0.0, 1.0, bands + 1)
    a, b = [np.clip(np.histogram(p, edges)[0] / len(p), 1e-4, None) for p in values]
    return float(np.sum((b - a) * np.log(b / a)))


def data_checks(cases: pd.DataFrame, data_end: pd.Timestamp, known_services: Optional[List[str]] = None) -> Dict[str, Any]:
    """Private data diagnostics. Never count an opening after the observation bound."""
    end = scoring.event_clock(data_end)
    opened = scoring._boston_utc(cases["opened_at"]) if len(cases) else pd.Series(dtype="datetime64[ns, UTC]")
    visible = opened.le(end)
    recent = cases[visible & opened.ge(end - pd.Timedelta(days=7))] if len(cases) else cases
    out: Dict[str, Any] = {
        "cases_total": int(visible.sum()), "cases_last_7_days": len(recent),
        "newest_opening": str(cases.loc[visible, "opened_at"].max()) if visible.any() else None,
        "newest_event": str(data_end),
        "missing_service_share": None, "missing_neighborhood_share": None,
    }
    if not len(recent):
        return out
    service = recent["service_raw"].astype("object")
    out.update(missing_service_share=float(service.isna().mean()),
               missing_neighborhood_share=float(recent["neighborhood"].isna().mean()))
    if known_services is not None:
        counts = service[service.notna() & ~service.isin(known_services)].value_counts()
        out["new_services"] = {str(k): int(v) for k, v in counts.items()}
    return out


def _service_mix(before: pd.DataFrame, last: pd.DataFrame) -> Dict[str, Any]:
    """Distinguish a different mix of filings from forecast movement within shared services."""
    if (not {"service", "status", "closed_within_7d"} <= set(before)
            or min(len(before), len(last)) < RULES["forecast_drift"]["min_count"]):
        return {}
    shares = [part["service"].astype("object").fillna("unknown").value_counts(normalize=True) for part in (before, last)]
    a, b = shares[0].align(shares[1], fill_value=0)
    out = {"service_mix_total_variation": float((a - b).abs().sum() / 2)}
    # A shared-service comparison excludes rare or newly appearing services
    # from both periods. The shared mass says how much of the comparison remains.
    def by_service(frame):
        eligible = frame[(frame["status"] == scoring.SUPPORTED) & frame["closed_within_7d"].notna()]
        return eligible.groupby("service", observed=True)["closed_within_7d"].agg(["size", "mean"])

    older, newer = by_service(before), by_service(last)
    merged = older.join(newer, how="inner", lsuffix="_prior", rsuffix="_now")
    common = merged[(merged.size_prior >= 11) & (merged.size_now >= 11)]
    if not common.empty and min(older["size"].sum(), newer["size"].sum()) >= RULES["forecast_drift"]["min_count"]:
        weights = np.minimum(common.size_prior / older["size"].sum(), common.size_now / newer["size"].sum())
        change = common.mean_now - common.mean_prior
        out.update(shared_forecast_mass=float(weights.sum()),
                   within_service_forecast_change=float(np.average(change, weights=weights)),
                   within_service_absolute_change=float(np.average(change.abs(), weights=weights)))
    return out


def drift_checks(forecasts: pd.DataFrame, data_end: pd.Timestamp) -> Dict[str, Any]:
    """Recent seven elapsed days against the preceding 28, with no replays or future cases."""
    end = scoring.event_clock(data_end)
    if len(forecasts):
        opened = scoring._boston_utc(forecasts["opened_at"])
        start = end - pd.Timedelta(days=7)
        visible = scoring.monitoring_rows(forecasts[opened.ge(end - pd.Timedelta(days=35)) & opened.le(end)])
        latest = scoring._boston_utc(visible["opened_at"]).ge(start)
        last, before = visible[latest], visible[~latest]
    else:
        last = before = forecasts
    out: Dict[str, Any] = {"requests_last_7_days": len(last), "requests_28_days_before": len(before)}
    if len(last):
        out["share_answered_last_7_days"] = float((last["status"] == scoring.SUPPORTED).mean())
        out["by_status_last_7_days"] = {str(k): int(v) for k, v in last["status"].value_counts().items()}

    def offered(frame):
        if not len(frame):
            return np.array([])
        p = scoring._vector(frame[frame["status"] == scoring.SUPPORTED], "closed_within_7d")
        return p[np.isfinite(p)]

    a, b = offered(before), offered(last)
    out["forecasts_compared"] = {"last_7_days": len(b), "before": len(a)}
    out["days_in_reference_period"] = int(pd.to_datetime(before["opened_at"]).dt.normalize().nunique()) if len(before) else 0
    if len(a) and len(b):
        out["forecast_stability_index"] = population_stability(a, b)
        out["mean_7_day_forecast"] = {"last_7_days": float(b.mean()), "before": float(a.mean())}
    if out["days_in_reference_period"] >= 14:
        out.update(_service_mix(before, last))
    return out


_SERVICE_BANDS = {"service_slow": LATENCY, "service_errors": ERROR_RATE}


def assessable_rules(facts: Dict[str, Any]) -> set[str]:
    """A missing, malformed or undersized measurement is not evidence of recovery."""
    result = set()
    for rule_id, fact in facts.items():
        if rule_id not in RULES or not isinstance(fact, dict):
            continue
        if "band" in fact:
            if set(fact) == {"band"} and fact["band"] in _SERVICE_BANDS.get(rule_id, ()):
                result.add(rule_id)
            continue
        value, count = fact.get("value"), fact.get("count", 0)
        if (isinstance(value, (int, float, np.number)) and not isinstance(value, bool) and np.isfinite(value)
                and isinstance(count, (int, np.integer)) and not isinstance(count, bool) and count >= RULES[rule_id]["min_count"]):
            result.add(rule_id)
    return result


def evaluate_rules(facts: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Turn measured facts into alerts. ``facts`` maps a rule id to {"value": ..., "count": ..., "detail": ...}."""
    alerts = []
    measured = assessable_rules(facts)
    for rule_id, fact in facts.items():
        if rule_id not in measured:
            continue
        rule = RULES[rule_id]
        if "band" in fact:
            if fact["band"] == _SERVICE_BANDS[rule_id][1]:
                alerts.append(safe_alert({"id": rule_id}))
            continue
        value, count = fact["value"], fact.get("count", 0)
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


def update_alerts(store: OpsStore, alerts: List[Dict[str, Any]], run_id: str, *,
                  assessed: Optional[set[str]] = None) -> Dict[str, Any]:
    """Persist only canonical alerts. Unmeasurable rate alarms stay open until checked."""
    now = iso(store.clock())
    previous_rows = [safe_alert(a) for a in store.read_json("alerts/open.json", [])]
    open_before = {a["id"]: a for a in previous_rows if a}
    open_now, raised, cleared = [], [], []
    for incoming in alerts:
        alert = safe_alert(incoming)
        if not alert:
            continue
        previous = open_before.get(alert["id"])
        record = safe_alert({**alert, "first_raised_at_utc": (previous or {}).get("first_raised_at_utc", now),
                             "last_seen_at_utc": now, "run_id": run_id})
        open_now.append(record)
        if previous is None:
            raised.append(record)
    for alert_id, previous in open_before.items():
        if alert_id in {a["id"] for a in open_now}:
            continue
        if (assessed is not None and alert_id not in assessed and RULES.get(alert_id, {}).get("min_count", 0) > 0
                and alert_id != "new_categories"):
            open_now.append(previous)
            continue
        ended = safe_alert({**previous, "cleared_at_utc": now})
        cleared.append(ended)
        store.append_line("alerts/history.jsonl", ended)
    store.write_json("alerts/open.json", open_now)
    return {"open": open_now, "raised": raised, "cleared": cleared}


def format_alert(alert: Dict[str, Any], test: bool = False) -> str:
    """No detail, service name, raw error, statistic or case count leaves in an alert."""
    clean = safe_alert(alert)
    if not clean:
        raise ValueError("Unrecognized monitoring alert")
    label = "TEST ALERT, no action needed. " if test else ""
    return f"{label}[{clean['severity']}] {clean['id']}. {clean['action']}"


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
        clean = safe_alert(alert)
        text = format_alert(clean, test)
        record = {"sent_at_utc": iso(store.clock()), "test": test, "text": text, "alert": clean, "webhook": None}
        if webhook_url:
            try:
                request = urllib.request.Request(webhook_url, data=json.dumps({"text": text}).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(request, timeout=15) as response:  # noqa: S310 - the address comes from the operator's own secret store
                    record["webhook"] = f"delivered, status {response.status}"
            except Exception:  # a broken webhook must not break the job or echo connection details
                record["webhook"] = "delivery failed"
        store.append_line("alerts/outbox.jsonl", record)
        delivered.append(record)
    return {"sent": len(delivered), "webhook_configured": bool(webhook_url), "records": delivered}
