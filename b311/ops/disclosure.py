"""Allowlisted, idempotent monitoring exports. No input is trusted as already safe.

The registry, case forecasts, model internals and raw monitoring summaries are
private. Release only validated operational identifiers and times and fixed
aggregate bands. Never release exact resident counts, free text or overlapping
service, week and kind totals. The same projection applies to older snapshots.
"""
from __future__ import annotations

import math
import re
from datetime import datetime
from numbers import Integral, Real
from typing import Any, Mapping


def _mapping(obj: Any) -> Mapping:
    return obj if isinstance(obj, Mapping) else {}


def _choice(value, options):
    return value if isinstance(value, str) and value in options else None


def _date(value):
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d(?:\.\d{1,9})?(?:Z|\+00:00)?", value):
        return None
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return None
    return value


def _compact(value, *, run=False):
    pattern = r"[0-9]{8}T[0-9]{6}Z" + (r"-[a-f0-9]{6}" if run else "")
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        return None
    try:
        datetime.strptime(value[:16], "%Y%m%dT%H%M%SZ")
    except ValueError:
        return None
    return value


def safe_alert(alert: Any) -> dict:
    """Only a known rule can appear, with its locally defined severity and advice."""
    from b311.ops.quality import RULES

    raw = _mapping(alert)
    code = _choice(raw.get("id"), {*RULES, "test_alert"})
    if code is None:
        return {}
    rule = RULES.get(code, {"severity": "warning", "threshold": 1, "action": "This tests alert delivery only."})
    result = {"id": code, "severity": rule["severity"], "threshold": rule["threshold"], "action": rule["action"]}
    for field in ("first_raised_at_utc", "last_seen_at_utc", "cleared_at_utc"):
        if stamp := _date(raw.get(field)):
            result[field] = stamp
    if run := _compact(raw.get("run_id"), run=True):
        result["run_id"] = run
    return result


# Only these strings, validated individually, can survive a second projection.
# Neither a version flag nor a claim of prior redaction bypasses the checks.
ENOUGH = "at least 1,000"
WITHHELD = "insufficient or withheld"
QUALIFIED = "qualified"
BRIER = tuple(f"{n / 100:.2f} to {(n + 1) / 100:.2f}" for n in range(100))
GAPS = ("within 5 points", "5 to 8 points low", "5 to 8 points high", "over 8 points low", "over 8 points high")
ECE = ("up to 3 points", "3 to 6 points", "over 6 points")
DELAY = ("under 12 hours", "12 to 24 hours", "24 to 48 hours", "48 hours or more")
COVERAGE = ("below 80 percent", "80 percent or higher")
STABILITY = ("at or below 0.25", "over 0.25")
MIX = ("under 5 points", "5 to 15 points", "15 points or more")
LATENCY = ("at or below 250 ms", "over 250 ms")
ERROR_RATE = ("at or below 2 percent", "over 2 percent")
TRIGGERS = {"manual", "schedule", "simulation", "workflow_dispatch", "repository_dispatch", "recovery"}
RECIPES = {"blend_slot_curve_joint_gbm", "service_curve_daily", "overall_curve", "curve_daily_time_slot",
           "curve_daily_slot_translated", "gbm_joint_flag"}


def _number(x, low=0, high=1) -> bool:
    return isinstance(x, Real) and not isinstance(x, bool) and low <= x <= high and math.isfinite(x)


def _count(x, least=0) -> bool:
    return isinstance(x, Integral) and not isinstance(x, bool) and least <= x < 10**10


def _safe_count(x) -> bool:
    return _count(x) and (x == 0 or x >= 11)


def _volume(n):
    if _count(n, 1000) or _choice(n, {ENOUGH}):
        return ENOUGH
    return 0 if _count(n) and n == 0 else None


def _score(v):
    return BRIER[min(99, math.floor(100 * v))]


def _gap(v):
    if abs(v) <= 0.05:
        return GAPS[0]
    offset = 0 if abs(v) <= 0.08 else 2
    return GAPS[offset + (1 if v < 0 else 2)]


def _bundle_id(value):
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9._-]{0,63})\+([0-9]{8}T[0-9]{4})\+[0-9a-f]{8}", value)
    if not match or re.search(r"BCS-\d|gh[pousr]_|github_pat_|sk-|secret|password|token|[0-9]{12}", match[1], re.I):
        return None
    try:
        datetime.strptime(match[2], "%Y%m%dT%H%M")
    except ValueError:
        return None
    return value


def _bundle(raw):
    raw = _mapping(raw)
    identifier = _bundle_id(raw.get("bundle_id"))
    if not identifier:
        return None
    out = {"bundle_id": identifier, "model_version": identifier.split("+")[0]}
    trained = _date(raw.get("trained_as_of"))
    age = raw.get("model_age_days")
    out.update(trained_as_of=trained, model_age_days=float(age) if trained and _number(age, 0, 100_000) else None)
    if recipe := _choice(raw.get("recipe"), RECIPES):
        out["recipe"] = recipe
    for key in ("activated_at_utc", "data_cutoff"):
        if stamp := _date(raw.get(key)):
            out[key] = stamp
    return out


def _source(raw):
    raw = _mapping(raw)
    out = {"snapshot_id": _compact(raw.get("snapshot_id")),
           "retrieved_at_utc": _date(raw.get("retrieved_at_utc")),
           "newest_event_boston_time": _date(raw.get("newest_event_boston_time"))}
    age = raw.get("age_hours")
    out["age_hours"] = round(float(age), 1) if _number(age, 0, 1_000_000) else None
    return out


def _probe(raw):
    raw = _mapping(raw)
    if type(raw.get("reachable")) is not bool:
        return None
    out = {"reachable": raw["reachable"]}
    for key in ("degraded", "active_publication"):
        if type(raw.get(key)) is bool:
            out[key] = raw[key]
    if out.get("degraded") or not out["reachable"]:
        out["active_publication"] = False
    if identifier := _bundle_id(raw.get("bundle_id")):
        out["bundle_id"] = identifier
    for key, limit in (("data_age_hours", 1_000_000), ("seconds_until_ready", 3600), ("uptime_seconds", 10**9)):
        if _number(raw.get(key), 0, limit):
            out[key] = round(float(raw[key]), 1)
    # The 95th percentile needs at least 11 visits in its upper tail.
    if _count(raw.get("prediction_requests"), 220) and _number(raw.get("p95_ms"), 0, 10**7):
        out["latency_band"] = LATENCY[int(raw["p95_ms"] > 250)]
    elif "prediction_requests" not in raw and (band := _choice(raw.get("latency_band"), LATENCY)):
        out["latency_band"] = band
    total, rate = raw.get("api_requests"), raw.get("error_share")
    if _count(total, 200) and _number(rate):
        errors = round(rate * total)
        if abs(rate * total - errors) <= 1e-6 and _safe_count(errors) and _safe_count(total - errors):
            out["error_band"] = ERROR_RATE[int(rate > 0.02)]
    elif "api_requests" not in raw and (band := _choice(raw.get("error_band"), ERROR_RATE)):
        out["error_band"] = band
    return out


def _alerts(rows):
    return [clean for row in rows if (clean := safe_alert(row))] if isinstance(rows, list) else []


def _ids(values):
    if not isinstance(values, list):
        return []
    return [clean["id"] for value in values if (clean := safe_alert({"id": value}))]


def _projected_quality(raw):
    """Revalidate a serialized set of bands. No number can enter through this path."""
    primary = _mapping(raw.get("primary"))
    if (set(raw) - {"state", "requests", "answered", "window", "primary", "conditional_check", "by_horizon"}
            or set(primary) != {"primary_brier", "cases"}):
        return None
    if not all(_choice(v, {ENOUGH}) for v in (raw.get("requests"), raw.get("answered"), primary.get("cases"))):
        return None
    level = _choice(primary.get("primary_brier"), BRIER)
    rows = raw.get("by_horizon")
    if not level or not isinstance(rows, list) or len(rows) != 3:
        return None
    safe = []
    for h, item in zip((1, 3, 7), rows):
        row = _mapping(item)
        if set(row) != {"horizon_days", "gap_band", "ece_band", "brier"}:
            return None
        gap, ece, score = _choice(row.get("gap_band"), GAPS), _choice(row.get("ece_band"), ECE), _choice(row.get("brier"), BRIER)
        if not _count(row.get("horizon_days")) or row["horizon_days"] != h or not (gap and ece and score):
            return None
        safe.append({"horizon_days": h, "gap_band": gap, "ece_band": ece, "brier": score})
    return level, safe


def _qualified_quality(raw):
    """Require one broad live cohort with jointly safe counts at 1, 3 and 7 days.

    Older summaries lack label provenance. Their numbers cannot be qualified
    retroactively. A single incomplete or unsafe horizon suppresses the panel.
    """
    n, total = raw.get("answered"), raw.get("requests")
    primary = _mapping(raw.get("primary"))
    proof = _mapping(raw.get("label_availability"))
    rows = raw.get("by_horizon")
    if not (_count(n, 1000) and _count(total, n) and _safe_count(total - n)
            and _count(primary.get("cases")) and primary["cases"] == n
            and _count(primary.get("pending")) and not primary["pending"] and _number(primary.get("primary_brier"))
            and set(proof) == {"observed"} and _count(proof["observed"]) and proof["observed"] == n
            and isinstance(rows, list)):
        return None
    safe, closed, scores = [], [0], []
    for h in (1, 3, 7):
        matches = [row for row in rows if isinstance(row, Mapping) and _count(row.get("horizon_days")) and row["horizon_days"] == h]
        if len(matches) != 1:
            return None
        row = matches[0]
        if not all(_count(row.get(k)) and row[k] == expected for k, expected in (
                ("forecasts", n), ("scored", n), ("pending", 0), ("not_offered_at_this_horizon", 0))):
            return None
        rate, forecast, gap, brier, ece = (row.get(k) for k in ("observed_share", "mean_forecast", "gap", "brier", "ece"))
        if not (all(_number(v) for v in (rate, forecast, brier, ece)) and _number(gap, -1, 1)
                and abs(gap) <= ece + 1e-9 and ece * ece <= brier + 1e-9
                and abs(forecast - rate - gap) <= 1e-9 and abs(rate * n - round(rate * n)) <= 1e-6):
            return None
        closed.append(round(rate * n))
        scores.append(brier)
        safe.append({"horizon_days": h, "gap_band": _gap(gap), "brier": _score(brier),
                     "ece_band": ECE[0 if ece <= 0.03 else 1 if ece <= 0.06 else 2]})
    closed.append(n)
    if not all(_safe_count(b - a) for a, b in zip(closed, closed[1:])):
        return None
    if abs(sum(scores) / len(scores) - primary["primary_brier"]) > 1e-9:
        return None
    return _score(primary["primary_brier"]), safe


def _quality(raw):
    raw = _mapping(raw)
    out = {"state": WITHHELD, "primary": {"primary_brier": None, "cases": None}, "by_horizon": [],
           "conditional_check": {"state": WITHHELD, "by_horizon": []}}
    bands = _qualified_quality(raw) or _projected_quality(raw)
    if bands is None:
        return out
    score, rows = bands
    out.update(state=QUALIFIED, requests=ENOUGH, answered=ENOUGH, primary={"cases": ENOUGH, "primary_brier": score},
               by_horizon=rows)
    window = _mapping(raw.get("window"))
    start, end = _date(window.get("from")), _date(window.get("to"))
    if start and end:
        out["window"] = {"from": start, "to": end}
    return out


def _drift(raw):
    raw = _mapping(raw)
    # Revalidated categorical outputs can safely be projected again. Raw
    # numeric fields below still require the actual sample sizes.
    allowed = {"coverage_band": COVERAGE, "forecast_stability_band": STABILITY, "service_mix_band": MIX,
               "within_service_change_band": MIX}
    out = {}
    if set(raw) <= {"state", *allowed}:
        out = {name: option for name, options in allowed.items() if (option := _choice(raw.get(name), options))}
    n = raw.get("requests_last_7_days")
    statuses = _mapping(raw.get("by_status_last_7_days"))
    offered = statuses.get("supported", 0)
    rate = raw.get("share_answered_last_7_days")
    if (_count(n, 500) and _safe_count(offered) and _safe_count(n - offered)
            and set(statuses) <= {"supported", "limited", "unsupported", "unavailable"}
            and all(_count(v) for v in statuses.values()) and sum(statuses.values()) == n
            and _number(rate) and abs(rate * n - offered) <= 1e-6):
        out["coverage_band"] = COVERAGE[0 if rate < 0.8 else 1]
    compared = _mapping(raw.get("forecasts_compared"))
    prior = raw.get("requests_28_days_before")
    if (_count(raw.get("days_in_reference_period"), 14) and raw["days_in_reference_period"] <= 30
            and _count(n, 500) and _count(prior, 500)
            and _count(compared.get("last_7_days"), 500) and _safe_count(n - compared["last_7_days"])
            and _count(compared.get("before"), 500) and _safe_count(prior - compared["before"])):
        index = raw.get("forecast_stability_index")
        if _number(index, 0, 100):
            out["forecast_stability_band"] = STABILITY[0 if index <= 0.25 else 1]
        for key, label in (("service_mix_total_variation", "service_mix_band"),
                           ("within_service_absolute_change", "within_service_change_band")):
            value = raw.get(key)
            if _number(value):
                out[label] = MIX[0 if value < 0.05 else 1 if value < 0.15 else 2]
    return {"state": QUALIFIED if out else WITHHELD, **out}


def _observation(raw):
    raw = _mapping(raw)
    out = {}
    for key, label in (("median_hours_from_opening_to_first_seen", "median_delay_band"),
                       ("p90_hours_from_opening_to_first_seen", "p90_delay_band")):
        value = raw.get(key)
        if _count(raw.get("cases"), 1000) and _number(value, 0, 10**6):
            out[label] = DELAY[0 if value < 12 else 1 if value < 24 else 2 if value < 48 else 3]
        elif "cases" not in raw and (choice := _choice(raw.get(label), DELAY)):
            out[label] = choice
    return {"state": QUALIFIED if out else WITHHELD, **out}


def safe_monitoring(summary: Any) -> dict:
    """Project an internal or historical daily summary for storage, CLI and dashboards."""
    raw = _mapping(summary)
    active = _mapping(raw.get("alerts"))
    out = {
        "generated_at_utc": _date(raw.get("generated_at_utc")), "trigger": _choice(raw.get("trigger"), TRIGGERS),
        "run_id": _compact(raw.get("run_id"), run=True), "source": _source(raw.get("source")),
        "in_service": _bundle(raw.get("in_service")), "previous_bundle": _bundle(raw.get("previous_bundle")),
        "quality_recent_window": _quality(raw.get("quality_recent_window")),
        "drift": _drift(raw.get("drift")), "observation": _observation(raw.get("observation")),
        "forecasts_stored": {"total": _volume(_mapping(raw.get("forecasts_stored")).get("total"))},
        "service_probe": _probe(raw.get("service_probe")),
        "alerts": {"open": _alerts(active.get("open")), "raised_this_run": _ids(active.get("raised_this_run")),
                   "cleared_this_run": _ids(active.get("cleared_this_run"))},
        "paused": raw.get("paused") if type(raw.get("paused")) is bool else None,
        "jobs": [], "cohorts": [],
    }
    return out


def safe_weekly_report(report: Any) -> dict:
    """One broad panel only. Withhold overlapping week, service and kind breakdowns."""
    raw = _mapping(report)
    return {
        "generated_at_utc": _date(raw.get("generated_at_utc")), "data_end_boston_time": _date(raw.get("data_end_boston_time")),
        "forecasts": _volume(raw.get("forecasts")), "recent_window": _quality(raw.get("recent_window")),
        "observation": _observation(raw.get("observation")), "open_alerts": _alerts(raw.get("open_alerts")),
        "by_kind": {}, "by_opening_week": [], "by_opening_week_and_kind": [], "by_service_recent_window": [],
    }
