"""Public response fields. Never turn an internal bundle into a response by unpacking it.

Counts at neighboring horizons, across days or in two different responses can be
subtracted. Even a large total does not protect a rare closure type. Keep all such
evidence, ratios and raw evaluation reports out of this boundary, including for
bundles built before this policy. The only numeric predictions here are the
released filing forecast, conditional on the usual release checks.
"""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Any

_HORIZONS = (1, 3, 7, 14, 30)
_SUPPORT = ("cases_for_a_forecast", "cases_for_a_count", "month_old_cases", "window_days")
_STATUSES = ("supported", "limited", "unsupported", "unavailable")
_OFFICIAL = "https://www.boston.gov/departments/boston-311"
_ID = re.compile(r"[a-zA-Z0-9_.+~-]{1,160}")
_STAMP = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,9})?)?(?:Z|[+-]\d{2}:\d{2})?)?")


def _timestamp(value: Any) -> str | None:
    return value if isinstance(value, str) and _STAMP.fullmatch(value) else None


def _id(value: Any) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError("Invalid public model identifier")
    return value


def _label(value: Any) -> str:
    # Only catalog values already checked by the predictor may be passed here.
    if not isinstance(value, str) or not value.strip() or len(value) > 120 or not value.isprintable():
        raise ValueError("Invalid public catalog label")
    return value


def _number(value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Invalid public numeric field")
    return float(value)


def _days(values: list[int | float]) -> list[int]:
    if any(type(day) not in (int, float) or day not in _HORIZONS for day in values):
        raise ValueError("Invalid public horizon")
    return [int(day) for day in values]


def _support(rule: dict) -> dict:
    return {key: rule[key] for key in _SUPPORT if type(rule.get(key)) is int and rule[key] >= 0}


def _validation(day: int) -> str:
    return f"The {day}-day figure is validated on development data only. Its independent check is pending."


def _policy(policy: dict | None) -> dict | None:
    if not policy:
        return None
    public = {}
    if type(policy.get("forecasts_released")) is bool:
        public["forecasts_released"] = policy["forecasts_released"]
    if policy.get("released_recipe"):
        public["released_recipe"] = _id(policy["released_recipe"])
    if "longest_horizon_days" in policy:
        public["longest_horizon_days"] = _days([policy["longest_horizon_days"]])[0]
    # Operator-entered reasons are private. A floor is a list, a bundle maps
    # service names to reasons. Preserve those shapes without the reasons.
    held = policy.get("limited_services", [])
    public["limited_services"] = ({_label(k): None for k in held} if isinstance(held, dict) else [_label(k) for k in held])
    if "labelled_horizons" in policy:
        public["labelled_horizons"] = _days(policy["labelled_horizons"])
    if "horizon_notes" in policy:
        public["horizon_notes"] = {str(h): _validation(h) for h in _HORIZONS if policy["horizon_notes"].get(str(h))}
    return public


def options(data: dict) -> dict:
    """Only catalog entries and the rule, never the evidence for each entry."""
    services = []
    for entry in data["services"]:
        status = entry["status"]
        if status not in _STATUSES:
            raise ValueError("Invalid service status")
        services.append({"name": _label(entry["name"]), "status": status,
                         "horizons": _days(entry.get("horizons", [])) if status == "supported" else []})
    return {"services": services, "neighborhoods": [_label(n) for n in data["neighborhoods"]],
            "horizons_days": _days(data["horizons_days"]), "support_rule": _support(data["support_rule"]),
            "release_policy": _policy(data.get("release_policy"))}


def _estimate(data: dict) -> dict:
    points = []
    for point in data["closed_within"]:
        day = _days([point["days"]])[0]
        chance = _number(point["probability"])
        if chance > 1 or (points and (day <= points[-1]["days"] or chance < points[-1]["probability"])):
            raise ValueError("Invalid public probability curve")
        row = {"days": day, "probability": chance}
        if point.get("validation"):
            row["validation"] = _validation(day)
        points.append(row)
    longest = _days([data["longest_horizon_days"]])[0]
    if not points or points[-1]["days"] != longest:
        raise ValueError("Incomplete public probability curve")

    def duration(value):
        return None if value is None else _number(value)

    span = data.get("range_days") or {}
    return {"closed_within": points, "typical_days": duration(data.get("typical_days")),
            "range_days": {"low": duration(span.get("low")), "high": duration(span.get("high"))},
            "longest_horizon_days": longest}


def prediction(data: dict) -> dict:
    """Project Predictor.predict before constructing any resident-facing strings."""
    req, status = data["request"], data["status"]
    if status not in _STATUSES:
        raise ValueError("Invalid forecast status")
    estimate = _estimate(data["estimate"]) if status == "supported" and data.get("estimate") else None
    result = {
        "request": {"service": _label(req["service"]), "neighborhood": _label(req["neighborhood"]) if req.get("neighborhood") else None,
                    "asked_at_boston_time": _timestamp(req["asked_at_boston_time"])},
        "model_version": _id(data["model_version"]), "bundle_id": _id(data["bundle_id"]),
        "data_cutoff_boston_time": _timestamp(data["data_cutoff_boston_time"]),
        "data_age_hours": _number(data["data_age_hours"]), "data_is_stale": data.get("data_is_stale") is True,
        "status": status, "estimate": estimate, "official_311_url": _OFFICIAL,
        # Preserve nullable fields for older clients. None contain group statistics.
        "what_happened_so_far": None, "closure_kinds": None, "evidence": None,
        "notes": [p["validation"] for p in (estimate or {}).get("closed_within", []) if "validation" in p],
    }
    if status == "limited":
        result["held_back_after_accuracy_check"] = data.get("held_back_after_accuracy_check") is True
    if "answered_at_boston_time" in data:
        result["answered_at_boston_time"] = _timestamp(data["answered_at_boston_time"])
    return result


def model(data: dict) -> dict:
    """Project the model route. Evaluation prose and tables need their own reviewed publication."""
    internal = data.get("provenance") or {}
    trained = _timestamp(internal.get("trained_as_of"))
    provenance = {"trained_as_of": trained} if trained else {}
    # Staging checks the source snapshot, even if the active bundle itself is older.
    snapshot = internal.get("snapshot_id")
    if isinstance(snapshot, str) and re.fullmatch(r"[0-9]{8}T[0-9]{6}Z", snapshot):
        try:
            datetime.strptime(snapshot, "%Y%m%dT%H%M%SZ")
        except ValueError:
            pass
        else:
            provenance["snapshot_id"] = snapshot
    return {"model_version": _id(data["model_version"]), "recipe": _id(data["recipe"]), "bundle_id": _id(data["bundle_id"]),
            "description": data["description"] if isinstance(data.get("description"), str) else "",
            "created_at_utc": _timestamp(data.get("created_at_utc")), "data_cutoff_boston_time": _timestamp(data.get("data_cutoff_boston_time")),
            "provenance": provenance, "evaluation": {},
            "horizons_days": _days(data["horizons_days"]), "support_rule": _support(data.get("support_rule") or {}),
            "release_policy": _policy(data.get("release_policy")), "enforced_floor": _policy(data.get("enforced_floor")),
            "official_311_url": _OFFICIAL}
