"""One filing decision for the API and isolated, invented measurement.

Make the decision on the original precision, project the safe fields, and
round only what the page can use. A diagnostic never enters this path.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

from b311.ops.publish import strict_json
from b311.serving import display, public
from b311.serving.identity import data_origin
from b311.serving.lookup import source_block
from b311.serving.predictor import Predictor

DISPLAY_CHECKS_FILE = Path(__file__).resolve().parent / "display_checks.json"
# The approved service membership, independent of order or explanatory metadata.
# Change only alongside an explicit review of the evidence for the new list.
DISPLAY_MEMBERSHIP_SHA256 = "16418a3b048e04dc03decc4fd969f2ff0ba1ccd1f758e2c7037674f3879e2b52"


def load_display_checks(path: Path = DISPLAY_CHECKS_FILE) -> Dict[str, Any]:
    try:
        policy = strict_json(path.read_bytes())
    except (OSError, ValueError, RecursionError):
        raise RuntimeError("The reviewed filing display policy cannot be read") from None
    if not isinstance(policy, dict):
        raise RuntimeError("The reviewed filing display policy is invalid")
    durations, shares = policy.get("typical_duration"), policy.get("share_sentence")
    if (not isinstance(durations, list) or not isinstance(shares, list)
            or any(not isinstance(s, str) or not s or s.strip() != s for s in durations + shares)
            or (len(durations), len(shares)) != (5, 17)
            or len(set(durations + shares)) != 22 or "Illegal Graffiti" in durations + shares):
        raise RuntimeError("The reviewed filing display policy is invalid")
    membership = json.dumps([sorted(durations), sorted(shares)], separators=(",", ":")).encode("utf-8")
    if hashlib.sha256(membership).hexdigest() != DISPLAY_MEMBERSHIP_SHA256:
        raise RuntimeError("The reviewed filing display policy changed")
    return policy


def new_request_form(checks: Optional[Dict[str, Any]], service: str) -> str:
    """Which kind of answer a new request of this issue type may get. An issue type that is not named gets no number."""
    checks = checks or {}
    if service in (checks.get("typical_duration") or []):
        return display.DURATION
    return display.SHARE if service in (checks.get("share_sentence") or []) else display.NO_NUMBER


def project(predictor: Predictor, raw: dict, moment) -> dict:
    """Interpret freshness at the actual question time, even across a five-minute boundary."""
    origin = data_origin(predictor.bundle)
    source = source_block(predictor.bundle.data_cutoff, moment, example=origin == "example")
    raw = dict(raw, data_age_hours=source["age_hours"], data_is_stale=source["is_stale"])
    if source["is_expired"]:
        raw.update(status="unavailable", estimate=None)
    result = public.prediction(raw)
    if result.get("held_back_after_accuracy_check"):
        result["notes"].append("This service did not pass its accuracy check. No forecast is available.")
    result.update(source=source, data_origin=origin)
    return result


def headline(predictor: Predictor, result: dict, policy: dict) -> dict:
    name = result["request"]["service"]
    held = bool(predictor.services[name].get("held_back_by_policy"))
    example = result.get("data_origin") == "example"
    stale = ("These example records are older than usual." if example else "The City's records behind this are older than usual.")
    return display.new_request_answer(
        result["estimate"], result["status"], held_back=held, show=new_request_form(policy, name),
        data_note=stale if result["data_is_stale"] and result["estimate"] is not None else None, example=example,
    )


def resident_projection(predictor: Predictor, raw: dict, moment, policy: dict) -> dict:
    result = project(predictor, raw, moment)
    result["answer"] = headline(predictor, result, policy)
    # Withhold a number everywhere when the wording was not supported.
    # Rounding here, after the decision, cannot move a resident across a cutoff.
    if result["estimate"] is not None:
        estimate = result["estimate"]
        for block in result["answer"]["details"]:
            if block["type"] == "chances":
                for row in block["rows"]:
                    row["share"] = round(row["share"], 3)
        if result["answer"]["kind"] == "no_estimate":
            result.update(status="unsupported", estimate=None, notes=[])
        else:
            for point in estimate["closed_within"]:
                point["probability"] = round(point["probability"], 3)
            if result["answer"]["shown"] is None:
                estimate.update(typical_days=None, range_days={"low": None, "high": None})
            else:
                estimate["typical_days"] = round(estimate["typical_days"], 5)
                for key, value in estimate["range_days"].items():
                    estimate["range_days"][key] = None if value is None else round(value, 5)
    return result
