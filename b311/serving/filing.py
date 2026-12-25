"""One filing decision for the API and isolated, invented measurement.

Make the decision on the original precision, project the safe fields, and
round only what the page can use. A diagnostic never enters this path.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import threading
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from starlette.concurrency import run_in_threadpool

from b311.ops.publish import strict_json
from b311.serving import display, public
from b311.serving.identity import data_origin
from b311.serving.lookup import source_block
from b311.serving.predictor import SUPPORTED, TIME_STEP_MINUTES, Predictor, UnknownOption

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


class UnstableClock(RuntimeError):
    """The step or freshness boundary changed during both calculations."""


class FilingTemplates:
    """Bounded catalog projections for the five-minute forecasting grid.

    Each key includes a requested catalog service, its five-minute step,
    the verified model and freshness state. No raw query, address, exact
    visit time, lookup, diagnostic or chosen neighborhood is cached. The
    entire set of catalog choices is computed together for an eligible issue.
    """

    def __init__(self, policy, *, limit=1024):
        if type(limit) is not int or limit <= 0:
            raise ValueError("The template budget must be positive")
        self.policy, self.limit = policy, limit
        self._rows = 0
        self._ready = OrderedDict()
        self._lock = threading.Lock()
        # No thread can hold the cache lock while building a table. A miss
        # waits only in worker threads and never delays a ready cache hit.
        self._building = tuple(threading.Lock() for _ in range(16))

    def lookup(self, key):
        with self._lock:
            return self._ready.get(key)

    def _prepare(self, predictor, key, moment):
        with self._building[hash(key) % len(self._building)]:
            known = self.lookup(key)
            if known is not None:
                return known
            name = key[2]
            source_is_expired = key[-1]
            # Declined answers are identical for every place. An eligible
            # service already needs all places to decide if the question
            # would change the headline. Keep the checked results as well.
            varies = (predictor.services[name]["status"] == SUPPORTED and not source_is_expired
                      and new_request_form(self.policy, name) != display.NO_NUMBER)
            options = [None, *predictor.neighborhoods] if varies else [None]
            rows, headlines = {}, set()
            supported = True
            for place in options:
                raw = predictor.predict(name, place, moment, for_display=True)
                body = resident_projection(predictor, raw, moment, self.policy)
                for field in ("request", "source", "data_age_hours", "answered_at_boston_time"):
                    body.pop(field, None)
                supported &= body["estimate"] is not None
                headlines.add(body["answer"]["headline"])
                # Store only the serialized public projection. A caller
                # mutating any nested field cannot alter another response.
                rows[place] = json.dumps(body, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            entry = rows, supported and len(headlines) > 1, varies
            if len(rows) <= self.limit:
                with self._lock:
                    while self._rows + len(rows) > self.limit:
                        _, old = self._ready.popitem(last=False)
                        self._rows -= len(old[0])
                    self._ready[key] = entry
                    self._rows += len(rows)
            return entry

    @staticmethod
    def _context(model, canonical, moment):
        source = source_block(model.data_cutoff, moment, example=data_origin(model) == "example")
        # The service clock is a naive Boston wall time. Integer division
        # locates the same five-minute cell without rebuilding a timestamp.
        tick = (moment.value // (TIME_STEP_MINUTES * 60_000_000_000) if moment.tzinfo is None
                else moment.floor(f"{TIME_STEP_MINUTES}min"))
        key = (model.manifest_sha256, tick, canonical, source["is_future"], source["is_stale"], source["is_expired"])
        return key, source

    async def answer(self, predictor, name, place, moment, *, clock=None):
        if name not in predictor.services:
            raise UnknownOption("service", name)
        if place is not None and place not in predictor.neighborhoods:
            raise UnknownOption("neighborhood", place)
        model = predictor.bundle
        moment = pd.Timestamp(moment)
        canonical = predictor.services[name]["name"]
        key, source = self._context(model, canonical, moment)
        for _ in range(2):
            entry = self.lookup(key)
            if entry is not None:
                break
            entry = await run_in_threadpool(self._prepare, predictor, key, moment)
            # A sleeping service can cross a five-minute or expiry boundary.
            # Recheck after every yield, including the final permitted retry.
            moment = pd.Timestamp(clock()) if clock is not None else moment
            latest, source = self._context(model, canonical, moment)
            if latest == key:
                break
            key = latest
        else:
            raise UnstableClock("An answer for the current step is not ready")
        rows, offered, varies = entry
        template = json.loads(rows[place if varies else None])
        stamp = moment.strftime("%Y-%m-%dT%H:%M:%S")
        return {**template, "request": {"service": canonical, "neighborhood": place, "asked_at_boston_time": stamp},
                "source": source, "data_age_hours": source["age_hours"], "answered_at_boston_time": stamp,
                "refine": {"neighborhood": {"offered": offered, "chosen": place}}}
