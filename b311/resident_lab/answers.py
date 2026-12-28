"""Small resident-facing output schema. Status outcomes take precedence over every prediction."""

from __future__ import annotations

from datetime import datetime, timedelta
import re

from .sources import BOSTON, HELD_SERVICES, Observation, Refused, UTC, check_date, date_field, local_instant
from .conditional import frequency

HISTORY_END = datetime(2026, 11, 23, tzinfo=BOSTON).astimezone(UTC)
STATUS = frozenset({"open", "closed", "transferred", "reopened", "unknown"})
REASONS = frozenset({
    "first", "history", "support", "age", "long", "closed", "transferred", "reopened",
    "unknown", "quality", "held", "early", "high", "ready", "stale", "time",
})
OUTPUT = frozenset({
    "status", "source", "service", "opened", "checked", "updated", "elapsedMinutes",
    "reason", "tenth", "start", "until", "moment", "method", "usedText",
})


def iso(when):
    return when.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def must(form, names):
    if type(form) is not dict or set(form) != set(names):
        raise Refused("invalid")


def boolean(value):
    if type(value) is not bool:
        raise Refused("invalid")
    return value


def manual(form, roster, clean, now):
    must(form, ("service", "filed", "time", "status", "words"))
    name = form["service"]
    if type(name) is not str or name not in roster:
        raise Refused("invalid")
    state = form["status"]
    if type(state) is not str or state not in STATUS:
        raise Refused("invalid")
    if type(form["words"]) is not str or len(form["words"]) > 1200:
        raise Refused("invalid")
    day = date_field(form["filed"], now)
    opened = local_instant(day, form["time"], now)
    elapsed = (now - opened).total_seconds()
    text = clean(form["words"]) if (state == "open" and name not in HELD_SERVICES and 300 <= elapsed < 3600) else ""
    return Observation(name, opened, now, state, text)


def validate(out, roster):
    """Never echo a user identifier, address, notes, upstream text, URL or model vector."""
    if type(out) is not dict or set(out) != OUTPUT:
        raise Refused()
    if out["status"] not in STATUS or out["reason"] not in REASONS or out["source"] not in ("manual", "city", "example"):
        raise Refused()
    if out["service"] is not None and out["service"] not in roster:
        raise Refused()
    if out["moment"] not in ("intake", "remaining", None) or out["method"] not in ("adaptive", "incumbent", None):
        raise Refused()
    if type(out["usedText"]) is not bool or type(out["elapsedMinutes"]) is not int or out["elapsedMinutes"] < 0:
        raise Refused()
    for field in ("opened", "checked", "updated", "start", "until"):
        value = out[field]
        if value is None and field not in ("checked", "opened"):
            continue
        if type(value) is not str or not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", value):
            raise Refused()
    if out["reason"] == "ready":
        if (out["status"] != "open" or out["service"] is None or out["service"] in HELD_SERVICES or
                type(out["tenth"]) is not int or not 1 <= out["tenth"] <= 9 or
                any(out[key] is None for key in ("method", "moment", "start", "until"))):
            raise Refused()
        if out["usedText"] and (out["method"] != "adaptive" or out["moment"] != "intake"):
            raise Refused()
    elif any(out[key] is not None for key in ("tenth", "start", "until", "moment", "method")) or out["usedText"]:
        raise Refused()
    return out


def answer(obs: Observation, original: bool, model, *, now=None, allow_words=False):
    """Apply one of two disjoint forecast clocks. Neither clock subtracts an elapsed ETA."""
    current = now or datetime.now(UTC)
    if obs.checked.tzinfo is None or obs.filed.tzinfo is None:
        raise Refused("time")
    check_date(obs.filed.astimezone(BOSTON).date(), current)
    start = obs.filed.astimezone(UTC)
    observed = obs.checked.astimezone(UTC)
    elapsed = (observed - start).total_seconds()
    if elapsed < 0 or observed > current + timedelta(seconds=30):
        raise Refused("time")
    result = dict(status=obs.state, source=obs.source, service=obs.service, opened=iso(start),
                  checked=iso(observed), updated=iso(obs.updated) if obs.updated else None,
                  elapsedMinutes=int(elapsed // 60), reason="unknown", tenth=None, start=None, until=None,
                  moment=None, method=None, usedText=False)

    def finish(reason):
        result["reason"] = reason
        return validate(result, model.roster)

    if current - observed > timedelta(minutes=5):
        return finish("stale")
    if obs.state != "open":
        return finish(obs.state)
    if not original:
        return finish("history")
    if elapsed < 300:
        return finish("first")
    if elapsed > 30 * 86400 or start < HISTORY_END:
        return finish("age")
    if obs.service in HELD_SERVICES:
        return finish("held")
    if obs.service is None or obs.service not in model.roster:
        return finish("support")
    mode = "intake" if elapsed < 3600 else "remaining"
    # Declining text is a decision. Missing public wording is a different
    # observation and must not be imputed just because consent was withheld.
    permitted = mode == "intake" and allow_words is True
    estimate = model.forecast(obs, mode, allow_words=permitted)
    if estimate["reason"] != "ready":
        return finish(estimate["reason"])
    if not permitted and (estimate["used_text"] or (mode == "intake" and estimate["method"] != "incumbent")):
        return finish("quality")
    tenth = frequency(estimate["week"], elapsed / 3600.)
    if tenth is None:
        return finish("high")
    base = start if mode == "intake" else observed
    result.update(tenth=tenth, start=iso(base), until=iso(base + timedelta(days=7)), moment=mode,
                  method=estimate["method"], usedText=estimate["used_text"])
    return finish("ready")
