"""Measure answer availability, without any user inputs, outcomes or storage.

An operator supplies the verified resident model in memory. There is no loader
or network client here. The tests pass a synthetic model. No historical scores
or individual predictions are reconstructed.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime
import math

import pandas as pd

from b311.resident_lab.conditional import frequency
from b311.resident_lab.domain import BOSTON
from deploy.resident import protocol, worker

AGES = (1800, 3600, 14400, 43200, 86400, 172800, 259200, 345600, 604800, 1209600, 2592000)


def clocks():
    """Equal weight to each combination of service, weekday and six-hour period."""
    for service in protocol.SERVICES:
        for day in range(12, 19):
            for hour in (2, 8, 14, 20):
                yield service, datetime(2027, 4, day, hour, 5, tzinfo=BOSTON)


class _Decision:
    """Record the stage reached, before the normal public output is minimized."""

    def __init__(self, model):
        self.model = model
        self.ref = model.ref
        self.outcome = None

    def forecast(self, *args, **kwargs):
        self.outcome = self.model.forecast(*args, **kwargs)
        return self.outcome


def classify(model, service, opened, age):
    protocol.accept(age in AGES and opened.tzinfo == BOSTON and opened.minute == 5 and not opened.second)
    index = protocol.SERVICES.index(service)
    seconds = int(opened.timestamp())
    request = protocol.Features(index, seconds // protocol.SLOT, age, False, ())
    approved = protocol.validate(request.data(), seconds+age, len(worker.WORDS))
    trace = _Decision(model)
    reply = worker.forecast(trace, approved)
    result = trace.outcome
    if result["reason"] != "ready":
        protocol.accept(reply["state"] == "limited" and result["reason"] in {"long", "support"})
        return result["reason"], ()
    weekly = result["week"]
    rounded = frequency(weekly, age/3600)
    protocol.accept(rounded == reply.get("tenth"))
    if rounded is not None:
        protocol.accept(reply["state"] == "ready")
        return "shown", ()
    protocol.accept(reply["state"] == "limited")
    if weekly < .05:
        return "low", ()
    if age >= 3600:
        return "upper", ()
    # This diagnostic has no BERT inputs. Check that its full reference curve
    # is the one whose seven-day value was withheld, before considering other days.
    curve, = model.ref.forecast(service, pd.Timestamp(opened.replace(tzinfo=None)))
    protocol.accept(len(curve) == 3 and 0 <= curve[0] <= curve[1] <= curve[2] <= 1)
    protocol.accept(math.isclose(float(curve[2]), weekly, abs_tol=1e-12, rel_tol=0))
    alternatives = tuple(day for day, p in zip((1, 3), curve[:2]) if frequency(float(p), age/3600) is not None)
    return "upper", alternatives


def summarize(model):
    """Return counts only. A shorter horizon passing a numeric check is not validation."""
    rows = {}
    shorter = Counter()
    for age in AGES:
        counts = Counter()
        for service, opened in clocks():
            reason, alternatives = classify(model, service, opened, age)
            counts[reason] += 1
            if age == 1800 and reason == "upper":
                shorter["one"] += int(1 in alternatives)
                shorter["three"] += int(3 in alternatives)
                shorter["either"] += int(bool(alternatives))
        protocol.accept(sum(counts.values()) == len(protocol.SERVICES) * 7 * 4)
        rows[age] = dict(counts)
    return {"by_age": rows, "shorter": dict(shorter)}
