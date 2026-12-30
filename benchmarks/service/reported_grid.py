"""Generated-clock audit of the current worker contract, without an outcome reader.

Supply the protected, verified model in memory. This module cannot download it,
make a City request or process the contents of a visit. The service labels
are the existing public catalog. No complaint text is needed for this audit.
"""
from __future__ import annotations

from collections import Counter

from benchmarks.service.display_audit import AGES, clocks
from deploy.resident import protocol, worker


CHECKS = (0, 120, 300, *AGES)


def measure(model):
    grid = tuple(clocks())
    rows = {}
    for seconds in CHECKS:
        counts = Counter()
        labels = set()
        for label, opening in grid:
            start = int(opening.timestamp())
            ordinal = protocol.SERVICES.index(label)
            request = protocol.Features(ordinal, start // protocol.SLOT, seconds, False, (), 0)
            checked = protocol.validate(request.data(), start + seconds, len(worker.WORDS))
            answer = worker.forecast(model, checked)
            protocol.checked_answer(protocol.compact(answer), checked)
            if answer["state"] == "limited":
                counts["withheld"] += 1
                continue
            protocol.accept(not answer["area"] and answer["method"] in ("remaining", "structured"))
            counts["one_day" if answer["days"] == 1 else "week"] += 1
            labels.add(label)
        protocol.accept(sum(counts.values()) == len(grid))
        rows[seconds] = {"week": counts["week"], "one_day": counts["one_day"],
                         "withheld": counts["withheld"], "services_with_an_answer": len(labels)}
    return {"source": "invented", "per_age": len(grid), "observed": rows}
