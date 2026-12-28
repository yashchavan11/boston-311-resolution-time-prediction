"""Fixed fictional requests shared by the loopback and private Linux trial."""
from __future__ import annotations

from datetime import datetime, timedelta

from .answers import answer
from .domain import HELD_SERVICES, Observation, Refused, UTC


# Fixed invented situations. The client gets a choice of issues, never a
# gallery of real records. None of these actions sends a network request.
EXAMPLES = {
    "street": ("Street Light Outage", "open", 12., "A single street lamp went dark by a crosswalk"),
    "road": ("Pothole", "open", .5, "Deep hole in the road along a crossing"),
    "rubbish": ("Litter & Debris", "open", 4., "Litter and broken glass on a sidewalk"),
    "park": ("Park Groundskeeping", "closed", 48., ""),
    "tree": ("Fallen Tree or Branches", "transferred", 10., ""),
    "sidewalk": ("Sidewalk Repair", "reopened", 36., ""),
    "bin": ("Missed Waste Pick-up", "open", .25, "A trash bin was missed during the pickup"),
    "prune": ("Pruning Request", "open", 730., ""),
    "sign": ("Street Light Knockdown", "unknown", 8., ""),
    "overflow": ("Overflowing Trash", "open", .04, "Overflowing bin"),
}
EXAMPLE_CLOCK = datetime(2026, 12, 27, 17, 0, tzinfo=UTC)


def example(model, label: str):
    if type(label) is not str or label not in EXAMPLES:
        raise Refused("invalid")
    name, state, hours, description = EXAMPLES[label]
    service = name if name in model.roster else None
    # A synthetic older-than-thirty-days example uses a separate simulated
    # clock outside the protected windows, never a City reference or status.
    anchor = EXAMPLE_CLOCK if hours <= 72 else datetime(2026, 11, 10, 18, tzinfo=UTC)
    opened = anchor - timedelta(hours=hours)
    include = (state == "open" and service and service not in HELD_SERVICES and 5/60 <= hours < 1)
    obs = Observation(service, opened, anchor, state, model.clean(description) if include else "",
                      source="example")
    return answer(obs, True, model, now=anchor, allow_words=bool(include))
