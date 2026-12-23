"""The label an outside model would be asked for: the fields of the Illegal Parking labeling guide, as a JSON schema.

The schema uses plain JSON Schema only (type, enum, properties, required, additionalProperties), because the API
rejects keywords outside it. Every field has a "cannot tell" or "none stated" value, as the guide requires: the label
records what a sentence states, not what is likely.
"""
from __future__ import annotations

from typing import Dict, List

FIELDS: Dict[str, List[str]] = {
    "what_is_blocked": ["bike lane", "bus stop or bus lane", "crosswalk", "pedestrian ramp or accessible space", "fire hydrant", "driveway", "sidewalk", "travel lane",
                        "resident-permit space", "no-stopping, tow or loading zone", "street-cleaning restriction", "other", "cannot tell"],
    "is_it_there_now": ["stated as there now", "stated as recurring or long-standing", "stated as already gone", "cannot tell"],
    "stated_effect": ["someone cannot pass", "view blocked", "none stated"],
    "kind_of_vehicle": ["commercial or delivery", "private", "cannot tell"],
    "how_many_vehicles": ["one", "several", "cannot tell"],
}

SCHEMA = {
    "type": "object",
    "properties": {name: {"type": "string", "enum": values} for name, values in FIELDS.items()},
    "required": list(FIELDS),
    "additionalProperties": False,
}


def problems(label) -> List[str]:
    """Why a returned label is not acceptable. An empty list means it fits the schema."""
    if not isinstance(label, dict):
        return ["the label is not an object"]
    found = []
    for name, values in FIELDS.items():
        if name not in label:
            found.append(f"{name} is missing")
        elif label[name] not in values:
            found.append(f"{name} has a value outside its list")
    for name in label:
        if name not in FIELDS:
            found.append(f"{name} is not a field of the label")
    return found
