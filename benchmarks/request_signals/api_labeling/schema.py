"""The label an outside model would be asked for, for four services, as JSON schemas both providers accept.

The fields of each service are the fields of its labeling guide (docs/product/request_signals_labeling_guides.md).
Three more fields are the same for every service, and they are how a label says what it does not know:

unknown       every field of a service has a value that means "the report does not say": "cannot tell",
              "none stated" or, for a yes-or-no field, "no". It is always the last value in the field's list.
abstention    ``label_given`` says whether a label was made at all. A report that belongs to another service, a
              report with too little in it, and a report in which something identifies a person are not labelled:
              every field of the service then holds its "does not say" value. This is rules 4 and 6 of the guides.
uncertainty   ``certainty`` separates a label that is plain from what was given from a reading another person
              might not share. It is the labeler's own judgment of the label, not a probability.
basis         ``rests_on`` says whether the label came from the text, the picture or both. A report can be either.

The schemas use plain JSON Schema only (type, enum, properties, required, additionalProperties). Every property
is required and no other property is allowed, which is what OpenAI's strict mode demands and what Anthropic's
structured output accepts. The order of the properties is the order a model fills them in: whether to label
at all comes first.
"""
from __future__ import annotations

from typing import Dict, List

LABELLED = "labelled"
NOT_APPLICABLE = "not applicable"

BEFORE: Dict[str, List[str]] = {
    "label_given": [LABELLED, "belongs to another service", "too little to label", "something in it identifies a person"],
    "rests_on": ["the text", "the picture", "both", "neither"],
}
AFTER: Dict[str, List[str]] = {
    "certainty": ["plain from what is given", "a reading another person might not share", NOT_APPLICABLE],
}
COMMON = (*BEFORE, *AFTER)

SERVICES: Dict[str, Dict[str, List[str]]] = {
    "Illegal Parking": {
        "what_is_blocked": ["bike lane", "bus stop or bus lane", "crosswalk", "pedestrian ramp or accessible space", "fire hydrant", "driveway", "sidewalk", "travel lane",
                            "resident-permit space", "no-stopping, tow or loading zone", "street-cleaning restriction", "other", "cannot tell"],
        "is_it_there_now": ["stated as there now", "stated as recurring or long-standing", "stated as already gone", "cannot tell"],
        "stated_effect": ["someone cannot pass", "view blocked", "none stated"],
        "kind_of_vehicle": ["commercial or delivery", "private", "cannot tell"],
        "how_many_vehicles": ["one", "several", "cannot tell"],
    },
    "Litter & Debris": {
        "what_it_is": ["loose litter", "bagged household trash", "bulky item", "construction or yard debris", "glass or other sharp objects", "other", "cannot tell"],
        "where": ["street or gutter", "sidewalk", "park or other open space", "private property or vacant lot", "cannot tell"],
        "how_much": ["a few items", "a pile", "spread along a block", "cannot tell"],
        "stated_hazard": ["blocks the way", "sharp or unsanitary", "none stated"],
    },
    "Sidewalk Repair": {
        "defect": ["raised or uneven slab", "hole or missing section", "crumbling surface", "broken curb or ramp", "loose brick or paver", "utility cover or utility cut", "other",
                   "cannot tell"],
        "stated_cause": ["tree root", "construction or utility work", "vehicle", "weather", "none stated"],
        "stated_consequence": ["someone fell or tripped", "someone cannot pass", "none stated"],
        "extent": ["one spot", "several slabs", "most of a block", "cannot tell"],
    },
    "Illegal Graffiti": {
        "what_it_is_on": ["private building, door or fence", "City building", "sign, pole, signal or utility box", "mailbox or other fixture that belongs to someone else",
                          "park structure or playground", "bridge, underpass or highway wall", "street or sidewalk surface", "other", "cannot tell"],
        "height": ["reachable from the ground", "higher", "cannot tell"],
        "said_to_be_offensive": ["yes", "no"],
        "size": ["a small tag", "larger than a door", "cannot tell"],
    },
}
DEFAULT_SERVICE = "Illegal Parking"
DOES_NOT_SAY = ("cannot tell", "none stated", "no")


def service_fields(service: str = DEFAULT_SERVICE) -> Dict[str, List[str]]:
    """The fields of one service's labeling guide, without the three common ones."""
    if service not in SERVICES:
        raise KeyError(f"there is no label for the service {service!r}. Labels exist for: {', '.join(SERVICES)}")
    return SERVICES[service]


def fields_for(service: str = DEFAULT_SERVICE) -> Dict[str, List[str]]:
    """Every field of a label, in the order a model fills them in: whether to label, what it rests on, the service's fields, how certain."""
    return {**BEFORE, **service_fields(service), **AFTER}


def schema_for(service: str = DEFAULT_SERVICE) -> Dict:
    fields = fields_for(service)
    return {"type": "object", "properties": {name: {"type": "string", "enum": values} for name, values in fields.items()}, "required": list(fields),
            "additionalProperties": False}


def unlabelled(service: str = DEFAULT_SERVICE, why: str = "too little to label", rests_on: str = "neither") -> Dict[str, str]:
    """The label of a report that was not labelled: every field of the service says that the report does not say."""
    return {"label_given": why, "rests_on": rests_on, **{name: values[-1] for name, values in service_fields(service).items()}, "certainty": NOT_APPLICABLE}


def labelled(service: str = DEFAULT_SERVICE, rests_on: str = "the text", certainty: str = "plain from what is given", **stated: str) -> Dict[str, str]:
    """A label with the stated fields filled in and every other field of the service at "does not say"."""
    out = unlabelled(service, LABELLED, rests_on)
    out["certainty"] = certainty
    for name, value in stated.items():
        if name not in service_fields(service):
            raise KeyError(f"{name!r} is not a field of the {service} label")
        out[name] = value
    return out


FIELDS = fields_for(DEFAULT_SERVICE)
SCHEMA = schema_for(DEFAULT_SERVICE)


def problems(label, service: str = DEFAULT_SERVICE) -> List[str]:
    """Why a returned label is not acceptable. An empty list means it fits the schema and does not contradict itself."""
    if not isinstance(label, dict):
        return ["the label is not an object"]
    fields = fields_for(service)
    found = []
    for name, values in fields.items():
        if name not in label:
            found.append(f"{name} is missing")
        elif label[name] not in values:
            found.append(f"{name} has a value outside its list")
    for name in label:
        if name not in fields:
            found.append(f"{name} is not a field of the label")
    if found:
        return found
    if label["label_given"] == LABELLED:
        if label["certainty"] == NOT_APPLICABLE:
            found.append("a label was given, so certainty cannot be 'not applicable'")
        if label["rests_on"] == "neither":
            found.append("a label was given, so it must rest on the text, the picture or both")
    else:
        if label["certainty"] != NOT_APPLICABLE:
            found.append("no label was given, so certainty must be 'not applicable'")
        filled = [name for name, values in service_fields(service).items() if label[name] != values[-1]]
        if filled:
            found.append("no label was given, but these fields are filled in: " + ", ".join(filled))
    return found
