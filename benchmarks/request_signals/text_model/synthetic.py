"""Invented sentences for testing the text steps. Nobody wrote these to the City.

Work on what residents wrote is on hold, and the text steps still have
to be built and checked. So they are checked on sentences made up here:
each is put together from a made-up pattern and made-up fillers, and
each belongs to one of a few kinds of problem. The kinds are the safety
violations that the City's own parking page names (blocked roadways,
crosswalks, pedestrian ramps, bike lanes and fire hydrants), and one
kind that is none of them.

The patterns come in two sets with different wording for the same kind
of problem. A model can be fitted on one set and checked on the other,
which is the question a text model has to answer: does it recognise the
same thing said differently? A model that only counts words has seen
none of the second set's words for a kind. Nothing learned here says
anything about real requests.
"""
from __future__ import annotations

import random
from typing import Dict, List, Tuple

KINDS = ("bike lane", "hydrant", "crosswalk", "ramp", "travel lane", "something else")

# Two wordings per kind. Set "a" and set "b" share no content word for the thing that is blocked.
PATTERNS: Dict[str, Dict[str, List[str]]] = {
    "bike lane": {
        "a": ["{vehicle} parked in the bike lane {where}", "bike lane blocked by {vehicle} {where} {again}", "{vehicle} sitting in the bike lane, cyclists have to swerve {where}"],
        "b": ["{vehicle} stopped on the cycle track {where}", "the path for bicycles is obstructed by {vehicle} {where} {again}", "riders forced into traffic because {vehicle} is on the cycling strip {where}"],
    },
    "hydrant": {
        "a": ["{vehicle} parked in front of the hydrant {where}", "hydrant blocked by {vehicle} {where} {again}", "{vehicle} right up against the fire hydrant {where}"],
        "b": ["{vehicle} is covering the fireplug {where}", "firefighters could not reach the water connection because of {vehicle} {where} {again}", "the red water post {where} has {vehicle} in front of it"],
    },
    "crosswalk": {
        "a": ["{vehicle} parked across the crosswalk {where}", "crosswalk blocked by {vehicle} {where} {again}", "people have to walk around {vehicle} standing in the crosswalk {where}"],
        "b": ["{vehicle} stopped on the zebra stripes {where}", "the pedestrian crossing {where} is covered by {vehicle} {again}", "walkers cannot use the marked crossing because {vehicle} sits on it {where}"],
    },
    "ramp": {
        "a": ["{vehicle} blocking the curb ramp {where}", "wheelchair ramp blocked by {vehicle} {where} {again}", "{vehicle} parked over the ramp, a wheelchair cannot get up {where}"],
        "b": ["{vehicle} is on the sloped cut in the kerb {where}", "someone using a mobility chair could not reach the pavement because of {vehicle} {where} {again}", "the accessible dropped edge {where} has {vehicle} across it"],
    },
    "travel lane": {
        "a": ["{vehicle} double parked {where}", "double parked {vehicle} blocking the travel lane {where} {again}", "{vehicle} stopped in the middle of the road {where}"],
        "b": ["{vehicle} left beside the row of parked cars so traffic cannot pass {where}", "the roadway is down to one side because {vehicle} was abandoned in it {where} {again}", "drivers are squeezing by {vehicle} standing in the carriageway {where}"],
    },
    "something else": {
        "a": ["{vehicle} parked here without a permit {where}", "{vehicle} has not moved in a long time {where} {again}", "{vehicle} parked too far from the curb {where}"],
        "b": ["{vehicle} has an expired sticker {where}", "nobody has shifted {vehicle} for ages {where} {again}", "{vehicle} is facing the wrong way {where}"],
    },
}
FILLERS = {
    "vehicle": ["a car", "a van", "a delivery truck", "a pickup", "an SUV", "a box truck", "a sedan", "a taxi"],
    "where": ["outside the bakery", "by the school", "at the corner", "near the library", "next to the playground", "across from the pharmacy", "behind the market", "by the bus shelter"],
    "again": ["", "again", "every morning", "for the third day", "all afternoon", "since last night"],
}


def sentences(n: int, wording: str = "a", seed: int = 0) -> List[Tuple[str, str]]:
    """``n`` invented sentences in one wording ("a" or "b"), each with its kind. The same seed gives the same list."""
    if wording not in ("a", "b"):
        raise ValueError("wording must be 'a' or 'b'")
    rng = random.Random(f"{wording}-{seed}")
    out = []
    for i in range(n):
        kind = KINDS[i % len(KINDS)]
        pattern = rng.choice(PATTERNS[kind][wording])
        text = pattern.format(**{name: rng.choice(choices) for name, choices in FILLERS.items()})
        out.append((" ".join(text.split()), kind))
    rng.shuffle(out)
    return out


def with_identifiers(n: int = 6) -> List[str]:
    """Invented sentences that contain things the redaction must remove: a made-up phone number, e-mail address, plate and street address."""
    return ["call me on 617-555-0142 about the van by the school",
            "write to nobody@example.org, the car is still at 12 Invented Street",
            "plate 1ABC23 double parked again at the corner",
            "my name is Pat Example and the truck is outside 48 Madeup Avenue apartment 3",
            "see https://example.org/photo for the blocked ramp",
            "the sedan at 7 Nowhere Road has been there since last night"][:n]
