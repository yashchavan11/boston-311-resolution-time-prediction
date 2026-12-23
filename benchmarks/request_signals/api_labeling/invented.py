"""Invented reports for the four services: sentences written for this file, and pictures drawn by it.

Nothing here comes from any request. The sentences were made up to exercise the code, each for one kind of
problem, and say nothing about how residents write. The pictures are a few coloured shapes: they exist so that a
request with an image can be built, checked and priced, and no model has ever been shown one.

Illegal Parking reuses the sentences the local text model is tested on (``text_model.synthetic``).
"""
from __future__ import annotations

import io
import random
from typing import Dict, List, Optional, Tuple

from benchmarks.request_signals.api_labeling import guard, schema

# service -> (the field the kind decides, kind -> (value of that field, sentences))
REPORTS: Dict[str, Tuple[str, Dict[str, Tuple[str, List[str]]]]] = {
    "Litter & Debris": ("what_it_is", {
        "loose litter": ("loose litter", ["Wrappers and paper cups are scattered along the curb.", "There is loose trash blowing around the corner again.",
                                          "Lots of small litter on the ground by the bench."]),
        "bagged trash": ("bagged household trash", ["Several tied trash bags were left at the corner.", "Someone put household trash bags out and they have sat there for days.",
                                                    "Black bags of garbage are piled against the fence."]),
        "bulky item": ("bulky item", ["A mattress and a broken chair are sitting on the sidewalk.", "An old refrigerator was left beside the road.",
                                      "There is a couch dumped next to the tree."]),
        "construction debris": ("construction or yard debris", ["A pile of lumber and plaster was dumped by the lot.", "Bags of yard waste and branches are heaped at the curb.",
                                                                "Broken drywall and tiles were left in the gutter."]),
        "sharp": ("glass or other sharp objects", ["Broken glass is spread across the path.", "There are shards of glass all over the sidewalk.",
                                                   "Smashed bottles are lying where people walk."]),
    }),
    "Sidewalk Repair": ("defect", {
        "raised slab": ("raised or uneven slab", ["One slab is lifted a couple of inches and people trip on it.", "The sidewalk panels are uneven here.",
                                                  "A tree root has pushed the slab up."]),
        "hole": ("hole or missing section", ["There is a hole in the sidewalk near the crossing.", "A piece of the sidewalk is missing.",
                                             "A deep gap has opened in the pavement where people walk."]),
        "crumbling": ("crumbling surface", ["The surface is crumbling for most of the block.", "The concrete is breaking up into gravel.",
                                            "The sidewalk is flaking apart after the winter."]),
        "curb or ramp": ("broken curb or ramp", ["The curb ramp is broken and a wheelchair cannot get up it.", "The curb has collapsed at the corner.",
                                                 "The ramp at the crossing is cracked right through."]),
        "loose brick": ("loose brick or paver", ["Several bricks are loose and wobble underfoot.", "The pavers have come out of the walkway.",
                                                 "Loose bricks are sticking up from the path."]),
        "utility cover": ("utility cover or utility cut", ["The utility cover has sunk below the pavement.", "A cut made for utility work was never filled in properly.",
                                                           "The metal cover in the sidewalk rocks when you step on it."]),
    }),
    "Illegal Graffiti": ("what_it_is_on", {
        "private building": ("private building, door or fence", ["Someone sprayed the side of the building again.", "There is a tag on the garage door.",
                                                                  "The wooden fence has been painted on."]),
        "sign or box": ("sign, pole, signal or utility box", ["There is spray paint on the signal box at the corner.", "The street sign has been tagged.",
                                                              "The light pole is covered in marker."]),
        "park structure": ("park structure or playground", ["There is graffiti on the playground slide.", "The park bench and shelter were tagged.",
                                                            "Someone painted on the wall of the park building."]),
        "underpass": ("bridge, underpass or highway wall", ["There is a large tag on the underpass wall.", "The bridge wall has been sprayed, high up.",
                                                            "Graffiti runs along the highway wall."]),
        "street surface": ("street or sidewalk surface", ["Paint is scrawled on the sidewalk itself.", "Somebody sprayed words on the roadway.",
                                                          "There are tags on the pavement in front of the stop."]),
    }),
}
PARKING_KINDS = {"bike lane": "bike lane", "hydrant": "fire hydrant", "crosswalk": "crosswalk", "ramp": "pedestrian ramp or accessible space",
                 "travel lane": "travel lane", "something else": "other"}
NOT_LABELLED = {"another service": "belongs to another service", "too little": "too little to label", "identifies": "something in it identifies a person"}


def decided_by(service: str) -> Tuple[str, Dict[str, str]]:
    """The field a report's kind decides, and the value of that field for each kind."""
    if service == "Illegal Parking":
        return "what_is_blocked", dict(PARKING_KINDS)
    field, kinds = REPORTS[service]
    return field, {kind: value for kind, (value, _) in kinds.items()}


def sentences(service: str, n: int, seed: int = 0) -> List[guard.SyntheticText]:
    """``n`` invented sentences for one service, each with the kind it was written to describe. The same seed gives the same list."""
    schema.service_fields(service)
    if service == "Illegal Parking":
        from benchmarks.request_signals.text_model import synthetic

        return guard.from_synthetic(synthetic.sentences(n, "a", seed=seed))
    _, kinds = REPORTS[service]
    rng = random.Random(f"{service}-{seed}")
    names = list(kinds)
    out = []
    for i in range(n):
        kind = names[i % len(names)]
        out.append(guard.SyntheticText(f"{rng.choice(kinds[kind][1])} (invented report {i + 1})", kind))
    rng.shuffle(out)
    return out


def expected_label(service: str, kind: Optional[str], rests_on: str = "the text") -> Dict[str, str]:
    """The label an invented report was written to get. A kind that names a reason not to label gives the unlabelled form."""
    if kind in NOT_LABELLED:
        return schema.unlabelled(service, NOT_LABELLED[kind], rests_on)
    field, values = decided_by(service)
    if kind not in values:
        return schema.unlabelled(service, "too little to label", "neither")
    return schema.labelled(service, rests_on, **{field: values[kind]})


def drawn_picture(seed: int = 0, size: Tuple[int, int] = (640, 480)) -> bytes:
    """A JPEG of a few coloured shapes on a grey ground. A drawing, not a photograph, and it shows nothing."""
    from PIL import Image, ImageDraw

    rng = random.Random(f"picture-{seed}")
    image = Image.new("RGB", size, (150, 150, 150))
    draw = ImageDraw.Draw(image)
    for _ in range(6):
        x0, y0 = rng.randrange(size[0] - 60), rng.randrange(size[1] - 60)
        x1, y1 = x0 + rng.randrange(30, 200), y0 + rng.randrange(30, 160)
        colour = tuple(rng.randrange(40, 230) for _ in range(3))
        (draw.rectangle if rng.random() < 0.6 else draw.ellipse)([x0, y0, x1, y1], fill=colour)
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=85)
    return out.getvalue()


def with_picture(item: guard.SyntheticText, seed: int = 0, keep_text: bool = True) -> guard.SyntheticReport:
    """The same invented report with a drawn picture attached, or the picture alone."""
    return guard.SyntheticReport(item.text if keep_text else "", item.kind, drawn_picture(seed))
