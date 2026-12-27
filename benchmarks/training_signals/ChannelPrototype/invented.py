"""Generate procedural filing content and the observation ledger in memory."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from generator import check, stream
import settings as base
import settings_channels as fixed

# Written for the experiment. No external labels, field names, dates or places.
OPENINGS = (
    "There is a rough section here", "I spotted a damaged area",
    "The surface looks uneven", "There is a worn patch", "The surface has a dip",
)
ACCESS = (
    ("A cart has plenty of room to reach it", "There is a wide approach",
     "The path is clear on both sides", "You can drive right up to the spot"),
    ("There is only a narrow gap to reach it", "Access is through a tight gate",
     "The path is blocked on one side", "You have to walk in from the entrance"),
    ("Vehicles can pull alongside", "Entry is unobstructed",
     "The route is spacious", "The opening can fit a large vehicle"),
    ("Entry is single file", "Equipment has to be carried through",
     "The passage is restricted", "The route is too slim for vehicles"),
)
ENDINGS = ("Please take a look", "Could someone check", "Please inspect the area", "")


@dataclass(frozen=True)
class Reports:
    incident: np.ndarray
    opened: np.ndarray


@dataclass(frozen=True)
class Versions:
    report: np.ndarray
    stage: np.ndarray
    created: np.ndarray
    received: np.ndarray
    position: np.ndarray


@dataclass(frozen=True)
class Ledger:
    reports: Reports
    text: Versions
    pixels: Versions
    words: tuple
    sensor: np.ndarray


@dataclass(frozen=True)
class AtFiling:
    """The entire input surface of the feature encoders."""
    text: np.ndarray
    image: np.ndarray
    words: tuple
    sensor: np.ndarray


def reports(context, seed):
    # The numeric keys exist only inside this synthetic join.
    n = len(context.day)
    rng = stream(seed, 201)
    repeated = np.flatnonzero(rng.random(n) < fixed.DUPLICATE_FRACTION)
    ids = np.concatenate([np.arange(n), repeated])
    times = np.concatenate([context.step, context.step[repeated] + base.SLOTS * fixed.OFFSET_DAYS])
    order = rng.permutation(len(ids))
    return Reports(ids[order], times[order])


def versions(source, arrived, seed, axis):
    """Include backdated, delayed and non-original decoys in arbitrary order."""
    rng = stream(seed, axis)
    n = len(source.incident)
    ordered = np.arange(n)
    opened = source.opened
    origin = arrived[source.incident]
    # The same incident may have a later report. Its attachment belongs
    # to the later report only and must never populate the first one.
    submitted = np.maximum(origin, opened)
    possible = origin >= 0
    index = np.concatenate([ordered[possible], ordered, ordered, ordered])
    kind = np.concatenate([np.zeros(possible.sum(), dtype=int), np.zeros(n, dtype=int),
                           np.ones(n, dtype=int), np.full(n, 2, dtype=int)])
    created = np.concatenate([opened[possible], opened, opened, opened])
    received = np.concatenate([submitted[possible], opened + base.SLOTS, opened, opened + 2 * base.SLOTS])
    payload = np.concatenate([source.incident[possible], np.full(n * 3, len(arrived))])
    order = rng.permutation(len(index))
    return Versions(index[order], kind[order], created[order], received[order], payload[order])


def messages(glyphs, seed):
    rng = stream(seed, 211)
    picks = rng.integers(0, 4, len(glyphs))
    choice = rng.integers(0, len(OPENINGS), len(glyphs))
    ends = rng.integers(0, len(ENDINGS), len(glyphs))
    result = []
    for row, (cue, tone, _, _) in enumerate(glyphs):
        parts = (OPENINGS[choice[row]], ACCESS[int(cue)-1][picks[row]], ENDINGS[ends[row]])
        sentence = ". ".join(p for p in parts if p)
        result.append(sentence.upper() + "!!!" if tone == 6 else sentence + ".")
    return tuple(result) + ("LATER MATERIAL ONLY",)


def images(tiles, seed):
    """A synthetic sensor, independent of the text generator and outcome draw."""
    rng = stream(seed, 221)
    side = fixed.IMAGE_SIDE
    n = len(tiles)
    result = np.empty((n + 1, side, side), dtype=np.uint8)
    y, x = np.ogrid[:side, :side]
    base_light = tiles.min(axis=(1,2))
    area = np.sum(tiles > base_light[:,None,None], axis=(1,2))
    # Translate the original two nuisance and extent codes only inside the renderer.
    for start in range(0, n, 256):
        sl = slice(start, min(n, start + 256))
        m = len(area[sl])
        def draw(lo, hi):
            return rng.uniform(lo, hi, (m,1,1))
        radius = np.sqrt(area[sl,None,None]) * draw(1.0, 2.1)
        dx = x - draw(side * .25, side * .75)
        dy = y - draw(side * .25, side * .75)
        angle = draw(0, np.pi)
        u = (dx*np.cos(angle) + dy*np.sin(angle)) / radius
        v = (-dx*np.sin(angle) + dy*np.cos(angle)) / (radius * draw(.55,1.1))
        edge = np.hypot(u,v) + .05*np.sin(.6*x) + .09*np.cos(.4*y)
        darkness = np.clip((1.08 - edge) * 5, 0, 1) * draw(25,78)
        illumination = 79 + .84*base_light[sl,None,None] + draw(-22,22)
        field = (illumination + draw(-.8,.8)*dx + draw(-.6,.6)*dy
                 + rng.normal(0,1,(m,side,side)) * draw(5,17) - darkness)
        result[sl] = np.clip(field,0,255).astype(np.uint8)
    result[-1] = 255
    return result


def render(context, material, seed):
    source = reports(context, seed)
    return Ledger(source, versions(source, material.text_arrived, seed, 231),
                  versions(source, material.image_arrived, seed, 232),
                  messages(material.glyphs, seed), images(material.tiles, seed))


def first_reports(source):
    ids, ticks = source.incident, source.opened
    check(ids.ndim == 1 and len(ids) > 0 and ids.shape == ticks.shape and ids.dtype.kind in "iu"
          and ticks.dtype.kind in "iu" and ids.min() == 0 and ticks.min() >= 0, "Invalid filing ledger")
    order = np.lexsort((ticks, ids))
    keys = ids[order]
    start = np.r_[True, keys[1:] != keys[:-1]]
    first = order[start]
    check(np.array_equal(ids[first], np.arange(len(first))), "Missing incident")
    check(int((ticks == ticks[first][ids]).sum()) == len(first), "Ambiguous first filing")
    return first


def on_time(source, first, events, limit):
    fields = (events.report, events.created, events.received, events.stage, events.position)
    check(all(field.shape == events.report.shape and field.ndim == 1 and field.dtype.kind in "iu"
              and (field >= 0).all() for field in fields), "Unaligned observation ledger")
    report = events.report
    check((report < len(source.incident)).all() and (events.position < limit).all()
          and (events.created <= events.received).all() and np.isin(events.stage, (0,1,2)).all(),
          "Invalid observation evidence")
    ids = source.incident[report]
    anchor = source.opened[first][ids]
    usable = ((report == first[ids]) & (events.stage == 0) & (events.created <= anchor)
              & (events.received <= anchor))
    chosen = ids[usable]
    check(len(chosen) == len(np.unique(chosen)), "Ambiguous original content")
    result = np.full(len(first), -1, dtype=np.int64)
    result[chosen] = events.position[usable]
    return result


def observe(ledger):
    """Join before fitting. No late payload is used to fill an earlier blank."""
    source = ledger.reports
    first = first_reports(source)
    t = on_time(source, first, ledger.text, len(ledger.words))
    i = on_time(source, first, ledger.pixels, len(ledger.sensor))
    words = tuple(ledger.words[where] if where >= 0 else "" for where in t)
    sensor = np.zeros((len(first), *ledger.sensor.shape[1:]), dtype=np.uint8)
    visible = i >= 0
    sensor[visible] = ledger.sensor[i[visible]]
    return AtFiling(t >= 0, visible, words, sensor)
