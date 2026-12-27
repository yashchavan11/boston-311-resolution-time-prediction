"""Generate the entire experiment in memory. The evaluator alone sees the hidden law."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

import settings as cfg


def check(condition, message):
    if not condition:
        raise ValueError(message)


def stream(seed, component):
    # Stable component indices prevent a formatting change from altering outcomes.
    return np.random.default_rng(np.random.SeedSequence((seed, component)))


@dataclass(frozen=True)
class Context:
    day: np.ndarray
    step: np.ndarray
    cell: np.ndarray


@dataclass(frozen=True)
class Material:
    glyphs: np.ndarray
    tiles: np.ndarray
    text_arrived: np.ndarray
    image_arrived: np.ndarray


@dataclass(frozen=True)
class Visible:
    text: np.ndarray
    image: np.ndarray
    glyphs: np.ndarray
    tiles: np.ndarray

    def take(self, rows):
        return Visible(self.text[rows], self.image[rows], self.glyphs[rows], self.tiles[rows])


@dataclass(frozen=True)
class Synthetic:
    context: Context
    material: Material
    events: np.ndarray


@dataclass(frozen=True)
class Law:
    prior: np.ndarray
    text: np.ndarray
    image: np.ndarray
    text_reliability: float
    image_reliability: float
    style_reliability: np.ndarray
    hazards: np.ndarray


@dataclass(frozen=True)
class Reference:
    latent_mean: np.ndarray
    ideal: dict[str, np.ndarray]


# Rows in a conditional mixture are ordered as (0,0), (0,1), (1,0), (1,1).
ACCESS = np.array([0, 0, 1, 1])
EXTENT = np.array([0, 1, 0, 1])


def context(seed):
    random = stream(seed, 0)
    day = np.repeat(np.arange(cfg.DAYS), cfg.PER_DAY)
    service = random.integers(0, 3, len(day))
    slot = random.integers(0, cfg.SLOTS, len(day))
    late = slot >= cfg.LATE_FROM
    weekend = day % 7 >= 5
    busy = (day // 3 + day // 11) % 2
    cell = 8 * service + 4 * late + 2 * weekend + busy
    return Context(day, day * cfg.SLOTS + slot, cell)


def unpack(cell):
    return cell // 8, (cell // 4) % 2, (cell // 2) % 2, cell % 2


def probability(bit, p):
    """Bernoulli mass, vectorized over states or observations."""
    return np.where(bit, p, 1 - p)


def law(x, world):
    check(world in cfg.WORLDS, "Unknown world")
    service, late, weekend, busy = unpack(x.cell[:, None])
    a, b, c, d = cfg.ACCESS_PRIOR
    p_access = a + b * service + c * busy + d * late
    a, b, c, d = cfg.EXTENT_PRIOR
    p_extent = a + b * service + c * weekend + d * busy
    prior = probability(ACCESS, p_access) * probability(EXTENT, p_extent)

    if world in ("null", "random"):
        mt, mi = (np.full_like(prior, p) for p in cfg.RANDOM_PRESENT)
    else:
        mt = np.broadcast_to(np.asarray(cfg.SELECTED_TEXT)[ACCESS], prior.shape).copy()
        mi = np.broadcast_to(np.asarray(cfg.SELECTED_IMAGE)[EXTENT], prior.shape).copy()
    later = x.day >= cfg.FIRST_TEST
    if world == "outage":
        mt[later] = 0.
        mi[later] = 0.
    reliable_t, reliable_i = (.5, .5) if world == "presence" else cfg.SEMANTIC
    style = np.full(len(x.day), .5)
    if world == "shift":
        style = np.where(later, cfg.STYLE_SHIFT[1], cfg.STYLE_SHIFT[0])

    access, extent = 2 * ACCESS - 1, 2 * EXTENT - 1
    a, b, c = cfg.CLOSE_CONTEXT
    close_base = np.asarray(cfg.SERVICE_SPEED)[service] + a * late + b * weekend + c * busy
    a, b = cfg.EXIT_CONTEXT
    exit_base = a * service + b * late
    a, b, c = cfg.CLOSE_HIDDEN
    hidden_close = a * access + b * extent + c * access * extent
    a, b = cfg.EXIT_HIDDEN
    hidden_exit = a * access + b * extent
    scale = float(world != "null")
    close = (close_base + scale * hidden_close)[..., None] + np.asarray(cfg.CLOSE_INTERCEPTS)
    transfer = (exit_base + scale * hidden_exit)[..., None] + np.asarray(cfg.EXIT_INTERCEPTS)
    logits = np.stack([np.zeros_like(close), close, transfer], axis=-1)
    hazards = softmax(logits, axis=-1)
    check(np.all(prior > 0) and np.allclose(prior.sum(axis=1), 1), "Invalid prior")
    return Law(prior, mt, mi, reliable_t, reliable_i, style, hazards)


def select(array, state):
    return array[np.arange(len(state)), state]


def _arrivals(step, available, late):
    # An unavailable item is either absent (-1) or arrives after the filing.
    return np.where(available, step, np.where(late, step + 1, -1))


def visible(x, material):
    def on_time(stamps):
        return (stamps >= 0) & (stamps <= x.step)

    mt = on_time(material.text_arrived)
    mi = on_time(material.image_arrived)
    return Visible(mt, mi, np.where(mt[:, None], material.glyphs, 0),
                   np.where(mi[:, None, None], material.tiles, 0))


def _media(x, dist, state, seed, world):
    n = len(state)
    a, b = ACCESS[state], EXTENT[state]
    seen_draw = stream(seed, 2).random((2, n))
    late_draw = stream(seed, 3).random((2, n)) < cfg.LATE_PROB
    mt = seen_draw[0] < select(dist.text, state)
    mi = seen_draw[1] < select(dist.image, state)
    signal = stream(seed, 4).random((2, n))
    style = stream(seed, 5).random((2, n))
    cue_t = np.where(signal[0] < dist.text_reliability, a, 1 - a)
    cue_i = np.where(signal[1] < dist.image_reliability, b, 1 - b)
    tone_t = np.where(style[0] < dist.style_reliability, a, 1 - a)
    tone_i = np.where(style[1] < dist.style_reliability, b, 1 - b)
    alias = ((world == "shift") & (x.day >= cfg.FIRST_TEST) &
             (stream(seed, 6).random(n) < cfg.ALIAS_RATE))
    # The synthetic language consists solely of numeric symbols. Zero denotes absence.
    filler = stream(seed, 7).integers(7, 11, (n, 2))
    glyphs = np.column_stack([1 + cue_t + 2 * alias, 5 + tone_t, filler]).astype(np.uint8)
    width = np.asarray(cfg.WIDTHS)[cue_i]
    # Placement carries no evidence about the outcome once patch size is known.
    offsets = stream(seed, 8).integers(0, cfg.SIDE - max(cfg.WIDTHS) + 1, (2, n, 1, 1))
    rr, cc = np.ogrid[:cfg.SIDE, :cfg.SIDE]
    dr, dc = rr - offsets[0], cc - offsets[1]
    patch = (dr >= 0) & (dc >= 0) & (dr < width[:, None, None]) & (dc < width[:, None, None])
    base = np.asarray(cfg.BACKGROUNDS)[tone_i, None, None]
    tiles = (base + cfg.CONTRAST * patch).astype(np.uint8)
    material = Material(glyphs, tiles, _arrivals(x.step, mt, late_draw[0]), _arrivals(x.step, mi, late_draw[1]))
    return material, (cue_t, tone_t, cue_i, tone_i)


def incidence(hazards):
    """Probability of closure by each endpoint for arbitrary leading dimensions."""
    check(hazards.shape[-2:] == (len(cfg.HORIZONS), 3), "Bad hazard dimensions")
    check(np.isfinite(hazards).all() and hazards.min() >= 0 and hazards.max() <= 1
          and np.allclose(hazards.sum(axis=-1), 1, atol=1e-10, rtol=0), "Invalid hazards")
    survival = hazards[..., 0]
    reach = np.concatenate([np.ones_like(survival[..., :1]), np.cumprod(survival[..., :-1], axis=-1)], axis=-1)
    closed = np.cumsum(reach * hazards[..., 1], axis=-1)
    transferred = np.cumsum(reach * hazards[..., 2], axis=-1)
    check(np.all(np.diff(closed, axis=-1) >= 0) and np.allclose(
        closed + transferred + np.cumprod(survival, axis=-1), 1, atol=1e-10, rtol=0),
        "Inconsistent competing risks")
    return closed


def _exits(hazards, seed):
    # -1 is structurally off risk, 0 remains open, 1 closes and 2 transfers.
    u = stream(seed, 9).random(hazards.shape[:2])
    out = np.full(u.shape, -1, dtype=np.int8)
    at_risk = np.ones(len(u), dtype=bool)
    for j in range(u.shape[1]):
        event = (u[:, j] >= hazards[:, j, 0]).astype(np.int8)
        event += (u[:, j] >= hazards[:, j, 0] + hazards[:, j, 1]).astype(np.int8)
        out[at_risk, j] = event[at_risk]
        at_risk &= event == 0
    return out


def labels(events):
    check(events.ndim == 2 and events.shape[1] == len(cfg.HORIZONS)
          and np.isin(events, (-1, 0, 1, 2)).all(), "Invalid event panel")
    check(np.all(events[:, 0] >= 0) and np.array_equal(events[:, 1:] >= 0, events[:, :-1] == 0),
          "A risk set is inconsistent with a preceding exit")
    return np.cumsum(events == 1, axis=1, dtype=float)


def oracle(dist, mt, mi, cues):
    """Sum over the four possible hidden states, conditioning on visible channels only."""
    cue_t, tone_t, cue_i, tone_i = cues
    mass = dist.prior
    mask_mass = mass * probability(mt[:, None], dist.text) * probability(mi[:, None], dist.image)

    def evidence(flag, cue, tone, bit, reliability):
        semantics = probability(cue[:, None] == bit, reliability)
        style = probability(tone[:, None] == bit, dist.style_reliability[:, None])
        return np.where(flag[:, None], semantics * style, 1.)

    text = evidence(mt, cue_t, tone_t, ACCESS, dist.text_reliability)
    pixels = evidence(mi, cue_i, tone_i, EXTENT, dist.image_reliability)
    curves = incidence(dist.hazards)

    def conditional(weights):
        denominator = weights.sum(axis=1)
        check((denominator > 0).all(), "Impossible evidence in oracle")
        return np.einsum("ns,nsh->nh", weights, curves) / denominator[:, None]

    return {"structure": conditional(mass), "flags": conditional(mask_mass),
            "tokens": conditional(mask_mass * text), "pixels": conditional(mask_mass * pixels),
            "both": conditional(mask_mass * text * pixels)}


def generate(seed, world):
    x = context(seed)
    dist = law(x, world)
    u = stream(seed, 1).random(len(x.day))
    state = np.sum(u[:, None] > dist.prior.cumsum(1)[:, :-1], axis=1)
    material, cues = _media(x, dist, state, seed, world)
    selected = select(dist.hazards, state)
    events = _exits(selected, seed)
    observed = visible(x, material)
    reference = Reference(incidence(selected), oracle(dist, observed.text, observed.image, cues))
    return Synthetic(x, material, events), reference
