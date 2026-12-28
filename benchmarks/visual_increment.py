"""A generated-only experiment in learning from incomplete feedback.

    python -I -B benchmarks/visual_increment.py --verify

See docs/product/visual-increment.md for the fixed design. No external
inputs, model files, data caches or network access are used.
"""
from __future__ import annotations

from dataclasses import dataclass
import sys

import numpy as np


WEEK = 7 * 1440
START, TEST, STOP = 6, 16, 24
SEEDS = range(43001, 43033)
WORLDS = ("stable", "no cue", "selective loss", "reversal", "outage", "duplicate stress")
ARMS = ("text", "full", "ordinary", "conservative")
TESTS = (("stable", "text", -.001), ("selective loss", "ordinary", 0.),
         ("no cue", "text", .0005), ("reversal", "text", .0005))
# All possible closure-by-deadline patterns, including competing handoffs.
OUTCOMES = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 1], [1, 1, 1]], dtype=float)


def require(ok):
    if not ok:
        raise ValueError("Invalid synthetic experiment")


def cumulative(p):
    require(p.shape[-1] == 3 and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
            and (np.diff(p, axis=-1) >= 0).all())


@dataclass(frozen=True)
class Population:
    opened: np.ndarray
    context: np.ndarray
    severity: np.ndarray
    truth: np.ndarray
    noise: np.ndarray
    position: np.ndarray


def generate(seed):
    """One common draw for all scenarios. Only the evaluator sees this object."""
    rng = np.random.Generator(np.random.PCG64(seed))
    day = np.repeat(np.arange(7 * STOP), 64)
    service, afternoon, word, severity = rng.integers(0, 2, (4, len(day)))
    opened = day * 1440 + (9 + afternoon * 6) * 60
    context = 4 * service + 2 * afternoon + word
    first = .35 + .11 * service - .06 * afternoon - .08 * word + .17 * (1 - 2 * severity)
    draw = rng.random(len(day))
    deadlines = first[:, None] + np.array([0., .13, .26])
    handoff = (draw >= deadlines[:, 2]) & (draw < deadlines[:, 2] + .06)
    truth = (draw[:, None] < deadlines).astype(float)
    require((deadlines[:, 2] + .06 <= 1).all() and not truth[handoff].any())
    return Population(opened, context, severity, truth, rng.random((5, len(day))),
                      rng.integers(0, 5, (2, len(day))))


def first_image(incident, opened, arrived, usable, tiles):
    """Use the first filing per incident. Later copies never fill a blank."""
    require(incident.shape == opened.shape == arrived.shape == usable.shape
            and tiles.shape == (len(incident), 8, 8) and usable.dtype == bool)
    order = np.lexsort((opened, incident))
    keys, start, sizes = np.unique(incident[order], return_index=True, return_counts=True)
    require(np.array_equal(keys, np.arange(len(keys))))
    first = order[start]
    repeats = start[sizes > 1]
    require((opened[order[repeats]] < opened[order[repeats + 1]]).all())
    delay = arrived[first] - opened[first]
    take = (delay >= 0) & (delay <= 5) & usable[first]
    code = np.full(len(keys), -1, dtype=int)
    area = (tiles[first[take]] > 127).sum(axis=(1, 2))
    require(np.isin(area, (4, 16)).all())
    code[take] = area == 16
    return code


@dataclass(frozen=True)
class History:
    opened: np.ndarray
    context: np.ndarray
    image: np.ndarray      # -1 unavailable, otherwise inferred from the tile
    outcome: np.ndarray    # NaN for unresolved follow-up


def observe(pop, world):
    """The simulator alone determines which outcomes become observable."""
    require(world in WORLDS)
    offer, late, damaged, signal, lost = pop.noise
    later = pop.opened >= TEST * WEEK
    available = offer < np.where(pop.severity == 1, .82, .48)
    if world == "outage":
        available[later] = False
    if world in ("no cue", "selective loss"):
        bit = signal < .5
    else:
        reliability = np.where(later & (world == "reversal"), .11, .89)
        bit = np.where(signal < reliability, pop.severity, 1 - pop.severity)
    # A bright square at a random offset. No renderer bit enters the learner.
    r, c = np.ogrid[:8, :8]
    r = r - pop.position[0, :, None, None]
    c = c - pop.position[1, :, None, None]
    width = np.where(bit, 4, 2)[:, None, None]
    tiles = np.where((r >= 0) & (r < width) & (c >= 0) & (c < width), 220, 30).astype(np.uint8)
    ids = np.arange(len(bit))
    opened = pop.opened
    arrived = np.where(available, opened + 5 + (late < .10), -1)
    usable = damaged >= .12
    if world == "duplicate stress":
        # Different copies, sometimes in a different fold, arrive first in storage order.
        again = ids[::2]
        duplicate = np.full_like(tiles[again], 30)
        duplicate[:, :2, :2] = 220
        duplicate[bit[again] == 0, :4, :4] = 220
        tiles = np.concatenate((duplicate, tiles))
        ids = np.r_[again, ids]
        arrived = np.r_[opened[again] + 9 * 1440 + 5, arrived]
        opened = np.r_[opened[again] + 9 * 1440, opened]
        usable = np.r_[np.ones(len(again), bool), usable]
    image = first_image(ids, opened, arrived, usable, tiles)
    unresolved = lost < .02
    if world == "selective loss":
        disagrees = (image >= 0) & ((image == 0) != pop.truth[:, 1])
        unresolved |= disagrees & (lost < .55)
    return History(pop.opened, pop.context, image, np.where(unresolved[:, None], np.nan, pop.truth))


def estimate(cells, image, labels, train, query):
    """Nested cumulative rates share deadlines, training cases and shrinkage."""
    def rates(group, take, prior):
        n = np.bincount(group[take], minlength=len(prior))
        total = np.column_stack([np.bincount(group[take], weights=y[take], minlength=len(prior))
                                 for y in labels.T])
        return (total + 12 * prior) / (n[:, None] + 12)

    has = image >= 0
    group = 2 * cells + has
    parent = rates(group, train, np.tile(labels[train].mean(axis=0), (16, 1)))
    p = parent[group[query]]
    child = 2 * group + image
    detail = rates(child, train & has, np.repeat(parent, 2, axis=0))
    q = p.copy()
    seen = query & has
    q[has[query]] = detail[child[seen]]
    return p, q


def weights(p, q, labels, has):
    """Fit ordinary and worst-case blends on earlier out-of-time predictions."""
    require(p.shape == q.shape == labels.shape == (len(has), 3) and has.dtype == bool
            and np.array_equal(p[~has], q[~has]))
    cumulative(p)
    cumulative(q)
    resolved = np.isfinite(labels).all(axis=1)
    require(np.isnan(labels[~resolved]).all() and np.isin(labels[resolved], [0., 1.]).all())
    cumulative(labels[resolved])
    if np.count_nonzero(resolved & has) < 100:
        return np.zeros(2)
    d = q - p
    a = np.mean(d * d, axis=1)
    b = np.empty(len(a))
    b[resolved] = np.mean(d[resolved] * (p[resolved] - labels[resolved]), axis=1)
    # A filing has one consistent trajectory across deadlines. Maximize
    # the paired loss difference, never the two arms' losses separately.
    b[~resolved] = np.max([np.mean(d[~resolved] * (p[~resolved] - y), axis=1)
                           for y in OUTCOMES], axis=0)
    w = np.clip([-b[resolved].sum() / (1 + a[resolved].sum()),
                 -b.sum() / (1 + a.sum())], 0., 1.)
    # The reference lies in the convex hull of the four label trajectories.
    # Its worst-case linear term cannot be negative for an unresolved row.
    require((b[~resolved] >= -1.e-12).all() and w[1] <= w[0] + 1.e-12)
    return w


def walk(h):
    """Issue Monday forecasts and retain the four matched test arms in memory."""
    n = len(h.opened)
    require(n == STOP * 7 * 64 and h.context.shape == h.image.shape == (n,)
            and h.outcome.shape == (n, 3) and np.isin(h.image, [-1, 0, 1]).all()
            and np.isin(h.context, np.arange(8)).all())
    block = h.opened // WEEK
    require(np.array_equal(block, np.repeat(np.arange(STOP), 7 * 64)))
    resolved = np.isfinite(h.outcome).all(axis=1)
    require(np.isnan(h.outcome[~resolved]).all() and np.isin(h.outcome[resolved], [0., 1.]).all())
    cumulative(h.outcome[resolved])
    p = np.full((n, 3), np.nan)
    q = np.full_like(p, np.nan)
    mixtures = []
    forecasts = []
    for week in range(START, STOP):
        mature = h.opened + WEEK < week * WEEK
        train = mature & resolved
        query = block == week
        require(train.any() and not (mature & query).any() and np.isnan(p[query]).all())
        p[query], q[query] = estimate(h.context, h.image, h.outcome, train, query)
        if week >= TEST:
            issued = mature & (block >= START)
            w = weights(p[issued], q[issued], h.outcome[issued], h.image[issued] >= 0)
            mixtures.append(w)
            moved = q[query] - p[query]
            forecasts.append(np.stack([p[query], q[query], *(p[query] + t * moved for t in w)], axis=1))
    panel = np.concatenate(forecasts)
    require(panel.shape == ((STOP - TEST) * 7 * 64, len(ARMS), 3))
    cumulative(panel)
    missing = panel[h.image[block >= TEST] < 0]
    require((missing == missing[:, :1]).all())
    return panel, np.asarray(mixtures)


def replicate(seed):
    """Score every original test filing, even for deliberately hidden labels."""
    pop = generate(seed)
    truth = pop.truth[pop.opened >= TEST * WEEK]
    results = []
    for world in WORLDS:
        h = observe(pop, world)
        panel, mix = walk(h)
        if world == "stable":
            stable, original = panel, h
        if world == "duplicate stress":
            require(np.array_equal(h.image, original.image) and np.array_equal(panel, stable))
        if world == "outage":
            require((h.image[pop.opened >= TEST * WEEK] < 0).all() and (panel == panel[:, :1]).all())
        loss = ((panel - truth[:, None, :]) ** 2).mean(axis=(0, 2))
        words = np.floor(10 * panel[:, :, 2] + .5)
        changed = np.mean(words[:, 0] != words[:, 3])
        results.append(np.r_[loss, changed, mix.mean(axis=0)])
    return np.asarray(results)


def evaluate():
    rows = np.stack([replicate(seed) for seed in SEEDS])
    require(rows.shape == (32, 6, 7) and np.isfinite(rows).all())
    return rows


def summary(rows):
    require(rows.shape == (32, 6, 7) and np.isfinite(rows).all())
    lines = ["Generated filings only. Lower Brier is better.",
             "Changed measures rounded weekly forecasts that differ between Robust and Text.",
             "Scenario            Text      Full  Ordinary    Robust  Changed  w-ord  w-rob"]
    for world, r in zip(WORLDS, rows.mean(axis=0)):
        lines.append(f"{world:17} {r[0]:8.5f} {r[1]:8.5f} {r[2]:8.5f} {r[3]:8.5f}"
                     f" {r[4]:7.1%} {r[5]:6.3f} {r[6]:6.3f}")
    lines.append("Paired robust minus comparator. Intervals describe 32 independent simulated populations.")
    passed = True
    for world, control, margin in TESTS:
        sample = rows[:, WORLDS.index(world)]
        delta = sample[:, ARMS.index("conservative")] - sample[:, ARMS.index(control)]
        mean = delta.mean()
        half = 2.70 * delta.std(ddof=1) / np.sqrt(len(delta))
        status = "PASS" if mean + half < margin else "MISS"
        passed = passed and status == "PASS"
        lines.append(f"{world:16} vs {control:8} {mean:+.6f} [{mean-half:+.6f}, {mean+half:+.6f}]"
                     f"  upper < {margin:+.4f}  {status}")
    lines.append("All four simulation criteria passed." if passed else "The method missed a simulation criterion.")
    lines.append("This exercise provides no evidence of resident accuracy.")
    return "\n".join(lines)


def main(args):
    if args not in ([], ["--verify"]):
        print("Use no arguments or --verify.")
        return 2
    report = summary(evaluate())
    if args:
        print("Verified cohort, curve, duplicate and outage invariants. Performance tests are separate.")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
