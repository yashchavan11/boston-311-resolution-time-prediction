"""D4 public-only arithmetic. No cohort, predictions or private totals are inputs.

Keep D2's original inequalities. Construct one sufficient, simultaneous
integer witness for the new overlaps. Separately check that every earlier
allocation can still be extended in the public count model. No optimization
of any historical cell is permitted. A proposed center never leaves here.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from . import bounds as b, certificate as d2, run as d1
from .disclosure import MINIMUM
from .reference import require

PRIOR_DIGEST = "8caf1c7d25bf0d998e160c7b17ab6ec6e0628de888dcb892656f5b4481566bb9"
STEP, WIDTH, RADIUS = 5, 10, 11
# Published percentages only. The serialization and source are pinned again
# at admission. No omitted table, private support or forecast enters the box.
_COVERAGE = (
    ("all_mature", "five", ((18, 20), (52, 57), (26, 31))),
    ("all_mature", "six", ((22, 27), (48, 51), (26, 31))),
    ("initial_support", "five", ((23, 25), (66, 71), (7, 12))),
    ("initial_support", "six", ((28, 33), (61, 63), (7, 12))),
    ("after_restriction", "five", ((23, 27), (66, 74), (6, 9))),
    ("after_restriction", "six", ((28, 35), (61, 66), (6, 9))),
    ("last_28_days_after_restriction", "five", ((22, 24), (68, 70), (7, 8))),
)
_DURATION = (("five", ((52, 60), (12, 20), (48, 56))), ("six", ((52, 60), (12, 20), (48, 54))))
# Public M1 two-week supports, and cumulative 30- and 14-day supports.
FOLDS = (6429, 7015, 7821, 5993, 5532, 4987, 5333, 2717)
THIRTY, FOURTEEN = 37203, 43110


def _registered():
    coverage = [(pop, policy, kind, b.Range(*pair)) for pop, policy, periods in _COVERAGE
                for kind, pair in zip(d2.COVERAGE, periods)]
    duration = [(policy, kind, b.Range(*pair)) for policy, periods in _DURATION
                for kind, pair in zip(b.CRITERIA, periods)]
    return coverage, duration


def public_bands():
    coverage, duration = _registered()
    require(d1.digest(d2.serialize(coverage, duration)) == PRIOR_DIGEST, "D2 constraints changed")
    return coverage, duration


def valid_band(band):
    return (type(band) is b.Range and 0 <= band.lo < band.hi <= 100
            and band.lo % STEP == band.hi % STEP == 0 and band.hi - band.lo <= WIDTH)


def preserves_prior(band):
    """Sufficient extension for every D2 count allocation, not only one fitted center.

    For any ordinary numerical set A, assign L guaranteed losses, H-L
    unresolved opportunities, A-H known retentions and any W in [L,H].
    All existing subsets inherit intersections with those assignments and
    retain their old totals. This is an existence proof for the count model.
    The separate row-level machinery enforces the actual indivisible blocks.
    """
    if band is None:
        # Withholding is also feasible for every old allocation, e.g. all
        # numerical blocks opaque. No reason for withholding is released.
        return True
    if not valid_band(band):
        return False
    # Use one published lower endpoint only. Do not tighten any older band.
    minimum_a = (69 * b.ALL + 99) // 100
    lower = max(MINIMUM, band.lo * b.ALL // 100 + 1)
    upper = min((band.hi * b.ALL - 1) // 100, minimum_a - MINIMUM)
    return (lower <= upper and 100 * lower <= (band.lo + STEP) * b.ALL
            and (band.hi - STEP) * b.ALL <= 100 * upper < band.hi * b.ALL
            and minimum_a - upper >= MINIMUM and lower + minimum_a - upper >= 200)


def constraints(coverage, duration, band):
    """Combine D2 with disjoint numerical leaves, marginal overlaps and complements.

    The witness uses D2's hypothetical arrangement with distinct released
    duration groups and all released phrase groups in unchanged frequencies.
    The time and recent membership labels can be assigned within each loss
    and retention stratum without inspecting any historical memberships.
    """
    require(band is None or valid_band(band), "Invalid candidate band")
    a, rhs = d2.constraints(coverage, duration)
    # Calendar prefixes preserve the exact old fold and maturity margins.
    ends = sorted(set(np.cumsum(FOLDS).tolist()) | {THIRTY, FOURTEEN})
    require(sum(FOLDS) == b.INITIAL and sum(FOLDS[:-1]) == FOURTEEN and ends[-1] == b.INITIAL,
            "Prior support calendar changed")
    # Each duration has five possible mutually exclusive scored outcomes.
    # Add an unscored residual for each policy, two literal under-hour
    # outcomes, and two outcomes for each released weekly phrase.
    n_atoms = 3 * 5 + 2 + 2 + 2 * len(b.PHRASES)
    prior_end = sum(FOLDS[:-2])
    names = (*d2.VARIABLES, "L", "H", "R", "W", "joint_trash", "joint_d", "joint_x",
             *(f"loss_{i}" for i in range(n_atoms)), "recent_d", "recent_x", "recent_f",
             "boundary_lost", "boundary_kept",
             *(f"{key}_{i}" for i, end in enumerate(ends[:-1]) if end != prior_end for key in ("issued", "lost")))
    vectors = np.eye(len(names) + 1, dtype=np.int64)
    v, one = dict(zip(names, vectors[:-1])), vectors[-1]
    clauses = []

    def at_least(expr, minimum=0):
        clauses.append(expr - minimum * one)

    def split(size, lost):
        at_least(lost, MINIMUM)
        at_least(size - lost, MINIMUM)

    d, x, f = (v[k] for k in "dxf")
    ordinary = d + x + f
    low, high, retained, lost = (v[k] for k in ("L", "H", "R", "W"))
    at_least(low, MINIMUM)
    at_least(retained, MINIMUM)
    at_least(low + retained, 200)
    # An unresolved row can be a loss, a retention or nonnumerical.
    for part in (lost - low, ordinary - lost - retained, high + retained - ordinary,
                 b.INITIAL * one - high - retained):
        at_least(part, MINIMUM)
    if band is None:
        # A sufficient independent witness on the withholding branch.
        at_least(100 * (high - low) - WIDTH * b.ALL * one, 1)
    else:
        at_least(100 * low - band.lo * b.ALL * one, 1)
        at_least((band.lo + STEP) * b.ALL * one - 100 * low)
        at_least(100 * high - (band.hi - STEP) * b.ALL * one)
        at_least(band.hi * b.ALL * one - 100 * high, 1)

    def outcomes(total, hit, late, by, joint):
        # Late is disjoint from both hits and by-D events. Their intersection
        # is otherwise free. All five cells sum exactly to the parent.
        return [joint, hit - joint, by - joint, late, total - hit - by - late + joint]

    hit, late, by = (d2._known_part(b.TRASH, b.TRASH_RATES[k]) * one for k in b.CRITERIA)
    fast = d2._known_part(b.FAST, b.FAST_RATE) * one
    atoms_d = outcomes(b.TRASH * one, hit, late, by, v["joint_trash"])
    atoms_d += [fast, b.FAST * one - fast]
    atoms_d += outcomes(v["q5"] - (b.TRASH + b.FAST) * one, v["hit5"] - hit - fast, v["late5"] - late,
                        v["by5"] - by - fast, v["joint_d"])
    atoms_d += [d - v["q5"]]
    atoms_x = outcomes(v["qx"], v["hitx"], v["latex"], v["byx"], v["joint_x"]) + [x - v["qx"]]
    atoms_f = []
    for size, rate in b.PHRASES.values():
        yes = d2._known_part(size, rate)
        atoms_f.extend((yes * one, (size - yes) * one))
    atoms = atoms_d + atoms_x + atoms_f
    require(len(atoms) == n_atoms and np.array_equal(sum(atoms_d), d) and np.array_equal(sum(atoms_x), x),
            "Invalid outcome partition")
    losses = [v[f"loss_{i}"] for i in range(n_atoms)]
    for size, count in zip(atoms, losses):
        split(size, count)
    split(ordinary - sum(atoms), lost - sum(losses))
    lost_d = sum(losses[:len(atoms_d)])
    lost_x = sum(losses[len(atoms_d):len(atoms_d) + len(atoms_x)])
    current = (d, x, f)
    loss = (lost_d, lost_x, lost - lost_d - lost_x)
    recent = [v["overlap_" + k] for k in "dxf"]
    recent_loss = [v["recent_" + k] for k in "dxf"]
    for size, count, overlap, inside in zip(current, loss, recent, recent_loss):
        split(overlap, inside)
        split(size - overlap, count - inside)

    # Cumulative support totals are fixed. The last two folds alone can
    # overlap the recent window, and its final full mature fold is inside.
    prev_n, prev_a, prev_w = 0, 0 * one, 0 * one
    pieces = []
    for i, end in enumerate(ends):
        if end == prior_end:
            # With all other coordinates fixed, let a,w be the two old
            # prefix coordinates. Edge losses are W - recent losses - w.
            # Edge retentions are A - recent issues - a - edge losses.
            # The map (a,w) -> (edge losses, edge retentions) has matrix
            # [[0,-1],[-1,1]], determinant -1. These inverse equations keep
            # precisely the same integer points and all old projections.
            # The witness varies the residuals directly, retaining radius
            # 11 for these and every other independent count. Any nonconstant
            # integer contrast still has at least 23 possible values.
            a_end = ordinary - sum(recent) - v["boundary_lost"] - v["boundary_kept"]
            w_end = lost - sum(recent_loss) - v["boundary_lost"]
        else:
            a_end = ordinary if end == b.INITIAL else v[f"issued_{i}"]
            w_end = lost if end == b.INITIAL else v[f"lost_{i}"]
        issued, dropped = a_end - prev_a, w_end - prev_w
        split(issued, dropped)
        at_least((end - prev_n) * one - issued, MINIMUM)
        pieces.append((issued, dropped))
        prev_n, prev_a, prev_w = end, a_end, w_end
    last_a, last_w = pieces[-1]
    after_a, after_w = (sum(pair[i] for pair in pieces[-2:]) for i in (0, 1))
    split(sum(recent) - last_a, sum(recent_loss) - last_w)
    split(after_a - sum(recent), after_w - sum(recent_loss))
    at_least(sum(FOLDS[-2:]) * one - after_a - v["overlap_n"], MINIMUM)
    extra = np.stack(clauses)
    return (np.vstack([np.pad(a, ((0, 0), (0, len(names)-a.shape[1]))), -extra[:, :-1]]),
            np.concatenate([rhs, extra[:, -1]]))


def exact_box(a, rhs):
    """Require the D2 check and independently verify every worst corner with Python integers."""
    if not d2.interior_box(a, rhs):
        return False
    # A different objective can propose another witness. Integer arithmetic,
    # not optimizer tolerance or the proposed center, decides the certificate.
    norm = np.abs(a).sum(axis=1)
    fit = linprog(np.ones(a.shape[1]), A_ub=a, b_ub=rhs - (RADIUS + .5) * norm,
                  bounds=(RADIUS + .5, b.ALL - RADIUS - .5), method="highs", options={"disp": False})
    if not fit.success or np.shape(fit.x) != (a.shape[1],) or not np.isfinite(fit.x).all():
        return False
    center = [round(float(x)) for x in fit.x]
    if not all(RADIUS <= x <= b.ALL - RADIUS for x in center):
        return False
    for row, upper in zip(a.tolist(), rhs.tolist()):
        # Every affine inequality is maximized at the sign-selected corner.
        if sum(k * (x + RADIUS if k >= 0 else x - RADIUS) for k, x in zip(row, center)) > upper:
            return False
    return True


def certified(coverage, duration, band):
    return ((coverage, duration) == _registered() and preserves_prior(band)
            and exact_box(*constraints(coverage, duration, band)))


def preflight():
    """Use public constraints only. Check the withheld branch before any new measurement."""
    cov, grade = public_bands()
    require(certified(cov, grade, None), "No safe withholding certificate")
    feasible = frozenset(b.Range(lo, lo + width) for lo in range(0, 100, STEP)
                         for width in (STEP, WIDTH) if lo + width <= 100
                         and certified(cov, grade, b.Range(lo, lo + width)))
    require(feasible, "No possible public certificate")
    return feasible
