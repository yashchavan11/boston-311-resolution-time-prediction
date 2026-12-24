"""O2 measurements from protected cells only. Neither raw outcomes nor case rows enter here."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

from .partition import SMALL, UNKNOWN, verify
from .replay import COST, WEEKS, USUAL, LONGER, UNUSUAL, require

BOOTSTRAPS, SEED = 4000, 20261225
COVERAGE = ("supported", "supported_both")
BANDS = {"usual": USUAL, "longer": LONGER, "much_longer": UNUSUAL}
PAIRS = ("primary", "common_current", "common_earlier")
TESTS = (*COVERAGE, *BANDS, *PAIRS)


@dataclass(frozen=True)
class Envelope:
    """Bounds expressed as integers in percentage points or hundredths of one loss unit."""
    low: int
    high: int
    week_low: int
    week_high: int
    fortnight_low: int
    fortnight_high: int

    def extent(self):
        return min(self.low, self.week_low, self.fortnight_low), max(self.high, self.week_high, self.fortnight_high)


def band_judgment(name, envelope):
    """Judge printed outer bounds only. The exact ordinary/long decision has strict lower edges."""
    low, high = envelope.extent()
    if name in PAIRS:
        return "reviewed_lower" if high < 0 else "simple_lower" if low > 0 else "unresolved"
    if name in BANDS:
        bottom, top = {"usual": (50, 100), "longer": (20, 50), "much_longer": (-1, 20)}[name]
        if low > bottom and high <= top:
            return "within_band"
        if high <= bottom:
            return "below_band"
        if low > top:
            return "above_band"
        return "unresolved"
    require(name in COVERAGE, "Unregistered decision")
    return "descriptive"


def draws(width):
    require(width in (1, 2), "Unknown resampling clock")
    n = WEEKS // width
    rng = np.random.Generator(np.random.PCG64(SEED))
    sampled = rng.integers(0, n, size=(BOOTSTRAPS, n))
    weights = np.zeros((BOOTSTRAPS, n), dtype=np.int16)
    np.add.at(weights, (np.arange(BOOTSTRAPS)[:, None], sampled), 1)
    return np.repeat(weights, width, axis=1)


# Bounds on denominators, binary successes and failures, signed contributions
# and comparator loss. Loss quantities are in exact integer tenths here.
WIDTH = 10
N_MIN, N_MAX, YES, NO, MIN_POS, MIN_NEG, MAX_POS, MAX_NEG, BASE_MIN, BASE_MAX = range(WIDTH)


@lru_cache(maxsize=96)
def possible_losses(a, b, y, required):
    """Enumerate only logical completions of already certified decisions.

    No counts, forecasts or unreleased labels enter this function. The
    comparator and reviewed decision must share the same survival outcome.
    Membership in the common comparison can itself still be unresolved.
    """
    choices = (1, 2, 3)
    require(a in (UNKNOWN, *choices) and b in (UNKNOWN, *choices) and y in (UNKNOWN, 0, 1),
            "Invalid partial label")
    deltas, simple = ([] if required else [0]), ([] if required else [0])
    for status in ((0, 1) if y == UNKNOWN else (y,)):
        for benchmark in (choices if b == UNKNOWN else (b,)):
            cost = int(COST[benchmark, status])
            simple.append(cost)
            for reviewed in (choices if a == UNKNOWN else (a,)):
                deltas.append(int(COST[reviewed, status]) - cost)
    return min(deltas), max(deltas), min(simple), max(simple)


def contributions(cells, name):
    require(name in TESTS, "Unregistered measure")
    matrix = np.zeros((WEEKS + 1, WIDTH), dtype=np.int64)
    for cell in cells:
        current = cell.covered
        common = 0 if current == 0 else cell.common
        answer = UNKNOWN
        if name in COVERAGE:
            member = cell.included
            answer = current if name == "supported" else common
        elif name in BANDS:
            member = 0 if current == 0 else UNKNOWN if cell.reviewed == UNKNOWN else int(cell.reviewed == BANDS[name])
            answer = cell.survived
        else:
            member = current if name == "primary" else common
        if member == 0:
            continue
        tally = matrix[cell.week]  # -1 is the single opaque timing row
        n = cell.size
        tally[N_MAX] += n
        if member == 1:
            tally[N_MIN] += n
            if answer == 1:
                tally[YES] += n
            elif answer == 0:
                tally[NO] += n
        if name not in PAIRS:
            continue
        a, b = (cell.earlier, cell.earlier_simple) if name == "common_earlier" else (cell.reviewed, cell.simple)
        lo, hi, min_base, max_base = possible_losses(a, b, cell.survived, member == 1)
        # Keep signs separate before weighting. A time-opaque group could
        # place negative contributions in the most heavily sampled week.
        tally[MIN_POS if lo >= 0 else MIN_NEG] += lo * n
        tally[MAX_POS if hi >= 0 else MAX_NEG] += hi * n
        tally[BASE_MIN] += min_base * n
        tally[BASE_MAX] += max_base * n
    return matrix


def adequate(matrix):
    if matrix[:, N_MIN].sum() < 500:
        return False
    for width, required in ((1, 8), (2, 4)):
        bins = matrix[:WEEKS].reshape(-1, width, matrix.shape[1]).sum(axis=1)
        active = (bins[:, N_MAX] > 0) | (matrix[-1, N_MAX] > 0)
        if np.count_nonzero(bins[:, N_MIN]) < required or np.any(bins[active, N_MIN] < SMALL):
            return False
    return True


def weighted(matrix, weights):
    """Each unresolved time can land in any block, from the smallest to the largest multiplicity."""
    require(weights.ndim == 2 and weights.shape[1] == WEEKS and (weights >= 0).all(), "Invalid paired weights")
    known = weights @ matrix[:WEEKS]
    low = known + weights.min(axis=1, keepdims=True) * matrix[-1]
    high = known + weights.max(axis=1, keepdims=True) * matrix[-1]
    return low, high


def ranges(matrix, weights, kind):
    """Propagate membership, value and time uncertainty before taking any quantile."""
    low, high = weighted(matrix, weights)
    if np.any(low[:, N_MIN] <= 0):
        return None
    if kind == "rate":
        # A guaranteed success has one weight in the numerator and the
        # denominator. Weight those successes least and everything else
        # most, then reverse the roles of successes and failures.
        possible_yes = high[:, N_MAX] - high[:, NO]
        possible_no = high[:, N_MAX] - high[:, YES]
        return low[:, YES] / (low[:, YES] + possible_no), possible_yes / (low[:, NO] + possible_yes)
    require(kind in ("absolute", "relative"), "Unknown paired scale")
    delta_min = low[:, MIN_POS] + high[:, MIN_NEG]
    delta_max = high[:, MAX_POS] + low[:, MAX_NEG]
    if kind == "absolute":
        denom_min, denom_max = 10 * low[:, N_MIN], 10 * high[:, N_MAX]
    else:
        denom_min, denom_max = low[:, BASE_MIN], high[:, BASE_MAX]
        if (denom_min <= 0).any():
            return None
    lower = np.minimum(delta_min / denom_min, delta_min / denom_max)
    upper = np.maximum(delta_max / denom_min, delta_max / denom_max)
    if kind == "absolute":
        return np.maximum(lower, -1.3), np.minimum(upper, 1.3)
    return np.maximum(lower, -1.0), upper


def _outer(left, right, kind):
    require(math.isfinite(left) and math.isfinite(right) and left <= right, "Invalid uncertainty envelope")
    # Strictly outward at exact grid ties. Rates cannot escape [0, 100].
    lo = math.floor(np.nextafter(100 * left, -np.inf))
    hi = math.ceil(np.nextafter(100 * right, np.inf))
    if kind == "rate":
        return max(0, lo), min(100, hi)
    if kind == "absolute":
        return max(-130, lo), min(130, hi)
    return max(-100, lo), hi


def estimate(matrix, kind, calendars):
    if not adequate(matrix):
        return None
    if kind == "rate" and (matrix[:, YES].sum() < SMALL or matrix[:, NO].sum() < SMALL):
        return None
    point = ranges(matrix, np.ones((1, WEEKS), dtype=int), kind)
    if point is None:
        return None
    limits = list(_outer(point[0][0], point[1][0], kind))
    for weights in calendars:
        band = ranges(matrix, weights, kind)
        if band is None:
            return None  # Do not drop any bootstrap draws.
        bounds = np.quantile(band[0], 0.025, method="lower"), np.quantile(band[1], 0.975, method="higher")
        limits.extend(_outer(*bounds, kind))
    return Envelope(*limits)


def assess(cells):
    verify(cells)
    calendars = (draws(1), draws(2))
    metrics = {}
    for name in TESTS:
        tally = contributions(cells, name)
        kinds = ("absolute", "relative") if name in PAIRS else ("rate",)
        for kind in kinds:
            result = estimate(tally, kind, calendars)
            if result is None:
                break
            metrics[name, kind] = result
    return metrics
