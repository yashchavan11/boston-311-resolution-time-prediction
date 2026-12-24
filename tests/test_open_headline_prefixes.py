"""Exhaustive O2 prefix tests. No membership or outcome data are read."""
from itertools import product

import numpy as np
import pytest

from benchmarks.open_headline import measure as m, partition as p


def cost(a, y):
    """Integer tenths, derived from the two threshold decisions directly."""
    return sum(t * (1 - y) if a > j else (10 - t) * y for j, t in ((1, 2), (2, 5)))


@pytest.mark.parametrize("a,b,y,required", product((-1, 1, 2, 3), (-1, 1, 2, 3), (-1, 0, 1), (False, True)))
def test_each_partial_label_has_the_sharp_bound_without_additional_observations(a, b, y, required):
    pairs = [] if required else [(0, 0)]
    for left, right, event in product((1, 2, 3), (1, 2, 3), (0, 1)):
        if a in (-1, left) and b in (-1, right) and y in (-1, event):
            pairs.append((cost(left, event) - cost(right, event), cost(right, event)))
    signed, baseline = zip(*pairs)
    assert m.possible_losses(a, b, y, required) == (min(signed), max(signed), min(baseline), max(baseline))


def test_unknown_prefix_retains_all_possibilities_and_known_choice_is_tighter():
    assert m.possible_losses(-1, -1, -1, False) == (-13, 13, 0, 13)
    # Reviewed says usual and the case exited. Simple can never cost more.
    assert m.possible_losses(3, -1, 0, True) == (0, 7, 0, 7)
    # Same label, outcome unresolved. These losses will always cancel.
    assert m.possible_losses(2, 2, -1, True) == (0, 0, 2, 5)


def complete_questions(week):
    yield (1, 0, week)  # no current support
    for reviewed, y, baseline in product((1, 2, 3), (0, 1), (1, 2, 3)):
        yield (1, 1, week, reviewed, y, baseline, 0)
        for a, b in product((1, 2, 3), repeat=2):
            yield (1, 1, week, reviewed, y, baseline, 1, a, b)


def exact_contribution(name, flags, weights):
    """Independent unit contribution to a complete draw, including refusals."""
    if not flags:
        return 0, 0, 0
    included, covered, week, a, event, b, common, aa, bb = (*flags, *([0] * (9 - len(flags))))
    size = 37 * weights[:, week]
    if name in m.COVERAGE:
        return size, size * (covered if name == "supported" else common), 0
    if name in m.BANDS:
        n = size * int(a == m.BANDS[name])
        return n, n * event, 0
    if name != "primary" and not common or not covered:
        return 0, 0, 0
    if name == "common_earlier":
        a, b = aa, bb
    return size, size * (cost(a, event) - cost(b, event)), size * cost(b, event)


@pytest.mark.parametrize("name", m.TESTS)
def test_every_terminal_prefix_bounds_all_week_assignments_and_all_logical_completions(name):
    # Each original week takes the entire weight in one draw. Include irregular
    # weights, equal weights, and fortnightly draws as well. Since a hidden
    # block may split across weeks, its sums are convex combinations of these
    # all-in-one-week assignments. Ratios have strictly positive denominators.
    weights = np.vstack([14 * np.eye(14, dtype=int), np.ones((1, 14), dtype=int), m.draws(1)[:12], m.draws(2)[:12]])
    base = tuple(p.Cell(37, *fields) for week in range(14) for fields in complete_questions(week))
    base_matrix = m.contributions(base, name)
    known = [0, 0, 0]
    for week in range(14):
        for fields in complete_questions(week):
            addition = exact_contribution(name, fields, weights)
            known = [a + b for a, b in zip(known, addition)]

    kinds = ("rate",) if name not in m.PAIRS else ("absolute", "relative")
    intervals = {}
    for fields in [(), *(q for week in range(14) for q in complete_questions(week))]:
        addition = exact_contribution(name, fields, weights)
        n, numerator, comparator = [a + b for a, b in zip(known, addition)]
        # Unknown weeks are tried against every possible placement. For the
        # remaining prefixes the week is known, so one representative week
        # suffices by symmetry, including bunched and zero-multiplicity draws.
        stop = len(fields) + 1 if not fields or fields[2] == 0 else 3
        for prefix_size in range(stop):
            prefix = fields[:prefix_size]
            for kind in kinds:
                if (prefix, kind) not in intervals:
                    cell = p.Cell(37, *prefix)
                    p.verify((cell,))
                    matrix = base_matrix + m.contributions((cell,), name)
                    intervals[prefix, kind] = m.ranges(matrix, weights, kind)
                low, high = intervals[prefix, kind]
                denominator = comparator if kind == "relative" else n * 10 if kind == "absolute" else n
                point = numerator / denominator
                assert np.all(low <= point + 1e-12) and np.all(point <= high + 1e-12)
