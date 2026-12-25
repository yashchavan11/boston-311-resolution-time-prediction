"""D4 public constraints and invented arithmetic only. No pilot, cache or historical labels."""
from __future__ import annotations

import itertools
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import Bounds, LinearConstraint, milp

from benchmarks.resident_display import beta_coverage as d4, beta_coverage_certificate as proof
from benchmarks.resident_display import beta_coverage_run as runner, bounds as b, certificate as d2
from benchmarks.resident_display.reference import GuardError


def check(ok):
    # Never include proposed allocations in a test failure.
    if not ok:
        raise AssertionError("Public certificate disagreement")


@pytest.fixture(scope="module")
def feasible():
    return proof.preflight()


def test_invented_exact_ties_and_unknown_contributions_are_bounded():
    for total in (200, 237, 600, 1501, b.ALL):
        for low in range(11, total-11, max(1, total//50)):
            for high in (low, low+1, total-11):
                band = d4.quantize(low, high, total)
                assert band.lo % 5 == band.hi % 5 == 0
                assert band.lo * total < 100 * low <= (band.lo + 5) * total
                assert (band.hi - 5) * total <= 100 * high < band.hi * total
    assert d4.quantize(40, 40, 200) == b.Range(15, 25)
    assert not proof.valid_band(d4.quantize(40, 50, 200))
    with pytest.raises(GuardError):
        d4.quantize(100, 99, 200)


def test_each_public_branch_has_a_checked_witness_or_is_rejected(feasible):
    cov, grade = proof.public_bands()
    check(d2.certified(cov, grade) and proof.certified(cov, grade, None))
    check(b.Range(0, 5) in feasible and b.Range(0, 10) in feasible)
    check(b.Range(70, 75) not in feasible and not proof.preserves_prior(b.Range(70, 75)))
    for band in feasible:
        check(proof.valid_band(band) and proof.certified(cov, grade, band))


def _independent_checks(point, band):
    """Check the joint integer allocation by direct arithmetic, independent of the LP."""
    m = len(d2.VARIABLES)
    v = dict(zip(d2.VARIABLES, point[:m]))
    issued = v["d"] + v["x"] + v["f"]
    low, high, kept, lost, joint_t, joint_d, joint_x = point[m:m+7]
    check(11 <= low <= lost <= high and kept >= 11 and low + kept >= 200)
    check(lost + kept <= issued <= high + kept <= b.INITIAL)
    if band is None:
        check(100*(high-low) > b.ALL*10)
    else:
        check(d4.quantize(low, high, b.ALL) == band)

    def outcomes(n, hit, late, by, together):
        result = [together, hit-together, by-together, late, n - hit - by - late + together]
        check(sum(result) == n and result[0]+result[1] == hit and result[0]+result[2] == by)
        return result

    hit, late, by = [round(b.TRASH * b.TRASH_RATES[k]) for k in b.CRITERIA]
    fast = round(b.FAST * b.FAST_RATE)
    traditional = outcomes(b.TRASH, hit, late, by, joint_t) + [fast, b.FAST-fast]
    traditional += outcomes(v["q5"] - b.TRASH - b.FAST, v["hit5"] - hit - fast, v["late5"] - late,
                            v["by5"] - by - fast, joint_d) + [v["d"] - v["q5"]]
    moved = outcomes(v["qx"], v["hitx"], v["latex"], v["byx"], joint_x) + [v["x"]-v["qx"]]
    stable = []
    for n, share in b.PHRASES.values():
        yes = round(n * share)
        stable.extend([yes, n-yes])
    stable.append(v["f"] - sum(stable))
    cells = traditional + moved + stable
    k = m + 7
    losses = point[k:k+len(cells)-1]
    k += len(losses)
    losses = [*losses, lost-sum(losses)]
    check(sum(cells) == issued and all(11 <= w <= n-11 for n, w in zip(cells, losses)))
    recent_w = point[k:k+3]
    offset = 0
    for kind, group, newly in zip("dxf", [traditional, moved, stable], recent_w):
        count = sum(losses[offset:offset + len(group)])
        offset += len(group)
        recent = v["overlap_" + kind]
        check(11 <= newly <= recent-11 and 11 <= count-newly <= sum(group)-recent-11)

    # Recover the original pair of pre-recent cumulative coordinates by
    # integer addition/subtraction. Reapplying the forward map must be exact.
    edge_lost, edge_kept = point[k+3:k+5]
    overlap = sum(v["overlap_"+kind] for kind in "dxf")
    before_a = issued - overlap - edge_lost - edge_kept
    before_w = lost - sum(recent_w) - edge_lost
    check(issued - before_a - (lost - before_w) - (overlap - sum(recent_w)) == edge_kept)
    check(lost - before_w - sum(recent_w) == edge_lost)
    check(min(edge_lost, edge_kept) >= 11)
    check(issued - before_a + v["overlap_n"] <= sum(proof.FOLDS[-2:]) - 11)
    ends = sorted(set(itertools.accumulate(proof.FOLDS)) | {proof.THIRTY, proof.FOURTEEN})
    dim = iter(point[k+5:])
    n0 = a0 = w0 = 0
    for n in ends:
        if n == b.INITIAL:
            a, w = issued, lost
        elif n == sum(proof.FOLDS[:-2]):
            a, w = before_a, before_w
        else:
            a, w = next(dim), next(dim)
        check(11 <= w-w0 <= a-a0-11 and a-a0 <= n-n0-11)
        if n == b.INITIAL:
            check(11 <= sum(recent_w) - (w-w0) <= overlap - (a-a0) - 11)
        n0, a0, w0 = n, a, w
    check(next(dim, None) is None)


@pytest.mark.parametrize("band", [None, b.Range(0, 5), b.Range(0, 10), b.Range(10, 20)])
def test_an_independent_integer_center_and_worst_corner_for_every_inequality(band):
    cov, grade = proof.public_bands()
    a, rhs = proof.constraints(cov, grade, band)
    prior, prior_rhs = d2.constraints(cov, grade)
    check(np.array_equal(a[:len(prior), :prior.shape[1]], prior))
    check(not a[:len(prior), prior.shape[1]:].any())
    check(np.array_equal(rhs[:len(prior_rhs)], prior_rhs))
    n = a.shape[1]
    solution = milp(np.zeros(n), integrality=np.ones(n), bounds=Bounds(11, b.ALL - 11),
                    constraints=LinearConstraint(a, ub=rhs - 11*np.abs(a).sum(axis=1)))
    check(solution.success)
    center = np.rint(solution.x).astype(np.int64)
    for row in a:
        corner = center + np.where(row >= 0, 11, -11)
        check(np.all(a @ corner <= rhs))
        _independent_checks(corner.tolist(), band)


def test_impossible_correlation_or_overconfident_optimizer_fails(monkeypatch):
    cov, grade = proof.public_bands()
    conflicts = [(pop, policy, kind, b.Range(80, 81) if kind == "duration" else band)
                 for pop, policy, kind, band in cov]
    check(not proof.certified(conflicts, grade, b.Range(0, 5)))
    monkeypatch.setattr(d2, "interior_box", lambda *args: True)
    monkeypatch.setattr(proof, "linprog", lambda *args, **kwargs: SimpleNamespace(success=True, x=np.array([200., 200.])))
    # A center is feasible, a corner is not.
    assert not proof.exact_box(np.array([[1, -1]], dtype="int64"), np.array([0], dtype="int64"))


def test_only_the_canonical_band_or_an_undifferentiated_refusal_can_be_serialized(feasible):
    for band in (None, b.Range(0, 5), b.Range(0, 10)):
        raw = runner.serialize(band, feasible)
        runner.validate(raw, feasible)
        assert b"requests" not in raw and b"mass" not in raw
    for bad in (b.Range(0, 15), b.Range(1, 6), b.Range(70, 75)):
        with pytest.raises(GuardError):
            runner.serialize(bad, feasible)
    for raw in (b'{"status":"withheld","detail":"unknown"}', b'{"status":"withheld","status":"withheld"}',
                b'{"status":"other"}', b'{"status":"bounded","lower_pp":false,"upper_pp":5}'):
        with pytest.raises(GuardError):
            runner.validate(raw, feasible)
