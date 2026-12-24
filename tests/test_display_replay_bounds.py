"""D2 privacy and arithmetic tests use only invented choices and public constraints."""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from benchmarks.resident_display import bounds, certificate, d2
from benchmarks.resident_display.bounds import Range
from benchmarks.resident_display.reference import GuardError, WITHHELD
from benchmarks.resident_display.replay import Cases, Shown, DURATION, FREQUENCY, NO_NUMBER


def test_previous_tiny_intersections_are_never_inspected():
    def forbidden(_):
        raise AssertionError("An opaque decision was inspected")
    assert bounds.split_block(np.arange(10), forbidden) is None
    packet, = bounds.labels(np.arange(10), bounds.CATEGORIES, "GDXF", {"G": forbidden})
    assert packet.sealed and packet.possible == bounds.CATEGORIES


@pytest.mark.parametrize("k", [1, 10, 90, 99])
def test_new_small_numerator_or_complement_is_opaque(k):
    rows = np.arange(100)
    def forbidden(_):
        raise AssertionError("A later refinement used a sealed block")
    packet, = bounds.labels(rows, bounds.CATEGORIES, "GDXF", {"G": lambda r: r < k, "D": forbidden})
    assert packet.sealed and packet.possible == bounds.CATEGORIES
    assert bounds.count([packet], np.ones(100, bool), "G") == Range(0, 100)


def test_later_suppression_cannot_undo_an_earlier_safe_split():
    groups = list(bounds.labels(np.arange(100), bounds.CATEGORIES, "GDXF",
                                {"G": lambda r: r < 45, "D": lambda r: r < 50}))
    assert len(groups) == 2 and not groups[0].sealed and groups[1].sealed
    assert bounds.count(groups, np.ones(100, bool), "G") == Range(45, 45)
    assert bounds.count(groups, np.ones(100, bool), "D") == Range(0, 55)


@pytest.mark.parametrize("m", [0, 11, 50, 89, 100])
def test_only_entire_safe_children_are_ever_retained(m):
    yes, no = bounds.split_block(np.arange(100), lambda r: r < m)
    assert len(yes) == m and len(no) == 100 - m
    assert np.array_equal(np.union1d(yes, no), np.arange(100))


@pytest.mark.parametrize("step", [1, 2])
def test_outward_grid_contains_exact_boundaries_and_ambiguity(step):
    for n in (200, 231, 1000, 12345):
        for low in range(0, n + 1, max(n // 17, 1)):
            for high in (low, min(n, low + 12), n):
                band = bounds.percent(Range(low, high), Range(n, n), step)
                assert band.lo * n <= 100 * low <= 100 * high <= band.hi * n
                assert band.lo < band.hi and band.lo % step == band.hi % step == 0
                possible = band.count(n)
                assert possible.lo <= low and possible.hi >= high
    assert bounds.percent(Range(100, 100), Range(200, 200), step) == Range(50 - step, 50 + step)


def test_direct_narrow_contrast_fails_even_for_an_optimistic_solver(monkeypatch):
    # The proposed center is checked with integer arithmetic, independently of solver messages.
    from types import SimpleNamespace
    monkeypatch.setattr(certificate, "linprog", lambda *args, **kwargs: SimpleNamespace(success=True, x=np.array([50.0])))
    assert not certificate.interior_box(np.array([[1], [-1]], dtype=np.int64), np.array([59, -41], dtype=np.int64))
    assert certificate.interior_box(np.array([[1], [-1]], dtype=np.int64), np.array([61, -39], dtype=np.int64))


def test_overlap_constraint_visible_only_in_combination_rejects_entire_family():
    a = [("all_mature", "five", "duration", Range(15, 16))]
    b = [("initial_support", "five", "duration", Range(17, 18))]
    assert certificate.certified(a, []) and certificate.certified(b, [])
    assert not certificate.certified(a + b, [])
    assert certificate.accepted(a + b, []) == ([], [])
    with pytest.raises(GuardError):
        certificate.serialize(a + b, [])


def test_recent_policy_link_protects_the_difference_from_a_public_total():
    # This forces the moved cases to zero or contradicts the old total.
    assert not certificate.certified([("last_28_days_after_restriction", "five", "duration", Range(28, 30))], [])


def test_duration_and_coverage_must_be_jointly_feasible():
    # A hypothetical huge drop in hit rate cannot come from a near-identical policy by itself.
    a = [("initial_support", "five", "duration", Range(52, 54)),
         ("initial_support", "six", "duration", Range(53, 54))]
    b = [("five", "within_factor_two", Range(82, 86)), ("six", "within_factor_two", Range(8, 10))]
    assert certificate.certified(a, []) and not certificate.certified(a, b)
    assert certificate.accepted(a, b) == (a, [])


@pytest.mark.parametrize("row", [
    ("other", "five", "duration", Range(10, 30)),
    ("all_mature", "other", "duration", Range(10, 30)),
    ("all_mature", "five", "unreviewed", Range(10, 30)),
    ("all_mature", "five", "duration", Range(-1, 30)),
    ("all_mature", "five", "duration", Range(10, 10)),
])
def test_unknown_fields_and_intervals_fail_closed(row):
    with pytest.raises(GuardError):
        certificate.certified([row], [])


def test_extra_metadata_is_rejected_even_if_all_existing_fields_are_valid():
    meta = dict(d2.META, implementation="e" * 40, script_sha256="f" * 64, payload_sha256="c" * 64, run_utc="20261224T220000Z")
    assert json.loads(d2.metadata(meta)) == meta
    with pytest.raises(GuardError):
        d2.metadata(dict(meta, unexpected=0))


def invented():
    """Arbitrary synthetic assignments with the public cohort sizes. No source data."""
    n = 63_012
    codes = np.full(n, "N")
    recent = np.zeros(n, bool)
    status = np.full(n, "unsupported", object)
    cursor, tail = 0, bounds.ALL
    # Invented memberships with overlap across the mature and 28-day periods.
    for key, size, inside, future in [
        ("D", 11400, 1930, 930), ("X", 3600, 530, 70), ("F", 26100, 4980, 2965),
        ("G", 2800, 0, 0), ("N", 1927, 460, 499),
    ]:
        codes[cursor:cursor + size] = key
        recent[cursor:cursor + inside] = True
        status[cursor:cursor + size] = "supported"
        codes[tail:tail + future] = key
        recent[tail:tail + future] = True
        status[tail:tail + future] = "supported"
        cursor += size
        tail += future
    observed = np.where(np.arange(n) < bounds.ALL, 720.0, 24.0)
    closed = np.resize([0.25, 0.9, 1.6, 2.5, np.inf], n)
    cases = Cases(np.where(codes == "G", WITHHELD, "Invented"), status, np.ones((n, 5), bool),
                  closed, observed, recent, np.arange(n) % 16)
    def answer(labels):
        display = np.where(np.isin(codes, list(labels)), DURATION, np.where(np.isin(codes, ["X", "F"]), FREQUENCY, NO_NUMBER))
        return Shown(display, np.ones(n), np.zeros(n, bool), np.zeros(n, int),
                     np.zeros(n, int), np.zeros(n), np.zeros(n))
    return cases, answer("D"), answer("DX")


def test_whole_block_bounds_contain_synthetic_decisions_and_prevent_small_cells():
    cases, five, six = invented()
    eligible = cases.mature & cases.supported
    recent = cases.recent & cases.allowed
    # Deliberately cut through an existing atom. The exact contribution of this
    # branch must stay hidden and all bounds must still contain the truth.
    prior = [eligible, recent, recent & (six.mode == DURATION), recent & (six.mode == FREQUENCY)]
    prior.append((np.arange(len(eligible)) >= 1925) & (np.arange(len(eligible)) < 2200))
    prior.append(np.arange(len(eligible)) < 7)
    zero = np.zeros(len(eligible), bool)
    blocks = list(bounds.classify(cases, five, six, prior, zero, zero))
    assert any(packet.sealed for packet in blocks)
    assert all(len(packet.rows) >= 11 for packet in blocks if not packet.sealed)
    cov, grade = bounds.coverage(blocks, cases), bounds.duration_bands(blocks, cases, five, six)
    assert len(cov) == 21 and len(grade) == 6
    assert certificate.certified(cov, grade)
    assert set(certificate.serialize(cov, grade)) == {"coverage.csv", "duration.csv"}
    masks = dict(zip(certificate.POPS, (cases.mature, eligible, cases.mature & cases.allowed, recent)))
    for pop, policy, kind, interval in cov:
        shown = five if policy == "five" else six
        mode = {"duration": DURATION, "frequency": FREQUENCY, "no_number": NO_NUMBER}[kind]
        rate = 100 * np.mean(shown.mode[masks[pop]] == mode)
        assert interval.lo <= rate <= interval.hi
    for policy, metric, interval in grade:
        shown = five if policy == "five" else six
        mask = eligible & (shown.mode == DURATION)
        rate = 100 * np.mean(bounds.duration_events(cases.closed_hours, shown.hours)[metric][mask])
        assert interval.lo <= rate <= interval.hi


def test_prior_metadata_mismatch_prevents_reuse_of_unrelated_aggregates():
    with pytest.raises(GuardError):
        bounds.prior(*invented())


def test_d2_cli_stops_before_data_if_previous_outputs_exist(tmp_path, monkeypatch):
    checkout = os.environ.get("DISPLAY_REPLAY_UI")
    if not checkout:
        pytest.skip("Set DISPLAY_REPLAY_UI for the pinned source check")
    def forbidden():
        raise AssertionError("Unexpected development access")
    monkeypatch.setattr(d2, "inputs", forbidden)
    monkeypatch.setattr(d2, "DEST", tmp_path)
    assert d2.main(["--ui-repo", checkout]) == 0
    assert d2.main(["--ui-repo", checkout, "--development"]) != 0 and not list(tmp_path.iterdir())
