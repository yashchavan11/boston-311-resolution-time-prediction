"""O2 synthetic disclosure, paired uncertainty, and fail-closed release checks."""
from dataclasses import replace
import csv
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.open_headline import certificate, measure as m, partition as p, replay as r, run


def trial():
    weights = []
    for week in range(14):
        for band, yes, no in ((r.USUAL, 180, 60), (r.LONGER, 90, 150), (r.UNUSUAL, 25, 215)):
            for y, count in ((True, yes), (False, no)):
                for earlier in (True, False):
                    for simple in (band, 4 - band):
                        weights.append((count, (7 * week, y, band, simple, simple if earlier else 0, band if earlier else 0)))
        weights.append((120, (7 * week, True, 0, 0, 0, 0)))
    raw = np.repeat(np.array([row for count, row in weights], dtype=int), [count for count, row in weights], axis=0)
    return r.Windows(raw[:, 0], raw[:, 1].astype(bool), *raw[:, 2:].T)


def example_cells():
    obs = trial()
    return obs, p.protected_cells(obs, [np.ones(len(obs.day), bool)])


def constant(low, high):
    return m.Envelope(low, high, low, high, low, high)


def test_loss_and_support_use_exactly_matching_decisions_and_denominator():
    obs, cells = example_cells()
    p.verify(cells)
    for name in ("primary", "common_current", "common_earlier"):
        common = (obs.reviewed > 0) & ((obs.early_reviewed > 0) if name != "primary" else True)
        a, b = (obs.early_reviewed, obs.early_baseline) if name == "common_earlier" else (obs.reviewed, obs.baseline)
        left, right = r.loss(a[common], obs.y[common]), r.loss(b[common], obs.y[common])
        matrix = m.contributions(cells, name)
        assert matrix[:, m.N_MIN].sum() == matrix[:, m.N_MAX].sum() == common.sum()
        for kind, expected in (("absolute", left.mean() - right.mean()), ("relative", left.mean() / right.mean() - 1)):
            bounds = m.ranges(matrix, np.ones((1, 14)), kind)
            assert bounds[0][0] == pytest.approx(expected) and bounds[1][0] == pytest.approx(expected)
    assert m.contributions(cells, "supported")[:, m.YES].sum() == (obs.reviewed > 0).sum()
    assert m.contributions(cells, "supported_both")[:, m.YES].sum() == (obs.early_reviewed > 0).sum()


def test_bootstrap_weights_are_paired_by_whole_noon_weeks():
    for n in (1, 2):
        weights = m.draws(n)
        assert weights.shape == (4000, 14) and (weights.sum(axis=1) == 14).all()
        assert np.array_equal(weights, m.draws(n))
        if n == 2:
            assert np.array_equal(weights[:, 0::2], weights[:, 1::2])
    with pytest.raises(r.StudyGuard):
        m.draws(3)


def test_all_interval_directions_and_threshold_edges():
    for name, low, high, decision in (
            ("usual", 51, 85, "within_band"), ("usual", 50, 85, "unresolved"), ("usual", 35, 50, "below_band"),
            ("longer", 21, 50, "within_band"), ("longer", 20, 50, "unresolved"), ("longer", 51, 55, "above_band"),
            ("much_longer", 0, 20, "within_band"), ("much_longer", 20, 21, "unresolved"), ("much_longer", 21, 91, "above_band"),
            ("primary", -20, -1, "reviewed_lower"), ("primary", -1, 0, "unresolved"), ("primary", 1, 10, "simple_lower")):
        assert m.band_judgment(name, constant(low, high)) == decision
    assert m.band_judgment("usual", replace(constant(60, 75), fortnight_low=48)) == "unresolved"
    assert m.band_judgment("primary", replace(constant(-8, -2), week_high=2)) == "unresolved"


def test_exact_block_means_are_inside_protected_intervals_and_earlier_can_reverse():
    obs, cells = example_cells()
    results = m.assess(cells)
    for name, code in m.BANDS.items():
        share = 100 * obs.y[obs.reviewed == code].mean()
        envelope = results[name, "rate"]
        assert envelope.low <= share <= envelope.high
        assert m.band_judgment(name, envelope) == "within_band"
    assert m.band_judgment("primary", results["primary", "absolute"]) == "reviewed_lower"
    assert m.band_judgment("common_earlier", results["common_earlier", "absolute"]) == "simple_lower"


def test_bootstrap_respects_unequal_request_weights_without_averaging_week_means():
    matrix = np.zeros((15, m.WIDTH), dtype=np.int64)
    matrix[0, [m.N_MIN, m.N_MAX, m.YES]] = 100
    matrix[1, [m.N_MIN, m.N_MAX, m.NO]] = 900
    weights = np.zeros((1, 14), int)
    weights[0, 0:2] = [2, 1]
    low, high = m.ranges(matrix, weights, "rate")
    assert low[0] == pytest.approx(200 / 1100) and high[0] == pytest.approx(200 / 1100)
    assert m.ranges(matrix, np.zeros_like(weights), "rate") is None


def test_zero_or_insufficient_evidence_suppresses_interval_and_relative_scale():
    obs, cells = example_cells()
    matrix = m.contributions(cells, "primary")
    calendars = [m.draws(n) for n in (1, 2)]
    matrix[:, m.BASE_MIN] = 0
    assert m.estimate(matrix, "relative", calendars) is None
    matrix[7:] = 0
    assert m.estimate(matrix, "absolute", calendars) is None
    sparse = np.zeros_like(matrix)
    sparse[:14, m.N_MIN:m.N_MAX+1] = 33
    assert not m.adequate(sparse)
    matrix = m.contributions(cells, "primary")
    matrix[5, m.N_MIN] = 10
    assert not m.adequate(matrix)


def test_any_zero_denominator_draw_withholds_the_entire_interval():
    _, cells = example_cells()
    matrix = m.contributions(cells, "primary")
    weights = m.draws(1)
    weights[17] = 0
    assert m.estimate(matrix, "absolute", (weights, m.draws(2))) is None


def test_hidden_contributions_and_timing_bound_every_constructed_completion():
    _, base = example_cells()
    # An unknown status, an unknown simple choice and a completely opaque block.
    hidden = (p.Cell(80, 1, 1, 3), p.Cell(70, 1, 1, 4, 1, 0), p.Cell(40))
    weights = m.draws(1)[:60]
    rng = np.random.default_rng(35)
    for index in range(20):
        completed = []
        for cell in hidden:
            if cell.included == -1 and rng.random() < 0.5:
                continue
            choose = lambda value, n: int(value) if value >= 0 else int(rng.integers(0, n))
            week = choose(cell.week, 14)
            if cell.covered == -1 and rng.random() < 0.5:
                completed.append(p.Cell(cell.size, 1, 0, week))
                continue
            completed.append(p.Cell(cell.size, 1, 1, week, max(1, choose(cell.reviewed, 4)),
                                    choose(cell.survived, 2), max(1, choose(cell.simple, 4)), 0))
        for name, kind in (("supported", "rate"), ("much_longer", "rate"), ("primary", "absolute"), ("primary", "relative")):
            outer = m.ranges(m.contributions(base + hidden, name), weights, kind)
            exact = m.ranges(m.contributions(base + tuple(completed), name), weights, kind)
            assert (outer[0] <= exact[0] + 1e-12).all() and (outer[1] >= exact[1] - 1e-12).all()


@pytest.mark.parametrize("split", [1, 10, 90, 99])
def test_unsafe_subdivision_freezes_whole_parent(split):
    d = np.ones(100, dtype=int)
    obs = r.Windows(d, d.astype(bool), d, np.where(np.arange(100) < split, 2, 1), d, d)
    cell, = p.protected_cells(obs, [np.ones(100, bool)])
    assert cell.size == 100 and cell.reviewed == 1 and cell.survived == 1
    assert cell.simple == cell.common == cell.earlier == cell.earlier_simple == p.UNKNOWN


def test_multiple_prior_memberships_can_create_opaque_intersections():
    d = np.ones(100, int)
    obs = r.Windows(d, d.astype(bool), d, d, d, d)
    first = np.arange(100) < 50
    second = np.roll(first, 1)
    cells = p.protected_cells(obs, [first, second])
    assert sum(c.size for c in cells if c.included == -1) == 22
    assert all(c.size >= 11 for c in cells)
    assert all(c.reviewed == -1 for c in cells if c.included == -1)


def test_unknown_clock_or_exposure_cannot_be_followed_by_a_disclosed_outcome():
    for invalid in (p.Cell(10), p.Cell(20, 1, 0, 3, 2), p.Cell(11, 1, 1, -1, 2),
                    p.Cell(100, 1, 1, 0, 4), p.Cell(100, 1, 1, 0, 1, 0, 1, 0, 1, 1)):
        with pytest.raises(r.StudyGuard):
            p.verify([invalid])


def test_independent_partition_check_rejects_mixed_or_duplicate_cells():
    d = np.ones(20, int)
    obs = r.Windows(d, np.arange(20) < 12, d, d, d, d)
    index = np.arange(20)
    for groups in ([(index, (1, 1, 0, 1, 1))], [(index[:10], ()), (index[:10], ())], [(index[1:], ())]):
        with pytest.raises(r.StudyGuard):
            p._audit_partition(obs, np.zeros(20), groups)


def test_joint_release_rejects_incompatible_coverage_or_loss_signs():
    first = {("supported", "rate"): constant(40, 50)}
    other = {("supported_both", "rate"): constant(60, 75)}
    assert certificate.certified(first) and certificate.certified(other)
    assert not certificate.certified({**first, **other})
    opposite = {("primary", "absolute"): constant(-20, -10), ("primary", "relative"): constant(10, 25)}
    assert not certificate.certified(opposite)
    assert ("primary", "relative") not in certificate.release(opposite)


def test_public_box_checker_requires_an_exact_integer_certificate(monkeypatch):
    matrix = np.zeros((1, certificate.COLUMNS), dtype=np.int64)
    matrix[0, 0] = 1
    monkeypatch.setattr(certificate, "linprog", lambda *a, **kw: SimpleNamespace(success=True, x=np.full(certificate.COLUMNS, 44.0)))
    assert not certificate.box(matrix, np.array([54], np.int64))
    assert certificate.box(matrix, np.array([55], np.int64))


def test_unsafe_sensitivity_is_dropped_as_an_entire_family():
    raw = {("supported", "rate"): constant(70, 85), ("primary", "absolute"): constant(-30, 20),
           ("supported_both", "rate"): constant(90, 99), ("common_current", "absolute"): constant(-20, 25),
           ("common_earlier", "absolute"): constant(-10, 15)}
    assert set(certificate.release(raw)) == {("supported", "rate"), ("primary", "absolute")}


@pytest.mark.parametrize("entry", [
    {("unsupported_field", "rate"): constant(5, 70)},
    {("usual", "absolute"): constant(10, 20)},
    {("usual", "rate"): constant(10, 10)},
    {("supported", "rate"): constant(50, 101)},
    {("primary", "relative"): constant(10, 30)},
])
def test_unknown_fields_bad_ranges_and_subsets_fail_closed(entry):
    with pytest.raises(r.StudyGuard):
        run.report(entry)


def test_emission_is_limited_to_the_registered_grid_and_verdict():
    _, cells = example_cells()
    safe = certificate.release(m.assess(cells))
    data = run.report(safe).decode()
    reader = csv.DictReader(io.StringIO(data))
    assert reader.fieldnames == list(run.FIELDS)
    rows = list(reader)
    assert rows and all(row["measurement"] in m.TESTS and row["unit"] in run.SCALES.values() for row in rows)
    assert "requests" not in data and "service" not in data
    receipt = dict(run.META, implementation="a" * 40, sources_sha256="b" * 64, bounds_sha256="c" * 64,
                   written_at_utc="20261224T220000Z")
    assert json.loads(run.metadata(receipt)) == receipt
    with pytest.raises(r.StudyGuard):
        run.metadata({**receipt, "private": "unclassified"})


def test_cli_default_never_opens_data_and_no_overwrite(tmp_path, monkeypatch, capsys):
    def forbidden():
        raise AssertionError("forbidden path")
    monkeypatch.setattr(run, "run_development", forbidden)
    assert run.main([]) == 0
    monkeypatch.setattr(run, "source_check", lambda **kwargs: ("a" * 40, "b" * 64))
    monkeypatch.setattr(run, "DEST", tmp_path)
    assert run.main(["--development"]) == 1
    assert "publication guard" in capsys.readouterr().err and not list(tmp_path.iterdir())


def test_no_exception_values_or_private_rows_can_reach_the_cli(tmp_path, monkeypatch, capsys):
    def stop():
        raise ValueError("private-test-message")
    monkeypatch.setattr(run, "run_development", stop)
    monkeypatch.setattr(run, "source_check", lambda **kwargs: ("a" * 40, "b" * 64))
    monkeypatch.setattr(run, "DEST", tmp_path / "absent")
    assert run.main(["--development"]) == 1
    output = capsys.readouterr()
    assert "private-test-message" not in output.err + output.out and not run.DEST.exists()
