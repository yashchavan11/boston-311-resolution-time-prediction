"""M9 checks use manufactured outcomes only. No operational or historical sources."""
from dataclasses import replace
from datetime import datetime, timedelta
from itertools import product

import numpy as np
import pytest
from scipy.optimize import isotonic_regression

from benchmarks.new_modeling import calendar_pool_example as example
from benchmarks.new_modeling.publication_replay import service_guard


def _train(data):
    return example.mature(data, cutoff=example.moment(17, 8, 30),
                          received=example.moment(17, 12), fit_at=example.moment(17, 12))


def test_fixed_membership_can_make_advance_impossible_for_every_prediction():
    # Invented cohorts exercise the exact M3 gate without opening any stored panels.
    service = np.repeat(["a", "b"], 400)
    outcomes = np.zeros((len(service), 3))
    outcomes[:200] = 1
    outcomes[400] = 1  # A deliberately unsafe artificial split. Zero would be eligible.
    incumbent_loss = np.full(len(service), .1)
    assert service_guard(service, outcomes, np.zeros(len(service)), incumbent_loss) == "incomplete"
    assert service_guard(service, outcomes, incumbent_loss, incumbent_loss) == "incomplete"
    assert service_guard(service, outcomes, incumbent_loss * 2, incumbent_loss) == "regression"
    outcomes[400:600] = 1
    assert service_guard(service, outcomes, incumbent_loss, incumbent_loss) == "clear"


def test_generated_calendar_is_known_and_separate_from_future_comparison():
    rows = example.generate(311, 1)
    training = _train(rows)
    assert training.rows == tuple(q for q in example.contexts(3) if q.service != 11)
    assert np.array_equal(training.sizes, np.repeat(example.WEIGHTS[:-1], 56))
    assert (np.diff(training.closures, axis=1) >= 0).all()
    assert np.all(training.closures[:, -1] <= training.sizes)
    assert np.allclose(example.clock(example.moment(3, 0)), [0, 1, 0, 1])
    assert example.clock(example.moment(3, 6, 4)) == example.clock(example.moment(3, 6))
    assert example.clock(example.moment(3, 6, 5)) != example.clock(example.moment(3, 6))
    assert example.clock(example.moment(3, 6)) == example.clock(example.moment(10, 6))
    assert max(example.utc(r.opened) for r in training.rows) < training.fitted_at
    assert min(example.utc(r.opened) for r in example.contexts(24)) > training.fitted_at
    with pytest.raises(ValueError):
        example.predict(training, example.contexts(3))


def test_shifted_phase_and_role_of_service_are_known_in_the_generator():
    entries = [example.Context(0, example.moment(3, h)) for h in [6, 18]]
    changes = [example.probability(entries[0], s) - example.probability(entries[1], s) for s in [1, 0, -1]]
    assert (changes[0] > 0).all() and (changes[1] == 0).all() and (changes[2] < 0).all()
    for scenario in (1, 0, -1):
        assert all((np.diff(example.probability(q, scenario)) > 0).all() for q in example.contexts(24))


def test_noon_release_and_refusal_on_missing_future_unpublished_or_expired_state():
    cutoff, noon = example.moment(17, 8, 30), example.moment(17, 12)
    assert example.last_release(example.moment(17, 11, 59)) == example.utc(example.moment(16, 8, 30))
    assert example.last_release(noon) == example.utc(cutoff)
    for args in ((None, noon, noon), (cutoff, None, noon), (noon, cutoff, noon),
                 (cutoff, noon, noon - timedelta(seconds=1)), (cutoff, noon, cutoff + timedelta(hours=36)),
                 (cutoff.replace(tzinfo=None), noon, noon)):
        with pytest.raises(ValueError):
            example.valid_clock(*args)


def test_a_hand_off_and_an_open_case_are_negatives_at_each_deadline():
    x = example.Batch(example.Context(1, example.moment(3)), (0, 20, 0, 20, 20, 20))
    training = _train([x])
    assert np.array_equal(training.closures, [[0, 20, 20, 40]])
    assert training.sizes.tolist() == [80]
    with pytest.raises(ValueError):
        _train([x, x])
    with pytest.raises(ValueError):
        _train([replace(x, exits=(50, 50, 0, 0, 0, -1))])


def test_exclusive_follow_up_masks_even_known_early_successes_and_any_future_outcome():
    past = example.Batch(example.Context(2, example.moment(10, 8, 29)), (0, 0, 0, 0, 0, 80))
    edge = example.Batch(example.Context(1, example.moment(10, 8, 30)), (80, 0, 0, 0, 0, 0))
    class Withheld:
        context = example.Context(2, example.moment(17, 10))

        @property
        def exits(self):
            raise AssertionError("Premature outcome access")

    original, later = _train([past]), _train([past, edge, Withheld()])
    assert original.rows == later.rows and np.array_equal(original.closures, later.closures)
    assert np.array_equal(original.sizes, later.sizes)
    with pytest.raises(ValueError):
        _train([edge])


@pytest.mark.parametrize("month,day,duration", [(3, 4, 167), (10, 28, 169)])
def test_elapsed_maturity_across_clock_changes(month, day, duration):
    opened = datetime(2026, month, day, 8, 30, tzinfo=example.BOSTON)
    after = opened + timedelta(days=7)
    assert (example.utc(after)-example.utc(opened)).total_seconds() / 3600 == duration
    batches = [example.Batch(example.Context(1, opened), (0, 0, 0, 0, 80, 0))]
    kwargs = dict(cutoff=after, received=after, fit_at=after)
    if duration > 168:
        assert example.mature(batches, **kwargs).sizes.tolist() == [80]
    else:
        with pytest.raises(ValueError):
            example.mature(batches, **kwargs)


def test_invalid_and_ambiguous_clock_inputs_cannot_select_a_step():
    for time in (datetime(2026, 3, 8, 2, 30, tzinfo=example.BOSTON),
                 datetime(2026, 11, 1, 1, 30, tzinfo=example.BOSTON, fold=0),
                 datetime(2026, 11, 1, 1, 30, tzinfo=example.BOSTON, fold=1)):
        with pytest.raises(ValueError):
            example.clock(time)


def test_ridge_newton_equations_match_numeric_differentiation_and_have_positive_curvature():
    matrix = np.array([[1., 0., -1.], [1., .5, 1.], [1., 1., .3]])
    inputs = (matrix, np.array([13., 23., 19.]), np.array([60., 48., 41.]), np.array([.25, 2., 4.]))
    w = np.array([-.3, .6, -.2])
    g, h = example.derivatives(w, *inputs)
    step = 1e-5
    diff = np.eye(len(w)) * step
    numerical = [(example.objective(w + e, *inputs) - example.objective(w - e, *inputs)) / (2 * step) for e in diff]
    assert np.allclose(g, numerical, atol=1e-7, rtol=0)
    assert np.linalg.eigvalsh(h).min() > 0
    fitted = example.fit(*inputs)
    assert example.objective(fitted, *inputs) < example.objective(w, *inputs)
    assert np.abs(example.derivatives(fitted, *inputs)[0]).max() <= 1e-7
    with pytest.raises(ValueError):
        example.fit(*inputs[:-1], np.array([1., 0., 1.]))


def test_horizon_order_projection_matches_independent_solver_and_every_primary_outcome():
    grid = np.asarray(list(product([0., .25, .5, .75, 1.], repeat=4)))
    repaired = example.primary_first(grid)
    reference = np.array([isotonic_regression(row[1:]).x for row in grid])
    assert np.allclose(repaired[:, 1:], reference, atol=1e-14, rtol=0)
    assert np.array_equal(repaired[:, 0], np.minimum(grid[:, 0], repaired[:, 1]))
    assert (np.diff(repaired, axis=1) >= 0).all()
    for event in range(4):
        truth = (np.arange(3) >= event).astype(float)
        before = np.square(grid[:, 1:] - truth).sum(axis=1)
        after = np.square(repaired[:, 1:] - truth).sum(axis=1)
        assert (after <= before + 1e-14).all()


def test_auxiliary_score_can_improve_at_the_expense_of_the_primary_if_repaired_together():
    p, y = np.array([.8, .2, .6, .7]), np.array([0., 0., 1., 1.])
    naive = isotonic_regression(p).x
    safe = example.primary_first(p[None, :])[0]
    assert np.square(naive-y).sum() < np.square(p-y).sum()
    assert np.square(naive[1:]-y[1:]).sum() > np.square(p[1:]-y[1:]).sum()
    assert np.allclose(safe, [.2, .2, .6, .7])


def test_prediction_is_monotone_including_cold_service_and_primary_is_independent_of_early_labels():
    fit = _train(example.generate(311, 1))
    questions = example.contexts(24)
    full = example.predict(fit, questions)
    assert set(full) == set(example.METHODS)
    changed = fit.closures.copy()
    changed[:, 0] = 0
    no_early = example.predict(replace(fit, closures=changed), questions)
    for method, p in full.items():
        assert p.shape == (12 * 56, 4) and np.isfinite(p).all() and (np.diff(p, axis=1) >= 0).all()
        assert np.allclose(no_early[method][:, 1:], p[:, 1:], rtol=0, atol=1e-12)
    # A constrained cold-service prediction is possible in the illustration.
    # It never grants eligibility for an operational service.
    assert np.ptp(full["pooled"][-56:, -1]) > 0
    assert np.allclose(full["counts"][-1], (fit.closures.sum(axis=0)+1)/(fit.sizes.sum()+2))


def test_known_population_risk_is_the_same_as_weighting_both_binary_outcomes():
    p = np.array([[.2, .3, .5, .8], [.1, .1, .3, .4]])
    q = np.array([[.3, .3, .4, .5], [.2, .3, .7, .8]])
    direct = q * np.square(1-p) + (1-q) * np.square(p)
    assert np.allclose(example.expected_brier(p, q), [direct[:, 1:].mean(), direct[:, 0].mean()])
    for bad in (np.nan, np.inf, 1.1, -1.):
        with pytest.raises(ValueError):
            example.primary_first(np.array([[bad, .4, .6, .8]]))
    with pytest.raises(ValueError):
        example.expected_brier(p, q[:, ::-1])


def test_command_accepts_no_input_or_output_override(capsys):
    assert example.main(["--data", "not-an-input"]) == 2
    assert "not-an-input" not in capsys.readouterr().out


def test_prespecified_example_and_controls_reproduce_the_full_result():
    # The expectations describe invented distributions. Never mix these with a City score.
    assert example.run() == {
        "scope": "Generated probabilities only", "horizons": ["primary", "eight_hours"],
        "mean_expected_brier": {
            "shared": {"counts": [.222510, .150658], "independent": [.199683, .140386],
                       "pooled": [.196926, .138068]},
            "null": {"counts": [.215884, .134281], "independent": [.218752, .136237],
                     "pooled": [.216408, .134509]},
            "reversed": {"counts": [.222510, .150658], "independent": [.294739, .185574],
                         "pooled": [.299267, .186376]},
        },
    }
