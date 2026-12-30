"""Time, eligibility and model checks using invented cases only."""
from dataclasses import replace

import numpy as np
import pytest

from benchmarks import episode_clocks as demo


REOPENED = demo.Visit(family=0, record=0, service=2, filed=4, prior_exit=32, prior_kind="closed",
                      prior_seen=35, start=50, kind="reopened", start_seen=53, ask=60, open_as_of=60)
SUCCESSOR = replace(REOPENED, record=7, prior_kind="transferred", prior_exit=52,
                    prior_seen=54, kind="successor")
LINK = demo.Link(0, 7, 55)


def test_earlier_successor_opening_does_not_backdate_a_link():
    # Entry at hour 50 precedes the recorded transfer at 52. Visibility
    # of the successor and the release of the link are different facts.
    pending = replace(SUCCESSOR, ask=55, open_as_of=55)
    known = demo.admissible([SUCCESSOR, pending], [LINK])
    assert known == [(SUCCESSOR, 55)]
    assert demo.admissible([SUCCESSOR], []) == []
    assert demo.admissible([SUCCESSOR], [replace(LINK, received=53)]) == []
    assert demo.admissible([SUCCESSOR], [replace(LINK, received=60)]) == []
    assert demo.admissible([SUCCESSOR], [replace(LINK, received=62)]) == []


@pytest.mark.parametrize("conflict", [demo.Link(0, 4, 62), demo.Link(5, 7, 62), demo.Link(7, 0, 62)])
def test_future_link_conflict_only_changes_later_eligibility(conflict):
    later = replace(SUCCESSOR, ask=70, open_as_of=70)
    assert demo.admissible([later, SUCCESSOR], [conflict, LINK, LINK]) == [(SUCCESSOR, LINK.received)]
    assert demo.admissible([later], [LINK, conflict]) == []


@pytest.mark.parametrize("bad", [
    replace(REOPENED, prior_kind="transferred"), replace(REOPENED, record=1),
    replace(REOPENED, start=32), replace(REOPENED, start_seen=49),
    replace(REOPENED, prior_seen=31), replace(REOPENED, prior_seen=60),
    replace(REOPENED, filed=32), replace(REOPENED, start_seen=61),
    replace(REOPENED, open_as_of=None), replace(REOPENED, open_as_of=59),
    replace(REOPENED, open_as_of=61), replace(REOPENED, service=-1),
    replace(REOPENED, start_seen=None), replace(REOPENED, prior_seen=None),
    replace(REOPENED, start=float("nan")), replace(REOPENED, record=False),
    replace(REOPENED, kind="reassigned"), replace(REOPENED, kind="unknown"),
])
def test_reopen_must_be_the_same_case_and_confirmed_open_now(bad):
    assert demo.admissible([REOPENED], []) == [(REOPENED, REOPENED.start_seen)]
    assert demo.admissible([bad], []) == []


def test_no_duplicate_visits_or_unsupported_transfers():
    with pytest.raises(ValueError):
        demo.admissible([REOPENED, REOPENED], [])
    with pytest.raises(ValueError):
        demo.admissible([SUCCESSOR], [LINK, replace(LINK, received=None)])
    for bad in (replace(SUCCESSOR, prior_kind="closed"), replace(SUCCESSOR, record=0),
                replace(SUCCESSOR, record=8), replace(SUCCESSOR, filed=51)):
        assert demo.admissible([bad], [LINK]) == []


def test_three_distinct_clocks_for_a_successor():
    future = demo.Followup(np.array([400]), np.array(["closed"]), np.array([500]), np.array([3]))
    panel = demo.assemble([SUCCESSOR], [LINK], future)
    clocks = panel.features
    assert clocks.filing_age[0] == 56
    assert clocks.episode_age[0] == 10
    assert clocks.confirmed_age[0] == 5
    assert clocks.prior_wait[0] == 48
    # Moving the receipt delays the confirmation clock only.
    later = demo.assemble([SUCCESSOR], [replace(LINK, received=59)], future)
    assert later.features.confirmed_age[0] == 1
    assert later.features.episode_age[0] == 10


def small_panel(hours, causes, coverage=None, lag=None):
    n = len(hours)
    visits = [replace(REOPENED, family=i, record=i) for i in range(n)]
    through = np.full(n, demo.WEEK) if coverage is None else np.array(coverage)
    delay = np.zeros(n, dtype=int) if lag is None else np.array(lag)
    future = demo.Followup(REOPENED.ask + np.array(hours), np.array(causes), REOPENED.ask + through, delay)
    return demo.assemble(visits, [], future)


def test_competing_exits_and_exact_deadline_ties():
    panel = small_panel([24, 72, 168, 169, 12, 1],
                        ["closed", "closed", "closed", "unseen", "transferred", "administrative"])
    selected = np.arange(6)
    rows, y = demo.labels_at(panel, selected, REOPENED.ask + demo.WEEK + 1)
    assert np.array_equal(rows, selected)
    assert np.array_equal(y, [[1, 1, 1], [0, 1, 1], [0, 0, 1], [0, 0, 0], [0, 0, 0], [0, 0, 0]])


def test_seven_days_of_coverage_and_strict_receipt_even_for_quick_closures():
    panel = small_panel([3, 3, 3, 3], ["closed"]*4, coverage=[167, 168, 168, 168], lag=[0, 0, 7, 8])
    deadline = REOPENED.ask + demo.WEEK
    assert not demo.labels_at(panel, np.arange(4), deadline)[0].size
    assert demo.labels_at(panel, np.arange(4), deadline+7)[0].tolist() == [1]
    assert demo.labels_at(panel, np.arange(4), deadline+8)[0].tolist() == [1, 2]
    assert demo.labels_at(panel, np.arange(4), deadline+9)[0].tolist() == [1, 2, 3]


@pytest.mark.parametrize("hours,cause,lag", [(0, "closed", 0), (-1, "closed", 0), (6, "unclear", 0),
                                            (4, "closed", -1)])
def test_inconsistent_known_followup_stops_the_experiment(hours, cause, lag):
    data = small_panel([hours], [cause], lag=[lag])
    with pytest.raises(ValueError):
        demo.labels_at(data, np.array([0]), 500)


def test_training_quantiles_and_pooled_deadline_rates():
    age = np.arange(16)
    before = demo.age_groups(age, np.arange(8))
    age[8:] = 0
    after = demo.age_groups(age, np.arange(8))
    assert np.array_equal(before[:8], after[:8])
    parent = np.array([[.2, .4, .6], [.3, .5, .7]])
    labels = np.array([[0., 1., 1.], [1., 1., 1.]])
    rates = demo._rates(np.array([0, 0, 0, 1]), 2, np.array([0, 1]), labels, np.array([2, 3]), parent, 2.)
    assert np.allclose(rates[0], (np.array([1., 2., 2.]) + 2*parent[0]) / 4., atol=1.e-12, rtol=0.)
    assert np.array_equal(rates[1], parent[1])


def test_one_bounded_calibration_weight_for_the_three_deadlines():
    parent = np.full((2, 3), .25)
    detail = np.full_like(parent, .75)
    balanced = np.array([[0., 0., 0.], [1., 1., 1.]])
    assert demo.calibrate(parent, detail, balanced) == .5
    assert demo.calibrate(parent, detail, np.zeros_like(parent)) == 0.
    assert demo.calibrate(parent, detail, np.ones_like(parent)) == 1.
    assert demo.calibrate(parent, parent, balanced) == 0.


@pytest.fixture(scope="module")
def panel():
    return demo.generate("fresh", daily=24)


def test_future_features_and_unobserved_outcomes_cannot_reach_fit_or_calibration(panel):
    start = demo.STARTS[2]
    freeze = start - demo.CALIBRATION
    before = demo.issue(panel, start)
    future = panel.followup
    known = np.zeros(len(future.cause), dtype=bool)
    for low, high in ((0, freeze), (freeze, start)):
        visits = np.flatnonzero((panel.ask >= low) & (panel.ask < high))
        complete = ((panel.ask[visits] + demo.WEEK + future.receipt_lag[panel.family[visits]] < high)
                    & (panel.ask[visits] + demo.WEEK <= future.observed_through[panel.family[visits]]))
        assert complete.any() and not complete.all()
        known[panel.family[visits[complete]]] = True
    # Break the as-yet-unseen labels. A learner using any of them would stop.
    changed = replace(future, cause=np.where(known, future.cause, "unknown"),
                      exit_time=np.where(known, future.exit_time, -1))
    invisible = panel.ask >= start + demo.BLOCK
    altered = replace(panel.features, service=np.where(invisible, -1, panel.features.service))
    after = demo.issue(replace(panel, features=altered, followup=changed), start)
    for attr in ("rows", "probabilities", "weights"):
        assert np.array_equal(getattr(before, attr), getattr(after, attr))
    # In contrast, changing eligible training outcomes must change the forecasts.
    other = replace(future, cause=np.full_like(future.cause, "transferred"))
    revised = demo.issue(replace(panel, followup=other), start)
    assert revised.probabilities.mean() < before.probabilities.mean()


def test_no_original_request_can_cross_a_split(panel):
    start = demo.STARTS[0]
    candidates = np.flatnonzero(panel.ask < start-demo.CALIBRATION)
    train, _ = demo.labels_at(panel, candidates, start-demo.CALIBRATION)
    family = panel.family.copy()
    family[np.flatnonzero(panel.ask >= start)[0]] = family[train[0]]
    with pytest.raises(ValueError):
        demo.issue(replace(panel, family=family), start)
    with pytest.raises(ValueError):
        demo.issue(panel, start+1)


def test_calibration_can_change_a_clock_weight_but_cannot_refit_the_base(panel):
    start = demo.STARTS[2]
    earlier = (panel.ask >= start-demo.CALIBRATION) & (panel.ask < start)
    known = np.isin(np.arange(len(panel.followup.cause)), panel.family[earlier])
    altered = np.where(known, "transferred", panel.followup.cause)
    a = demo.issue(panel, start)
    b = demo.issue(replace(panel, followup=replace(panel.followup, cause=altered)), start)
    assert np.array_equal(a.probabilities[:, 0], b.probabilities[:, 0])
    assert not np.array_equal(a.weights, b.weights)


def test_missing_calibration_evidence_cannot_be_replaced_with_later_labels(panel):
    start = demo.STARTS[2]
    later = panel.ask >= start-demo.CALIBRATION
    delay = panel.followup.receipt_lag.copy()
    delay[panel.family[later]] = demo.CALIBRATION
    with pytest.raises(ValueError):
        demo.issue(replace(panel, followup=replace(panel.followup, receipt_lag=delay)), start)


def test_other_queries_in_the_same_fortnight_cannot_change_the_first_day(panel):
    start = demo.STARTS[0]
    later = panel.ask >= start + demo.DAY
    other = replace(panel.features, service=np.where(later, (panel.features.service+1) % demo.SERVICES,
                                                      panel.features.service))
    a = demo.issue(panel, start)
    b = demo.issue(replace(panel, features=other), start)
    first = ~later[a.rows]
    assert first.any() and not first.all()
    assert np.array_equal(a.probabilities[first], b.probabilities[first])
    assert np.array_equal(a.weights, b.weights)
    assert not np.array_equal(a.probabilities[~first], b.probabilities[~first])


def test_complete_rolling_validation_and_equal_family_summary(panel):
    seen = set()
    visit_losses = []
    family_losses = {}
    for t in demo.STARTS:
        result = demo.issue(panel, t)
        expected = np.flatnonzero((panel.ask >= t) & (panel.ask < t+demo.BLOCK))
        assert np.array_equal(result.rows, expected)
        current = set(panel.family[expected])
        assert not current.intersection(seen)
        seen.update(current)
        assert ((0 <= result.weights) & (result.weights <= 1)).all()
        p = result.probabilities
        assert p.shape == (len(expected), len(demo.METHODS), 3)
        assert np.isfinite(p).all() and (np.diff(p, axis=2) >= -1.e-12).all()
        rows, outcomes = demo.labels_at(panel, expected, demo.FINAL_READ)
        for i, target in zip(rows, outcomes):
            loss = ((p[np.searchsorted(expected, i)] - target)**2).mean(axis=1)
            visit_losses.append(loss)
            family_losses.setdefault(panel.family[i], []).append(loss)
    summary = demo.evaluate(panel)
    assert summary.issued == (panel.ask >= demo.FIRST_TEST).sum()
    assert summary.scheduled == 2 * len(demo.STARTS) * 14 * 24
    assert summary.scheduled > summary.open_checks > summary.issued
    assert 0 < summary.scored == len(visit_losses) < summary.issued
    assert len(seen) < summary.issued
    assert np.allclose(summary.mean, np.mean(visit_losses, axis=0), rtol=0., atol=1.e-12)
    means = [np.mean(v, axis=0) for v in family_losses.values()]
    assert np.allclose(summary.per_family, np.mean(means, axis=0), rtol=0., atol=1.e-12)


@pytest.mark.parametrize("scenario", demo.SCENARIOS)
def test_racing_exit_clocks_against_the_discrete_conditional_probability(scenario):
    """Independent probability check. This calculation never enters the learned models."""
    panel = demo.generate(scenario, seed=116, daily=36)
    rows, labels = demo.labels_at(panel, np.arange(len(panel.ask)), demo.FINAL_READ)
    x = panel.features
    scale = (1. + .25*x.service[rows]) * np.where(x.successor[rows], 1.25, 1.)
    age = x.episode_age[rows]

    def component(mean):
        # For a closure in future hour k, both clocks must survive k-1
        # hours and the competing clock must also survive hour k itself.
        p, q = np.exp(-1./(scale*mean)), np.exp(-1./320)
        survive = (p*q)**age
        conditional = np.column_stack([(1.-p)*q*(1.-(p*q)**h)/(1.-p*q) for h in demo.HORIZONS])
        return survive, conditional

    if scenario == "memoryless":
        _, expected = component(78.)
    else:
        fast, a = component(22.)
        slow, b = component(350.)
        prior = .72 if scenario == "fresh" else np.where(x.prior_wait[rows] < 10*demo.DAY, .92, .24)
        weight = prior*fast / (prior*fast + (1.-prior)*slow)
        expected = weight[:, None]*a + (1.-weight[:, None])*b
    # A broad deterministic simulation check on younger and older survivors.
    for part in (age <= 48, age > 48):
        assert part.sum() > 500
        assert np.max(np.abs((labels[part]-expected[part]).mean(axis=0))) < .04


def test_synthetic_mechanisms_can_reverse_the_comparison():
    fresh = demo.evaluate(demo.generate("fresh"))
    persistent = demo.evaluate(demo.generate("persistent"))
    neutral = demo.evaluate(demo.generate("memoryless"))
    # These are properties of the invented scenarios, never acceptance criteria for a real model.
    assert fresh.mean[2] < fresh.mean[1]
    assert persistent.mean[2] > persistent.mean[1]
    assert abs(neutral.mean[2] - neutral.mean[1]) < .003
    assert fresh.by_block.shape == (len(demo.STARTS), len(demo.METHODS))
    assert fresh.by_episode.shape == (2, len(demo.METHODS))
    assert np.isfinite(fresh.calibration).all()


def test_only_generated_modes_and_no_external_arguments(monkeypatch):
    with pytest.raises(ValueError):
        demo.generate("unknown")
    monkeypatch.setattr(demo.sys, "argv", ["episode_clocks.py", "--input"])
    with pytest.raises(SystemExit):
        demo.main()
