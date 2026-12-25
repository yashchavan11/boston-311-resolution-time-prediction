"""M7 geography is an available-at-filing distribution, never the filing's own area."""
import numpy as np
import pandas as pd
import pytest

from b311.closure import NOT_CLOSED, RESOLVED
from b311.features import calendar_features, information_cutoff
from b311.models import time_slot
from benchmarks.new_modeling import area_mixture as model
from benchmarks.new_modeling.maturity_replay import StudyError, prepare
from tests.test_time_exposure import invented, example

T = pd.Timestamp


def test_weighted_closure_curve_is_the_mean_not_the_unknown_path_or_a_mean_of_times():
    conditional = np.array([[[.3, .8, .85, .95], [.1, .2, .26, .3]]])
    result = model.integrate(conditional, [[[.75, .25]]])[0, 0]
    np.testing.assert_allclose(result, [.25, .65, .7025, .7875])
    loss = lambda guess: .65*(1-guess)**2 + .35*guess**2
    np.testing.assert_allclose(loss(.2) - loss(result[1]), .2025)
    same = np.repeat(conditional[:, :1], 2, axis=1)
    np.testing.assert_allclose(model.integrate(same, [[[.1, .9]]])[0, 0], same[0, 0])


@pytest.mark.parametrize("mass", [[[-.1, 1.1]], [[.1, .1]], [[1]], [[0, np.nan]],
                                  [[np.inf, 0]], [.5, .5], [], [[]]])
def test_missing_mass_wrong_dimensions_and_invalid_weights_are_refused(mass):
    with pytest.raises(StudyError):
        model.integrate(np.ones((1, 2, 4)), [mass])


@pytest.mark.parametrize("p", [[.1, .5, .4, .8], [.1, .2, np.nan, .3], [-.1, .2, .5, .8], [.1, .4, .5, 1.1]])
def test_a_zero_weight_cannot_hide_an_invalid_curve(p):
    with pytest.raises(StudyError):
        model.integrate([[p, [.1, .2, .3, .4]]], [[[0., 1.]]])


def question(service="A", when="2026-08-03 12:05"):
    dates = pd.Series([T(when)])
    return pd.DataFrame({"service": service, "opened": dates, "slot": time_slot(calendar_features(dates)),
                         "cutoff": information_cutoff(dates)})


def test_local_prior_keeps_missing_mass_and_new_service_gets_pooled_distribution():
    # Monday daytime is the same slot for the ask and the daytime training row.
    past = invented([("2026-07-27 09:00", None, NOT_CLOSED, "A", "west"),
                     ("2026-07-27 23:00", None, NOT_CLOSED, "A", None),
                     ("2026-07-28 13:00", 1., RESOLVED, "B", "east"),
                     ("2026-08-03 08:29", None, NOT_CLOSED, "B", "east"),
                     ("2026-08-03 08:30", None, NOT_CLOSED, "A", "forbidden"),
                     ("2026-08-03 12:05", None, NOT_CLOSED, "A", "future")])
    history = model.openings(past)
    queries = pd.concat([question(s) for s in ("A", "new", "B")], ignore_index=True)
    cutoff = queries.cutoff.iloc[0]
    areas, w = model.weights(history, cutoff, queries[["service", "slot"]])
    assert list(areas) == ["east", "unknown", "west"]
    np.testing.assert_allclose(w[0, 0], [0, 25/51, 26/51])
    np.testing.assert_allclose(w[0, 2], [.5, .25, .25])
    np.testing.assert_allclose(w[1, 0], [.5, .25, .25])
    np.testing.assert_allclose(w[1, 1], np.full(3, 1/3))
    np.testing.assert_allclose(w[2, 0], [1, 0, 0])
    with pytest.raises(StudyError):
        model.weights(history, cutoff, queries[["service", "slot"]].assign(area="known"))


@pytest.mark.parametrize("stamp", ["2026-04-20 08:30", "2026-11-19 08:30"])
def test_calendar_days_preserve_the_boston_boundaries_across_clock_changes(stamp):
    cutoff = T(stamp)
    start = cutoff - pd.Timedelta(days=56)
    delta = pd.Timedelta(seconds=1)
    cases = invented([(clock, None, NOT_CLOSED, "A", area)
                      for clock, area in [(start-delta, "early"), (start, "first"), (cutoff-delta, "last"), (cutoff, "late")]])
    got = model.before(model.openings(cases), cutoff)
    assert got.overall.to_dict() == {"first": .5, "last": .5}
    elapsed = (cutoff.tz_localize("America/New_York") - start.tz_localize("America/New_York")).total_seconds()/3600
    assert abs(elapsed - 56*24) == 1
    with pytest.raises(StudyError):
        model.before(model.openings(cases), cutoff+delta)


def _test_curve(x):
    # Both the geography and filing clock must survive expansion.
    first = .12 + x.neighborhood.map({"north": .21, "south": .04}).fillna(.03) + .002*x.hour
    return first.to_numpy()[:, None] + np.arange(4) * .1


def test_expansion_matches_literal_average_and_respects_repeated_times_and_the_query_order(monkeypatch):
    cases = example()
    table = model.train.state(cases, model.data.END)
    history = model.openings(cases)
    q = pd.concat([question("B"), question("A"), question("B"), question("C", "2026-08-04 06:00")],
                  ignore_index=True)
    monkeypatch.setattr(model, "BATCH", 3)
    answer = model.mix_fold(history, q, table, _test_curve, audit=True)
    assert answer.shape == (4, 3, 4)
    np.testing.assert_array_equal(answer[0], answer[2])
    for i, row in enumerate(q.itertuples()):
        ref = model._literal(history, row.cutoff, row.opened, row.service, row.slot, table, _test_curve)
        np.testing.assert_allclose(answer[i], ref)
    np.testing.assert_allclose(model.mix_fold(history, q.iloc[::-1], table, _test_curve), answer[::-1])
    with pytest.raises(StudyError):
        model.mix_fold(history, q.assign(cutoff=T("2026-08-04 08:30")), table, _test_curve)


def test_area_or_outcome_not_present_at_publication_has_no_influence():
    base = example()
    changed = base.copy()
    later = changed.opened_at >= T("2026-08-03 08:30")
    changed.loc[later, "neighborhood"] = "area-from-the-future"
    # The direct weight constructor never inspects an outcome.
    scenario = changed.drop(columns=["is_closed", "closed_at", "closed_at_utc", "closure_class"])
    query = question()
    def run(cases):
        return model.weights(model.openings(cases), query.cutoff.iloc[0], query[["service", "slot"]])
    for first, second in zip(run(base), run(scenario)):
        np.testing.assert_array_equal(first, second)
    view = prepare(base)
    db, dc = [model.filing_queries(base, model.m5.five_minutes(source), view) for source in (base, changed)]
    pd.testing.assert_frame_equal(db, dc)
    assert "neighborhood" not in dc and "area" not in dc


def test_slot_boundary_and_five_minute_step_preserve_publication():
    cases = example()
    query = model.m5.five_minutes(cases)
    view = prepare(cases)
    frame = model.filing_queries(cases, query, view)
    assert frame.loc[frame.opened == T("2026-08-03 11:55"), "cutoff"].iloc[0] == T("2026-08-02 08:30")
    assert frame.loc[frame.opened == T("2026-08-03 12:00"), "cutoff"].iloc[0] == T("2026-08-03 08:30")
    history = model.openings(cases)
    assert set(history) == {"service", "area", "opened", "slot"}
    model.pilot(cases, query, view)


def test_mislabelled_service_and_clock_never_reach_training():
    cases = example()
    view = prepare(cases)
    query = model.m5.five_minutes(cases)
    for edited in (query.assign(service_raw="other"), query.iloc[::-1], query.iloc[:-1],
                   query.assign(opened_at=query.opened_at + pd.Timedelta(minutes=5))):
        with pytest.raises(StudyError):
            model.filing_queries(cases, edited, view)


def test_stale_only_area_never_disappears_or_leaks_forward():
    cutoff = T("2026-08-03 08:30")
    old = cutoff - pd.Timedelta(days=56, hours=1)
    cases = invented([(old, None, NOT_CLOSED, "A", "earlier-only"),
                      (T("2026-07-26"), None, NOT_CLOSED, "A", None),
                      (T("2026-08-03 05:00"), None, NOT_CLOSED, "A", "current-only")])
    areas, w = model.weights(model.openings(cases), cutoff, question()[["service", "slot"]])
    assert list(areas) == ["current-only", "earlier-only", "unknown"]
    assert w[0, 0, 1] == w[0, 1, 0] == w[0, 2, 1] == 0
    assert w[0, 1, 1] > 0 and w[0, 0, 0] > 0 and (w[:, :, 2] > 0).all()


def test_noon_changes_the_prior_only_for_available_rows_with_nondefault_index():
    q = pd.concat([question(when=f"2026-08-03 {stamp}") for stamp in ("11:55", "12:00", "12:00")],
                  ignore_index=True).set_axis([41, 3, 40])
    cases = example()
    table = model.train.state(cases, model.data.END)
    history = model.openings(cases)
    got = model.mix_fold(history, q, table, _test_curve, audit=True)
    for i, row in enumerate(q.itertuples()):
        np.testing.assert_allclose(got[i], model._literal(history, row.cutoff, row.opened, row.service,
                                                        row.slot, table, _test_curve))
    np.testing.assert_array_equal(got[1], got[2])


def test_m7_control_reconstruction_agrees_with_m5_before_retraining():
    cases = example()
    view = prepare(cases)
    q = model.m5.five_minutes(cases)
    old = model.m5.count_models(cases, view, q)[0][model.m5.WITHOUT]
    new = model.counts(cases, q, view)
    assert set(new) == set(model.SIMPLE)
    for method in new:
        np.testing.assert_allclose(new[method], old[method], rtol=0, atol=1e-12)


def test_real_features_preserve_as_of_state_despite_post_cutoff_exit_or_new_area():
    prior = example()
    history = model.openings(prior)
    forecast_time = question()
    prior_state = model.train.state(prior, model.data.END)
    def signal(x):
        assert (x.state_age_hours == 3+35/60).all()
        service = x.service.eq("A").astype(float)
        first = (.1 + .01*x.nbhd_open_now.fillna(0) + .05*x.svc_rate_1d.fillna(0) +
                 .05*service + .001*x.state_age_hours + .02*x.minute_of_day_sin)
        return first.to_numpy()[:, None] + np.arange(4)*.1
    expected = model.mix_fold(history, forecast_time, prior_state, signal)
    changed = prior.copy()
    # This exit is later than the available publication. Remove it, and
    # introduce a new service and area only after the available cutoff.
    position = changed.index[changed.opened_at == T("2026-07-28 08:30")][0]
    assert changed.loc[position, "closed_at"] > T("2026-08-03 08:30")
    changed.loc[position, ["closed_at", "closed_at_utc"]] = pd.NaT
    changed.loc[position, "closure_class"] = NOT_CLOSED
    changed.loc[position, "is_closed"] = False
    added = invented([("2026-08-21 18:17", 1., RESOLVED, "new-issue", "unseen-area")])
    changed = pd.concat([changed, added], ignore_index=True)
    revised = model.mix_fold(model.openings(changed), forecast_time, model.train.state(changed, model.data.END), signal)
    np.testing.assert_allclose(expected, revised, rtol=0, atol=1e-12)


def test_excessive_area_cardinality_fails_the_pilot(monkeypatch):
    monkeypatch.setattr(model, "BATCH", 1)
    with pytest.raises(StudyError, match="memory budget"):
        model.weights(model.openings(example()), T("2026-08-03 08:30"), question()[["service", "slot"]])
