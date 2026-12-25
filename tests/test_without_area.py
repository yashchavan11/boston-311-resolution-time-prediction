"""M8 feature, timing and paired-fit checks on invented histories only."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from b311.asof import as_of
from b311.closure import NOT_CLOSED, RESOLVED, TRANSFERRED
from b311.target import outcome_frame
from benchmarks.new_modeling import optional_area as m5, without_area as m
from benchmarks.new_modeling import without_area_study as study
from benchmarks.new_modeling.maturity_replay import StudyError, prepare, predict
from tests.test_area_mixture_rehearsal import fixture
from tests.test_time_exposure import example, invented

T = pd.Timestamp


def earlier(cases, current, until):
    """Replace mapping and legacy file access with an invented second source."""
    old = as_of(cases, until).reset_index(drop=True)
    assert old.opened_at.lt(until).all() and old.closed_at.dropna().lt(until).all()
    return m.train.observed_features(old, m.train.state(old, until)), outcome_frame(old, until)


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("Unexpected external input")

    monkeypatch.setattr(m.data, "load_development", deny)
    monkeypatch.setattr(study.prior, "reference", deny)
    monkeypatch.setattr(m.train, "load_legacy", deny)
    monkeypatch.setattr(m.train, "legacy_inputs", earlier)
    monkeypatch.setattr(m, "THREADS", 1)
    monkeypatch.setattr(m, "ROUNDS", 5)
    monkeypatch.setattr(m.train, "GBM_ROUNDS", 5)


def strong_area():
    return invented([(stamp, duration, cause, "A", area)
                     for stamp in pd.date_range("2026-06-01 13:30", periods=900, freq="h")
                     for area, duration, cause in (("east", 1., RESOLVED), ("west", None, NOT_CLOSED),
                                                   ("south", 6., TRANSFERRED))])


def assembled(current, old, until):
    table = m.train.state(current, m.data.END)
    features = m.train.observed_features(current, table)
    x, y = m.joined(current, old, features, until)
    return x, y, features, table


def test_both_sources_are_reduced_together_and_the_full_control_matches_m3():
    current, old = strong_area(), strong_area()
    until = T("2026-07-30 08:30")
    x, y, features, table = assembled(current, old, until)
    assert set(x[m.LEGACY_FLAG]) == {0., 1.}
    full = m._fit(x, y)
    standard = m.train.fit(current, old, features, until, threads=1, rounds=5)
    ask = pd.DataFrame({"service_raw": ["A", "A", "other"], "neighborhood": ["east", "west", "unseen"],
                        "opened_at": T("2026-08-03 12:05")})
    detailed = m.train.observed_features(ask, table)
    original = m.train.four_horizons(full, detailed)
    np.testing.assert_array_equal(original, m.train.four_horizons(standard, detailed))
    assert not np.allclose(original[0], original[1])
    reduced = m.reduced(x)
    assert set(x) - set(reduced) == {c for c in x if c.startswith("nbhd_") or c == "neighborhood"}
    assert {m.LEGACY_FLAG, "service", "all_open_now", "svc_open_now", "state_age_hours"} <= set(reduced)
    pd.testing.assert_series_equal(reduced[m.LEGACY_FLAG], x[m.LEGACY_FLAG])
    direct = m._fit(reduced, y)
    pred = m.train.four_horizons(direct, m.reduced(detailed))
    np.testing.assert_array_equal(pred[0], pred[1])
    changed = current.assign(neighborhood="changed")
    for new, legacy in ((changed, old), (current, changed)):
        xx, yy, _, _ = assembled(new, legacy, until)
        assert not xx.equals(x)
        pd.testing.assert_frame_equal(m.reduced(xx), reduced)
        pd.testing.assert_frame_equal(y, yy)
        again = m._fit(m.reduced(xx), yy)
        np.testing.assert_array_equal(m.train.four_horizons(again, m.reduced(detailed)), pred)
    for schedule, raw in m.queries(ask, table).items():
        pd.testing.assert_frame_equal(raw, m.queries(ask.assign(neighborhood="unseen"), table)[schedule])
        assert raw.neighborhood.eq("unknown").all()
    for damaged in (x.assign(other_area=0), x.drop(columns="neighborhood"), x.iloc[:, ::-1]):
        with pytest.raises(StudyError):
            m.reduced(damaged)


def test_future_starts_and_a_closure_exactly_at_the_publication_are_excluded():
    until = m.train.training_cutoff(T("2026-08-03"))
    assert until == T("2026-08-02 08:30")
    earlier_rows = [("2026-06-01 12:30", 2., RESOLVED, "A", "north"),
                    ("2026-07-10 04:01", None, NOT_CLOSED, "A", None)]
    prior = invented(earlier_rows + [("2026-08-01 08:30", None, NOT_CLOSED, "A", "north")])
    altered = invented(earlier_rows + [("2026-08-01 08:30", 24., RESOLVED, "A", "north"),
                                      (until, 0., RESOLVED, "unseen", "future"),
                                      ("2026-08-03 12:01", 1., TRANSFERRED, "B", None)])
    x, y, _, t = assembled(prior, prior, until)
    revised, yy, _, u = assembled(altered, altered, until)
    pd.testing.assert_frame_equal(x, revised)
    pd.testing.assert_frame_equal(y, yy)
    ask = pd.DataFrame({"service_raw": ["A"], "opened_at": [T("2026-08-03 11:55")]})
    for schedule in m.SCHEDULES:
        pd.testing.assert_frame_equal(m.queries(ask, t)[schedule], m.queries(ask, u)[schedule])


def test_clocks_use_boston_publications_and_utc_elapsed_age():
    cases = invented([(d, None, NOT_CLOSED, "A", None) for d in (
        "2026-02-22 10:00", "2026-03-08 11:59:59", "2026-03-08 12:00",
        "2026-11-01 11:59:59", "2026-11-01 12:00")])
    ask = m5.five_minutes(cases).iloc[1:]
    schedules = m.queries(ask, m.train.state(cases, m.data.END))
    current, late = (schedules[s] for s in m.SCHEDULES)
    np.testing.assert_allclose(current.state_age_hours, [26+25/60, 3.5, 28+25/60, 3.5])
    np.testing.assert_allclose(late.state_age_hours, [50+25/60, 26.5, 52+25/60, 28.5])
    fields = [c for c in m.CALENDAR_FEATURES if c != "state_age_hours"]
    pd.testing.assert_frame_equal(current[fields], late[fields])


def test_controls_match_m5_and_delay_only_the_information_set():
    cases = example()
    view = prepare(cases)
    query = m5.five_minutes(cases)
    expected = m5.count_models(cases, view, query)[0][m5.WITHOUT]
    methods = m.controls(cases, query, view)
    for name in m.SIMPLE:
        np.testing.assert_allclose(methods[m.SCHEDULED][name], expected[name], rtol=0, atol=1e-12)
    direct = predict(view, mature=False, days_late=1)
    for name in ("slot", "service", "service_recent"):
        np.testing.assert_allclose(methods[m.DELAYED][name], direct[name][:, :4], rtol=0, atol=1e-12)
    altered = cases.assign(neighborhood="different")
    comparison = m.controls(altered, m5.five_minutes(altered), prepare(altered))
    for schedule in m.SCHEDULES:
        for name in m.SIMPLE:
            np.testing.assert_allclose(comparison[schedule][name], methods[schedule][name], rtol=0, atol=1e-12)


def test_changed_population_and_inputs_fail_before_a_fit():
    cases = example()
    view, query = prepare(cases), m5.five_minutes(cases)
    for rows in (view.rows[:-1], np.roll(view.rows, 1), np.repeat(view.rows[:1], len(view.rows))):
        with pytest.raises(StudyError):
            m.align(cases, query, replace(view, rows=rows))
    for broken in (query.assign(service_raw="changed"), query.iloc[::-1],
                   query.assign(opened_at=query.opened_at + pd.Timedelta(minutes=5))):
        with pytest.raises(StudyError):
            m.align(cases, broken, view)
    with pytest.raises(StudyError):
        m.align(cases, query, replace(view, cutoffs=view.cutoffs - pd.Timedelta(days=1)))


def test_eight_fold_real_learners_same_training_rows_and_both_schedules(monkeypatch):
    cases = fixture()
    view, query = prepare(cases), m5.five_minutes(cases)
    calls, fits = [], []
    original = m._fit

    def legacy(copies, current, until):
        calls.append(until)
        return earlier(copies, current, until)

    def train(x, y):
        if len(fits) % 2 == 0:
            fits.append((m.reduced(x), y.copy()))
        else:
            pd.testing.assert_frame_equal(fits[-1][0], x)
            pd.testing.assert_frame_equal(fits[-1][1], y)
            fits.append(None)
        return original(x, y)

    monkeypatch.setattr(m.train, "legacy_inputs", legacy)
    monkeypatch.setattr(m.train, "load_legacy", lambda _end: cases)
    monkeypatch.setattr(m, "_fit", train)
    simple = m.controls(cases, query, view)
    forecasts, seconds = m.refit(cases, query, view, simple)
    assert seconds > 0 and len(fits) == 16
    assert calls == [m.train.training_cutoff(f.train_cutoff) for f in m.stats.FOLDS]
    methods = {s: {**simple[s], **forecasts[s]} for s in m.SCHEDULES}
    for name in m.ARMS:
        assert not np.array_equal(methods[m.SCHEDULED][name], methods[m.DELAYED][name])
    masks = m.stats.populations(view)
    monkeypatch.setattr(study.prior, "COUNTS", {k: int(v.sum()) for k, v in masks.items() if k[0] != "30d"})
    panels = study.measure.evaluate(view, masks, methods)
    study.measure.validate(panels)
    assert set(panels["decision"].screen) <= {"stop", "research_only", "descriptive"}
