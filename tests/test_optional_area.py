"""M5 uses the synthetic fixtures of the earlier chronological tests."""
import numpy as np
import pandas as pd
import pytest

from b311.closure import NOT_CLOSED, RESOLVED
from benchmarks.new_modeling import optional_area as model, optional_area_study as study
from benchmarks.new_modeling import maturity as stats
from benchmarks.new_modeling.maturity_replay import StudyError, prepare
from tests.test_time_exposure import example, invented
from tests.test_time_exposure_study import imagined


def test_triangular_clock_matches_direct_calculation_on_edges_and_ties():
    rng = np.random.default_rng(8)
    times = np.r_[.1, 10, 95, 100, 105, 195, 1438, 1439, rng.uniform(0, 1440, 2000)]
    label = np.r_[np.full(8, 1), rng.integers(1, 16, 2000)]
    outcomes = rng.integers(0, 2, len(times))
    query = np.r_[0, 5, 10, 105, 1435, rng.integers(0, 1440, 100)]
    groups = np.r_[np.full(5, 1), rng.integers(1, 20, 100)]
    expected = np.maximum(1 - abs(times[None, :] - query[:, None]) / 90, 0) * (label[None, :] == groups[:, None])
    n, k = model.triangular(times, label, outcomes, query, groups)
    np.testing.assert_allclose(n, expected.sum(axis=1), atol=1e-9)
    np.testing.assert_allclose(k, expected @ outcomes, atol=1e-9)


def test_midpoint_of_the_displayed_interval_and_extremes():
    np.testing.assert_allclose(model.phrase_midpoint([0, .05, .0501, .1499, .15, .25, .5, .94999, .95, 1]),
                               [.025, .025, .1, .1, .2, .3, .5, .9, .975, .975])
    with pytest.raises(StudyError):
        model.phrase_midpoint([np.nan])


def test_rounding_keeps_calendar_and_exclusive_publication_assignment():
    cases = invented([(stamp, None, NOT_CLOSED, "Test", None) for stamp in [
        "2026-03-08 01:59", "2026-03-08 03:02", "2026-11-01 01:58",
        "2026-11-03 11:59:59", "2026-11-03 12:00:00", "2026-11-03 12:04:59"]])
    q = model.five_minutes(cases)
    assert q.opened_at.dt.minute.tolist() == [55, 0, 55, 55, 0, 0]
    assert (q.opened_at_utc <= cases.opened_at_utc).all()
    assert ((cases.opened_at_utc - q.opened_at_utc) < pd.Timedelta(minutes=5)).all()


def test_forecasting_before_any_change_is_independent_of_later_outcomes_and_locations():
    cases = example()
    view = prepare(cases)
    first = view.dates.dt.normalize() == pd.Timestamp("2026-08-03")
    answer, exact = model.count_models(cases, view, model.five_minutes(cases))
    direct = model.exposure.forecast(cases, view)
    np.testing.assert_allclose(exact, direct["scheduled"]["exposure_clock"], atol=1e-12)
    future = cases.opened_at >= pd.Timestamp("2026-08-05")
    cases.loc[future, "neighborhood"] = "different-area"
    cases.loc[future, "is_closed"] = True
    cases.loc[future, "closed_at"] = cases.loc[future, "opened_at"] + pd.Timedelta(hours=1)
    cases.loc[future, "closed_at_utc"] = cases.loc[future, "opened_at_utc"] + pd.Timedelta(hours=1)
    cases.loc[future, "closure_class"] = RESOLVED
    new, _ = model.count_models(cases, prepare(cases), model.five_minutes(cases))
    for mode, methods in answer.items():
        for key, values in methods.items():
            np.testing.assert_allclose(new[mode][key][first], values[first], atol=1e-10)


def test_omitting_the_input_is_invariant_to_reassigning_all_areas():
    cases = example()
    def results(c):
        return model.count_models(c, prepare(c), model.five_minutes(c))[0]
    original = results(cases)
    changed = results(cases.assign(neighborhood="other"))
    for method, values in original[model.WITHOUT].items():
        np.testing.assert_allclose(values, changed[model.WITHOUT][method], atol=1e-10)
    assert not np.allclose(original[model.WITH]["exposure_clock"], changed[model.WITH]["exposure_clock"])


def test_reporting_validates_the_entire_panel_and_unchanged_cohorts(tmp_path):
    view, masks, _, _, _ = imagined()
    data = {}
    for area in model.SIMPLE:
        data[area] = {k: np.tile([.4, .61, .7, .84], (len(view.rows), 1))
                      for k in (*model.SIMPLE[area], "incumbent", "exposure_clock")}
    frames = study.evaluate(view, masks, data)
    frames["provenance"] = study.provenance("2026-12-24T19:00:00Z", 1.5, 1.2)
    study.validate(frames)
    folder = tmp_path / "optional_area"
    folder.mkdir()
    for name, frame in frames.items():
        study.output.write(frame, folder, name, spec=study.TABLES[name])
    assert (frames["paired"].difference == 0).all()
    assert set(frames["decision"].area_screen) == {"descriptive", "stop"}
    frames["scores"]["unreviewed"] = "unsafe"
    with pytest.raises(StudyError):
        study.validate(frames)


def test_no_test_output_replaces_prior_reports(tmp_path):
    with pytest.raises(StudyError, match="already exists"):
        study.run(tmp_path)
