"""Synthetic controls for M2, including time, linkage, projection and disclosure boundaries."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.isotonic import isotonic_regression

from b311.target import BIN_EDGES_DAYS
from benchmarks.new_modeling import clock_blend as cb, clock_blend_study as study, common, maturity
from benchmarks.new_modeling.maturity_replay import METHODS, StudyError


def invented():
    rng = np.random.default_rng(12)
    dates = pd.Series(pd.date_range("2026-08-03", periods=112 * 96, freq="15min"))
    n = len(dates)
    rows = np.arange(n)
    utc = dates.dt.tz_localize("America/New_York", ambiguous=True).dt.tz_convert("UTC")
    truth = (rng.random((n, 1)) < np.array([.25, .45, .58, .76, .84])).astype(float)
    view = SimpleNamespace(rows=rows, dates=dates, opened=utc.array.as_unit("ns").asi8,
                           groups={"service": rows % 4}, supported=rows % 7 != 0, allowed=rows % 7 > 1,
                           labels=truth)
    curves = {k: np.sort(rng.uniform(0.03, .97, (n, 4)), axis=1) for k in (*METHODS, "trees")}
    curves["incumbent"] = .5 * (curves["slot"] + curves["trees"])
    return view, curves


def test_projection_matches_least_squares_with_ties_and_reversals():
    raw = np.random.default_rng(42).uniform(size=(100, 4))
    raw[:3] = [[0, 1, 0, 1], [1, 1, 0, 0], [.5]*4]
    result = cb.isotonic(raw)
    np.testing.assert_allclose(result, np.stack([isotonic_regression(row) for row in raw]), atol=1e-12)
    np.testing.assert_allclose(result, cb.isotonic(result))


def test_8h_and_primary_use_separate_past_fully_observed_labels():
    v, curves = invented()
    ref = cb.stacked(v, curves)
    fold = maturity.FOLDS[-1]
    ask = (v.dates >= fold.train_cutoff).to_numpy()
    # 08:30 Sunday directly before the fold. Even the first horizon
    # for a filing at 00:30 Sunday has not matured strictly before publication.
    after = (v.dates >= fold.train_cutoff - pd.Timedelta(hours=23, minutes=30)).to_numpy()
    v.labels[after] = np.nan
    np.testing.assert_allclose(cb.stacked(v, curves), ref)
    v, curves = invented()
    # A future change to slower outcomes must not affect the current week.
    v.labels[(v.dates >= fold.train_cutoff - pd.Timedelta(days=7)).to_numpy(), 1:4] = 0
    np.testing.assert_allclose(cb.stacked(v, curves)[ask], ref[ask])
    v, curves = invented()
    v.labels[:] = 0
    assert np.any(abs(cb.stacked(v, curves)[ask] - ref[ask]) > 1e-4)


def test_first_window_preserves_prior_and_all_weights_are_convex():
    view, curves = invented()
    prediction = cb.stacked(view, curves)
    first = (view.dates < maturity.FOLDS[0].test_end).to_numpy()
    mixed = cb.fixed(curves, False)
    mixed[:, 0] = .5 * (curves["trees"][:, 0] + curves[cb.CLOCK][:, 0])
    np.testing.assert_allclose(prediction[first], cb.isotonic(mixed[first]))
    prior = np.full(4, .25)
    x = np.stack([curves[k] for k in cb.BASES], axis=2)
    fitted = cb.weights(x, view.labels[:, :4], prior)
    assert (fitted >= 0).all() and fitted.sum() == pytest.approx(1)
    np.testing.assert_array_equal(cb.weights(x[:1000], view.labels[:1000, :4], prior), prior)


def cache():
    view = SimpleNamespace(rows=np.arange(100, 120), dates=pd.Series(pd.date_range("2026-08-03", periods=20)))
    rows = []
    for role, model in cb.ORIGINAL.items():
        for pos, day in zip(view.rows, view.dates):
            fold = next(f.name for f in maturity.FOLDS if f.train_cutoff <= day < f.test_end)
            level = {"service": .25, "trees": .7, "incumbent": .6, "slot": .5}[role]
            rows.append((model, pos, fold, np.linspace(0, level, len(BIN_EDGES_DAYS))))
    return pd.DataFrame(rows, columns=["model", "row", "fold", "cif"]), view


def test_cache_key_and_fold_alignment_is_order_invariant():
    rows, view = cache()
    a, b = cb.aligned_cache(rows, view), cb.aligned_cache(rows.sample(frac=1, random_state=1), view)
    for name in a:
        np.testing.assert_array_equal(a[name], b[name])


@pytest.mark.parametrize("error", ["missing", "duplicate", "fold", "position", "shape", "blend", "decreasing", "nan"])
def test_linkage_and_curve_failures_stop_before_comparison(error):
    rows, view = cache()
    if error == "missing":
        rows = rows.iloc[1:]
    if error == "duplicate":
        rows = pd.concat([rows, rows.iloc[:1]])
    if error == "fold":
        rows.loc[0, "fold"] = "2026-10-12"
    if error == "position":
        rows.loc[0, "row"] = 0
    if error == "shape":
        # Keep the array rectangular to test the explicit shape guard.
        rows["cif"] = rows.cif.map(lambda p: p[:-1])
    if error == "blend":
        rows.loc[rows.model == cb.ORIGINAL["incumbent"], "cif"].iloc[0][:] *= .9
    if error == "decreasing":
        rows.at[0, "cif"][0] = 1.
    if error == "nan":
        rows.at[0, "cif"][1] = np.nan
    with pytest.raises(StudyError):
        cb.aligned_cache(rows, view)


def test_empty_incomplete_and_changed_cache_never_triggers_a_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(cb.source, "DEFAULT_DATA", tmp_path / "data")
    with pytest.raises(FileNotFoundError):
        cb.load_cache(None)
    folder = tmp_path / "outputs/experiments/e4_strategies"
    folder.mkdir(parents=True)
    (folder / "predictions.parquet").write_bytes(b"unapproved input")
    with pytest.raises(StudyError, match="Unknown development cache"):
        cb.load_cache(None)


def test_complete_outputs_and_fail_closed_classification(tmp_path):
    view, curves = invented()
    cached = {k: curves[k] for k in cb.ORIGINAL}
    result = cb.all_methods(view, {m: curves[m] for m in METHODS}, cached)
    tables = study.compare(view, result, maturity.populations(view))
    tables["provenance"] = study.provenance("2026-12-24T00:00:00Z", 1.5)
    study.validate(tables)
    assert tables["scores"].shape[0] == 44
    assert set(tables["scores"].population) == {"initial_support", "all"}
    assert (tables["decision"].query("method != 'clock_blend'").screen == "diagnostic").all()
    folder = tmp_path / "new_modeling" / "clock_blend"
    folder.mkdir(parents=True)
    for name, frame in tables.items():
        common.write(frame, folder, name)
    tables["pairs"]["unknown"] = 1
    with pytest.raises(StudyError):
        study.validate(tables)
    tables["pairs"] = tables["pairs"].drop(columns="unknown")
    tables["scores"].loc[0, "requests"] = 1
    with pytest.raises(StudyError):
        study.validate(tables)


def test_group_screen_refuses_unreliable_splits_and_detects_regressions():
    y = np.ones((400, 1))
    use = np.zeros(len(y))
    loss = y[:, 0] * .2
    y[:5] = 0
    assert study.guard_service_loss(use, y, loss, loss) == "uncertain"
    y[:200] = 0
    assert study.guard_service_loss(use, y, loss * 1.06, loss) == "regression"
    assert study.guard_service_loss(use, y, loss, loss) == "clear"
    np.testing.assert_allclose(study.verbal(np.array([.349, .35, .75])), [.3, .4, .8])
