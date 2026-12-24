"""Synthetic reporting and schedule tests for the M3 comparison."""
import numpy as np
import pandas as pd
import pytest

from benchmarks.new_modeling import common, publication_replay as replay
from benchmarks.new_modeling.maturity_replay import METHODS, StudyError
from tests.test_clock_blend import invented


def test_both_schedules_and_only_the_two_existing_cohorts_are_released(tmp_path):
    v, curves = invented()
    controls = {s: {m: curves[m] for m in METHODS} for s in replay.SCHEDULES}
    trees = {s: curves["trees"] for s in replay.SCHEDULES}
    tables = replay.evaluate(v, controls, trees)
    tables["provenance"] = replay.provenance("2026-12-24T18:00:00Z", 10.5, 5.8)
    replay.validate(tables)
    folder = tmp_path / "new_modeling" / "publication_replay"
    folder.mkdir(parents=True)
    for name, table in tables.items():
        common.write(table.round(9), folder, name)
    pairs = tables["comparisons"]
    assert set(pairs.population) == {"initial_support", "all"}
    assert set(pairs.block_days) == {7, 14}
    for output in ("scores", "comparisons", "calibration"):
        a, b = [g.drop(columns="schedule").reset_index(drop=True) for _, g in tables[output].groupby("schedule")]
        pd.testing.assert_frame_equal(a, b)
    tables["scores"]["unknown"] = "not allowed"
    with pytest.raises(StudyError):
        replay.validate(tables)


def test_missing_schedule_refused_before_scoring():
    view, _ = invented()
    with pytest.raises(StudyError):
        replay.evaluate(view, {}, {})


def test_a_small_split_cannot_hide_a_regression_in_a_different_broad_service():
    group = np.arange(1000) // 500
    outcome = np.zeros((1000, 1))
    outcome[:5] = outcome[500:750] = 1
    base = np.ones(1000) * .10
    assert replay.service_guard(group, outcome, base, base) == "incomplete"
    assert replay.service_guard(group, outcome, base + .02, base) == "regression"


def test_refits_use_only_preceding_mornings_and_exactly_one_shared_fit(monkeypatch):
    view, _ = invented()
    calls = []
    cases = pd.DataFrame({"index": view.rows})
    monkeypatch.setattr(replay.training, "load_legacy", lambda *args: object())
    monkeypatch.setattr(replay.training, "state", lambda *args: object())
    monkeypatch.setattr(replay.training, "observed_features", lambda c, table, lag: c.assign(lag=lag))
    monkeypatch.setattr(replay.training, "fit", lambda c, o, x, until, threads: calls.append(until))
    monkeypatch.setattr(replay.training, "four_horizons", lambda t, x: np.ones((len(x), 4)) * (.25 + x.lag.iloc[0] * .25))
    p, _ = replay.refit(cases, view)
    assert len(calls) == len(set(calls)) == 8
    for cutoff, fold in zip(calls, replay.stats.FOLDS):
        assert fold.train_cutoff - cutoff == pd.Timedelta(hours=15, minutes=30)
    assert np.all(p["scheduled"] == .25) and np.all(p["one_publication_late"] == .5)
