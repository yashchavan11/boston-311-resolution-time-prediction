"""Reconcile published M2 evidence without touching a forecast or outcome."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmarks.new_modeling import clock_blend_study as study

ROOT = Path(__file__).resolve().parents[1] / "reports"


@pytest.fixture(scope="module")
def tables():
    return {p.stem: pd.read_csv(p) for p in (ROOT / "new_modeling/clock_blend").glob("*.csv")}


def test_m2_reports_have_the_expected_schema_and_only_historical_population_sizes(tables):
    study.validate(tables)
    assert set(tables["scores"]["population"]) == {"initial_support", "all"}
    assert all(v >= 200 for v in tables["folds"].requests)
    assert not tables["scores"].duplicated(["question", "population", "method"]).any()


def test_m2_reproduces_previous_controls_on_every_population(tables):
    original = pd.read_csv(ROOT / "request_signals/baselines/scores.csv",
                           usecols=["population", "horizon", "requests", "model", "score"])
    scored = tables["scores"].query("method not in @study.cb.CANDIDATES").copy()
    scored["population"] = scored.population.replace({"all": "all requests", "initial_support": "answered"})
    scored["horizon"] = scored.question.replace({"8h": "8 hours"})
    scored["model"] = scored.method.replace({"incumbent": "blend"})
    match = scored.merge(original, on=["population", "horizon", "model", "requests"], how="left", validate="one_to_one")
    assert len(match) == 32 and match.score.notna().all()
    np.testing.assert_allclose(match.brier, match.score, atol=1e-9, rtol=0)


def test_m2_absolute_relative_and_fold_results_are_paired(tables):
    losses = tables["scores"].set_index(["population", "question", "method"])
    for row in tables["pairs"].itertuples():
        candidate = losses.loc[row.population, row.question, row.method]
        reference = losses.loc[row.population, row.question, row.comparator]
        assert candidate.requests == row.requests == reference.requests
        assert row.difference == pytest.approx(candidate.brier - reference.brier, abs=1.5e-9)
        assert row.relative_pct == pytest.approx(100 * (candidate.brier / reference.brier - 1), abs=1.1e-6)
        assert row.difference_high >= row.difference_low and row.relative_high_pct >= row.relative_low_pct
    for name, part in tables["folds"].groupby("method"):
        row = losses.loc["initial_support", "primary", name]
        assert len(part) == part.fold.nunique() == 8 and part.requests.sum() == row.requests
        assert np.average(part.brier, weights=part.requests) == pytest.approx(row.brier, abs=1.1e-9)


def test_decision_does_not_turn_an_early_signal_into_a_primary_claim(tables):
    fixed = tables["decision"].query("method == 'clock_blend'").set_index("question")
    assert fixed.loc["primary", "screen"] == "stop"
    assert (fixed.ambition == "missed").all()
    for row in fixed.itertuples():
        early = tables["pairs"].query(
            "population == 'initial_support' and question == @row.Index and method == 'clock_blend' and block_days == 7")
        assert set(early.comparator) == {"incumbent", row.strongest_simple}
        if row.screen == "explore":
            assert row.Index == "8h" and (early.difference_high < 0).all()
            assert early.set_index("comparator").loc["incumbent", "relative_pct"] <= -2
