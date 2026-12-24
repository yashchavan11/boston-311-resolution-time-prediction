"""Independent M4 arithmetic and disclosure checks on aggregate tables alone."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmarks.new_modeling import time_exposure as model
from benchmarks.new_modeling import time_exposure_study as study
from benchmarks.request_signals import report_fields as rule

ROOT = Path(__file__).resolve().parents[1] / "reports"


@pytest.fixture(scope="module")
def tables():
    return {f.stem: pd.read_csv(f) for f in (ROOT / "time_exposure").glob("*.csv")}


def test_only_the_registered_panels_and_original_denominators_are_reported(tables):
    assert set(tables) == set(study.TABLES)
    for key, table in tables.items():
        assert set(table.columns) == set(study.TABLES[key].fields)
        assert not rule.check(key, table, study.TABLES)
        if "requests" in table:
            assert all(n == study.PUBLISHED_N[q, p] for n, q, p in zip(table.requests, table.question, table.population))
    record = tables["provenance"].iloc[0]
    assert record.input_sha256 == study.data.TABLE_SHA and record.m3_aggregates_sha256 == study.SCORES_SHA
    assert record.seed == 20261224 and record.draws == 4000 and record.plan == model.PLAN


def test_original_controls_reproduce_both_schedules_with_unchanged_rounding(tables):
    prior = study.published().reset_index()
    base = tables["scores"].query("method in @study.METHODS")
    both = base.merge(prior, on=study.KEYS + ["requests", "method"], validate="one_to_one")
    assert len(both) == len(base) == 48
    for col in ("brier", "verbal_brier"):
        np.testing.assert_allclose(both[col + "_x"], both[col + "_y"], atol=1e-9, rtol=0)


def test_all_paired_effects_match_scores_and_have_no_m3_incumbent_intervals(tables):
    values = tables["scores"].set_index(study.KEYS + ["method"]).brier
    paired = tables["paired"]
    assert not set(paired.opponent) & set(study.M3)
    for r in paired.itertuples():
        key = r.question, r.population, r.schedule
        current, baseline = values.loc[(*key, model.CLOCK)], values.loc[(*key, r.opponent)]
        assert r.difference == pytest.approx(current - baseline, abs=1.51e-9)
        assert r.relative_pct == pytest.approx(100 * (current / baseline - 1), abs=1.51e-6)
        assert r.difference_low <= r.difference_high and r.relative_low_pct <= r.relative_high_pct
        assert 0 <= r.windows_improved <= 8


def test_m3_comparisons_are_only_differences_of_reported_means(tables):
    prior = study.published()
    current = tables["scores"].set_index(study.KEYS + ["method"])
    comparisons = tables["m3_aggregate_only"]
    assert len(comparisons) == 64 and set(comparisons.m3_method) == set(study.M3)
    assert not any(c.endswith(("_high", "_low")) for c in comparisons)
    for r in comparisons.itertuples():
        key = r.question, r.population, r.schedule
        original = prior.loc[(*key, r.m3_method)]
        new = current.loc[(*key, r.method)]
        assert new.requests == r.requests == original.requests
        assert original.brier == r.m3_brier
        assert r.difference == pytest.approx(new.brier - original.brier, abs=1.51e-9)
        assert r.relative_pct == pytest.approx(100 * (new.brier / original.brier - 1), abs=1.51e-6)


def test_screen_can_never_be_rescued_by_a_secondary_method(tables):
    decisions = tables["decision"].set_index("question")
    assert decisions.loc["primary", "screen"] == "stop"
    for question in ("primary", "8h"):
        decision = decisions.loc[question]
        scores = tables["scores"].query(
            "question == @question and population == 'initial_support' and schedule == 'scheduled'").set_index("method")
        best = scores.loc[list(study.METHODS)].brier.idxmin()
        assert decision.strongest == best
        assert (decision.ambition == "met") == (scores.loc[model.CLOCK, "brier"] <= 0.95 * scores.loc[best, "brier"])
        rivals = {decision.simple, model.PLAIN}
        paired = tables["paired"].query(
            "question == @question and population == 'initial_support' and block_days == 7 and opponent in @rivals")
        scheduled = paired[paired.schedule == "scheduled"].set_index("opponent")
        late = paired[paired.schedule == "one_publication_late"]
        assert set(scheduled.index) == set(late.opponent) == rivals
        assert (decision.improved_under_delay == "yes") == (late.difference < 0).all()
        assert decision.windows_improved_against_both <= min(scheduled.windows_improved)
        selected = tables["calibration"].query(
            "question == @question and population == 'initial_support' and schedule == 'scheduled' and method == @model.CLOCK")
        qualifies = (question == "8h" and decision.windows_improved_against_both >= 6
                     and decision.service_guard == "clear" and decision.improved_under_delay == "yes"
                     and (scheduled.difference_high < 0).all()
                     and scheduled.loc[decision.simple, "relative_pct"] <= -2 and selected.mean_gap.abs().max() <= 0.05)
        assert (decision.screen == "independent study") == qualifies
