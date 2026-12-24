"""Audit M3 from the checked summaries. No dependence on source files or case-level predictions."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmarks.new_modeling import publication_replay as replay


@pytest.fixture(scope="module")
def tables():
    folder = Path(__file__).resolve().parents[1] / "reports/new_modeling/publication_replay"
    return {p.stem: pd.read_csv(p) for p in folder.glob("*.csv")}


def test_evidence_is_complete_and_uses_the_declared_settings(tables):
    replay.validate(tables)
    for name, keys in [("scores", ["schedule", "population", "question", "method"]),
                       ("calibration", ["schedule", "population", "question", "method", "hours"]),
                       ("comparisons", ["schedule", "population", "question", "opponent", "block_days"])]:
        assert not tables[name].duplicated(keys).any()


def test_unchanged_simple_comparators_match_the_earlier_study(tables):
    earlier = pd.read_csv(Path(__file__).resolve().parents[1] / "reports/new_modeling/clock_blend/scores.csv")
    scheduled = tables["scores"].query("schedule == 'scheduled'")
    match = scheduled[scheduled.method.isin(replay.METHODS)].merge(
        earlier, on=["method", "question", "population", "requests"], how="inner", validate="one_to_one")
    assert len(match) == 24
    np.testing.assert_allclose(match.brier_x, match.brier_y, atol=1e-9, rtol=0)


def test_each_change_has_the_right_sign_denominator_and_sample(tables):
    scores = tables["scores"].set_index(["question", "schedule", "population", "method"])
    for pair in tables["comparisons"].itertuples():
        ref = scores.loc[pair.question, pair.schedule, pair.population, pair.opponent]
        proposed = scores.loc[pair.question, pair.schedule, pair.population, "clock_blend"]
        assert pair.requests == ref.requests == proposed.requests
        assert pair.difference == pytest.approx(proposed.brier - ref.brier, abs=1.6e-9)
        assert pair.relative_pct == pytest.approx(100 * (proposed.brier / ref.brier - 1), abs=1.1e-6)
        assert pair.difference_low < pair.difference_high
        assert pair.relative_low_pct < pair.relative_high_pct
        assert pair.blocks == (8 if pair.block_days == 14 else 15 if pair.question == "primary" else 16)


def test_the_short_horizon_screen_cannot_promote_the_primary_method(tables):
    decisions = tables["decision"].set_index("question")
    assert decisions.loc["primary", "screen"] == "stop" and decisions.ambition.eq("missed").all()
    eight = decisions.loc["8h"]
    assert eight.screen == "independent_study" and eight.service_guard == "clear"
    pairs = tables["comparisons"].query("question == '8h' and population == 'initial_support'")
    assert (pairs.windows_improved >= 6).all() and (pairs.difference_high < 0).all()
    assert (pairs[pairs.opponent == "incumbent"].relative_pct <= -2).all()
    gap = tables["calibration"].query("hours == 8 and method == 'clock_blend' and population == 'initial_support'")
    assert (gap.mean_gap.abs() < .05).all()
