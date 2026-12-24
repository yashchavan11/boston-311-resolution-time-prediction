"""Recalculate the M6 decisions from safe, published summaries alone."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmarks.new_modeling import lagged_errors_study as m

FOLDER = Path(__file__).resolve().parents[1] / "reports" / "lagged_errors"
BASE = ["question", "population", "schedule"]


@pytest.fixture(scope="module")
def tables():
    found = {p.stem: pd.read_csv(p) for p in FOLDER.glob("*.csv")}
    m.validate(found)
    return found


def test_only_frozen_methods_and_controls(tables):
    meta = tables["provenance"].iloc[0]
    assert meta.source_sha256 == m.identity() and meta.plan == m.PLAN
    assert meta.scores_sha256 == m.M5_SCORES
    assert meta.input_sha256 == m.data.TABLE_SHA and meta.seed == 20261224 and meta.draws == 4000
    assert tables["mix"].empty and set(tables["mix"]) == set(m.TABLES["mix"].fields)
    earlier = m.previous()
    scores = tables["scores"].set_index(BASE + ["method"], verify_integrity=True)
    assert len(scores) == 24
    for q, pop in m.N:
        for schedule in m.SCHEDULES:
            for method in m.METHODS:
                score = scores.loc[(q, pop, schedule, method)]
                assert score.requests == m.N[q, pop] and 0 <= score.brier <= 1 and 0 <= score.worded_brier <= 1
        saved = earlier.loc[(q, pop, "smooth_odds")]
        assert scores.loc[(q, pop, "scheduled", "baseline")].brier == pytest.approx(saved.brier, abs=1e-9)
        assert scores.loc[(q, pop, "scheduled", "baseline")].worded_brier == pytest.approx(saved.worded_brier, abs=1e-9)
    for row in tables["prior"].itertuples():
        ref = earlier.loc[(row.question, row.population, "incumbent")]
        new = scores.loc[(row.question, row.population, "scheduled", row.method)]
        assert row.m5_refit == ref.brier and row.requests == ref.requests
        assert row.difference == pytest.approx(new.brier - row.m5_refit, abs=2e-9)
        assert row.relative_pct == pytest.approx((new.brier / row.m5_refit - 1) * 100, abs=2e-6)
    assert not any(k.endswith(("_low", "_high")) for k in tables["prior"])


def test_original_fold_scores_match_all_paired_and_scale_claims(tables):
    scores = tables["scores"].set_index(BASE + ["method"])
    effects = tables["paired"].set_index(BASE + ["method", "control", "block_days"], verify_integrity=True)
    for q, pop in m.N:
        for s in m.SCHEDULES:
            for candidate, reference in m.CONTRASTS:
                left = scores.loc[q, pop, s, candidate]
                right = scores.loc[q, pop, s, reference]
                for block in (7, 14):
                    change = effects.loc[q, pop, s, candidate, reference, block]
                    assert change.difference == pytest.approx(left.brier - right.brier, abs=2e-9)
                    assert change.relative_pct == pytest.approx(100 * (left.brier / right.brier - 1), abs=2e-6)
                    assert change.worded_difference == pytest.approx(left.worded_brier - right.worded_brier, abs=2e-9)
                    assert change.difference_low <= change.difference <= change.difference_high
                    assert 0 <= change.folds_better <= 8
                    assert change.blocks == (8 if block == 14 else 15 if q == "primary" else 16)
    for row in tables["direction"].itertuples():
        effect = effects.loc[row.question, row.population, row.schedule, row.method, "baseline", 7]
        assert row.realized_gain == pytest.approx(-effect.difference, abs=1e-9)
        assert max(0, row.realized_gain) <= row.scale_bound + 1e-9
        assert row.scale_bound <= scores.loc[row.question, row.population, row.schedule, "baseline"].brier


def test_actual_calibration_gain_does_not_override_the_stop(tables):
    errors = tables["calibration"].set_index(BASE + ["method", "hours"], verify_integrity=True)
    assert (np.abs(errors.gap) <= errors.ece + 1e-9).all()
    for h in (24, 72, 168):
        current = errors.loc["primary", "initial_support", "scheduled", "recent", h]
        previous = errors.loc["primary", "initial_support", "scheduled", "baseline", h]
        assert current.ece < previous.ece and abs(current.gap) < abs(previous.gap)
    result = tables["decision"].iloc[0]
    assert result.screen == "stop" and result.ambition == "missed"
    assert m.decision(tables["paired"].to_dict("records"), tables["calibration"].to_dict("records")) == result.to_dict()
    tested = tables["paired"].query("population == 'initial_support' and method == 'recent' and control == 'baseline'")
    assert (tested.difference_low > 0).all() and (tested.worded_difference > 0).all()
