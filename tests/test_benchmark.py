"""Check time order, cohort alignment and the resampling arithmetic on invented data."""
import json

import numpy as np
import pandas as pd
import pytest

from benchmarks import compare as study
from b311.target import CLOSED, COMPETING


@pytest.fixture(scope="module")
def history():
    return study.generated_history()


def test_published_synthetic_results_can_be_recomputed():
    expected = json.loads((study.ROOT / "benchmarks/invented.json").read_text(encoding="utf-8"))
    result = study.run()
    if result != expected:
        print("Synthetic comparison differed on this platform.")
        print(json.dumps(result, allow_nan=False, sort_keys=True))
    assert result == expected
    assert result["scope"] == study.LABEL
    assert 0 < result["initial_support_fraction"] < 1
    for name in ("all_filings", "initially_supported"):
        scores = result[name]["models"]
        assert set(scores) == set(study.ARMS)
        for metrics in scores.values():
            assert np.mean(metrics["brier_by_horizon"]) == pytest.approx(metrics["mean_brier"], abs=.000001)


def test_duplicate_cases_cannot_buy_weight(history):
    with pytest.raises(ValueError, match="filing key"):
        study.forecast(pd.concat([history, history.iloc[:1]], ignore_index=True))


def test_early_exits_do_not_waive_common_follow_up(history):
    recent = history[history.opened_at >= study.OBSERVED - pd.Timedelta(days=2)]
    assert len(recent) and recent.closed_at.notna().any()
    with pytest.raises(ValueError, match="follow-up"):
        study.checked_truth(recent)


def test_competing_exits_are_zero_and_qualifying_closures_count(history):
    observed = history[history.opened_at.between(study.WINDOW, study.END)].reset_index(drop=True)
    outcomes = study.outcome_frame(observed, study.OBSERVED)
    labels = study.checked_truth(observed)
    competitor = (outcomes.state == COMPETING) & (outcomes.time_days < 1)
    closed = (outcomes.state == CLOSED) & (outcomes.time_days <= 1)
    assert competitor.any() and closed.any()
    assert (labels[competitor] == 0).all() and (labels[closed] == 1).all()


def test_five_minute_floor_respects_the_noon_publication():
    t = pd.to_datetime(["2026-08-03 11:59:59", "2026-08-03 12:00:00"])
    frame = pd.DataFrame({"opened_at": t, "service_raw": "Example"})
    queries = study.filing_inputs(frame)
    assert queries.neighborhood.isna().all()
    assert queries.opened_at.dt.minute.tolist() == [55, 0]
    assert list(study.information_cutoff(queries.opened_at)) == list(
        pd.to_datetime(["2026-08-02 08:30", "2026-08-03 08:30"]))


def test_future_rows_cannot_change_the_training_cutoff_or_issue_state(history):
    cutoff = pd.Timestamp("2026-08-02 08:30")
    current = history[history.source_system == study.NEW_SYSTEM]
    cohort = current[current.opened_at.between(study.WINDOW, study.WINDOW + pd.Timedelta(hours=11))]
    assert len(cohort)
    queries = study.filing_inputs(cohort)
    batch, _ = study.fit_recipe(study.CANDIDATE, history, cutoff, seed=study.SEED, n_rounds=5)
    assert batch.trees.params == {"num_threads": 1, "deterministic": True, "force_col_wise": True}
    past = study.as_of(history, cutoff)
    truncated, _ = study.fit_recipe(study.CANDIDATE, past, cutoff, seed=study.SEED, n_rounds=5)
    full, supported = study.daily_forecast(current, queries, cutoff, batch.trees)
    earlier, same = study.daily_forecast(past[past.source_system == study.NEW_SYSTEM], queries, cutoff, truncated.trees)
    np.testing.assert_array_equal(supported, same)
    for arm in study.ARMS:
        np.testing.assert_allclose(full[arm], earlier[arm], rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="Publication"):
        study.daily_forecast(current, queries, cutoff + pd.Timedelta(days=1), batch.trees)
    with pytest.raises(ValueError, match="Unexpected input"):
        study.daily_forecast(current, queries.assign(assigned_team="private"), cutoff, batch.trees)


def test_interval_resamples_complete_weeks_with_their_filing_counts():
    weeks = np.repeat(np.arange(8), [1, 2, 3, 4, 5, 6, 7, 8])
    loss = np.linspace(-.2, .3, len(weeks))
    for width in (1, 2):
        n = 8 // width
        blocks = [loss[weeks // width == k] for k in range(n)]
        draws = np.random.default_rng(study.SEED).integers(n, size=(study.RESAMPLES, n))
        means = [np.concatenate([blocks[i] for i in draw]).mean() for draw in draws]
        reference = np.quantile(means, [.025, .975]).round(6).tolist()
        assert study.paired_interval(loss, weeks, width) == reference
        assert study.paired_interval(np.zeros_like(loss), weeks, width) == [0., 0.]


@pytest.mark.parametrize("change", ["missing", "bad_order", "bad_truth", "short", "gap", "unknown_arm"])
def test_scores_require_complete_coherent_panels(change):
    weeks = np.arange(8)
    truth = np.tile([0., 1., 1.], (8, 1))
    predictions = {name: np.tile([.1, .6, .8], (8, 1)) for name in study.ARMS}
    if change == "missing":
        predictions[study.CONTROL][0, 0] = np.nan
    if change == "bad_order":
        predictions[study.CANDIDATE][1, 1] = .01
    if change == "bad_truth":
        truth[0, 2] = 0
    if change == "short":
        predictions[study.CANDIDATE] = predictions[study.CANDIDATE][:-1]
    if change == "gap":
        weeks[0] = 1
    if change == "unknown_arm":
        predictions["other"] = predictions.pop(study.CONTROL)
    with pytest.raises(ValueError):
        study.score(truth, predictions, weeks)
