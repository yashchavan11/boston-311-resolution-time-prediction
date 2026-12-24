"""Audit M1 independently from published aggregate tables. No case data needed."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmarks.new_modeling import maturity as study

REPORTS = Path(__file__).resolve().parents[1] / "reports"
FOLDER = REPORTS / "new_modeling" / "maturity"


@pytest.fixture(scope="module")
def tables():
    return {p.stem: pd.read_csv(p) for p in FOLDER.glob("*.csv")}


def scheduled(tables):
    rows = tables["comparisons"]
    return rows[(rows.availability == "scheduled") & (rows.block_days == 7)].copy()


def test_every_original_control_matches_the_earlier_same_population_aggregate(tables):
    prior = pd.read_csv(REPORTS / "request_signals" / "baselines" / "scores.csv",
                        usecols=["population", "model", "horizon", "requests", "score"])
    current = scheduled(tables).rename(columns={"method": "model"})
    current["horizon"] = current["question"].replace({"8h": "8 hours", "30d": "30 days"})
    current["population"] = current.population.replace({"initial_support": "answered", "all": "all requests"})
    paired = current.merge(prior, on=["population", "model", "horizon", "requests"], how="left", validate="one_to_one")
    assert len(paired) == 36 and paired.score.notna().all()
    np.testing.assert_allclose(paired.control_brier, paired.score, atol=1e-9, rtol=0)


def test_paired_scores_and_strongest_comparators_reconcile(tables):
    rows = scheduled(tables)
    for _, part in rows.groupby(["population", "question"]):
        assert set(part.method) == set(study.METHODS)
        assert part.requests.nunique() == 1
        best = part.loc[part.control_brier.idxmin()]
        assert part.strongest_control.eq(best.method).all()
        np.testing.assert_allclose(part.vs_strongest_control_pct, 100 * (part.mature_brier / best.control_brier - 1),
                                   atol=1.1e-6, rtol=0)
    for frame in (tables["comparisons"], tables["folds"]):
        np.testing.assert_allclose(frame.difference, frame.mature_brier - frame.control_brier, atol=1.1e-9, rtol=0)
        np.testing.assert_allclose(frame.relative_pct, 100 * (frame.mature_brier / frame.control_brier - 1),
                                   atol=1.1e-6, rtol=0)
    assert (rows.difference_high >= rows.difference_low).all()
    assert (rows.relative_high_pct >= rows.relative_low_pct).all()


def test_supported_fold_losses_are_pooled_by_requests_and_screen_is_reproducible(tables):
    rows = scheduled(tables)
    main = rows[(rows.method == study.MAIN) & (rows.question == "primary") & (rows.population == "initial_support")].iloc[0]
    folds = tables["folds"]
    assert len(folds) == folds.fold.nunique() == 8
    assert folds.requests.sum() == main.requests
    for key in ("control_brier", "mature_brier", "difference"):
        assert np.average(folds[key], weights=folds.requests) == pytest.approx(main[key], abs=1e-9, rel=0)
    assert tables["provenance"].iloc[0].primary_screen == ("advance" if study.passes_screen(tables) else "stop")
    assert tables["provenance"].iloc[0].plan_commit == study.PLAN_COMMIT
    assert tables["provenance"].iloc[0].table_sha256 == study.data.TABLE_SHA


def test_no_hidden_population_or_unclassified_columns_are_in_the_release(tables):
    assert {f"maturity/{key}.csv" for key in tables} == set(study.TABLES)
    for key, frame in tables.items():
        name = f"maturity/{key}.csv"
        assert set(frame.columns) == set(study.TABLES[name].fields)
        assert not study.rule.check(name, frame, study.TABLES)
        if "population" in frame:
            assert set(frame.population) == {"all", "initial_support"}
