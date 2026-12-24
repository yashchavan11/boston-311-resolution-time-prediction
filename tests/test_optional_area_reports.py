"""Verify M5 arithmetic and disclosure with aggregate reports only."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmarks.new_modeling import optional_area as model
from benchmarks.new_modeling import optional_area_study as study
from benchmarks.request_signals import report_fields as rule

ROOT = Path(__file__).resolve().parents[1] / "reports" / "optional_area"
KEY = ["question", "population", "area", "method"]
COUNTS = {("primary", "all"): 57_721, ("primary", "initial_support"): 45_827,
          ("8h", "all"): 62_902, ("8h", "initial_support"): 50_328}
INC = "incumbent"
CLOCK = "exposure_clock"
LOCATION = "same_filings_with_vs_without_area"


@pytest.fixture(scope="module")
def panels():
    return {f.stem: pd.read_csv(f) for f in ROOT.glob("*.csv")}


def test_m5_provenance_and_classified_panels(panels):
    sizes = {"scores": 68, "calibration": 136, "paired": 48, "decision": 4, "provenance": 1}
    assert set(panels) == set(sizes) == set(study.TABLES)
    for name, frame in panels.items():
        assert len(frame) == sizes[name] and not frame.isna().any().any()
        assert set(frame.columns) == set(study.TABLES[name].fields)
        assert not rule.check(name, frame, study.TABLES)
        if "requests" in frame:
            assert all(row.requests == COUNTS[row.question, row.population] for row in frame.itertuples())
    meta = panels["provenance"].iloc[0]
    assert meta.plan == model.PLAN == "a3e6ce2dfc474bf7f13b8655a9d68a9c4817a89d"
    assert meta.snapshot == study.data.SNAPSHOT and meta.input == study.data.TABLE_SHA
    assert meta.source == study.identity()
    assert (meta.minute_step, meta.seed, meta.draws) == (5, 20261224, 4000)
    assert 0 < meta.fit_seconds < meta.elapsed_seconds < 86400


def test_m5_cohorts_controls_and_calibration_match(panels):
    scores = panels["scores"].set_index(KEY, verify_integrity=True).sort_index()
    calibration = panels["calibration"].set_index(KEY + ["hours"], verify_integrity=True).sort_index()
    saved = study.m4.published()
    for q, pop in COUNTS:
        for area, simple in model.SIMPLE.items():
            part = scores.loc[(q, pop, area), :]
            assert set(part.index) == set(simple) | {INC, CLOCK}
            for method in part.index:
                key = (q, pop, area, method)
                score = scores.loc[key]
                assert 0 <= score.brier <= 1 and 0 <= score.worded_brier <= 1
                rows = calibration.loc[key, :]
                assert set(rows.index) == ({24, 72, 168} if q == "primary" else {8})
                assert (rows.gap.abs() <= rows.ece + 1e-9).all() and (rows.ece <= 1).all()
                # Published clock groups are constant within the five-minute step.
                if method in study.m4.METHODS:
                    before = saved.loc[(q, pop, "scheduled", method)]
                    assert before.requests == score.requests
                    assert abs(before.brier - score.brier) <= 1e-9
        for method in ("service", "service_recent", "slot"):
            np.testing.assert_array_equal(scores.loc[(q, pop, model.WITH, method)],
                                          scores.loc[(q, pop, model.WITHOUT, method)])


def test_m5_every_difference_matches_its_own_population_and_baseline(panels):
    scores = panels["scores"].set_index(KEY, verify_integrity=True).sort_index()
    pairs = panels["paired"].set_index(KEY + ["control", "block_days"], verify_integrity=True)
    expected = set()
    for q, pop in COUNTS:
        for area, simple in model.SIMPLE.items():
            part = scores.loc[(q, pop, area), :]
            best = part.loc[list(simple), "brier"].idxmin()
            for opponent in (INC, best):
                expected.add((q, pop, area, CLOCK, opponent))
        for method in (INC, CLOCK):
            expected.add((q, pop, LOCATION, method, "unspecified_area"))
    assert set(pairs.index) == {(*k, days) for k in expected for days in (7, 14)}
    for (q, pop, area, method, control, days), row in pairs.iterrows():
        if area == LOCATION:
            base, new = scores.loc[(q, pop, model.WITHOUT, method)], scores.loc[(q, pop, model.WITH, method)]
        else:
            base, new = scores.loc[(q, pop, area, control)], scores.loc[(q, pop, area, method)]
        assert abs(new.brier - base.brier - row.difference) < 2e-9
        assert abs(new.worded_brier - base.worded_brier - row.worded_difference) < 2e-9
        assert abs((new.brier / base.brier - 1) * 100 - row.relative_pct) < 2e-6
        assert row.blocks == (8 if days == 14 else 15 if q == "primary" else 16)
        assert 0 <= row.folds_better <= 8
        assert row.difference_low <= row.difference <= row.difference_high
        assert row.relative_low_pct <= row.relative_pct <= row.relative_high_pct


def test_m5_no_primary_gain_and_optional_early_area_only(panels):
    part = panels["scores"].query("population == 'initial_support'").set_index(["question", "area", "method"]).sort_index()
    direct = panels["paired"].query(
        "population == 'initial_support' and question == '8h' and area == @LOCATION and method == @CLOCK"
    ).set_index("block_days", verify_integrity=True)
    assert set(direct.index) == {7, 14}
    assert (direct.relative_pct <= -1).all() and (direct.difference_high < 0).all()
    assert (direct.folds_better >= 6).all() and (direct.worded_difference < 0).all()
    decisions = panels["decision"].set_index(["question", "area"], verify_integrity=True)
    for q in ("8h", "primary"):
        for area, simple in model.SIMPLE.items():
            table = part.loc[(q, area), :]
            best = table.loc[list(simple), "brier"].idxmin()
            choice = decisions.loc[(q, area)]
            assert choice.best_simple == best and choice.ambition == "missed"
            assert table.loc[CLOCK, "brier"] > .95 * table.loc[best, "brier"]
            if q == "8h":
                assert choice.area_screen == "optional"
                assert table.loc[CLOCK, "brier"] < table.loc[best, "brier"] < table.loc[INC, "brier"]
            else:
                assert choice.area_screen == "descriptive"
                assert table.loc[CLOCK, "brier"] > max(table.loc[best, "brier"], table.loc[INC, "brier"])
