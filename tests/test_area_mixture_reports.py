"""Independent arithmetic audit of the published M7 tables. Never opens a case file."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmarks.new_modeling import area_mixture as m, area_mixture_study as study
from benchmarks.request_signals import report_fields

PANEL = Path(__file__).resolve().parents[1] / "reports" / "area_mixture"
KEY = ["question", "population", "method"]


@pytest.fixture(scope="module")
def evidence():
    assert {p.name for p in PANEL.iterdir()} == {f"{k}.csv" for k in study.TABLES}
    data = {k: pd.read_csv(PANEL / (k + ".csv")) for k in study.TABLES}
    study.validate(data)
    return data


def test_only_reviewed_measurements_and_matching_versions(evidence):
    meta = evidence["provenance"].iloc[0]
    assert meta.implementation == "f71c3066074ede2a53a6f6e7e0a99e734be0c28a"
    assert meta.plan == m.PLAN == "06d448ea438e81aeb7b600bc9f69495068915a4a"
    assert meta.source == study.identity() and meta.input == study.data.TABLE_SHA
    assert meta.days == 56 and meta.strength == 50 and meta.minutes == 5 and meta.draws == 4000
    assert 0 < meta.fit_seconds < meta.elapsed_seconds
    for name, table in evidence.items():
        assert set(table) == set(study.TABLES[name].fields)
        assert not report_fields.check(name, table, study.TABLES)
        if "requests" in table:
            assert all(r.requests == study.COUNTS[r.question, r.population] for r in table.itertuples())


@pytest.mark.parametrize("question, population", list(study.COUNTS))
def test_control_identity_and_numerical_comparisons(evidence, question, population):
    prior = study.reference()
    score = evidence["scores"].set_index(KEY, verify_integrity=True).sort_index().loc[(question, population), :]
    gaps = evidence["calibration"].set_index(KEY + ["hours"], verify_integrity=True).sort_index()
    assert set(score.index) == set(m.MODELS) and score.brier.between(0., 1.).all()
    for method in (*m.SIMPLE, m.DEFAULT):
        previous = "incumbent" if method == m.DEFAULT else method
        old = prior["scores"].loc[(question, population, previous)]
        row = score.loc[method]
        assert row.requests == old.requests
        np.testing.assert_allclose(row[["brier", "worded_brier"]].to_numpy(dtype=float),
                                   old[["brier", "worded_brier"]].to_numpy(dtype=float), atol=1e-6, rtol=0)
        for hour in ([8] if question == "8h" else [24, 72, 168]):
            original = prior["calibration"].loc[(question, population, previous, hour)]
            current = gaps.loc[(question, population, method, hour)]
            np.testing.assert_allclose([current.gap, current.ece], [original.gap, original.ece], atol=1e-6, rtol=0)
    best = score.loc[list(m.SIMPLE), "brier"].idxmin()
    assert best == ("day_part" if question == "primary" else "smooth")
    frame = evidence["paired"]
    contrasts = frame[(frame.question == question) & (frame.population == population)]
    assert len(contrasts) == 4 and set(contrasts.control) == {best, m.DEFAULT}
    for result in contrasts.itertuples():
        base, mix = score.loc[result.control], score.loc[m.MIX]
        assert result.difference == pytest.approx(mix.brier-base.brier, abs=2e-9)
        assert result.relative_pct == pytest.approx(100*(mix.brier/base.brier-1), abs=2e-6)
        assert result.worded_difference == pytest.approx(mix.worded_brier-base.worded_brier, abs=2e-9)
        assert result.blocks == (8 if result.block_days == 14 else (15 if question == "primary" else 16))
        assert result.difference_low <= result.difference_high
        assert result.relative_low_pct <= result.relative_high_pct


def test_advance_is_impossible_on_the_primary_measure(evidence):
    decisions = evidence["decision"].set_index("question")
    assert decisions.loc["primary","screen"] == "stop" and decisions.loc["primary","ambition"] == "missed"
    assert decisions.loc["primary","joint_folds"] == 3 and decisions.loc["8h","screen"] == "descriptive"
    primary = evidence["paired"].query("question == 'primary' and population == 'initial_support'")
    assert primary.difference_low.lt(0).all() and primary.difference_high.gt(0).all()
    assert primary.folds_better.eq(5).all()
    assert primary.relative_pct.gt(-1).all()
    panel = evidence["scores"].query("question == 'primary' and population == 'initial_support'").set_index("method")
    assert panel.loc["pooled_mix","brier"] < panel.loc["service_slot_mix","brier"]
    assert set(evidence["paired"].query("question == 'primary' and population == 'all'").service_check) == {"incomplete"}
    assert evidence["paired"].query("question == '8h' and control == 'smooth'").folds_better.eq(0).all()
