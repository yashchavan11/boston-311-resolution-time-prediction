"""Independent consistency checks on the released O1 aggregate tables only."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmarks.open_landmarks import reporting as rep
from benchmarks.open_landmarks import replay
from benchmarks.request_signals import report_fields as rf

REPORTS = Path(__file__).resolve().parents[1] / "reports" / "open_landmarks"


@pytest.fixture(scope="module")
def published():
    return {path.stem: pd.read_csv(path) for path in REPORTS.glob("*.csv")}


def test_all_and_only_classified_public_fields_leave_the_study(published):
    assert {"coverage", "loss", "provenance"} <= set(published) <= set(rep.TABLES)
    for key, table in published.items():
        assert set(table.columns) == {c for c in rep.TABLES[key].fields if not c.startswith("_")}
        assert not rf.check(key, table, rep.TABLES)
        assert not table.empty
    record = published["provenance"].iloc[0]
    assert record.plan == replay.PLAN and record.reference == replay.REFERENCE
    assert record.contract == "0.4.2" and record.method == "open-counting-rescaled-1"
    assert record.input_sha256 == replay.data.TABLE_SHA


def test_calendar_groups_and_abstentions_reconcile(published):
    counts = published["coverage"].pivot(index="age", columns="stage", values="requests").fillna(0)
    assert set(counts.index) == set(replay.AGES)
    for _, row in counts.iterrows():
        only = sum(row.get(name, 0) for name in ("unusually_long", "limited_history", "comparison_only"))
        assert row.assigned >= row.still_open == row.weekly_sentence + row.unsupported_or_held + only
        assert rf.count_is_safe(row.assigned - row.still_open)
    for _, row in published["loss"].iterrows():
        assert row.requests == counts.loc[row.age, "weekly_sentence"]
    if "unusual" in published:
        for _, row in published["unusual"].iterrows():
            assert row.requests == counts.loc[row.age, "unusually_long"]
    if "headlines" in published:
        for _, row in published["headlines"].iterrows():
            totals = counts.loc[row.age]
            assert totals.still_open - totals.unsupported_or_held == row.issued
            assert row.judged <= row.issued and rf.count_is_safe(row.issued - row.judged)


def test_numerical_results_reconcile_and_preserve_the_predeclared_evidence_floor(published):
    loss = published["loss"]
    assert replay.LONG in set(loss.age)
    np.testing.assert_allclose(loss.sentence_brier - loss.probability_brier, loss.sentence_minus_probability,
                               rtol=0, atol=1.51e-6)
    assert (loss.difference_low <= loss.difference_high).all()
    assert (loss.optimism_low <= loss.optimism_high).all()
    for label in ("loss", "sentences", "unusual", "headlines"):
        if label not in published:
            continue
        rows = published[label]
        n = rows.judged if label == "headlines" else rows.requests
        assert (n >= 500).all() and rows.weeks.between(8, 13).all()


def test_each_released_sentence_gets_the_interpretation_of_its_ordinary_band(published):
    if "sentences" not in published:
        pytest.skip("Sentence details withheld by the reporting safeguards")
    rows = published["sentences"]
    for _, row in rows.iterrows():
        tenth = next(i for i in range(10) if replay.phrase(i) == row.sentence)
        assert tenth <= {"12 hours": 9, "2 days": 6, "7 or 14 days": 3}[row.age]
        low = max(0, tenth / 10 - 0.05)
        high = tenth / 10 + 0.05
        # The decision uses exact counts. A public share can round onto a boundary.
        slack = 0.5 * 10 ** -min(4, len(str(int(row.requests))) - 1) + 1e-12
        if row.point_check == "inside":
            assert low - slack <= row.observed <= high + slack
        elif row.point_check == "too high":
            assert row.observed <= low + slack
        else:
            assert row.point_check == "too low" and row.observed >= high - slack
    totals = published["loss"].set_index("age").requests
    shown = rows.groupby("age").requests.sum()
    assert all(n >= 0 and rf.count_is_safe(n) for n in totals - shown.reindex(totals.index, fill_value=0))


def test_policy_uses_the_original_display_population_and_requires_evidence(published):
    if "pause" not in published:
        pytest.skip("Pause details withheld by the reporting safeguards")
    table = published["pause"]
    assert len(table) == 1 and table.age.iloc[0] == replay.LONG
    row = table.iloc[0]
    before = published["loss"].set_index("age").loc[replay.LONG]
    assert row.random_withdrawal_expected_brier == before.sentence_brier
    assert before.requests > row.paused and rf.count_is_safe(before.requests - row.paused)
    opened = published["coverage"].set_index(["age", "stage"]).loc[(replay.LONG, "still_open"), "requests"]
    assert row.lost_coverage == round(row.paused / opened, min(4, len(str(int(opened))) - 1))
    if row.paused < 500 or row.weeks < 8:
        assert row.decision == "insufficient" and pd.isna(row.observed_low) and pd.isna(row.observed_high)
    elif row.decision == "shadow check only":
        assert row.paused / opened <= 0.05 and (row.observed_high <= 0.25 or row.observed_low >= 0.35)
    else:
        assert row.decision == "stop"
