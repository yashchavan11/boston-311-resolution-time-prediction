"""Synthetic-only D1 controls. No City or E4 files are opened by these tests."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from benchmarks.new_modeling.clock_blend import ORIGINAL
from benchmarks.new_modeling.maturity import FOLDS
from benchmarks.new_modeling.maturity_replay import StudyError
from benchmarks.resident_display import disclosure as guard
from benchmarks.resident_display.measure import cluster_interval, duration_events, full_duration, measurements, word_score
from benchmarks.resident_display.reference import EXTRA, GuardError, PLAN, UI, WITHHELD, check_sources, load_reference, verify_blob
from benchmarks.resident_display.replay import (
    CACHE_SHA, EDGES, Cases, DURATION, FREQUENCY, NO_NUMBER, Shown, all_displays, full_curves, render, source,
)
from benchmarks.resident_display import run


@pytest.fixture(scope="module")
def reference():
    checkout = os.environ.get("DISPLAY_REPLAY_UI")
    if not checkout:
        pytest.skip("Set DISPLAY_REPLAY_UI to the local checkout containing the pinned display source")
    check_sources()
    return load_reference(Path(checkout))


def cases(names):
    n = len(names)
    return Cases(np.array(names, object), np.full(n, "supported", object), np.ones((n, 5), bool),
                 np.full(n, np.inf), np.full(n, 200.0), np.ones(n, bool), np.arange(n) % 16)


def test_reference_pin_rejects_any_other_source():
    with pytest.raises(GuardError):
        verify_blob(b"changed", "0" * 40)


def test_uses_only_pinned_filing_functions(reference):
    run.examples(reference)
    assert reference.form(reference.policy, EXTRA) == "share"
    assert reference.form(reference.mechanical(), EXTRA) == "duration"
    assert reference.form(reference.policy, WITHHELD) == "no_number"
    assert not hasattr(reference.display, "create_app")


@pytest.mark.parametrize("share,expected", [
    (0.0, "very few"), (0.05, "very few"), (0.0501, "about 1 in 10"), (0.15, "about 2 in 10"),
    (0.4499, "about 4 in 10"), (0.45, "about half"), (0.55, "about 6 in 10"),
    (0.65, "about 7 in 10"), (0.9499, "about 9 in 10"), (0.95, "almost all"),
])
def test_frequency_ties_match_the_reviewed_renderer(reference, share, expected):
    assert reference.display.share_words(share)[0] == expected


def test_pending_horizon_cannot_authorize_a_duration(reference):
    demo = cases(["Needle Pickup"] * 3)
    demo.offered[1:, 3] = False
    demo.offered[2, 4] = False
    p = np.where(EDGES < 14, 0.3, 0.8)
    result = render(reference, demo, np.repeat(p[None, :], 3, axis=0))
    assert list(result.mode) == [DURATION, FREQUENCY, FREQUENCY]
    assert list(result.days) == [0, 7, 7]


def test_old_policy_does_not_change_unrelated_issues(reference):
    demo = cases([EXTRA, WITHHELD, "Sticker Request", "Pothole", "New issue", EXTRA])
    demo.status[-1] = "unsupported"
    five, six = all_displays(reference, demo, {"incumbent": np.ones((6, len(EDGES))) * 0.7})
    assert list(five["incumbent"].mode) == [FREQUENCY, NO_NUMBER, DURATION, FREQUENCY, NO_NUMBER, NO_NUMBER]
    assert list(six.mode) == [DURATION, NO_NUMBER, DURATION, FREQUENCY, NO_NUMBER, NO_NUMBER]


def test_closure_boundaries_and_hand_offs():
    y = np.array([0.5, 0.99, 1, 2, 3, 3.01, np.inf])
    result = duration_events(y, np.ones(len(y)))
    assert result["by_stated"].tolist() == [True, True, True, False, False, False, False]
    assert result["within_factor_two"].tolist() == [False, True, True, True, False, False, False]
    assert result["late_after_three_times"].tolist() == [False, False, False, False, False, True, True]


def test_mature_windows_exclude_equality_and_do_not_select_known_events():
    demo = cases(["Test"] * 4)
    demo.observed_hours[:] = [168, 169, 216, 216.0001]
    demo.closed_hours[:] = [1, 1, 2, np.inf]
    shown = Shown(np.ones(4), np.array([1, 1, 72, 72]), np.zeros(4, bool),
                  np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4))
    assert full_duration(demo, shown).tolist() == [False, True, False, True]


def cache_example():
    rows = np.array([3, 8, 11])
    view = SimpleNamespace(rows=rows, dates=pd.Series([FOLDS[0].train_cutoff] * 3))
    parts = [{"row": i, "model": m, "fold": FOLDS[0].name, "cif": np.linspace(0.02, 0.97, len(EDGES))}
             for m in ORIGINAL.values() for i in rows[::-1]]
    return pd.DataFrame(parts), view


def test_cache_sorts_valid_rows_and_keeps_every_edge():
    table, view = cache_example()
    full = full_curves(table, view)
    assert set(full) == {"service", "slot", "incumbent"}
    assert full["incumbent"].shape == (len(view.rows), len(EDGES))


@pytest.mark.parametrize("wrong", ["position", "fold", "grid", "shape", "missing", "infinite", "unapproved", "blend"])
def test_ambiguous_cache_is_rejected(wrong):
    table, view = cache_example()
    if wrong == "position":
        table.loc[0, "row"] += 1
    elif wrong == "fold":
        table.loc[0, "fold"] = "wrong"
    elif wrong == "grid":
        table.loc[0, "cif"][1] = 2
    elif wrong == "shape":
        table.at[0, "cif"] = np.ones(len(EDGES) - 1)
    elif wrong == "missing":
        table = table.iloc[1:]
    elif wrong == "infinite":
        table.loc[0, "cif"][2] = np.inf
    elif wrong == "unapproved":
        table["other"] = True
    else:
        table.loc[len(table) - 1, "cif"][1] += 0.001  # outside the four previously checked edges
    with pytest.raises((StudyError, GuardError, ValueError)):
        full_curves(table, view)


def test_frequency_comparator_cannot_shop_for_its_own_deadline(reference):
    p = np.array([np.where(EDGES < 3, 0.8, 0.92)])
    result = word_score(reference, p, np.array([3]), np.array([True]), np.array([True]))
    assert result[0] == pytest.approx((1 - 0.90) ** 2)


def test_block_uncertainty_changes_with_dependence():
    blocks = np.repeat(np.arange(8), 22)
    values = np.repeat([0.04, -0.04] * 4, 22)
    lo, hi = cluster_interval(values, blocks)
    assert lo < 0 < hi and hi == pytest.approx(-lo)
    lo, hi = cluster_interval(values, blocks // 2)
    assert hi - lo < 1e-12
    assert cluster_interval(values[:23], blocks[:23]) is None


def row(mask, positive):
    return dict(category="five", scored=int(mask.sum()), strictly_under_hour=float(positive[mask].mean()))


def test_rejects_small_hidden_difference_despite_safe_denominators():
    a = np.arange(100) < 50
    b = np.roll(a, 1)
    y = np.arange(100) % 2 == 0
    report = guard.Disclosure(len(a), prior=[a])
    assert not report.add("under_hour", row(b, y), b, outcomes=(y,))
    assert not report.tables["under_hour"]
    assert report.add("under_hour", row(a, y), a, outcomes=(y,))


def test_rejects_small_joint_remainder_from_two_otherwise_safe_rates():
    all_cases = np.ones(100, bool)
    first = np.arange(100) < 50
    second = np.roll(first, 1)
    report = guard.Disclosure(len(first))
    assert report.add("under_hour", row(all_cases, first), all_cases, outcomes=(first,))
    assert not report.add("under_hour", row(all_cases, second), all_cases, outcomes=(second,))


@pytest.mark.parametrize("size", [1, 10, 90, 99])
def test_unsafe_rate_or_complement_rejected(size):
    group = np.ones(100, bool)
    y = np.arange(100) < size
    report = guard.Disclosure(100)
    assert not report.add("under_hour", row(group, y), group, outcomes=(y,))


def test_refuses_unclassified_fields_even_after_validation():
    group = np.ones(100, bool)
    y = np.arange(100) < 30
    report = guard.Disclosure(100)
    with pytest.raises(GuardError):
        report.add("under_hour", dict(row(group, y), new_value=True), group)
    assert report.add("under_hour", row(group, y), group, outcomes=(y,))
    report.tables["under_hour"][0]["unknown"] = "x"
    with pytest.raises(GuardError):
        guard.serialize(report)


def test_provenance_fields_are_also_classified():
    valid = dict(protocol=PLAN, display_source=UI, implementation="a" * 40, development_snapshot=source.SNAPSHOT,
                 development_end_exclusive="2026-11-23", cache_sha256=CACHE_SHA, script_sha256="c" * 64,
                 payload_sha256="d" * 64, run_utc="20261224T220000Z", study="D1_historical_filing_display")
    assert json.loads(run.provenance(valid)) == valid
    with pytest.raises(GuardError):
        run.provenance(dict(valid, extra="unknown"))


def test_aggregate_run_on_invented_cases(reference):
    demo = cases(np.repeat(["Needle Pickup", EXTRA, "Pothole", WITHHELD, "Unsupported"], 1600))
    demo.status[-1600:] = "unsupported"
    demo.closed_hours[:] = np.resize(np.array([0.25, 0.6, 1, 1.8, 2.7, 15, 95, np.inf]), len(demo.names))
    demo.week[:] = np.repeat(np.arange(16), 100).tolist() * 5
    curves = {"service": np.full((len(demo.names), len(EDGES)), 0.4),
              "slot": np.full((len(demo.names), len(EDGES)), 0.6),
              "incumbent": np.full((len(demo.names), len(EDGES)), 0.7)}
    answers, six = all_displays(reference, demo, curves)
    result = measurements(reference, demo, answers, six, curves)
    assert result.tables["coverage"][0]["eligible"] == len(demo.names)
    assert result.tables["coverage"][0]["duration"] == 1600
    assert result.tables["coverage"][0]["frequency"] == 3200
    assert result.tables["coverage"][0]["no_number"] == 3200
    overall = result.tables["duration"][0]
    assert overall["within_factor_two"] == 0.375 and overall["late_after_three_times"] == 0.375
    assert result.tables["paired"] and result.tables["phrases"]
    assert all(b"Unsupported" not in b for b in guard.serialize(result).values())


def test_default_cli_does_not_open_any_case_data(monkeypatch, reference):
    def forbidden():
        raise AssertionError("Unexpected development read")
    monkeypatch.setattr(run, "inputs", forbidden)
    assert run.main(["--ui-repo", os.environ["DISPLAY_REPLAY_UI"]]) == 0


def test_no_overwrite_even_if_a_previous_report_is_incomplete(tmp_path, monkeypatch, reference, capsys):
    def forbidden():
        raise AssertionError("Unexpected development read")
    monkeypatch.setattr(run, "inputs", forbidden)
    monkeypatch.setattr(run, "DEST", tmp_path)
    assert run.main(["--ui-repo", os.environ["DISPLAY_REPLAY_UI"], "--development"]) != 0
    assert "publication guard" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []
