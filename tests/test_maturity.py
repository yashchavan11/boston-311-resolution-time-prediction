"""M1 inference, alignment and release guards on deterministic invented observations."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from b311.evaluate import ece
from benchmarks.new_modeling import common, maturity as m
from benchmarks.new_modeling.maturity_replay import StudyError


def invented():
    dates = pd.Series(pd.date_range("2026-08-03", periods=112, freq="D").repeat(80))
    i = np.arange(len(dates))
    # Four balanced eligibility groups in every week with sufficient support for all differences.
    group = i % 4
    outcomes = np.array([1, 13, 60, 96, 200, 1000, 5000, 0, 555, 670])[(i // 4) % 10]
    labels = (outcomes[:, None] <= np.array(m.HOURS)).astype(float)
    labels[i >= 82 * 80, -1] = np.nan
    labels[i >= 105 * 80, 3] = np.nan
    labels[i >= 111 * 80, :] = np.nan
    view = SimpleNamespace(labels=labels, dates=dates, supported=group > 0, allowed=group > 1, offered_month=group > 2)
    base = np.broadcast_to(np.array([0.10, 0.18, 0.22, 0.31, 0.48]), labels.shape).copy()
    correction = np.array([0.02, 0.03, 0.04, 0.05, 0.06])
    first = {name: base.copy() for name in m.METHODS}
    second = {name: base + correction for name in m.METHODS}
    late = ({m.MAIN: base.copy()}, {m.MAIN: base + correction})
    return view, first, second, late


@pytest.fixture
def tables():
    result = m.build_reports(*invented())
    result["provenance"] = m._provenance("2026-12-24T12:00:00Z", 3.25, m.passes_screen(result))
    return result


def test_recomputed_relative_interval_is_paired_and_uses_each_draws_baseline():
    a = np.repeat([0.1, 0.8, 0.5], [100, 50, 150])
    b = 0.9 * a
    blocks = np.repeat([2, 4, 6], [100, 50, 150])
    got = m.intervals(a, b, blocks)
    assert got["relative_low_pct"] == pytest.approx(-10)
    assert got["relative_high_pct"] == pytest.approx(-10)
    assert got["difference_low"] < got["difference_high"] < 0
    assert got == m.intervals(a, b, blocks)
    assert m.intervals(a, a, blocks)["difference_high"] == 0
    assert m.comparison(a, b)["difference"] == pytest.approx((b - a).mean())


def test_blocks_are_monday_aligned_and_partly_observed_last_fold_stays_separate():
    dates = pd.Series(pd.to_datetime(["2026-08-03", "2026-08-09", "2026-08-10", "2026-08-17", "2026-11-15"]))
    assert m.blocks_for(dates, 7).tolist() == [0, 0, 1, 2, 14]
    assert m.blocks_for(dates, 14).tolist() == [0, 0, 0, 1, 7]


def test_common_cases_cannot_be_silently_dropped():
    a = np.ones(500)
    b = a.copy()
    b[-1] = np.nan
    with pytest.raises(StudyError):
        m._loss(np.c_[b], np.c_[a])
    with pytest.raises(StudyError):
        m.intervals(a, b, np.arange(500) // 50)
    with pytest.raises(StudyError):
        m.comparison(a, b[:-1])
    with pytest.raises(StudyError):
        m.intervals(a, a, np.r_[np.zeros(495), np.ones(5)])


def test_calibration_residual_aggregation_matches_ten_band_reference():
    p = np.linspace(0, 1, 2001)
    y = (p > 0.35).astype(float)
    gap, aggregate = m.calibration(p, y)
    assert aggregate == pytest.approx(ece(p, y))
    assert gap == pytest.approx(p.mean() - y.mean())


@pytest.mark.parametrize("positive, total", [(3, 900), (493, 500), (1, 8), (10, 20)])
def test_unsafe_numerator_or_complement_holds_back_entire_collection(positive, total):
    with pytest.raises(StudyError, match="Unsafe"):
        m.protect_outcomes((np.arange(total) < positive).reshape(-1, 1))


def test_a_small_atom_recoverable_only_through_three_totals_is_refused():
    i = np.arange(500)
    m.protect_overlap([i < 400, i < 200, (i >= 200) & (i < 375)])
    with pytest.raises(StudyError, match="Overlapping"):
        m.protect_overlap([i < 400, i < 200, (i >= 200) & (i < 395)])


def test_reports_are_complete_and_safe_through_real_publisher(tmp_path, tables):
    m._verify_configuration()
    m.check_reports(tables)
    assert m.passes_screen(tables)
    for name, table in tables.items():
        common.write(table.round(9), tmp_path / "maturity", name)
        written = pd.read_csv(tmp_path / "maturity" / f"{name}.csv")
        assert not m.rule.check(f"maturity/{name}.csv", written, m.TABLES)
    comparisons = tables["comparisons"]
    assert set(comparisons.population) == set(tables["calibration"].population) == {"initial_support", "all"}
    assert len(comparisons[comparisons.availability == "one_day_late"]) == 1
    matched = comparisons[(comparisons.question == "primary") & (comparisons.population == "initial_support")]
    assert matched.requests.nunique() == 1
    assert matched.requests.iloc[0] == tables["folds"].requests.sum()
    assert (tables["calibration"].query("horizon_hours in [24,72,168]").groupby("population").requests.nunique() == 1).all()


def test_no_new_post_restriction_counts_or_inferable_statistics_leave_memory():
    view, a, b, delayed = invented()
    base = m.build_reports(view, a, b, delayed)
    view.allowed[:] = False
    view.offered_month[:] = False
    changed = m.build_reports(view, a, b, delayed)
    for key in base:
        pd.testing.assert_frame_equal(base[key], changed[key])


@pytest.mark.parametrize("case", ["unrecognized", "small", "nan", "unexpected", "bad_model", "incomplete", "extra"])
def test_unclassified_or_incomplete_tables_do_not_pass(tables, case):
    if case == "unrecognized":
        tables["comparisons"]["hidden"] = 8
    if case == "small":
        tables["calibration"].loc[0, "requests"] = 6
    if case == "nan":
        tables["folds"].loc[0, "mature_brier"] = np.nan
    if case == "unexpected":
        tables["provenance"].loc[0, "plan_commit"] = "unexpected"
    if case == "bad_model":
        tables["comparisons"].loc[0, "method"] = "unexpected"
    if case == "incomplete":
        tables["folds"] = tables["folds"].iloc[1:]
    if case == "extra":
        tables["unknown"] = pd.DataFrame()
    with pytest.raises(StudyError):
        m.check_reports(tables)


@pytest.mark.parametrize("problem", ["folds", "interval", "gain", "all", "gap"])
def test_only_the_predeclared_primary_screen_can_advance(tables, problem):
    pair = tables["comparisons"]
    focus = (pair.population == "initial_support") & (pair.method == m.MAIN) & (pair.question == "primary")
    if problem == "folds":
        tables["folds"].loc[:2, "difference"] = 0
    elif problem == "interval":
        pair.loc[focus, "difference_high"] = 0
    elif problem == "gain":
        pair.loc[focus, "relative_pct"] = -0.99
    elif problem == "all":
        pair.loc[(pair.population == "all") & (pair.method == m.MAIN), "relative_pct"] = 1.01
    else:
        cal = tables["calibration"]
        cal.loc[(cal.method == m.MAIN) & (cal.population == "initial_support") & (cal.horizon_hours == 24), "mature_gap"] = 0.5
    assert not m.passes_screen(tables)


def test_guarded_runner_never_overwrites_and_stops_on_failed_pilot(tmp_path, monkeypatch):
    def failure(_):
        raise StudyError("pilot failed")

    output = tmp_path / "maturity"
    monkeypatch.setattr(m.data, "load_development", lambda: object())
    monkeypatch.setattr(m, "pilot", failure)
    monkeypatch.setattr(m, "prepare", lambda *_args, **_kwargs: pytest.fail("full replay must not start"))
    with pytest.raises(StudyError, match="pilot"):
        m.run(output)
    assert not output.exists()
    output.mkdir()
    with pytest.raises(StudyError, match="already"):
        m.run(output)


def test_pilot_refuses_misalignment_before_any_scoring(monkeypatch):
    monkeypatch.setattr(m, "prepare", lambda *a, **kw: SimpleNamespace(rows=[]))
    monkeypatch.setattr(m, "predict", lambda *a, **kw: pytest.fail("scoring cannot start"))
    with pytest.raises(StudyError, match="cohort"):
        m.pilot(object())


def test_unknown_error_does_not_echo_source_values(monkeypatch, capsys):
    def fail(_):
        raise ValueError("invented private detail")
    monkeypatch.setattr(m, "run", fail)
    assert m.main(["--development"]) != 0
    assert "invented private detail" not in capsys.readouterr().out
