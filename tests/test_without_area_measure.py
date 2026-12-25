"""M8 grouped arithmetic, controls, stopping rules and disclosure on invented data."""
import io

import numpy as np
import pandas as pd
import pytest

from benchmarks.new_modeling import without_area as m, without_area_measure as measure, without_area_study as study
from benchmarks.new_modeling.maturity_replay import StudyError
from tests.test_time_exposure_study import imagined


@pytest.fixture
def design(monkeypatch):
    view, *_ = imagined()
    view.labels[view.dates >= pd.Timestamp("2026-11-16"), 3] = np.nan
    masks = m.stats.populations(view)
    monkeypatch.setattr(study.prior, "COUNTS", {k: int(v.sum()) for k, v in masks.items() if k[0] != "30d"})
    n = len(view.rows)
    weekly = ((m.stats.blocks_for(view.dates, 7) % 3) - 1)[:, None] * .01
    panels = {}
    for i, schedule in enumerate(m.SCHEDULES):
        panel = {k: np.tile([.55, .71, .86, .94], (n, 1)) for k in m.METHODS}
        panel[m.DEFAULT] = np.tile([.53, .69, .85, .92], (n, 1))
        panel[m.SIMPLE[i]] = np.tile([.47, .66, .80, .90], (n, 1))
        panel[m.CANDIDATE] = np.tile([.25, .5, 2/3, .75], (n, 1)) + weekly
        panels[schedule] = panel
    return view, masks, panels


@pytest.fixture
def tables(design):
    return measure.evaluate(*design)


def csv_round_trip(tables):
    """Use the reporting classification and CSV precision without making any files."""
    result = {}
    for key, frame in tables.items():
        spec = study.TABLES[key]
        checked = study.rule.apply(spec, frame.round(9))
        assert not study.rule.check(key, checked, study.TABLES)
        result[key] = pd.read_csv(io.StringIO(checked.to_csv(index=False, lineterminator="\n")))
    return result


def test_closed_panels_survive_serialization_with_verified_provenance(tables):
    tables["provenance"] = study.provenance("a" * 40, "2026-12-25T06:00:00Z", 6.3, 5.8)
    study.validate(tables)
    result = csv_round_trip(tables)
    study.validate(result)
    decision = result["decision"].set_index("question")
    assert decision.loc["primary", "screen"] == "research_only"
    assert decision.loc["primary", "ambition"] == "met"
    assert decision.loc["primary", "joint_folds"] == 8
    assert decision.loc["primary", "best_simple"] == m.SIMPLE[0]
    assert decision.loc["primary", "delayed_simple"] == m.SIMPLE[1]
    assert decision.loc["8h", "screen"] == "descriptive"
    for table in result.values():
        assert set(table).isdisjoint({"service", "neighborhood", "opened_at", "week", "closed_at", "case_id"})
    result["provenance"].loc[0, "fits"] += 1
    with pytest.raises(StudyError):
        study.validate(result)


def test_reference_verification_checks_incumbent_and_all_simple_scores_without_a_real_file(design, tables):
    view, masks, methods = design
    fixed = {"decision": tables["decision"].set_index("question")}
    for key in ("scores", "calibration"):
        frame = tables[key]
        columns = ["question", "population", "method"] + (["hours"] if key == "calibration" else [])
        fixed[key] = (frame[frame.schedule == m.SCHEDULED].replace({"method": {m.DEFAULT: study.prior.past.CONTROL}})
                      .set_index(columns).sort_index())
    current = methods[m.SCHEDULED]
    simple = {k: current[k] for k in m.SIMPLE}
    study.prior.verify(view, masks, simple, fixed)
    study.prior.verify(view, masks, current, fixed, refitted=True)
    changed = {**current, m.DEFAULT: current[m.CANDIDATE]}
    with pytest.raises(StudyError, match="loss mismatch"):
        study.prior.verify(view, masks, changed, fixed, refitted=True)
    fixed["calibration"].loc[("primary", "initial_support", "service", 24), "ece"] += .01
    with pytest.raises(StudyError, match="calibration mismatch"):
        study.prior.verify(view, masks, simple, fixed)


@pytest.mark.parametrize("days", [7, 14])
def test_independent_paired_resampling_moves_the_case_and_loss_denominators(design, tables, days):
    view, masks, forecasts = design
    use = masks["primary", "initial_support"]
    truth = view.labels[use, 1:4]
    methods = forecasts[m.SCHEDULED]
    candidate, baseline = [((methods[key][use, 1:4] - truth) ** 2).mean(axis=1) for key in (m.CANDIDATE, m.DEFAULT)]
    blocks = ((view.dates[use].dt.normalize() - pd.Timestamp("2026-08-03")).dt.days // days).to_numpy()
    size = np.bincount(blocks)
    assert len(set(size)) > 1
    loss = np.bincount(blocks, weights=baseline)
    delta = np.bincount(blocks, weights=candidate - baseline)
    draw = np.random.default_rng(20261224).integers(0, len(size), size=(4000, len(size)))
    weighted = np.array([np.bincount(p, minlength=len(size)) for p in draw])
    absolute = (weighted @ delta) / (weighted @ size)
    relative = 100 * (weighted @ delta) / (weighted @ loss)
    panel = tables["paired"]
    row = panel[(panel.schedule == m.SCHEDULED) & (panel.question == "primary")
                & (panel.population == "initial_support") & (panel.control == m.DEFAULT)
                & (panel.block_days == days)].iloc[0]
    np.testing.assert_allclose([row.difference, row.relative_pct],
                               [candidate.mean() - baseline.mean(), 100 * (candidate.mean() / baseline.mean() - 1)])
    np.testing.assert_allclose([row.difference_low, row.difference_high], np.quantile(absolute, [.025, .975]))
    np.testing.assert_allclose([row.relative_low_pct, row.relative_high_pct], np.quantile(relative, [.025, .975]))


@pytest.mark.parametrize("reason", ["joint", "weekly", "fortnight", "small", "words", "hidden", "service",
                                    "incomplete", "all", "delayed", "delayed_all", "ece"])
def test_each_primary_blocker_is_fatal_even_if_the_early_comparison_wins(tables, reason):
    pairs = tables["paired"]
    primary = pairs.question == "primary"
    current = primary & (pairs.schedule == m.SCHEDULED)
    selected = current & (pairs.population == "initial_support")
    late = primary & (pairs.schedule == m.DELAYED)
    joint = {"primary": 8, "8h": 8}
    if reason == "joint":
        joint["primary"] = 5
    elif reason in ("weekly", "fortnight"):
        pairs.loc[selected & (pairs.block_days == (7 if reason == "weekly" else 14)), "difference_high"] = 0.
    elif reason == "small":
        pairs.loc[selected & (pairs.control == m.DEFAULT), "relative_pct"] = -.999999
    elif reason in ("words", "hidden"):
        pairs.loc[selected, "worded_difference"] = 0. if reason == "words" else np.nan
    elif reason == "service":
        pairs.loc[selected, "service_check"] = "regression"
    elif reason == "incomplete":
        pairs.loc[current & ~selected, "service_check"] = "incomplete"
    elif reason == "all":
        pairs.loc[current & ~selected, "difference"] = .00001
    elif reason == "delayed":
        pairs.loc[late & (pairs.population == "initial_support"), "difference"] = 0.
    elif reason == "delayed_all":
        pairs.loc[late & (pairs.population == "all"), "difference"] = .0001
    else:
        cal = tables["calibration"]
        cal.loc[(cal.method == m.CANDIDATE) & (cal.hours == 72), "ece"] = .7
    reported = measure.decisions(tables, joint).set_index("question")
    assert reported.loc["primary", "screen"] == "stop"
    assert reported.loc["8h", "screen"] == "descriptive"


def test_equal_models_have_zero_gain_and_do_not_pass(design):
    view, masks, methods = design
    for arm in methods.values():
        for name in m.METHODS:
            arm[name] = arm[m.DEFAULT]
    tables = measure.evaluate(view, masks, methods)
    measure.validate(tables)
    assert tables["paired"].difference.eq(0).all()
    assert tables["decision"].set_index("question").loc["primary", "screen"] == "stop"


@pytest.mark.parametrize("supported", [True, False])
def test_a_tiny_changed_probability_in_either_recoverable_population_stops_the_release(design, supported):
    view, masks, methods = design
    panel = methods[m.DELAYED]
    panel[m.CANDIDATE] = panel[m.DEFAULT].copy()
    pos = np.flatnonzero(view.supported == supported)[0]
    panel[m.CANDIDATE][pos, 1] += .001
    with pytest.raises(StudyError, match="Sparse aggregate"):
        measure.evaluate(view, masks, methods)


def test_a_tiny_verbal_change_hides_all_verbal_contrasts_and_blocks_the_decision(design):
    view, masks, methods = design
    for index, panel in enumerate(methods.values(), 1):
        panel[m.CANDIDATE] = panel[m.DEFAULT] + .001 * index
    methods[m.DELAYED][m.CANDIDATE][0, 0] = .58
    tables = measure.evaluate(view, masks, methods)
    assert tables["scores"].worded_brier.isna().all()
    assert tables["paired"].worded_difference.isna().all()
    assert tables["decision"].set_index("question").loc["primary", "screen"] == "stop"
    measure.validate(csv_round_trip(tables))


@pytest.mark.parametrize("damage", ["new", "missing", "duplicate", "denominator", "clock", "method", "arm",
                                    "bad_time", "word", "loss", "calibration", "block", "interval",
                                    "relative", "folds", "decision", "ambition", "incomplete"])
def test_unreviewed_or_contradictory_cells_are_rejected(tables, damage):
    scores, pairs, decision = tables["scores"], tables["paired"], tables["decision"]
    if damage == "new":
        scores["unclassified"] = 1.
    elif damage == "missing":
        tables.pop("paired")
    elif damage == "duplicate":
        scores.iloc[1] = scores.iloc[0]
    elif damage == "denominator":
        scores.loc[0, "requests"] += 1
    elif damage == "clock":
        scores.loc[0, "schedule"] = "other"
    elif damage == "method":
        scores.loc[0, "method"] = "other"
    elif damage == "arm":
        pairs.loc[0, "control"] = "slot"
    elif damage == "bad_time":
        tables["calibration"].loc[0, "hours"] = 8
    elif damage == "word":
        scores.loc[0, "worded_brier"] = np.nan
    elif damage == "loss":
        scores.loc[0, "brier"] = np.inf
    elif damage == "calibration":
        tables["calibration"].loc[0, "gap"] = -.99
    elif damage == "block":
        pairs.loc[0, "blocks"] = 2
    elif damage == "interval":
        pairs.loc[0, "difference_low"] = .98
    elif damage == "relative":
        pairs.loc[0, "relative_pct"] += 1.
    elif damage == "folds":
        pairs.loc[0, "folds_better"] -= 1
    elif damage == "decision":
        decision.loc[decision.question == "primary", "screen"] = "stop"
    elif damage == "ambition":
        decision.loc[decision.question == "primary", "ambition"] = "missed"
    else:
        pairs.loc[(pairs.question == "primary") & (pairs.population == "all"), "service_check"] = "incomplete"
    with pytest.raises(StudyError):
        measure.validate(tables)
