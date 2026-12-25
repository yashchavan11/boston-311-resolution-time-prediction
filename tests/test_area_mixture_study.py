"""Single-run, disclosure and arithmetic tests without any case or model files."""
import numpy as np
import pandas as pd
import pytest

from benchmarks.new_modeling import area_mixture as model, area_mixture_study as study
from benchmarks.new_modeling.maturity_replay import StudyError
from tests.test_time_exposure_study import imagined


def demo():
    view, _, _, _, _ = imagined()
    view.labels[view.dates >= pd.Timestamp("2026-11-16"), 3] = np.nan
    masks = study.stats.populations(view)
    estimates = {name: np.tile([.38, .62, .84, .94], (len(view.rows), 1)) for name in model.MODELS}
    estimates[model.MIX][:] = [.25, .5, 2/3, .75]
    estimates[model.LAG][:] = [.26, .51, .69, .8]
    estimates[model.DEFAULT][:] = [.4, .63, .87, .93]
    return view, masks, estimates


def panels(monkeypatch):
    view, masks, estimates = demo()
    monkeypatch.setattr(study, "COUNTS", {k: int(mask.sum()) for k, mask in masks.items() if k[0] != "30d"})
    tables = study.evaluate(view, masks, estimates)
    tables["provenance"] = study.provenance("a"*40, "2026-12-24T23:00:00Z", 1.5, 1.25)
    return tables


def test_reference_uses_only_the_pinned_aggregate_panels():
    old = study.reference()
    assert old["decision"].loc["primary", "best_simple"] == "day_part"
    assert old["decision"].loc["8h", "best_simple"] == "smooth"
    assert old["scores"].loc[("primary", "initial_support", "incumbent"), "requests"] == 45827


def test_bad_reference_cannot_pass(monkeypatch):
    monkeypatch.setitem(study.REFERENCE, "scores", "0"*64)
    with pytest.raises(StudyError):
        study.reference()


def test_each_measure_is_paired_and_classified_before_and_after_writing(monkeypatch, tmp_path):
    tables = panels(monkeypatch)
    study.validate(tables)
    for key, frame in tables.items():
        study.output.write(frame.round(9), tmp_path, key, spec=study.TABLES[key])
    final = {name: pd.read_csv(tmp_path / (name+".csv")) for name in tables}
    study.validate(final)
    gate = final["decision"].set_index("question")
    assert gate.loc["primary", "screen"] == "research_only"
    assert gate.loc["8h", "screen"] == "descriptive"
    assert gate.loc["primary", "joint_folds"] == 8
    assert (final["paired"].difference_high < 0).all()
    assert set(final["paired"].blocks) == {8, 15, 16}
    for frame in final.values():
        assert {"neighborhood", "service", "match_key", "opened_at", "closed_at"}.isdisjoint(frame)


def test_identical_baselines_are_permitted_but_give_no_advance(monkeypatch):
    view, masks, methods = demo()
    for key in methods:
        methods[key] = methods[model.DEFAULT]
    result = study.evaluate(view, masks, methods)
    assert set(result["decision"].screen) == {"stop", "descriptive"}
    assert (result["paired"].difference == 0.).all()


def test_no_advance_on_only_six_individual_wins_or_unknown_service_status():
    a, b = np.arange(8) < 6, np.arange(8) >= 2
    assert a.sum() == b.sum() == 6
    assert study._joint_folds([a,b]) == 4
    with pytest.raises(StudyError):
        study._joint_folds([a, b[:-1]])
    with pytest.raises(StudyError):
        study._joint_folds([a, b.astype(int)])


@pytest.mark.parametrize("damage", ["joint", "gap", "pooled", "lag", "all", "single_week", "fortnight",
                                    "wording", "service", "incomplete", "threshold", "broad_failure", "broad_incomplete"])
def test_no_secondary_result_can_rescue_a_failed_primary_condition(damage):
    info = dict(joint_folds=8, best_simple="day_part", stale_ok=True, service_mix_matters=True, calibration_ok=True,
                five_percent=True, both_better_or_equal=True)
    summary = {(q, pop): info.copy() for q in study.cb.QUESTIONS for pop in study.stats.POPS}
    table = [dict(question="primary", population="initial_support", control=c, block_days=b,
                  relative_pct=-1., difference_high=-.0001, worded_difference=-.0001, service_check="clear")
             for b in (7, 14) for c in ("day_part", model.DEFAULT)]
    table += [dict(r, population="all") for r in table]
    assert study._decision(summary, table).set_index("question").loc["primary", "screen"] == "research_only"
    primary = summary["primary", "initial_support"]
    if damage == "joint":
        primary["joint_folds"] = 5
    elif damage in ("gap", "pooled", "lag"):
        primary[{"gap": "calibration_ok", "pooled": "service_mix_matters", "lag": "stale_ok"}[damage]] = False
    elif damage == "all":
        summary["primary", "all"]["both_better_or_equal"] = False
    elif damage == "single_week":
        table[0]["difference_high"] = 0
    elif damage == "fortnight":
        table[3]["difference_high"] = 0
    elif damage in ("broad_failure", "broad_incomplete"):
        table[-1]["service_check"] = "incomplete" if damage == "broad_incomplete" else "regression"
    elif damage == "wording":
        table[1]["worded_difference"] = 0
    elif damage in ("service", "incomplete"):
        table[0]["service_check"] = "regression" if damage == "service" else "incomplete"
    else:
        table[0]["relative_pct"] = -.9999
    gate = study._decision(summary, table).set_index("question")
    assert gate.loc["primary", "screen"] == "stop" and gate.loc["8h", "screen"] == "descriptive"


@pytest.mark.parametrize("damage", ["extra", "removed", "unexpected", "nan", "count", "method", "cohort", "pair",
                                    "wording", "units", "digest", "duplicate", "blocks", "inverted"])
def test_unknown_or_inconsistent_cells_are_refused(monkeypatch, damage):
    tables = panels(monkeypatch)
    scores, pairs = tables["scores"], tables["paired"]
    if damage == "extra":
        scores["another_field"] = 0.
    elif damage == "removed":
        del tables["paired"]
    elif damage == "unexpected":
        tables["new_type"] = pd.DataFrame()
    elif damage == "nan":
        scores.loc[0,"brier"] = np.nan
    elif damage == "count":
        scores.loc[0,"requests"] = 10
    elif damage == "method":
        scores.loc[0,"method"] = "one_more"
    elif damage == "cohort":
        pairs.loc[0,"requests"] += 12
    elif damage == "pair":
        pairs.loc[0,"difference"] = .6
    elif damage == "wording":
        pairs.loc[0,"worded_difference"] = .6
    elif damage == "units":
        tables["calibration"].loc[0, "hours"] = 720
    elif damage == "digest":
        tables["provenance"].loc[0, "source"] = "private"
    elif damage == "duplicate":
        scores.iloc[0] = scores.iloc[1]
    elif damage == "blocks":
        pairs.loc[0,"blocks"] = 16
    else:
        pairs.loc[0,"difference_low"] = 1.
    with pytest.raises(StudyError):
        study.validate(tables)


@pytest.mark.parametrize("prior", ["reports", "outputs"])
def test_earlier_results_or_receipts_stop_before_reading_a_source(tmp_path, monkeypatch, prior):
    old = tmp_path / prior / study.NAME
    old.mkdir(parents=True)
    monkeypatch.setattr(study.data, "ROOT", tmp_path)
    monkeypatch.setattr(study.data, "load_development", lambda: pytest.fail("Input accessed"))
    monkeypatch.setattr(study, "revision", lambda: pytest.fail("Too late"))
    assert study.main(["--development"]) == 1
    assert not list(old.iterdir())


def test_failed_run_cannot_print_unreviewed_text(monkeypatch, capsys):
    def failed():
        raise ValueError("unreviewed diagnostics")
    monkeypatch.setattr(study, "run", failed)
    assert study.main(["--development"]) == 1
    assert "unreviewed diagnostics" not in capsys.readouterr().out


def test_receipts_never_replace_prior_metadata(tmp_path):
    params = [tmp_path, "started", "2026-12-24T23:00:00Z", "b"*40, "a"*64]
    study.receipt(*params)
    first = (tmp_path/"started.json").read_bytes()
    with pytest.raises(FileExistsError):
        study.receipt(*params)
    assert (tmp_path/"started.json").read_bytes() == first


@pytest.mark.parametrize("damage", ["ambition", "folds", "copied", "all_service", "reversed_stale", "ece"])
def test_serialized_decision_must_match_all_evidence(monkeypatch, damage):
    tables = panels(monkeypatch)
    proof = tables["decision"]
    primary = proof.question == "primary"
    assert proof.loc[primary, "screen"].item() == "research_only"
    if damage == "ambition":
        proof.loc[primary,"ambition"] = "missed"
    elif damage == "folds":
        proof.loc[primary,"joint_folds"] = 7
    elif damage == "copied":
        tables["paired"].loc[0,"folds_better"] -= 1
    elif damage == "all_service":
        frame = tables["paired"]
        frame.loc[(frame.question == "primary") & (frame.population == "all"), "service_check"] = "incomplete"
    elif damage == "reversed_stale":
        scores = tables["scores"]
        scores.loc[scores.method == model.LAG, "brier"] = .95
    else:
        gaps = tables["calibration"]
        gaps.loc[gaps.method == model.MIX, "ece"] = .95
    with pytest.raises(StudyError):
        study.validate(tables)


@pytest.mark.parametrize("population", ["initial_support", "complement"])
def test_a_sparse_change_cannot_be_isolated_by_differencing_two_large_losses(population):
    view, masks, methods = demo()
    eligible = masks["primary", "initial_support"]
    if population == "complement":
        eligible = masks["primary", "all"] & ~eligible
    changed = np.flatnonzero(eligible)[:10]
    methods[model.MIX] = methods[model.DEFAULT].copy()
    methods[model.MIX][changed] = [.1,.2,.3,.4]
    with pytest.raises(StudyError, match="contrast"):
        study.evaluate(view, masks, methods)


def test_a_sparse_word_change_protects_both_diagnostics_without_zeroing_the_results(monkeypatch, tmp_path):
    view, masks, methods = demo()
    monkeypatch.setattr(study, "COUNTS", {k: int(v.sum()) for k,v in masks.items() if k[0] != "30d"})
    methods[model.LAG] = methods[model.MIX] + .001
    methods[model.LAG][0] = [.1,.3,.4,.5]
    tables = study.evaluate(view, masks, methods)
    tables["provenance"] = study.provenance("b"*40, "2026-12-24T23:00:00Z", 2, 1)
    study.validate(tables)
    frame = tables["scores"]
    off = frame.method.isin([model.LAG, model.POOL])
    assert frame.worded_brier.isna().equals(off)
    study.output.write(frame.round(9), tmp_path, "scores", spec=study.TABLES["scores"])
    tables["scores"] = pd.read_csv(tmp_path / "scores.csv")
    assert tables["scores"].worded_brier.isna().equals(off)
    study.validate(tables)
    tables["scores"].loc[off.idxmax(), "worded_brier"] = 0.
    with pytest.raises(StudyError):
        study.validate(tables)


def test_sparse_primary_word_changes_withhold_all_new_phrases_and_prevent_advancement(monkeypatch, tmp_path):
    view, masks, methods = demo()
    monkeypatch.setattr(study, "COUNTS", {k: int(v.sum()) for k,v in masks.items() if k[0] != "30d"})
    methods[model.DEFAULT] = methods[model.MIX] + .001
    methods[model.DEFAULT][0] = [.1,.3,.4,.5]
    tables = study.evaluate(view, masks, methods)
    tables["provenance"] = study.provenance("b"*40, "2026-12-24T23:00:00Z", 2, 1)
    study.validate(tables)
    frame = tables["scores"]
    assert frame.worded_brier.isna().equals(frame.method.isin(model.MIXTURES))
    assert tables["paired"].worded_difference.isna().all()
    assert set(tables["decision"].screen) == {"stop","descriptive"}
    for name, frame in tables.items():
        study.output.write(frame.round(9), tmp_path, name, spec=study.TABLES[name])
    exported = {k: pd.read_csv(tmp_path / (k + ".csv")) for k in tables}
    study.validate(exported)
    exported["paired"].loc[0, "worded_difference"] = 0.
    with pytest.raises(StudyError):
        study.validate(exported)
