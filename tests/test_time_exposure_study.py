"""M4 comparison and stopping rules on invented curves and synthetic labels."""
import copy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from benchmarks.new_modeling import time_exposure as model, time_exposure_study as study
from benchmarks.new_modeling.maturity_replay import StudyError
from benchmarks.request_signals import report_fields as rule


def imagined():
    dates = pd.Series(pd.date_range("2026-08-03", periods=112 * 48, freq="30min"))
    n = len(dates)
    i = np.arange(n)
    # Same outcome mix in every opening week.
    truth = np.column_stack([(i % 24 < k).astype(float) for k in (6, 12, 16, 18, 20)])
    view = SimpleNamespace(rows=i, dates=dates, groups={"service": (i // 24) % 4},
                           supported=(i // 24) % 5 != 0, labels=truth)
    panels = study.stats.populations(view)
    curve = lambda p: np.tile(p, (n, 1)).astype(float)
    simple = {key: {name: curve([.59, .73, .8, .9]) for name in study.METHODS} for key in model.SCHEDULES}
    predictions, reference = {}, []
    for schedule in model.SCHEDULES:
        simple[schedule][study.m2.SIMPLE["8h"]] = curve([.5, .65, .8, .9])
        simple[schedule][study.m2.SIMPLE["primary"]] = curve([.55, .6, .74, .84])
        predictions[schedule] = {model.CLOCK: curve([.25, .5, 2 / 3, .75]),
                                 model.PLAIN: curve([.5, .6, .75, .85]),
                                 model.ROTATED: curve([.7, .77, .8, .9])}
        for q in study.cb.QUESTIONS:
            for population in study.stats.POPS:
                for name in study.M3:
                    reference.append((q, population, schedule, name, int(panels[q, population].sum()), .21))
    ref = pd.DataFrame(reference, columns=[*study.KEYS, "method", "requests", "brier"]).set_index(study.KEYS + ["method"])
    return view, panels, simple, predictions, ref


def measured(monkeypatch):
    view, panels, simple, forecasts, ref = imagined()
    monkeypatch.setattr(study, "PUBLISHED_N", {k: int(m.sum()) for k, m in panels.items()})
    result = study.evaluate(view, panels, simple, forecasts, ref)
    result["provenance"] = study.provenance("2026-12-24T21:00:00Z", 10, 8)
    return result


def test_full_family_is_classified_aggregate_only_and_integrity_checked(tmp_path, monkeypatch):
    tables = measured(monkeypatch)
    study.validate(tables)
    assert not any(c.startswith("ci_") or c.endswith(("_high", "_low")) for c in tables["m3_aggregate_only"])
    assert not set(study.M3).intersection(set(tables["paired"].opponent))
    for name, frame in tables.items():
        study.output.write(frame.round(9), tmp_path / "time_exposure", name, spec=study.TABLES[name])
        public = pd.read_csv(tmp_path / "time_exposure" / f"{name}.csv")
        assert not rule.check(name, public, study.TABLES)
    scores = tables["scores"]
    for _, panel in scores.groupby(study.KEYS):
        assert panel.requests.nunique() == 1
        assert set(panel.method) == set(study.METHODS) | set(study.NEW)


def test_only_the_prespecified_clock_candidate_can_qualify(monkeypatch):
    result = measured(monkeypatch)
    decision = result["decision"].set_index("question")
    assert decision.loc["8h", "screen"] == "independent study"
    assert decision.loc["primary", "screen"] == "stop"
    assert decision.loc["8h", "windows_improved_against_both"] == 8
    assert decision.loc["8h", "service_guard"] == "clear"


@pytest.mark.parametrize("reason", ["late_clock", "no_calendar_gain", "bad_calibration", "service_harm"])
def test_a_single_failed_advancement_condition_is_enough(reason):
    view, masks, controls, forecasts, ref = imagined()
    if reason == "late_clock":
        forecasts["one_publication_late"][model.CLOCK] = forecasts["one_publication_late"][model.ROTATED]
    elif reason == "no_calendar_gain":
        forecasts["scheduled"][model.PLAIN] = forecasts["scheduled"][model.CLOCK]
    elif reason == "bad_calibration":
        forecasts["scheduled"][model.CLOCK][:, 0] = .32
    else:
        service = view.groups["service"]
        forecasts["scheduled"][model.CLOCK][service == 0] = [.65, .7, .75, .85]
    result = study.evaluate(view, masks, controls, forecasts, ref)
    early = result["decision"].set_index("question").loc["8h"]
    assert early.screen == "stop"
    if reason == "service_harm":
        assert early.service_guard == "regression"
    if reason == "late_clock":
        assert early.improved_under_delay == "no"


@pytest.mark.parametrize("issue", ["extra", "missing", "unknown", "small", "duplicate", "invalid", "aggregate", "wrong_seed"])
def test_incomplete_or_unreviewed_outputs_never_pass(monkeypatch, issue):
    tables = measured(monkeypatch)
    if issue == "extra":
        tables["scores"]["hidden"] = 1
    elif issue == "missing":
        tables["paired"] = tables["paired"].iloc[2:]
    elif issue == "unknown":
        tables["calibration"].loc[0, "method"] = "invented private label"
    elif issue == "small":
        tables["scores"].loc[0, "requests"] = 4
    elif issue == "duplicate":
        tables["scores"].loc[1] = tables["scores"].iloc[0]
    elif issue == "invalid":
        tables["scores"].loc[0, "brier"] = np.inf
    elif issue == "aggregate":
        tables["m3_aggregate_only"]["difference_high"] = 0.0
    elif issue == "wrong_seed":
        tables["provenance"].loc[0, "seed"] = 0
    with pytest.raises(StudyError):
        study.validate(tables)


def test_wrong_cohort_or_missing_schedule_stops_the_comparison():
    view, masks, controls, forecasts, ref = imagined()
    old = ref.copy()
    old.iloc[0, 0] -= 1
    with pytest.raises(StudyError, match="cohort"):
        study.evaluate(view, masks, controls, forecasts, old)
    other = copy.copy(forecasts)
    other.pop("scheduled")
    with pytest.raises(StudyError, match="schedule"):
        study.evaluate(view, masks, controls, other, ref)


def test_missing_references_or_existing_output_do_not_start_a_forecast(tmp_path, monkeypatch):
    monkeypatch.setattr(study.data, "load_development", lambda: pytest.fail("No study input should have been read"))
    monkeypatch.setattr(study, "M3_FOLDER", tmp_path)
    with pytest.raises(StudyError, match="already exists"):
        study.run(tmp_path)
    with pytest.raises(FileNotFoundError):
        study.run(tmp_path / "new")
    (tmp_path / "provenance.csv").write_bytes(b"not an approved summary")
    with pytest.raises(StudyError, match="fingerprint"):
        study.run(tmp_path / "new")
    assert not (tmp_path / "new").exists()


def test_unexpected_exceptions_never_echo_input(monkeypatch, tmp_path, capsys):
    def fail(*_args):
        raise ValueError("untrusted raw content")
    monkeypatch.setattr(study, "run", fail)
    monkeypatch.setattr(study.common, "ROOT", tmp_path)
    assert study.main(["--development"]) == 1
    assert "untrusted raw content" not in capsys.readouterr().out
