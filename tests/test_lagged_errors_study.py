"""Synthetic evidence for the M6 evaluation and release boundary."""
import numpy as np
import pandas as pd
import pytest

from benchmarks.new_modeling import lagged_errors_study as study
from benchmarks.new_modeling.maturity_replay import StudyError
from tests.test_time_exposure_study import imagined


def test_direction_identity_and_unfitted_scale_bound():
    rng = np.random.default_rng(44)
    y = rng.binomial(1, .43, (330, 3))
    base = rng.uniform(.1, .9, y.shape)
    for move in (.3 * (y - base), -.12 * (y - base), np.zeros_like(base), rng.uniform(-.5, .5, y.shape)):
        new = np.clip(base + move, 0, 1)
        r = study.direction(y, base, new)
        loss = np.mean((y - base) ** 2)
        assert abs(loss - np.mean((y - new) ** 2) - r["realized_gain"]) < 1e-12
        assert 0 <= r["scale_bound"] <= loss + 1e-12
        for step in np.arange(0, 4, .2):
            assert loss - np.mean((y - base - step * (new - base)) ** 2) <= r["scale_bound"] + 1e-12
    assert study.direction(y, base, base) == {"realized_gain": 0., "scale_bound": 0.}
    assert study.direction(y, base, np.clip(base - .05 * (y - base), 0, 1))["scale_bound"] == 0
    assert study.direction(y, base, base + .3 * (y - base))["scale_bound"] == pytest.approx(loss)
    with pytest.raises(StudyError):
        study.direction(y, base, new[:-1])


def test_symmetric_service_decomposition_is_complete_and_invariant_to_label_numbers():
    service = np.repeat([5, 8, 5, 8], [500, 250, 250, 500])
    period = np.arange(len(service)) >= 750
    y = np.tile([0, 1], len(period) // 2).reshape(-1, 1)
    losses = {"baseline": np.where(service == 5, .1, .4), "recent": np.where(period, .6, .2)}
    table = study.composition(service, period, y, losses)
    assert len(table) == 2
    assert table[0]["service_mix"] == pytest.approx(.1)
    assert table[0]["within_groups"] == pytest.approx(0.)
    assert table[1]["service_mix"] == pytest.approx(0.)
    assert table[1]["within_groups"] == pytest.approx(.4)
    for a, b in zip(table, study.composition(100 - service, period, y, losses)):
        assert a["period_change"] == pytest.approx(a["service_mix"] + a["within_groups"])
        assert a["within_groups"] == pytest.approx(b["within_groups"])
    y[:500] = 0
    y[15] = 1
    assert study.composition(service, period, y, losses) == []


def test_tiny_merged_category_withholds_the_entire_decomposition():
    y = np.repeat([0, 1], 500).reshape(-1, 1)
    service = np.zeros(len(y), dtype=int)
    service[:12] = 1
    assert study.composition(service, np.arange(len(y)) % 2 == 0, y, {"baseline": y[:, 0] * .02}) == []


def synthetic(monkeypatch):
    view, masks, _, predictions, _ = imagined()
    curves = {k: {"baseline": batch[study.ref.m4.model.PLAIN].copy(), "recent": batch[study.ref.m4.model.CLOCK].copy(),
                  "stale": batch[study.ref.m4.model.ROTATED].copy()} for k, batch in predictions.items()}
    rows = []
    for q, cols in study.cb.QUESTIONS.items():
        for pop in study.stats.POPS:
            mask = masks[q, pop]
            truth = view.labels[mask][:, cols]
            point = curves["scheduled"]["baseline"][mask][:, cols]
            for name in ("smooth_odds", "incumbent"):
                rows.append((q, pop, name, int(mask.sum()), ((truth - point) ** 2).mean(),
                             ((truth - study.m5.phrase_midpoint(point)) ** 2).mean()))
    prior = pd.DataFrame(rows, columns=["question", "population", "method", "requests", "brier", "worded_brier"])
    monkeypatch.setattr(study, "N", {k: int(m.sum()) for k, m in masks.items()})
    return view, masks, curves, prior.set_index(["question", "population", "method"])


def measured(monkeypatch):
    tables = study.evaluate(*synthetic(monkeypatch))
    tables["provenance"] = study.provenance("2026-12-24T22:55:00Z", 11.0)
    study.validate(tables)
    return tables


def test_all_emitted_values_are_classified_including_empty_output(tmp_path, monkeypatch):
    tables = measured(monkeypatch)
    for k, frame in tables.items():
        study.output.write(frame.round(9), tmp_path / "lagged_errors", k, spec=study.TABLES[k])
        assert not study.rule.check(k, pd.read_csv(tmp_path / "lagged_errors" / f"{k}.csv"), study.TABLES)
    tables["mix"] = tables["mix"].iloc[0:0]
    study.validate(tables)
    assert "difference_high" not in tables["prior"].columns


@pytest.mark.parametrize("change", ["label", "numeric", "evidence", "size", "method", "duplicate", "stamp"])
def test_reject_unreviewed_reports(monkeypatch, change):
    tables = measured(monkeypatch)
    if change == "label":
        tables["decision"]["why"] = "no."
    elif change == "numeric":
        tables["direction"].iloc[0, -1] = np.inf
    elif change == "evidence":
        tables["scores"].loc[0, "requests"] = 5
    elif change == "size":
        tables["calibration"] = tables["calibration"].iloc[:-1]
    elif change == "method":
        tables["paired"].loc[0, "method"] = "new"
    elif change == "duplicate":
        tables["mix"] = pd.concat([tables["mix"].iloc[:1]] * 3, ignore_index=True)
    else:
        tables["provenance"].loc[0, "source_sha256"] = "wrong"
    with pytest.raises(StudyError):
        study.validate(tables)


def test_earlier_control_score_and_wording_must_both_match(monkeypatch):
    view, masks, methods, prior = synthetic(monkeypatch)
    for field in ("brier", "worded_brier"):
        changed = prior.copy()
        changed.loc[("primary", "initial_support", "smooth_odds"), field] += .01
        with pytest.raises(StudyError):
            study.evaluate(view, masks, methods, changed)


def test_approved_m5_table_and_plan_are_pinned():
    assert len(study.previous()) == 8
    assert len(study.identity()) == 64


def test_screen_requires_every_guard_including_stale_and_delayed_controls():
    import copy
    pairs = [{"schedule": schedule, "population": who, "question": "primary", "method": "recent",
              "control": other, "folds_better": 6, "relative_pct": -1., "difference": -.0001,
              "difference_high": -.00001, "worded_difference": -.0002, "block_days": 7}
             for schedule, who, other in [("scheduled", "initial_support", "baseline"),
                                          ("scheduled", "initial_support", "stale"),
                                          ("one_publication_late", "initial_support", "baseline"),
                                          ("scheduled", "all", "baseline")]]
    calibration = [{"question": "primary", "population": "initial_support", "method": model, "schedule": "scheduled",
                    "hours": horizon, "ece": .02} for model in ("recent", "baseline") for horizon in (24, 72, 168)]
    assert study.decision(pairs, calibration)["screen"] == "research"
    for i, field, value in [(0, "relative_pct", -.99), (0, "difference_high", 0), (0, "folds_better", 5),
                            (0, "worded_difference", 0), (1, "difference", 0), (2, "difference", 0), (3, "difference", .0001)]:
        changed = copy.deepcopy(pairs)
        changed[i][field] = value
        assert study.decision(changed, calibration)["screen"] == "stop"
    calibration[1]["ece"] = .0301
    assert study.decision(pairs, calibration)["screen"] == "stop"


def test_existing_evidence_stops_before_data_access(monkeypatch, tmp_path):
    def no_access():
        raise AssertionError("should stop before loading")
    monkeypatch.setattr(study.data, "load_development", no_access)
    with pytest.raises(StudyError, match="exists"):
        study.run(tmp_path)
