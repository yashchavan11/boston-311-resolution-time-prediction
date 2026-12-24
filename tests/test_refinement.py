"""D3 tests use only invented curves, source code and released aggregate fingerprints."""
from dataclasses import replace
from datetime import datetime
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import json
import os

import numpy as np
import pytest

from benchmarks.resident_display import refinement as study
from benchmarks.resident_display.bounds import Block, INITIAL
from benchmarks.resident_display.reference import GuardError


def band(days, phrase):
    return SimpleNamespace(days=np.array(days), phrase=np.array(phrase),
                           mode=np.full(len(days), study.FREQUENCY, int))


def test_threshold_path_has_only_four_possible_monotone_decisions():
    x = band([1, 3, 7, 7, 7], [7, 10, 7, 6, 0])
    got = study.decisions(x, np.arange(5))
    np.testing.assert_equal(got, np.array([[1, 1, 1], [0, 1, 1], [0, 0, 1], [0, 0, 0], [0, 0, 0]], bool))
    with pytest.raises(GuardError):
        study.decisions(band([1], [6]), np.arange(1))


def test_threshold_cost_and_range_on_every_legal_event_and_decision_pattern():
    states = np.arange(3)[None, :] >= np.arange(4)[:, None]
    for first, second, outcome in product(states, repeat=3):
        pred = np.array([first, second], dtype=bool)
        truth = np.repeat(outcome[None, :].astype(int), 2, axis=0)
        costs = study.cost(pred, truth)
        reference = [sum(.65 if a and not y else .35 if not a and y else 0 for a, y in zip(p, outcome)) / 3 for p in pred]
        np.testing.assert_allclose(costs, reference)
        assert abs(costs[0] - costs[1]) <= .65
    for p in [.64, .65, .66]:
        expected = (.65 * (1-p)) - (.35 * p)
        assert expected == pytest.approx(.65-p, abs=1e-15)


@pytest.mark.skipif(not os.environ.get("DISPLAY_REPLAY_UI"), reason="Needs the existing separate resident source history")
def test_pinned_ui_handles_rounding_and_the_seven_day_fallback_exactly():
    for ref in study.references(Path(os.environ["DISPLAY_REPLAY_UI"])):
        for n in range(1, 10):
            edge = (n + .5) / 10
            for v in (edge - 1e-9, edge, edge + 1e-9):
                curve = [{"days": h, "probability": v} for h in [1, 3, 7]]
                answer = ref.display.new_request_answer({"closed_within": curve}, "supported", show=ref.display.SHARE)
                assert answer["stated"]["within_days"] == (1 if v >= .65 else 7)
                assert (answer["stated"]["low_share"] >= .65) == (v >= .65)
        for v in (0, .05, .0500001, .9499999, .95, 1):
            assert (ref.display.share_words(v)[1] >= .65) == (v >= .65)


def blocks(n, key="XF"):
    return [Block(np.arange(n), frozenset(key), True), Block(np.arange(n, INITIAL), frozenset("F"), False)]


def test_resolution_uses_only_the_prior_whole_blocks_and_an_exact_inequality():
    yes = np.ones(INITIAL, dtype=bool)
    for k in (11, 70, 71, 142, 1009):
        decision = study.preflight(blocks(k), yes)
        assert decision == ("stop_before_refit" if 1.30 * k / INITIAL >= .002 else "review_second_stage")
        assert study.preflight(blocks(k, "DG"), yes) == "review_second_stage"
    assert study.preflight(blocks(71, "DX"), yes) == "stop_before_refit"
    with pytest.raises(GuardError):
        study.resolution(1, 100)


@pytest.mark.parametrize("bad", ["loss", "duplicate", "move", "unclassified", "tiny", "membership", "off"])
def test_missing_repeated_or_uncertain_memberships_stop_before_writing(bad):
    yes = np.ones(INITIAL, dtype=bool)
    cells = blocks(200)
    if bad == "loss":
        cells = cells[:1]
    elif bad == "duplicate":
        cells += cells[:1]
    elif bad == "move":
        cells[0].rows[0] = -1
    elif bad == "unclassified":
        cells[0] = replace(cells[0], possible=frozenset("Z"))
    elif bad == "tiny":
        cells = blocks(3, "F")
        cells[0] = replace(cells[0], sealed=False)
    elif bad == "membership":
        yes[0] = False
        yes = np.append(yes, True)
    else:
        yes[1] = False
    with pytest.raises(GuardError):
        study.preflight(cells, yes)


def test_only_one_decision_is_released_never_a_derived_stopping_count():
    record = {**study.SETTINGS, "started_utc": datetime(2026,12,24).strftime("%Y%m%dT%H%M%SZ"),
              "implementation": "b"*40, "code_sha256": "a"*64, "outcome": "stop_before_refit"}
    assert json.loads(study.metadata(record)) == record
    for change in ({"count": 1}, {"outcome": "fail"}, {"tolerance": .01}, {"refit": 0}, {"denominator": 800}):
        with pytest.raises(GuardError):
            study.metadata({**record, **change})


def test_existing_evidence_stops_even_before_replaying_the_public_groups(tmp_path, monkeypatch):
    def no_read():
        pytest.fail("Occupied output must stop before access")
    monkeypatch.setattr(study, "DEST", tmp_path)
    monkeypatch.setattr(study, "inputs", no_read)
    with pytest.raises(GuardError, match="Existing"):
        study.execute(tmp_path)
