"""While the pause is on, nothing is read through Open311 and nothing is fitted on what residents wrote.

Every test here uses invented requests or none at all. No test touches the network.
"""
import json

import pytest

from benchmarks.request_signals import field_audit, intake_watch, open311, pause, text_pilot
from benchmarks.request_signals.prototype import build


def test_the_pause_is_on():
    # Lifting the pause is Yash's decision. It takes an edit to pause.py and to this line, so it cannot happen in passing.
    assert pause.RESIDENT_CONTENT_PAUSED is True
    assert pause.paused()


def test_the_message_says_what_is_on_hold_and_whose_decision_it_is():
    with pytest.raises(pause.Paused) as caught:
        pause.require_not_paused("Fitting on what residents wrote")
    text = str(caught.value)
    assert text.startswith("Fitting on what residents wrote is on hold")
    assert "pause.py" in text and "Yash" in text


def test_nothing_is_required_once_the_switch_is_off(monkeypatch):
    monkeypatch.setattr(pause, "RESIDENT_CONTENT_PAUSED", False)
    pause.require_not_paused("anything")          # does not raise
    assert not pause.paused()


def test_the_pilot_s_question_is_withdrawn_by_its_own_switch():
    # Bringing it back is a separate research decision by Yash. It takes an edit to pause.py and to this line.
    assert pause.PILOT_QUESTION_WITHDRAWN is True and pause.pilot_question_withdrawn()


def test_lifting_the_pause_does_not_bring_the_pilot_s_question_back(monkeypatch):
    monkeypatch.setattr(pause, "RESIDENT_CONTENT_PAUSED", False)
    assert not build.pilot_question_allowed()
    monkeypatch.setattr(field_audit, "load_sample", lambda *a, **k: pytest.fail("the descriptions were loaded"))
    with pytest.raises(pause.Paused, match="separate research decision"):
        build.blocked_adjustments(prep=None)


def test_the_question_needs_both_switches_off(monkeypatch):
    monkeypatch.setattr(pause, "PILOT_QUESTION_WITHDRAWN", False)
    assert not build.pilot_question_allowed()                        # the pause alone still keeps it off
    monkeypatch.setattr(pause, "RESIDENT_CONTENT_PAUSED", False)
    assert build.pilot_question_allowed()


def test_a_client_on_the_real_network_refuses_before_anything_is_sent(tmp_path, monkeypatch):
    sent = []

    def would_reach_the_network(url, params, headers, timeout):
        sent.append(url)
        return 200, {}, b"[]"

    monkeypatch.setattr(open311, "_requests_transport", would_reach_the_network)
    client = open311.Open311Client(tmp_path, sleep=lambda seconds: None)
    assert client.uses_network
    with pytest.raises(pause.Paused):
        client.requests(per_page=1)
    with pytest.raises(pause.Paused):
        client.services()
    assert sent == []
    assert not (tmp_path / "calls.jsonl").exists()          # not even a line in the call log: no call was made


def test_a_call_outside_the_documented_interface_is_still_refused_for_its_own_reason(tmp_path):
    client = open311.Open311Client(tmp_path, sleep=lambda seconds: None)
    with pytest.raises(open311.NotAllowed):
        client.get("v2/requests.json", {"q": "anything"})


def test_a_test_client_with_a_stand_in_for_the_network_still_works(tmp_path):
    def stand_in(url, params, headers, timeout):
        return 200, {}, json.dumps([{"service_request_id": "BCS-00000001"}]).encode()

    client = open311.Open311Client(tmp_path, transport=stand_in, sleep=lambda seconds: None)
    assert not client.uses_network
    assert client.requests(per_page=1) == [{"service_request_id": "BCS-00000001"}]


def test_the_field_sample_cannot_be_collected_again(monkeypatch):
    monkeypatch.setattr(field_audit, "sample_days", lambda *a, **k: pytest.fail("the sample was touched"))
    monkeypatch.setattr(field_audit, "Open311Client", lambda *a, **k: pytest.fail("a client was made"))
    with pytest.raises(pause.Paused):
        field_audit.collect(log=lambda message: None)


def test_the_intake_watch_cannot_start(monkeypatch):
    monkeypatch.setattr(intake_watch, "Open311Client", lambda *a, **k: pytest.fail("a client was made"))
    monkeypatch.setattr(intake_watch, "_salt", lambda *a, **k: pytest.fail("the watch got as far as its salt"))
    with pytest.raises(pause.Paused):
        intake_watch.watch(hours=0.01, every=1.0, max_calls=1, log=lambda message: None)


def test_the_description_pilot_cannot_run(monkeypatch):
    monkeypatch.setattr(field_audit, "load_sample", lambda *a, **k: pytest.fail("the descriptions were loaded"))
    with pytest.raises(pause.Paused):
        text_pilot.main()


def test_the_prototype_is_built_without_the_question_that_came_from_descriptions(monkeypatch):
    assert not build.pilot_question_allowed()
    monkeypatch.setattr(field_audit, "load_sample", lambda *a, **k: pytest.fail("the descriptions were loaded"))
    with pytest.raises(pause.Paused):
        build.blocked_adjustments(prep=None)


def invented_sample(folder):
    import pandas as pd

    day = field_audit.sample_days()["day"].iloc[0]
    rows = pd.DataFrame({"case_id": ["BCS-00000001", "BCS-00000002"], "id_format_ok": [True, True], "service_name": ["Pothole", "Pothole"],
                         "has_description": [True, False], "description_redacted": ["an invented sentence about a hole", ""], "language": ["en", "empty"],
                         "redactions": ["{}", "{}"], "n_chars": [33.0, 0.0], "n_words": [6.0, 0.0], "n_digits": [0.0, 0.0], "share_upper": [0.0, 0.0],
                         "n_exclaim": [0.0, 0.0], "n_lines": [1.0, 0.0], "n_photos_at_filing": [1, 0], "post_status": ["closed", "open"]})
    rows.to_parquet(folder / f"requests_{day}.parquet", index=False)


def test_the_sample_is_loaded_without_anything_a_resident_wrote_unless_asked(tmp_path, monkeypatch):
    invented_sample(tmp_path)
    monkeypatch.setattr(field_audit, "FOLDER", tmp_path)
    sample = field_audit.load_sample()
    assert not set(field_audit.TEXT_COLUMNS) & set(sample.columns)
    assert {"case_id", "has_description", "n_photos_at_filing", "post_status", "sample_day", "weight"} <= set(sample.columns)
    assert len(sample) == 2


def test_asking_for_what_residents_wrote_is_refused_while_the_pause_is_on(tmp_path, monkeypatch):
    invented_sample(tmp_path)
    monkeypatch.setattr(field_audit, "FOLDER", tmp_path)
    with pytest.raises(pause.Paused):
        field_audit.load_sample(with_text=True)
    with pytest.raises(pause.Paused):
        field_audit.report(log=lambda message: None)           # the field audit counts words and languages: it cannot be run again either
    monkeypatch.setattr(pause, "RESIDENT_CONTENT_PAUSED", False)
    assert "description_redacted" in field_audit.load_sample(with_text=True).columns
