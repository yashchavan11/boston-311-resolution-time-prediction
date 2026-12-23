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
