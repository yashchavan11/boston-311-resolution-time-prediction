"""Offline publication checks. The benchmark never makes a network request here."""

import json
import math

import pytest

from benchmarks.service import check_service


@pytest.fixture
def check(tmp_path, monkeypatch):
    pointer = tmp_path / "ACTIVE.json"
    pointer.write_text(json.dumps({"bundle_id": "approved"}), encoding="utf-8")
    ready = dict(status="ready", bundle_id="approved", data_age_hours=12.5, answering_from_fallback=False,
                 refresh_failed=False, rolled_back=False, data_is_stale=False, forecasts_withheld=False)
    calls, messages = [], []
    monkeypatch.setattr(check_service, "_say", messages.append)

    def run(status=200, response=ready, expected=True, extra=(), mismatch=None, catalog_override=None, answer_override=None):
        predictions = []
        def fake(base, path, **_):
            calls.append(path)
            if path == "/readyz":
                return status, response
            if path == "/healthz":
                return 200, {"status": "alive"}
            if path == "/api/v1/options":
                return 200, {"services": [{"name": "example", "status": "supported", "horizons": [1]},
                                          {"name": "held", "status": "limited", "horizons": []}],
                             "neighborhoods": ["place"], "synthetic": False, "resident_interface": "filing-1",
                             "features": {"open_requests": "off", "lookup": "off", "open_requests_validated": None},
                             "common_services": ["example"], **(catalog_override or {})}
            if "no%20such" in path:
                return 422, {"error": {"code": "unknown"}}
            assert path.startswith("/api/v1/predictions?")
            predictions.append(path)
            served = "other" if len(predictions) == mismatch else "approved"
            shared = {"synthetic": False, "next": {"label": "Report it", "url": "https://www.boston.gov/departments/boston-311"}}
            if "service=held" in path:
                return 200, {"status": "limited", "estimate": None, "bundle_id": served, **shared,
                             "answer": {"kind": "no_estimate", "headline": "Held", "details": []}, "request": {"service": "held"}}
            return 200, {"status": "supported", "bundle_id": served, "model_version": "example", "data_cutoff_boston_time": "example",
                         "answered_at_boston_time": "example", "estimate": {"closed_within": [{"probability": 0.75}]}, **shared,
                         "request": {"service": "example"}, "answer": {"kind": "new_request", "headline": "Example", "stated": {}},
                         **(answer_override or {})}
        monkeypatch.setattr(check_service, "fetch", fake)
        argv = ["--base", "synthetic", "--requests", "0", "--max-data-age-hours", "36"]
        if expected:
            argv += ["--expect-bundle-from", str(pointer)]
        return check_service.main([*argv, *extra])
    return run, pointer, ready, calls, messages


@pytest.mark.parametrize("raw", [
    "", "{}", "null", '["not-an-object"]', '{"bundle_id":null}', '{"bundle_id":false}', '{"bundle_id":0}',
    '{"bundle_id":""}', '{"bundle_id":" "}', '{"bundle_id":"unexpected value"}',
    '{"bundle_id":"private text","bundle_id":"approved"}',
    '{"bundle_id":"approved","extra":NaN}',
    pytest.param('{"bundle_id":"approved","extra":"' + "x" * 65536 + '"}', id="over-size-limit"),
])
def test_unusable_expected_pointer_never_turns_into_an_optional_check(check, raw, capsys):
    run, path, _, calls, messages = check
    path.write_text(raw, encoding="utf-8")
    assert run() == 1 and not calls and "bundle ID" in messages[-1]
    assert "private text" not in capsys.readouterr().out and "private text" not in messages[-1]


def test_absent_expected_pointer_is_a_failure_before_network_access(check):
    run, path, _, calls, _ = check
    path.unlink()
    assert run() == 1 and not calls


@pytest.mark.parametrize("age", [None, False, True, "12", -0.1, 36.1, float("nan"), math.inf, -math.inf])
@pytest.mark.parametrize("expected", [False, True])
def test_age_must_be_numeric_finite_nonnegative_and_within_limit(check, age, expected):
    run, _, ready, calls, messages = check
    ready["data_age_hours"] = age
    assert run(expected=expected) == 1 and calls == ["/readyz"] and "age" in messages[-1]


@pytest.mark.parametrize("field", ["data_age_hours", "bundle_id", "status", "answering_from_fallback", "refresh_failed",
                                  "rolled_back", "data_is_stale", "forecasts_withheld"])
def test_missing_readiness_field_stops_before_prediction(check, field):
    run, _, ready, calls, _ = check
    del ready[field]
    assert run() == 1 and calls == ["/readyz"]


@pytest.mark.parametrize("field", ["answering_from_fallback", "refresh_failed", "rolled_back", "data_is_stale", "forecasts_withheld"])
@pytest.mark.parametrize("value", [True, 0, "false", None])
def test_degraded_and_ambiguous_flags_cannot_confirm_the_publication(check, field, value):
    run, _, ready, calls, _ = check
    ready[field] = value
    assert run() == 1 and calls == ["/readyz"]


@pytest.mark.parametrize("status", [202, 301, 403, 503])
def test_ready_body_with_failed_http_status_does_not_pass_at_deadline(check, status):
    run, _, _, calls, messages = check
    assert run(status=status) == 1 and calls == ["/readyz"] and "readiness" in messages[-1]


@pytest.mark.parametrize("body", [[], None, "not a mapping", {"status": "ready", "bundle_id": "other"}])
def test_bad_readiness_body_fails_without_echoing_it(check, body, capsys):
    run, _, _, calls, messages = check
    assert run(response=body) == 1 and calls == ["/readyz"]
    printed = capsys.readouterr().out + "".join(messages)
    assert "not a mapping" not in printed and "other" not in printed


@pytest.mark.parametrize("limit", ["nan", "inf", "-1"])
def test_invalid_limit_cannot_bypass_the_age_check(check, limit):
    run, _, _, calls, _ = check
    assert run(extra=["--max-data-age-hours", limit]) == 1 and not calls


def test_consistent_current_explicitly_healthy_release_passes_at_age_boundary(check, capsys):
    run, _, ready, calls, messages = check
    ready.update(data_age_hours=36.0, ignored="private text")
    assert run() == 0 and calls[0:2] == ["/readyz", "/healthz"] and not messages
    result = capsys.readouterr().out
    assert "private text" not in result
    report = json.loads(result)
    assert report["passed"] is True and report["ready"]["data_age_hours"] == 36.0


@pytest.mark.parametrize("mismatch", [1, 2, 3])
def test_expected_id_applies_to_sample_withheld_and_timed_answers(check, mismatch):
    run, _, _, _, messages = check
    assert run(extra=["--requests", "1", "--concurrency", "1"], mismatch=mismatch) == 1
    assert "publication" in messages[-1]


@pytest.mark.parametrize("change", [
    {"resident_interface": None}, {"synthetic": True}, {"features": {"lookup": "synthetic"}},
    {"common_services": ["held"]}, {"services": [{"name": "Illegal Graffiti", "status": "supported", "horizons": [1]}]},
    {"services": [{"name": "example", "status": "supported", "horizons": [1], "evidence": "private text"}]},
])
def test_correct_bundle_but_incompatible_catalog_does_not_pass(check, change, capsys):
    run, _, _, calls, messages = check
    assert run(catalog_override=change) == 1 and calls[-1] == "/api/v1/options"
    assert "interface" in messages[-1] and "private text" not in capsys.readouterr().out


@pytest.mark.parametrize("change", [
    {"evidence": "private text"}, {"closure_kinds": {}}, {"what_happened_so_far": []},
    {"answer": {}}, {"answer": {"headline": "private text", "kind": "new_request", "shown": {}, "stated": {}}},
    {"request": {"service": "another issue"}}, {"next": {"label": "site", "url": "https://example.org"}},
    {"diagnostic": True}, {"estimate": {"closed_within": [{"probability": False}]}},
])
def test_correct_bundle_but_unsafe_or_mismatched_resident_answer_fails(check, change, capsys):
    run, _, _, _, messages = check
    assert run(answer_override=change) == 1
    assert "private text" not in capsys.readouterr().out + "".join(messages)
