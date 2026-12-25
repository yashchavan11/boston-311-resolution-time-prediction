"""The daily job looks at the public site from outside. A sleeping host must not look like a broken one.

A free host puts the service to sleep after fifteen minutes without
visitors and takes about a minute to wake it. The job runs when nobody may
have visited for hours, so its first call usually finds the service
asleep. Reporting that as an outage would page the owner every morning.
"""

import json
import sys

import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b311.ops import cli, quality


@pytest.mark.parametrize("signal", ["answering_from_fallback", "refresh_failed", "rolled_back", "unknown"])
def test_new_publication_requires_positive_confirmation_even_if_bundle_id_matches(signal, monkeypatch, tmp_path):
    from benchmarks.service import check_service
    current = tmp_path / "active.json"
    current.write_text(json.dumps({"bundle_id": "invented"}), encoding="utf-8")
    response = {"bundle_id": "invented", "status": "ready"}
    if signal != "unknown":
        response.update(answering_from_fallback=False, refresh_failed=False, rolled_back=False)
        response[signal] = True
    messages = []
    monkeypatch.setattr(check_service, "_say", messages.append)

    def fetch(base, path, **kwargs):
        assert path == "/readyz"
        return 200, response

    monkeypatch.setattr(check_service, "fetch", fetch)
    assert check_service.main(["--base", "https://site.example", "--expect-bundle-from", str(current)]) == 1
    assert "fallback" in messages[-1]


class Host:
    """A site that needs ``wake_after`` calls before it answers."""

    def __init__(self, wake_after=0, ready=True, data_age_hours=25.0, counters=None):
        self.wake_after, self.ready, self.age, self.counters, self.calls, self.now = wake_after, ready, data_age_hours, counters, [], 0.0

    def fetch(self, path, headers=None):
        self.calls.append((path, dict(headers or {})))
        if path == "/readyz":
            if sum(1 for called, _ in self.calls if called == "/readyz") <= self.wake_after:
                raise TimeoutError("timed out")
            return {"status": "ready" if self.ready else "no bundle", "bundle_id": "b-1", "data_age_hours": self.age}
        if self.counters is None:
            raise PermissionError("HTTP Error 401")
        return self.counters

    def sleep(self, seconds):
        self.now += seconds + 45          # each unanswered call also used up its own time limit

    def clock(self):
        return self.now


def look(host, token=None, patience=240.0):
    return cli.probe("https://site.example", token, patience_seconds=patience, fetch=host.fetch, sleep=host.sleep, clock=host.clock)


def test_a_service_that_is_awake_is_reported_at_once():
    host = Host()
    seen = look(host)
    assert seen["reachable"] is True and seen["bundle_id"] == "b-1" and seen["seconds_until_ready"] == 0 and len(host.calls) == 1 and "error" not in seen


def test_a_sleeping_service_is_waited_for_and_not_reported_as_down():
    host = Host(wake_after=2)
    seen = look(host)
    assert seen["reachable"] is True and seen["seconds_until_ready"] == 110.0 and "error" not in seen
    assert quality.evaluate_rules({"service_behind": {"value": seen["data_age_hours"], "count": 1}}) == []


def test_a_service_that_never_wakes_is_reported_with_the_last_thing_it_said():
    host = Host(wake_after=99)
    seen = look(host)
    assert seen["reachable"] is False and "not ready after 240 seconds" in seen["error"] and "TimeoutError" in seen["error"]
    assert 4 <= len(host.calls) <= 6, "it keeps asking, but not forever"


def test_a_service_that_answers_without_a_bundle_is_not_ready():
    seen = look(Host(ready=False))
    assert seen["reachable"] is False and "not ready (no bundle)" in seen["error"]


def test_counters_that_cannot_be_read_do_not_make_a_running_service_unreachable():
    seen = look(Host(counters=None), token="an-admin-token")
    assert seen["reachable"] is True and "PermissionError" in seen["error"] and "an-admin-token" not in str(seen)


def test_the_operator_s_token_is_sent_only_to_the_counters_route():
    host = Host(counters={"requests": {"/api/v1/predictions 200": 90, "/api/v1/predictions 500": 10}, "uptime_seconds": 60})
    seen = look(host, token="an-admin-token")
    assert host.calls == [("/readyz", {}), ("/admin/metrics", {"X-Admin-Token": "an-admin-token"})]
    assert "api_requests" not in seen and "error_share" not in seen and "error_band" not in seen


def test_a_site_answering_from_old_data_raises_a_critical_alert():
    """The job publishes a bundle every day. A site still on data from two days ago has stopped loading them."""
    assert "service_behind" in quality.RULES and quality.RULES["service_behind"]["severity"] == quality.CRITICAL
    fine = quality.evaluate_rules({"service_behind": {"value": 29.5, "count": 1, "detail": "the site is serving b-1"}})
    late = quality.evaluate_rules({"service_behind": {"value": 49.2, "count": 1, "detail": "the site is serving b-1"}})
    assert fine == [] and [a["id"] for a in late] == ["service_behind"] and late[0]["severity"] == "critical" and late[0]["detail"] == "the site is serving b-1"
    assert quality.evaluate_rules({"service_behind": {"value": 36.0, "count": 1}}) == [], "exactly at the limit is still fine"
