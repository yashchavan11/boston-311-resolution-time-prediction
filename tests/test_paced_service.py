"""No HTTP, waiting, credentials or real observations in these probe tests."""
import threading
from types import SimpleNamespace
import urllib.parse

import pytest

from benchmarks.service import check_service as check


def test_a_small_tail_is_never_reported_to_a_console_or_summary():
    assert check._timings(range(10)) == {"p50": None, "p95": None, "p99": None}
    assert check._timings(range(50)) == {"p50": 24, "p95": None, "p99": None}
    assert check._timings(range(219))["p95"] is None
    assert check._timings(range(220))["p95"] == 208
    assert check._timings(range(300)) == {"p50": 149, "p95": 284, "p99": None}
    assert check._timings(range(2000)) == {"p50": 999, "p95": 1899, "p99": 1979}


def fixture(monkeypatch, *, failure=None, paced=True, total=300, concurrency=5):
    args = SimpleNamespace(base="invented", seed=31, requests=total, concurrency=concurrency, p95_ms=2000.,
                           paced=paced, max_data_age_hours=36)
    calls, rests, checks = [], [], []
    guard = threading.Lock()

    def fake(base, path):
        assert base == "invented"
        if path == "/readyz":
            checks.append(len(calls))
            return 200, dict(status="ready", bundle_id="local", data_age_hours=3, answering_from_fallback=False,
                             refresh_failed=False, rolled_back=False, forecasts_withheld=False,
                             data_is_stale=failure == "stale_at_end" and len(calls) == total)
        item = urllib.parse.parse_qs(urllib.parse.urlsplit(path).query)
        name = item["service"][0]
        place = item.get("neighborhood", [None])[0]
        with guard:
            calls.append(name)
            n = len(calls)
        body = dict(synthetic=False, request={"service": name, "neighborhood": place},
                    status="supported", estimate={}, bundle_id="local",
                    answer=dict(kind="new_request", headline="Example", stated={}),
                    next={"label": "Report it", "url": "https://www.boston.gov/departments/boston-311"})
        if n == 75:
            if failure == "wrong_source":
                body["bundle_id"] = "old"
            if failure == "wrong_area":
                body["request"]["neighborhood"] = "elsewhere"
            if failure == "missing":
                return 429, {}
            if failure == "private":
                body["closure_kinds"] = {}
            if failure == "exception":
                raise OSError("Private details")
        return 200, body

    monkeypatch.setattr(check, "fetch", fake)
    monkeypatch.setattr(check.time, "sleep", rests.append)
    result = check._timed(args, [{"name": "Example service", "status": "supported"}], ["Area"], "local")
    return calls, rests, checks, result


def test_six_bursts_yield_only_one_joint_latency_report(monkeypatch):
    calls, rests, checks, (report, within) = fixture(monkeypatch)
    assert len(calls) == report["answered"] == 300 and within
    assert rests == [63] * 5 and checks == [0, 50, 100, 150, 200, 250, 300]
    assert report["ms"]["p95"] is not None and report["ms"]["p99"] is None
    assert "groups" not in report and "max" not in report["ms"]


@pytest.mark.parametrize("failure", ["wrong_source", "wrong_area", "missing", "private", "exception", "stale_at_end"])
def test_no_partial_or_mixed_publication_is_measured(monkeypatch, failure):
    calls, rests, _, result = fixture(monkeypatch, failure=failure)
    assert result is None
    assert len(calls) == (300 if failure == "stale_at_end" else 100)
    assert len(rests) == (5 if failure == "stale_at_end" else 1)


def test_non_divisible_or_very_small_plan_does_not_gain_or_lose_requests(monkeypatch):
    for n in (1, 7, 13, 123):
        calls, waits, checks, (report, _) = fixture(monkeypatch, total=n, concurrency=5, paced=False)
        assert len(calls) == n and not waits and not checks
        assert report["answered"] == (n if n >= 11 else None)
        assert report["ms"]["p95"] is None


@pytest.mark.parametrize("flags", [
    ["--paced"], ["--paced", "--concurrency", "10", "--requests", "300"],
    ["--concurrency", "0"], ["--concurrency", "10", "--requests", "-1"], ["--p95-ms", "nan"],
])
def test_invalid_timing_plans_do_not_contact_a_service(monkeypatch, flags):
    monkeypatch.setattr(check, "fetch", lambda *_a, **_k: pytest.fail("Unverified traffic"))
    assert check.main(["--base", "invented", *flags]) == 1
