"""The fast path shares catalog projections, never a previous visit or diagnostic."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import threading

from fastapi.testclient import TestClient
import pandas as pd
import pytest
from starlette.responses import StreamingResponse

from b311.bundle import load_bundle
from b311.serving.app import create_app
from b311.serving.filing import FilingTemplates, load_display_checks, resident_projection
from b311.serving.predictor import Predictor, UnknownOption
from benchmarks.service import check_warm_filing
from tests.test_serving import CUTOFF, NOW, TOKEN, world, bundle_dir  # noqa: F401
from tests.test_combined_service_gates import releases  # noqa: F401


PATH = "/api/v1/predictions"
ADMIN = {"X-Admin-Token": TOKEN}


def app_for(folder, clock, limit=500):
    return create_app(folder, now=lambda: clock[0], admin_token=TOKEN, rate_limit_per_minute=limit,
                      warm_in_background=False, start_refresher=False, settings={})


def test_same_step_and_all_catalog_choices_equal_direct_projection_without_saved_input(bundle_dir, monkeypatch):
    clock = [NOW.floor("5min") + pd.Timedelta(seconds=1)]
    app = app_for(bundle_dir, clock)
    p = app.state.service.predictor
    real, calls = p.predict, []
    def observe(name, area, *args, **kwargs):
        calls.append((name, area))
        return real(name, area, *args, **kwargs)
    monkeypatch.setattr(p, "predict", observe)
    policy = load_display_checks()
    with TestClient(app) as api:
        for offset in (1, 196, 299):
            clock[0] = NOW.floor("5min") + pd.Timedelta(seconds=offset)
            for service in p.services:
                for area in (None, *p.neighborhoods):
                    params = {"service": service, **({"neighborhood": area} if area else {})}
                    response = api.get(PATH, params=params, headers={"Origin": "https://example.invalid"})
                    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
                    assert response.headers["access-control-allow-origin"] == "*"
                    answer = response.json()
                    raw = real(service, area, clock[0], for_display=True)
                    direct = resident_projection(p, raw, clock[0], policy)
                    assert {k: answer[k] for k in direct} == direct
                    assert answer["refine"]["neighborhood"]["chosen"] == area
                    assert answer["answered_at_boston_time"] == clock[0].isoformat()
            if offset == 1:
                first = list(calls)
                assert set(area for name, area in first if name == "Pothole") == {None, *p.neighborhoods}
            else:
                assert calls == first
        clock[0] += pd.Timedelta(seconds=1)
        assert api.get(PATH, params={"service":"Pothole"}).status_code == 200
        assert len(calls) > len(first)


@pytest.mark.parametrize("hours", [48, 96])
def test_age_boundaries_in_the_middle_of_a_hot_step_are_applied_at_the_second(bundle_dir, hours):
    clock = [CUTOFF + pd.Timedelta(hours=hours)]
    app = app_for(bundle_dir, clock)
    with TestClient(app) as api:
        def ask():
            return api.get(PATH, params={"service": "Pothole"}).json()
        first = ask()
        clock[0] += pd.Timedelta(seconds=1)
        after = ask()
        assert first["data_age_hours"] == after["data_age_hours"]
        assert first["estimate"] is not None
        if hours == 48:
            assert not first["source"]["is_stale"] and after["source"]["is_stale"]
            assert "older than usual" not in json.dumps(first) and "older than usual" in json.dumps(after)
        else:
            assert after["source"]["is_expired"] and after["estimate"] is None
            assert after["status"] == "unavailable" and after["answer"]["kind"] == "no_estimate"
        clock[0] -= pd.Timedelta(seconds=1)
        assert ask() == first


def test_future_source_is_not_reused_as_a_live_answer_when_the_correct_clock_arrives(bundle_dir):
    clock = [CUTOFF - pd.Timedelta(seconds=2)]
    with TestClient(app_for(bundle_dir, clock)) as api:
        assert api.get(PATH, params={"service":"Pothole"}).json()["estimate"] is None
        clock[0] = CUTOFF
        assert api.get(PATH, params={"service":"Pothole"}).json()["estimate"] is not None


def test_drained_visits_still_obey_limits_and_diagnostics_are_never_cached(bundle_dir):
    with TestClient(app_for(bundle_dir, [NOW], limit=4)) as api:
        params = {"service": "Pothole"}
        diagnostic = {**params, "at": NOW.isoformat()}
        first = api.get(PATH, params=params).json()
        assert "answer" in first
        assert api.get(PATH, params=diagnostic).status_code == 403
        other = api.get(PATH, params=diagnostic, headers=ADMIN).json()
        assert other["diagnostic"] is True and "answer" not in other
        assert api.get(PATH, params=params).json() == first
        assert api.get(PATH, params=params).status_code == 429


def test_invalid_and_person_specific_fields_never_reach_the_template_table(bundle_dir):
    p = Predictor(load_bundle(bundle_dir))
    cache = FilingTemplates(load_display_checks(), limit=4)
    async def exercise():
        for name, place in (("a-private-input",None), ("Pothole","a-private-input")):
            with pytest.raises(UnknownOption):
                await cache.answer(p, name, place, NOW)
        assert not cache._ready
        for step in range(15):
            clock = NOW + pd.Timedelta(minutes=step*5)
            await cache.answer(p, "Pothole", "Roxbury", clock)
            assert 0 < cache._rows == sum(len(entry[0]) for entry in cache._ready.values()) <= cache.limit
            for rows, _, _ in cache._ready.values():
                assert set(rows) == {None, *p.neighborhoods}
                for stored in rows.values():
                    body = json.loads(stored)
                    assert not {"request", "source", "data_age_hours", "answered_at_boston_time", "refine"} & set(body)
        assert "a-private-input" not in str(cache._ready)
    asyncio.run(exercise())


def test_a_caller_cannot_mutate_a_nested_answer_for_the_next_visit(bundle_dir):
    p = Predictor(load_bundle(bundle_dir))
    cache = FilingTemplates(load_display_checks())
    async def exercise():
        first = await cache.answer(p, "Pothole", None, NOW)
        original = json.dumps(first, sort_keys=True)
        first["answer"]["details"].clear()
        first["estimate"]["closed_within"][0]["probability"] = -1
        first["request"]["service"] = "wrong"
        first["notes"].append("private")
        later = await cache.answer(p, "Pothole", None, NOW)
        assert json.dumps(later, sort_keys=True) == original
    asyncio.run(exercise())


@pytest.mark.parametrize("elapsed,offset", [(1, 20), (1, 302), (48, 1), (96, 1)])
def test_slow_first_answer_is_rechecked_at_delivery(bundle_dir, monkeypatch, elapsed, offset):
    clock = [CUTOFF + pd.Timedelta(hours=elapsed)]
    app = app_for(bundle_dir, clock)
    active = app.state.service.predictor
    predict = active.predict
    entered, finish = threading.Event(), threading.Event()
    def slow(*args, **kwargs):
        entered.set()
        assert finish.wait(10)
        return predict(*args, **kwargs)
    monkeypatch.setattr(active, "predict", slow)
    with TestClient(app) as api, ThreadPoolExecutor(max_workers=1) as pool:
        reply = pool.submit(api.get, PATH, params={"service":"Pothole"})
        try:
            assert entered.wait(4)
            clock[0] += pd.Timedelta(seconds=offset)
        finally:
            finish.set()
        body = reply.result(timeout=6).json()
        direct = resident_projection(active, predict("Pothole", None, clock[0], for_display=True), clock[0], load_display_checks())
        assert {k: body[k] for k in direct} == direct
        assert body["answered_at_boston_time"] == clock[0].isoformat()
        if elapsed == 96:
            assert body["estimate"] is None and body["source"]["is_expired"]
        if elapsed == 48:
            assert body["source"]["is_stale"]


def test_two_consecutive_rollovers_refuse_the_result(bundle_dir):
    readings = iter([NOW, NOW, NOW + pd.Timedelta(minutes=5), NOW + pd.Timedelta(minutes=10)])
    app = create_app(bundle_dir, now=lambda: next(readings), settings={}, warm_in_background=False)
    with TestClient(app) as api:
        response = api.get(PATH, params={"service":"Pothole"})
        assert response.status_code == 503 and response.json()["error"]["code"] == "not_ready"
        assert "estimate" not in response.json()


def test_first_answer_waiting_through_a_replacement_cannot_return_the_old_model(releases, monkeypatch):
    clock = [pd.Timestamp("2026-10-21 15:30")]
    app = app_for(releases.active, clock)
    old = app.state.service.predictor
    predict = old.predict
    entered, finish = threading.Event(), threading.Event()
    def slow(*args, **kwargs):
        entered.set()
        assert finish.wait(10)
        return predict(*args, **kwargs)
    monkeypatch.setattr(old, "predict", slow)
    with TestClient(app) as api, ThreadPoolExecutor(max_workers=2) as pool:
        earlier = pool.submit(api.get, PATH, params={"service":"Pothole"})
        try:
            assert entered.wait(4)
            app.state.service.load_from(releases.previous)
            assert api.get("/readyz").status_code == 200
        finally:
            finish.set()
        response = earlier.result(timeout=6)
        assert response.status_code == 503 and response.json()["error"]["code"] == "not_ready"
        answer = api.get(PATH, params={"service":"Pothole"}).json()
        assert answer["bundle_id"] == app.state.service.predictor.bundle.bundle_id != old.bundle.bundle_id


def test_application_errors_remain_generic_and_security_headers_survive_streams(bundle_dir):
    app = app_for(bundle_dir, [NOW])
    @app.get("/test-stream")
    async def testing():
        return StreamingResponse(iter([b"one", b"two"]))
    @app.get("/test-error")
    async def failing():
        raise RuntimeError("sensitive diagnostic")
    with TestClient(app) as api:
        result = api.get("/test-stream")
        assert result.text == "onetwo"
        failed = api.get("/test-error")
        assert failed.status_code == 500 and "sensitive" not in failed.text
        assert app.state.metrics.snapshot()["requests"]["/test-error 500"] == 1
        for response in (failed, result):
            assert response.headers["x-content-type-options"] == "nosniff"
            assert response.headers["x-frame-options"] == "DENY"
            assert response.headers["referrer-policy"] == "no-referrer"


def test_synchronized_bursts_require_eligible_tails_and_check_the_entire_answer(tmp_path, monkeypatch):
    from b311.serving import predictor
    monkeypatch.setattr(predictor, "FLOOR_FILE", check_warm_filing.ROOT / "b311/release_floor.json")
    check_warm_filing.build_example(tmp_path)
    app = check_warm_filing.application_for(tmp_path)
    with pytest.raises(ValueError):
        asyncio.run(check_warm_filing.measure(app, concurrency=20, batches=10))
    result = asyncio.run(check_warm_filing.measure(app, concurrency=20, batches=12))
    assert result["requests"] == 240 and result["simultaneous"] == 20
    assert result["p95_ms"] >= result["median_ms"] > 0 and result["requests_per_second"] > 0

    async def changed():
        choice = ("Pothole", None)
        _, reply = await check_warm_filing.single(app, choice)
        body = json.loads(reply)
        body["estimate"]["closed_within"][-1].pop("validation")
        with pytest.raises(ValueError):
            check_warm_filing.validate(json.dumps(body), choice)
        body["status"] = "unsupported"
        body["estimate"] = None
        body["answer"] = {"headline": "Unavailable", "kind": "no_estimate"}
        with pytest.raises(ValueError):
            check_warm_filing.validate(json.dumps(body), choice)
    asyncio.run(changed())


@pytest.mark.parametrize("when", ["2026-03-08 01:59:59", "2026-03-08 03:00:00", "2026-11-01 01:01:59", "2026-11-01 02:00:00"])
def test_cache_clock_agrees_with_the_predictor_step_at_boston_clock_changes(bundle_dir, when):
    clock = pd.Timestamp(when)
    model = load_bundle(bundle_dir)
    key, _ = FilingTemplates._context(model, "Pothole", clock)
    assert pd.Timestamp(key[1]*300_000_000_000) == clock.floor("5min")
