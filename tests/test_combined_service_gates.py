"""The restricted resident interface, served from an ordinary signed model.

Exercise the production floor, model, reader, application and job checks
together. Only the inputs, private release transport and clock are invented.
"""

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from b311 import github_releases
from b311.bundle import load_bundle
from b311.ops import job_checks, publish, source_evidence
from b311.ops.store import OpsStore
from b311.release import build_bundle
from b311.serving import app as service, fetch, predictor
from b311.training import fit_recipe
from tests.fake_github import FakeGitHub
from tests.test_source_evidence import fixture_source
from tests.test_target_and_features import history_rows
from tests.worlds import two_system_world


STAMP = pd.Timestamp("2026-10-21 15:00")
NOW = STAMP + pd.Timedelta(minutes=30)
UTC_NOW = datetime(2026, 10, 21, 19, 30, tzinfo=timezone.utc)
HELD = "Illegal Graffiti"
UNCHECKED = "Invented Service Without A Display Check"
PRIVATE = "synthetic-operator-note-must-stay-private"
SIGNING = b"fixture-only-never-a-deployment-credential"
ADMIN = {"X-Admin-Token": "invented-admin"}
PREDICT = "/api/v1/predictions"


@pytest.fixture(scope="module")
def releases(tmp_path_factory):
    # conftest switches off the floor for historical simulations. This
    # integration suite deliberately restores the one shipped with the API.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(predictor, "FLOOR_FILE", Path(predictor.__file__).parents[1] / "release_floor.json")
        floor = predictor.load_floor()
        recipe = floor["released_recipe"]
        assert recipe == "blend_slot_curve_joint_gbm" and floor["forecasts_released"] is True
        assert floor["limited_services"] == [HELD] and floor["labelled_horizons"] == [30]
        policy = {"released_recipe": recipe, "forecasts_released": True, "longest_horizon_days": 30,
                  "limited_services": {HELD: PRIVATE}, "horizon_notes": {"30": PRIVATE}, "basis": PRIVATE}
        root = tmp_path_factory.mktemp("combined")
        start = "2026-06-03 10:00:00"
        extra = history_rows(start=start, days=140, service=HELD, id_base=600000)
        extra += history_rows(start=start, days=140, service=UNCHECKED, id_base=700000)
        cases = two_system_world(root / "invented", new_start=start, new_days=140, extra_new_rows=extra)
        model, info = fit_recipe(recipe, cases, STAMP, n_rounds=3)

        def make(version, rules=policy, snapshot="20261021T190100Z"):
            folder = root / version
            _, provenance = fixture_source(started=UTC_NOW.replace(minute=1), retrieved=UTC_NOW.replace(minute=2))
            if snapshot == "invented":
                provenance = {"snapshot_id": snapshot}
            build_bundle(cases, folder, model_version=version, trained=model, as_of_time=STAMP, policy=rules,
                         created_at_utc="2026-10-21T19:05:00Z",
                         evaluation={"summary": PRIVATE, "by_service": {HELD: PRIVATE}},
                         provenance={"trained_as_of": info["trained_as_of"], **provenance, "training": PRIVATE})
            return folder

        active, previous = make("current"), make("previous")
        without_hold = make("withdrawn", {**policy, "limited_services": {}})
        preview_like = make("invented-city", snapshot="invented")
        # Both services really could have received a forecast. The two
        # distinct restrictions must be applied on top of model support.
        support = {s["name"]: s["status"] for s in load_bundle(without_hold).options["services"]}
        assert support[HELD] == support[UNCHECKED] == "supported"
        yield SimpleNamespace(active=active, previous=previous, without_hold=without_hold, preview_like=preview_like)


@pytest.fixture
def settings(tmp_path, monkeypatch):
    config = {"B311_BUNDLE_CACHE": str(tmp_path / "cache"), "B311_OPEN_REQUESTS": "counted", "B311_LOOKUP": "synthetic"}
    monkeypatch.setattr(service, "os", SimpleNamespace(environ=config))
    return config


def _app(folder=None, **options):
    return service.create_app(folder, now=lambda: NOW, admin_token=ADMIN["X-Admin-Token"],
                              start_refresher=False, warm_in_background=False, **options)


def _proof(folder):
    bundle = load_bundle(folder)
    return source_evidence.from_manifest(bundle.manifest, bundle.manifest_sha256, now_utc=UTC_NOW)


def _public(api, path, **params):
    response = api.get(path, params=params)
    assert response.status_code == 200
    assert PRIVATE not in response.text and SIGNING.decode() not in response.text
    if path.startswith("/api/"):
        assert response.headers["cache-control"] == "no-store"
    return response.json()


def _private_reader(monkeypatch, signed):
    github = FakeGitHub()
    github.new_release("staging-data")
    for path in signed.iterdir():
        github.put("staging-data", path.name, path.read_bytes())
    github.read_only = True
    original = github_releases.ReleaseStore

    def store(repository, release, token, **_):
        return original(repository, release, token, opener=github, plain_opener=github.cdn, sleep=lambda _: None)

    monkeypatch.setattr(github_releases, "ReleaseStore", store)
    env = {"B311_STATE_REPO": github.repository, "B311_BUNDLE_RELEASE": "staging-data",
           "B311_STATE_READ_TOKEN": github.token, "B311_BUNDLE_KEY": SIGNING.decode()}
    reader = fetch.private_release_reader(github.repository, "staging-data", github.token, require_private=True)
    return env, reader, github


def test_fresh_signed_start_proves_the_exact_model_and_renders_a_checked_filing(releases, settings, tmp_path, monkeypatch):
    signed, ops = tmp_path / "signed", OpsStore(tmp_path / "private")
    publish.publish(releases.previous, signed, SIGNING, pointer_name=publish.FALLBACK)
    expected = publish.publish(releases.active, signed, SIGNING)
    publish.remember_publication(ops, signed, SIGNING)
    env, reader, github = _private_reader(monkeypatch, signed)
    inventory, _ = fixture_source(started=UTC_NOW.replace(minute=1), retrieved=UTC_NOW.replace(minute=2))
    store = tmp_path / "input"
    latest = store / "runs" / inventory["snapshot_id"]
    latest.mkdir(parents=True)
    (store / "LATEST").write_text(inventory["snapshot_id"])
    (latest / "manifest.json").write_text(json.dumps(inventory))
    ops.write_once(f"bundles/{expected['bundle_id'].replace('+', '_')}/manifest.json", (releases.active / "manifest.json").read_bytes())
    env.update(B311_PUBLISH_DIR=str(signed), B311_OPS_STORE=str(ops.root), B311_SNAPSHOT_STORE=str(store), INPUT_COMMAND="daily", EXIT_CODE="0")
    monkeypatch.setattr(job_checks, "now", lambda: UTC_NOW)
    assert job_checks.pointer(env) == expected
    job_checks.run("archive", env)
    source = _proof(releases.active)
    assert job_checks.local_source(env, expected, now_utc=UTC_NOW) == source
    assert fetch.verified_active_source(expected, resource_id=source.resource_id, published_utc=source.published_utc,
                                        now_utc=UTC_NOW, env=env) == source
    app = _app(bundle_source=reader, bundle_key=SIGNING)
    with TestClient(app) as api:
        ready = _public(api, "/readyz")
        model = _public(api, "/api/v1/model")
        assert job_checks.wait_for_activation(expected, lambda route: _public(api, route),
                                              clock=lambda: UTC_NOW, patience=0, source=source) == STAMP.date()
        assert all(ready[name] is False for name in job_checks.SIGNALS)
        assert model["enforced_floor"]["limited_services"] == [HELD]
        assert model["release_policy"]["limited_services"] == {HELD: None}
        assert model["provenance"]["snapshot_id"] == "20261021T190100Z"
        assert source_evidence.FIELD not in model["provenance"] and source.resource_id not in json.dumps(model)
        assert "by_service" not in model["evaluation"] and "cases_counted" not in model["provenance"]
        assert model["evaluation"] == {}
        assert model["historical_reference"]["summary"].startswith("The original filing policy was checked once")
        body = _public(api, PREDICT, service="Pothole")
        assert body["bundle_id"] == model["bundle_id"] == ready["bundle_id"] == expected["bundle_id"]
        assert body["status"] == "supported" and body["synthetic"] is False
        answer, estimate = body["answer"], body["estimate"]
        assert answer["kind"] == "new_request" and answer["headline"] and answer["shown"] is None
        assert answer["stated"]["within_days"] in (1, 3, 7)
        assert estimate["typical_days"] is None and not any(estimate["range_days"].values())
        points = estimate["closed_within"]
        assert [p["days"] for p in points if p.get("validation")] == [30]
        assert "development data only" in points[-1]["validation"]
        assert any(row.get("note") == points[-1]["validation"]
                   for block in answer["details"] if block["type"] == "chances" for row in block["rows"])
        assert body["next"]["label"] and body["next"]["url"] == body["official_311_url"]
        assert all(body.get(field) is None for field in ("evidence", "closure_kinds", "what_happened_so_far"))
    assert github.calls and all(method == "GET" for _, method, _, _ in github.calls)


def test_the_accuracy_hold_and_the_display_check_both_remove_numbers(releases, settings):
    with TestClient(_app(releases.active)) as api:
        options = _public(api, "/api/v1/options")
        entries = {s["name"]: s for s in options["services"]}
        for name in (HELD, UNCHECKED):
            assert entries[name]["status"] != "supported" and entries[name]["horizons"] == []
            assert name not in options.get("common_services", [])
            body = _public(api, PREDICT, service=name)
            assert body["status"] != "supported" and body["estimate"] is None
            assert body["answer"]["kind"] == "no_estimate"
            assert body["answer"]["shown"] is None and body["answer"]["stated"] is None
            assert not any(block["type"] == "chances" for block in body["answer"]["details"])
            assert all(body.get(field) is None for field in ("evidence", "closure_kinds", "what_happened_so_far"))
        assert _public(api, PREDICT, service=HELD)["answer"]["reason"] == "held_back"
        serialized = json.dumps(options)
        assert all(name not in serialized for name in ("what_happened_so_far", "closure_kinds", "evidence",
                                                        "recent_cases_closed", "recent_cases_old_enough"))


def test_noop_requires_exact_pointer_and_matching_official_catalog_evidence(releases, tmp_path, monkeypatch):
    folder = tmp_path / "published"
    pointer = publish.publish(releases.active, folder, SIGNING)
    env, _, github = _private_reader(monkeypatch, folder)
    proof = _proof(releases.active)
    args = {"env": env, "resource_id": proof.resource_id, "published_utc": proof.published_utc, "now_utc": UTC_NOW}
    for change in ({"resource_id": "other"}, {"published_utc": UTC_NOW}, {"now_utc": proof.published_utc},
                   {"env": {**env, "B311_PUBLIC_TOKEN": "wrong-role"}}):
        assert fetch.verified_active_source(pointer, **{**args, **change}) is None
    for field in ("manifest_sha256", "archive_sha256", "signature"):
        assert fetch.verified_active_source({**pointer, field: "9" * 64}, **args) is None
    assert fetch.verified_active_source(pointer, **args) == proof
    assert all(method == "GET" for _, method, _, _ in github.calls)


def test_even_a_signed_unrestricted_model_fails_cold_start_and_job_proof(releases, settings, tmp_path, monkeypatch):
    signed = tmp_path / "unrestricted"
    invalid = publish.publish(releases.without_hold, signed, SIGNING)
    env, reader, _ = _private_reader(monkeypatch, signed)
    assert fetch.verify_active_release(invalid["bundle_id"], env=env) is False
    with TestClient(_app(bundle_source=reader, bundle_key=SIGNING)) as api:
        assert api.get("/healthz").status_code == 200
        assert api.get("/readyz").status_code == 503
        assert api.get(PREDICT, params={"service": HELD}).status_code == 503


@pytest.mark.parametrize("age", [pd.Timedelta(minutes=-1), pd.Timedelta(hours=97)])
def test_the_resident_answer_cannot_restore_a_forecast_when_the_clock_withholds_it(releases, settings, age):
    app = service.create_app(releases.active, now=lambda: STAMP + age, start_refresher=False, warm_in_background=False)
    with TestClient(app) as api:
        assert _public(api, "/readyz")["forecasts_withheld"] is True
        assert api.get("/api/v1/freshness").status_code == 503
        body = _public(api, PREDICT, service="Pothole")
        assert body["status"] == "unavailable" and body["estimate"] is None
        assert body["answer"]["kind"] == "no_estimate"
        assert body["answer"]["shown"] is None and body["answer"]["stated"] is None
        assert not body["refine"]["neighborhood"]["offered"]


@pytest.mark.parametrize("version", ["active", "preview_like"])
def test_misconfigured_public_service_never_enables_an_invented_or_open_flow(releases, settings, version):
    origin = "https://preview.invalid"
    settings["B311_ALLOWED_ORIGINS"] = origin
    app = _app(getattr(releases, version))
    with TestClient(app) as api:
        options = _public(api, "/api/v1/options")
        assert options["synthetic"] is False
        assert options["features"]["lookup"] == options["features"]["open_requests"] == "off"
        assert options["features"].get("open_requests_validated") is None
        assert _public(api, PREDICT, service="Pothole")["synthetic"] is False
        path = "/api/v1/lookups"
        schema = api.get("/api/v1/openapi.json").json()["paths"]
        assert PREDICT in schema and not any(name in schema for name in (path, path + "/samples", "/api/v1/open-requests"))
        hidden = [api.get(path + "/samples"), api.post(path, json={"sample": "longer"}),
                  api.post(path, content=PRIVATE, headers={"Origin": origin, "Content-Type": "text/plain"}),
                  api.options(path, headers={"Origin": origin, "Access-Control-Request-Method": "POST"}),
                  api.get("/api/v1/open-requests", params={"service": "Pothole", "reported_on": "2026-10-20"})]
        for result in hidden:
            assert result.status_code == 404 and PRIVATE not in result.text
            assert "access-control-allow-methods" not in result.headers
            assert "access-control-allow-origin" not in result.headers


def test_disabled_routes_never_redirect_a_trailing_slash_with_private_query_data(releases, settings):
    with TestClient(_app(releases.active), follow_redirects=False) as api:
        for method, path in (("GET", "open-requests"), ("POST", "lookups"), ("GET", "lookups/samples")):
            reply = api.request(method, f"/api/v1/{path}/", params={"request_id": PRIVATE})
            assert reply.status_code == 404 and "location" not in reply.headers
            assert PRIVATE not in reply.text and PRIVATE not in str(reply.headers)


def test_swapping_two_display_categories_cannot_authorize_an_unreviewed_duration(settings, tmp_path, monkeypatch):
    policy = service.load_display_checks()
    durations, shares = policy["typical_duration"], policy["share_sentence"]
    i = shares.index("Pothole")
    durations[0], shares[i] = shares[i], durations[0]
    changed = tmp_path / "display.json"
    changed.write_text(json.dumps(policy), encoding="utf-8")
    monkeypatch.setattr(service, "DISPLAY_CHECKS_FILE", changed)
    with pytest.raises((RuntimeError, ValueError)):
        service.load_display_checks()


def test_isolated_preview_requires_the_actual_fixture_and_ignores_deployment_configuration(releases, settings, tmp_path, monkeypatch):
    from tests.resident_world import resident_bundle, resident_cases

    preview = tmp_path / "preview"
    resident_bundle(preview, resident_cases(tmp_path / "invented", NOW), NOW)
    settings.update(B311_BUNDLE_RELEASE="production", B311_STATE_REPO="example/store",
                    B311_STATE_READ_TOKEN="fixture", B311_BUNDLE_KEY="fixture",
                    B311_ADMIN_TOKEN=ADMIN["X-Admin-Token"], B311_RATE_LIMIT="1",
                    B311_CLIENT_ADDRESS_HEADER="x-edge-fixture", B311_TRUSTED_PROXY_HOPS="1")
    monkeypatch.setattr(service, "private_release_reader", lambda *a, **kw: pytest.fail("unexpected private release read"))
    for folder in (releases.active, releases.preview_like):
        with pytest.raises((RuntimeError, ValueError)):
            service.create_app(folder, isolated_preview=True, now=lambda: NOW)
    app = service.create_app(preview, isolated_preview=True, now=lambda: NOW)
    assert app.state.refresher is None
    with TestClient(app) as api:
        catalog = _public(api, "/api/v1/options")
        assert catalog["synthetic"] is True
        assert catalog["features"]["open_requests"] == catalog["features"]["lookup"] == "off"
        assert api.get("/admin/metrics", headers=ADMIN).status_code == 403
        for _ in range(2):
            assert _public(api, PREDICT, service="Pothole")["synthetic"] is True
        assert app.state.metrics.snapshot()["counters"]["counted_by_connection_address"] == 2
    assert predictor.load_floor()["released_recipe"] == "blend_slot_curve_joint_gbm"


def test_unavailable_lookup_never_consumes_a_request_body(releases, settings):
    app = _app(releases.active)
    read, sent = [], []

    async def receive():
        read.append(True)
        return {"type": "http.request", "body": b"unused", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}, "http_version": "1.1",
             "method": "POST", "scheme": "http", "path": "/api/v1/lookups", "raw_path": b"/api/v1/lookups",
             "query_string": b"", "headers": [(b"host", b"testserver"), (b"content-type", b"application/json")],
             "client": ("127.0.0.1", 5000), "server": ("testserver", 80), "root_path": "", "app": app}
    asyncio.run(app(scope, receive, send))
    assert sent[0]["status"] == 404 and not read


def test_fallback_refresh_failure_and_operator_hold_never_confirm_active(releases, settings, tmp_path):
    target = tmp_path / "publication"
    older = publish.publish(releases.previous, target, SIGNING, pointer_name=publish.FALLBACK)
    current = publish.publish(releases.active, target, SIGNING)
    archive = target / current["archive"]
    intact = archive.read_bytes()
    archive.write_bytes(b"broken")
    app = _app(bundle_source=fetch.folder_reader(target), bundle_key=SIGNING)
    refresh = app.state.refresher
    with TestClient(app) as api:
        def cannot_confirm(expected, **signals):
            ready = _public(api, "/readyz")
            assert ready["bundle_id"] == expected["bundle_id"]
            assert all(ready[k] is v for k, v in signals.items())
            assert _public(api, PREDICT, service="Pothole")["bundle_id"] == expected["bundle_id"]
            with pytest.raises(job_checks.Refused):
                job_checks.assess(expected, ready, _public(api, "/api/v1/model"), UTC_NOW,
                                  source=_proof(releases.active if expected == current else releases.previous))

        for _ in range(2):
            assert refresh.check() is False
            cannot_confirm(older, answering_from_fallback=True, refresh_failed=True, rolled_back=False)
        archive.write_bytes(intact)
        assert refresh.check() is True
        assert job_checks.assess(current, _public(api, "/readyz"), _public(api, "/api/v1/model"), UTC_NOW,
                                 source=_proof(releases.active)) == STAMP.date()
        archive.write_bytes(b"broken again")
        for _ in range(2):
            assert refresh.check() is False
            cannot_confirm(current, answering_from_fallback=False, refresh_failed=True, rolled_back=False)
        assert api.post("/admin/rollback", headers=ADMIN).status_code == 200
        reload = api.post("/admin/reload", headers=ADMIN)
        assert reload.status_code == 409 and reload.json()["error"]["code"] == "signed_publication"
        assert _public(api, "/readyz")["bundle_id"] == older["bundle_id"]
        archive.write_bytes(intact)
        for _ in range(2):
            assert refresh.check() is False
            cannot_confirm(older, refresh_failed=True, rolled_back=True)
        assert api.get("/admin/dashboard", headers=ADMIN).json()["service"]["rolled_back_from"] == current["bundle_id"]


def test_id_match_alone_cannot_recover_a_fallback_on_the_restricted_service(releases, settings, tmp_path):
    target = tmp_path / "mirror"
    expected = publish.publish(releases.active, target, SIGNING)
    publish.publish(releases.active, target, SIGNING, pointer_name=publish.FALLBACK)
    active = target / publish.POINTER
    signed = active.read_bytes()
    active.write_bytes(b"{}")
    app = _app(bundle_source=fetch.folder_reader(target), bundle_key=SIGNING)
    with TestClient(app) as api:
        assert app.state.refresher.check() is False
        ready = _public(api, "/readyz")
        assert ready["bundle_id"] == expected["bundle_id"] and ready["answering_from_fallback"]
        with pytest.raises(job_checks.Refused):
            job_checks.assess(expected, ready, _public(api, "/api/v1/model"), UTC_NOW, source=_proof(releases.active))
        active.write_bytes(signed)
        assert app.state.refresher.check() is False
        assert app.state.refresher.last_result["loaded"] == 1
        assert job_checks.assess(expected, _public(api, "/readyz"), _public(api, "/api/v1/model"), UTC_NOW,
                                 source=_proof(releases.active)) == STAMP.date()


def test_resident_requests_retain_private_edge_and_proxy_rate_limits(releases, settings):
    settings.update(B311_CLIENT_ADDRESS_HEADER="x-edge-fixture", B311_TRUSTED_PROXY_HOPS="1", B311_RATE_LIMIT="1")
    app = _app(releases.active)
    with TestClient(app) as api:
        def ask(edge, forwarded):
            headers = {"X-Forwarded-For": forwarded}
            if edge:
                headers["X-Edge-Fixture"] = edge
            return api.get(PREDICT, params={"service": "Pothole"}, headers=headers)

        assert ask("2001:db8::1", "192.0.2.1").status_code == 200
        blocked = ask("2001:db8::2", "192.0.2.2")
        assert blocked.status_code == 429 and int(blocked.headers["retry-after"]) > 0
        assert ask("2001:db8:0:1::1", "192.0.2.2").status_code == 200
        assert ask(None, "192.0.2.3").status_code == 200
        assert ask(PRIVATE, "192.0.2.3").status_code == 429
        assert api.get("/admin/metrics").status_code == 403
        summary = api.get("/admin/dashboard", headers=ADMIN).json()["service"]
        assert summary["requests_counted_by"] == {"edge_header": "x-edge-fixture", "trusted_proxies": 1}
        assert not summary["counters"] and "requests" not in summary
        counters = app.state.metrics.snapshot()["counters"]
        assert counters["counted_by_edge_address"] == 3 and counters["counted_by_forwarded_address"] == 2
        assert counters["edge_address_unusable"] == counters["edge_address_absent"] == 1
        assert counters["rate_limited"] == 2
        for sensitive in (PRIVATE, "2001:db8:", "192.0.2.", "Pothole"):
            assert sensitive not in json.dumps(summary) and sensitive not in str(app.state.limiter.hits)


def test_slowest_histogram_bucket_keeps_both_operator_routes_json_safe(releases, settings):
    app = _app(releases.active)
    app.state.metrics.observe(PREDICT, 200, service.LATENCY_BUCKETS_MS[-1] + 1000)
    with TestClient(app) as api:
        for route in ("/admin/metrics", "/admin/dashboard"):
            response = api.get(route, headers=ADMIN)
            assert response.status_code == 200
            data = response.json()
            json.dumps(data, allow_nan=False)
            metrics = data["service"] if route.endswith("dashboard") else data
            raw = app.state.metrics.snapshot()
            assert raw["latency_counts"][PREDICT][-1] == 1
            assert raw["prediction_latency_ms_upper_bound"]["p95"] is None
            assert not {"requests", "latency_counts", "latency_band", "prediction_latency_ms_upper_bound"} & metrics.keys()


@pytest.mark.parametrize("setting,value", [
    ("B311_RATE_LIMIT", "0"), ("B311_RATE_LIMIT", "-1"),
    ("B311_REFRESH_SECONDS", "0"), ("B311_REFRESH_SECONDS", "-1"),
    ("B311_REFRESH_SECONDS", "nan"), ("B311_REFRESH_SECONDS", "inf"),
])
def test_invalid_rate_or_poll_period_is_rejected_before_a_download(settings, setting, value):
    settings[setting] = value
    def forbidden(*_):
        pytest.fail("A broken configuration reached the reader")
    with pytest.raises((ValueError, RuntimeError)):
        _app(bundle_source=forbidden, bundle_key=SIGNING)


def test_a_slow_private_dashboard_read_neither_blocks_the_api_nor_fans_out(releases, settings, monkeypatch):
    entered, proceed = threading.Event(), threading.Event()
    reads = []

    def read(name, _limit):
        reads.append(name)
        entered.set()
        if not proceed.wait(8):
            raise TimeoutError("private storage did not resume")
        return b'{"alerts":{"open":[]}}'

    settings.update(B311_STATE_REPO="example/state", B311_STATE_READ_TOKEN="fixture")
    monkeypatch.setattr(service, "private_release_reader", lambda *a, **kw: read)
    clock = [1_000_000.]
    monkeypatch.setattr(service.time, "time", lambda: clock[0])
    with TestClient(_app(releases.active)) as api, ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(api.get, "/admin/dashboard", headers=ADMIN)
        try:
            assert entered.wait(3)
            clock[0] += 360
            second = pool.submit(api.get, "/admin/dashboard", headers=ADMIN)
            public = pool.submit(api.get, "/readyz")
            assert public.result(timeout=3).status_code == 200 and not first.done()
            assert second.result(timeout=3).status_code == 200 and not first.done()
        finally:
            proceed.set()
        assert first.result(timeout=3).status_code == second.result(timeout=3).status_code == 200
        assert reads == ["monitoring.json"]


def test_private_release_checks_are_lazy_recoverable_and_required_for_each_download(releases, settings, tmp_path, monkeypatch):
    target = tmp_path / "signed"
    expected = publish.publish(releases.active, target, SIGNING)
    env, _, github = _private_reader(monkeypatch, target)
    settings.update(env)
    github.private = False
    app = _app()
    with TestClient(app) as api:
        assert api.get("/healthz").status_code == 200 and api.get("/readyz").status_code == 503
        assert not github.cdn_calls
        github.private = True
        assert app.state.refresher.check()
        assert _public(api, "/readyz")["bundle_id"] == expected["bundle_id"]
        reads = len(github.cdn_calls)
        github.private = False
        assert not app.state.refresher.check()
        assert _public(api, "/readyz")["refresh_failed"] is True
        assert len(github.cdn_calls) == reads


def test_missing_reader_key_cannot_silently_turn_off_a_signed_source(settings):
    with pytest.raises(RuntimeError, match="verification key"):
        _app(bundle_source=lambda *_: pytest.fail("unexpected read"), bundle_key=b" ")


def test_distinct_client_limit_does_not_displace_a_live_client_or_grow_without_bound():
    now = [0.]
    limits = service.RateLimiter(2, 60, lambda: now[0], capacity=2)
    assert limits.allow("first") is None
    now[0] += 5
    assert limits.allow("second") is None
    now[0] += 5
    assert limits.allow("first") is None
    for i in range(1000):
        assert limits.allow(str(i)) == 55
    assert len(limits.hits) == 2 and limits.allow("first") == 50
    now[0] = 65
    assert limits.allow("new") is None
    assert limits.key("first") in limits.hits and limits.key("second") not in limits.hits
    now[0] += 120
    assert limits.allow("later") is None and len(limits.hits) == 1


@pytest.mark.parametrize("values", [["bad-hop"], ["203.0.113.5, "], ["192.0.2.5", "203.0.113.1"]])
def test_unusable_forwarding_cannot_become_a_visitor_identity(values):
    from starlette.datastructures import Headers
    headers = Headers(raw=[(b"x-forwarded-for", value.encode()) for value in values])
    request = SimpleNamespace(client=SimpleNamespace(host="192.0.2.9"), headers=headers)
    assert service.client_of(request, 1) == "192.0.2.9"


def test_slow_local_reload_keeps_the_service_responsive_and_serializes_changes(releases, settings, monkeypatch):
    app = _app(releases.active)
    original = app.state.service.load
    entered, release = threading.Event(), threading.Event()

    def blocked():
        entered.set()
        assert release.wait(8)
        return original()

    monkeypatch.setattr(app.state.service, "load", blocked)
    with TestClient(app) as api, ThreadPoolExecutor(max_workers=2) as pool:
        reload = pool.submit(api.post, "/admin/reload", headers=ADMIN)
        try:
            assert entered.wait(3)
            assert pool.submit(api.get, "/readyz").result(timeout=3).status_code == 200
            for path in ("/admin/reload", "/admin/rollback"):
                response = pool.submit(api.post, path, headers=ADMIN).result(timeout=3)
                assert response.status_code == 409 and response.json()["error"]["code"] == "change_in_progress"
        finally:
            release.set()
        assert reload.result(timeout=4).json()["unchanged"] is True
