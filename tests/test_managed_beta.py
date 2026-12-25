"""The Render path with signed, generated fixtures and no network."""
from pathlib import Path
import os
import shutil
import subprocess

import pytest
from fastapi.testclient import TestClient

from b311.ops import publish
from b311.serving import app as service, deployment, fetch, predictor
from tests.test_combined_service_gates import HELD, NOW, PRIVATE, SIGNING, releases

ROOT = Path(__file__).resolve().parents[1]
SHA = "a" * 40


def environment(tmp_path):
    return {
        "RENDER": "true", "RENDER_GIT_COMMIT": SHA, "B311_APPROVED_PRODUCT_SHA": SHA,
        "B311_REQUIRE_PRIVATE_RELEASE": "1", "B311_BUNDLE_RELEASE": "staging-data",
        "B311_STATE_REPO": "yashchavan11/boston-311-state", "B311_STATE_RELEASE": "staging-state",
        "B311_STATE_READ_TOKEN": "invented-reader", "B311_ADMIN_TOKEN": "invented-admin",
        "B311_BUNDLE_KEY": SIGNING.decode(), "B311_BUNDLE_CACHE": str(tmp_path / "cache"),
        "B311_TRUSTED_PROXY_HOPS": "1", "B311_CLIENT_ADDRESS_HEADER": "cf-connecting-ip",
    }


@pytest.mark.parametrize("field", [*deployment.FORBIDDEN, *deployment.REQUIRED, "B311_REQUIRE_PRIVATE_RELEASE",
                                   "RENDER_GIT_COMMIT", "B311_APPROVED_PRODUCT_SHA", "B311_CLIENT_ADDRESS_HEADER",
                                   "B311_TRUSTED_PROXY_HOPS", "B311_BUNDLE_RELEASE", "B311_STATE_REPO", "B311_STATE_RELEASE"])
def test_configuration_is_checked_before_an_access_attempt(monkeypatch, tmp_path, field):
    env = environment(tmp_path)
    if field in deployment.FORBIDDEN:
        env[field] = "forbidden"
    else:
        del env[field]
    monkeypatch.setattr(service, "private_release_reader", lambda *_a, **_k: pytest.fail("Unexpected read"))
    with pytest.raises(RuntimeError, match="reviewed revision"):
        service.create_app(settings=env)


@pytest.mark.parametrize("change", [
    {"B311_APPROVED_PRODUCT_SHA": "b" * 40}, {"RENDER_GIT_COMMIT": "a", "B311_APPROVED_PRODUCT_SHA": "a"},
    {"B311_ADMIN_TOKEN": "invented-reader"}, {"B311_BUNDLE_KEY": "  "}, {"B311_LOOKUP": "synthetic"},
    {"B311_OPEN_REQUESTS": "counted"}, {"B311_REQUIRE_PRIVATE_RELEASE": "0"}, {"B311_RATE_LIMIT": "61"},
    {"B311_STATE_RELEASE": "service-state"}, {"B311_BUNDLE_RELEASE": "wrong"},
    {"B311_STATE_REPO": "someone/else"}, {"B311_TRUSTED_PROXY_HOPS": "0"}, {"B311_FRESHNESS_HOURS": "96"}
])
def test_settings_cannot_loosen_the_reviewed_contract(tmp_path, change):
    with pytest.raises(RuntimeError, match="private reader"):
        deployment.require_configuration({**environment(tmp_path), **change})


def test_a_public_model_url_and_externally_forced_local_mode_are_refused(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match="distribution"):
        service.create_app(settings={"B311_BUNDLE_URL": "https://example.org/no"})
    with pytest.raises(RuntimeError, match="managed service"):
        service.create_app(tmp_path, settings=environment(tmp_path))
    monkeypatch.setenv("RENDER", "true")
    with pytest.raises(RuntimeError, match="Local overrides"):
        service.create_app(settings={})
    with pytest.raises(RuntimeError, match="Local overrides"):
        service.create_app(tmp_path, isolated_preview=True, settings=environment(tmp_path))


def signed_host(monkeypatch, tmp_path, releases, *, damage=False, legacy=False):
    signed = tmp_path / "simulated-reader"
    publish.publish(releases.previous, signed, SIGNING, pointer_name=publish.FALLBACK)
    model = publish.publish(releases.preview_like if legacy else releases.active, signed, SIGNING)
    path = signed / model["archive"]
    correct = path.read_bytes()
    if damage:
        path.write_bytes(b"damaged")
    monkeypatch.setattr(predictor, "FLOOR_FILE", ROOT / "b311/release_floor.json")

    def private(repo, label, token, **kwargs):
        assert repo == "yashchavan11/boston-311-state"
        assert label in ("staging-data", "staging-state")
        assert token == "invented-reader" and kwargs == {"require_private": True}
        return fetch.folder_reader(signed)

    monkeypatch.setattr(service, "private_release_reader", private)
    monkeypatch.setattr(fetch.Refresher, "start", lambda self: None)
    app = service.create_app(settings=environment(tmp_path), now=lambda: NOW, warm_in_background=False)
    return app, path, correct


def assert_unavailable(client):
    assert client.get("/healthz").status_code == 200
    assert client.get("/").status_code == 200
    for path in ("/readyz", "/api/v1/freshness", "/api/v1/options", "/api/v1/model",
                 "/api/v1/predictions?service=Pothole"):
        response = client.get(path)
        assert response.status_code == 503
        assert PRIVATE not in response.text and "daily_source" not in response.text


def test_signed_fallback_and_repair_never_expose_a_superseded_forecast(releases, tmp_path, monkeypatch):
    app, path, content = signed_host(monkeypatch, tmp_path, releases, damage=True)
    with TestClient(app) as client:
        assert app.state.refresher.last_result["on_fallback"]
        assert_unavailable(client)
        path.write_bytes(content)
        assert app.state.refresher.check()
        assert client.get("/readyz").json()["answering_from_fallback"] is False
        result = client.get("/api/v1/predictions", params={"service": "Pothole"}).json()
        assert result["answer"]["kind"] == "new_request"
        assert client.get("/api/v1/predictions", params={"service": HELD}).json()["estimate"] is None
        assert client.get("/api/v1/lookups/samples").status_code == 404
        assert "daily_source" not in client.get("/api/v1/model").text
        assert PRIVATE not in client.get("/api/v1/model").text
        path.write_bytes(b"broken")
        assert not app.state.refresher.check()
        assert_unavailable(client)
        path.write_bytes(content)
        assert not app.state.refresher.check()  # same manifest, successful re-verification
        assert client.get("/readyz").status_code == 200
        app.state.service.confirmed_manifest = "f" * 64
        assert_unavailable(client)


def test_no_current_source_cannot_use_a_signed_fallback_to_qualify(releases, tmp_path, monkeypatch):
    app, _, _ = signed_host(monkeypatch, tmp_path, releases, legacy=True)
    with TestClient(app) as client:
        assert_unavailable(client)


@pytest.mark.parametrize("name", ["render.yaml", "deploy/render.staging.yaml"])
def test_managed_blueprints_require_explicit_approval_and_private_models(name):
    template = (ROOT / name).read_text(encoding="utf-8")
    assert template.count('autoDeployTrigger: "off"') == 2
    assert template.count("key: B311_APPROVED_PRODUCT_SHA\n        sync: false") == 2
    assert 'B311_REQUIRE_PRIVATE_RELEASE\n        value: "1"' in template
    assert "B311_BUNDLE_URL" not in template and "releases/download/" not in template
    assert "healthCheckPath: /readyz" in template


@pytest.mark.skipif(not shutil.which("sh"), reason="needs sh")
@pytest.mark.parametrize("sha,local,valid", [(SHA, "", True), ("b" * 40, "", False), (SHA, "1", False), ("", "", False)])
def test_static_host_enforces_the_same_source_approval(tmp_path, sha, local, valid):
    out = tmp_path / "site"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("B311_", "RENDER"))}
    env.update(RENDER_GIT_COMMIT=SHA, B311_LOCAL_TEST=local, B311_APPROVED_PRODUCT_SHA=sha,
               B311_API_HOST="estimate.example.org")
    done = subprocess.run([shutil.which("sh"), "deploy/build_static_site.sh", str(out)],
                          cwd=ROOT, capture_output=True, timeout=20, env=env)
    assert ((done.returncode == 0) is valid) and ((out / "index.html").is_file() is valid)
