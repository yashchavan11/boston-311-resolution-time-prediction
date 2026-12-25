"""Verify the two model paths and the failure behavior of a local signed startup."""
import json
import secrets
import shutil

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from b311.bundle import BundleError
from b311.ops.publish import FALLBACK, POINTER, UntrustedBundle
from b311.serving import app as service, predictor
from b311.serving.fetch import load_signed
from benchmarks.service import invented_release as example


@pytest.fixture(scope="module")
def signed(tmp_path_factory):
    """Generate the archive pair once. Mutating tests operate on private copies."""
    folder = tmp_path_factory.mktemp("generated-releases")
    target, verifier, _ = example._prepare(folder)
    return target, verifier


def local_copy(signed, tmp_path):
    source, verifier = signed
    target = tmp_path / "copy"
    shutil.copytree(source, target)
    return target, verifier


def _pointer(folder, name=POINTER):
    return json.loads((folder / name).read_bytes())


def test_only_reviewed_assets_are_served(signed, tmp_path, monkeypatch):
    source, verifier = signed
    folder = tmp_path / "assets"
    shutil.copytree(service.STATIC, folder)
    for name in ("scratch.js", "details.json", "extra.txt", "beta.html"):
        (folder / name).write_text("invented unreviewed document", encoding="utf8")
    monkeypatch.setattr(service, "STATIC", folder)
    app = service.create_app(release_dir=source, bundle_key=verifier, now=lambda: example.OBSERVED, rehearsal=True)
    with TestClient(app) as api:
        for asset in service.ASSETS:
            assert api.get("/static/" + asset).content == (folder / asset).read_bytes()
        assert api.get("/").status_code == api.get("/methodology").status_code == 200
        for name in ("scratch.js", "details.json", "extra.txt", "beta.html", "index.html", "methodology.html"):
            answer = api.get("/static/" + name)
            assert answer.status_code == 404 and "unreviewed" not in answer.text
            assert api.head("/static/" + name).status_code == 404
        (tmp_path / "another").hardlink_to(folder / "core.js")
        assert api.get("/static/core.js").status_code == 404


def test_the_signed_example_is_the_filing_service_only(tmp_path, monkeypatch):
    # Several earlier applications used these switches. The local app never
    # reads them, even if the host has all of them set at once.
    monkeypatch.setenv("B311_LOOKUP", "synthetic")
    monkeypatch.setenv("B311_OPEN_REQUESTS", "counted")
    monkeypatch.setenv("B311_BUNDLE_DIR", str(tmp_path / "absent"))
    app = example.build_example(tmp_path)
    with TestClient(app) as api:
        config = api.get("/static/config.js")
        assert config.status_code == 200 and example.NOTICE in config.text
        assert config.headers["x-content-type-options"] == "nosniff"
        assert api.head("/readyz").status_code == api.head("/healthz").status_code == 200
        ready = api.get("/readyz").json()
        details = api.get("/api/v1/model").json()
        assert ready["bundle_id"] == app.state.expected_publication == details["bundle_id"]
        assert ready["manifest_sha256"] == details["manifest_sha256"]
        assert not ready["answering_from_fallback"] and not ready["refresh_failed"]
        assert not ready["forecasts_withheld"] and not ready["data_is_stale"]
        assert ready["data_origin"] == details["data_origin"] == "example"
        assert details["recipe"] == "blend_slot_curve_joint_gbm"
        assert not details["evaluation"] and "historical_reference" not in details
        opts = api.get("/api/v1/options").json()
        assert opts["resident_interface"] == "filing-1" and opts["data_origin"] == "example"
        assert opts["synthetic"] is False
        assert opts["features"] == {"open_requests": "off", "lookup": "off", "open_requests_validated": None}
        assert api.get("/api/v1/freshness").status_code == 200
        routes = set(api.get("/api/v1/openapi.json").json()["paths"])
        for path in ("/api/v1/lookups/samples", "/api/v1/open-requests", "/api/v1/lookups",
                     "/admin/metrics", "/admin/rollback", "/ops", "/static/ops.js"):
            assert path not in routes and api.get(path).status_code == 404
        assert api.post("/api/v1/lookups", json={"sample": "pothole"}).status_code == 404
        assert api.post("/admin/reload").status_code == 404
        for name in ("Pothole", "Needle Pickup", "Illegal Graffiti", "Example with no display evidence"):
            response = api.get("/api/v1/predictions", params={"service": name})
            assert response.status_code == 200
            result = response.json()
            assert result["bundle_id"] == ready["bundle_id"] and result["synthetic"] is False
            assert result["data_origin"] == "example" and result["source"]["name"] == "Invented example records"
            assert result["answer"]["headline"] and result["next"]["label"]
            assert result["what_happened_so_far"] is result["evidence"] is result["closure_kinds"] is None
            assert (result["estimate"] is None) == (name in ("Illegal Graffiti", "Example with no display evidence"))
            assert response.headers["cache-control"] == "no-store"
            assert response.headers["referrer-policy"] == "no-referrer"
            assert "frame-ancestors 'none'" in response.headers["content-security-policy"]
        assert api.get("/api/v1/predictions", params={"service": "Pothole", "at": "earlier"}).status_code == 403


def test_signed_fixture_does_not_export_verifier_or_intermediate_rows(signed):
    folder, verifier = signed
    assets = {_pointer(folder, name)["archive"] for name in (POINTER, FALLBACK)}
    assert len(assets) == 2
    assert {p.name for p in folder.iterdir()} == {POINTER, FALLBACK} | assets
    for file in folder.parent.rglob("*"):
        if file.is_file():
            assert file.suffix not in (".csv", ".parquet", ".bin")
            assert file.name != "open_requests.json"
            if verifier in file.read_bytes():
                pytest.fail("Signing material must remain in process memory")


def test_no_unsigned_folder_or_demo_switch_can_bypass_verification(signed):
    folder, key = signed
    with pytest.raises(ValueError, match="signed"):
        service.create_app(folder.parent / "local-example")
    with pytest.raises(ValueError, match="signed"):
        service.create_app(release_dir=folder)
    with pytest.raises(UntrustedBundle):
        load_signed(folder, secrets.token_bytes(32), rehearsal=True)
    with pytest.raises(ValueError, match="Sample routes"):
        service.create_app(release_dir=folder, bundle_key=key, lookup="synthetic")
    with pytest.raises(RuntimeError, match="invented"):
        service.create_app(folder.parent / "local-example", isolated_preview=True, lookup="synthetic")


def test_a_damaged_primary_can_recover_only_in_the_generated_rehearsal(signed, tmp_path):
    folder, key = local_copy(signed, tmp_path)
    active = _pointer(folder)
    previous = _pointer(folder, FALLBACK)
    assert pd.Timestamp(previous["data_cutoff"]) < pd.Timestamp(active["data_cutoff"])
    damaged = folder / active["archive"]
    damaged.write_bytes(b"not a model")
    with pytest.raises(UntrustedBundle):
        service.create_app(release_dir=folder, bundle_key=key)
    app = service.create_app(release_dir=folder, bundle_key=key, rehearsal=True, now=lambda: example.OBSERVED)
    with TestClient(app) as api:
        status = api.get("/readyz").json()
        assert status["answering_from_fallback"] and status["refresh_failed"]
        assert status["bundle_id"] == previous["bundle_id"]
        reply = api.get("/api/v1/predictions", params={"service": "Illegal Graffiti"}).json()
        assert reply["estimate"] is None and reply["bundle_id"] == previous["bundle_id"]
        assert api.get("/api/v1/lookups/samples").status_code == 404
    assert damaged.read_bytes() == b"not a model"
    (folder / previous["archive"]).write_bytes(b"not a model")
    with pytest.raises(UntrustedBundle):
        service.create_app(release_dir=folder, bundle_key=key, rehearsal=True)


@pytest.mark.parametrize("damage", ["size", "name", "archive", "version", "cutoff", "signature", "unexpected", "duplicate"])
def test_every_pointer_field_must_match_the_checked_archive(signed, tmp_path, damage):
    folder, key = local_copy(signed, tmp_path)
    body = _pointer(folder)
    if damage == "size":
        body["archive_bytes"] = True
    elif damage == "name":
        body["archive"] = "../" + body["archive"]
    elif damage == "archive":
        body["archive"] = _pointer(folder, FALLBACK)["archive"]
    elif damage == "version":
        body["model_version"] = "wrong"
    elif damage == "cutoff":
        body["data_cutoff"] = "wrong"
    elif damage == "signature":
        body["signature"] = "damaged"
    elif damage == "unexpected":
        body["extra"] = "unknown"
    raw = json.dumps(body)
    if damage == "duplicate":
        raw = '{"model_version":"other",' + raw[1:]
    (folder / POINTER).write_text(raw, encoding="utf-8")
    with pytest.raises(UntrustedBundle):
        load_signed(folder, key)


def test_a_fallback_cannot_be_substituted_for_the_generated_current_release(signed, tmp_path):
    folder, key = local_copy(signed, tmp_path)
    (folder / POINTER).write_bytes((folder / FALLBACK).read_bytes())
    (folder / FALLBACK).write_bytes(b"invalid")
    with pytest.raises(UntrustedBundle):
        load_signed(folder, key, rehearsal=True)


@pytest.mark.parametrize("damage", ["missing", "none", "opening", "labels", "policy"])
def test_release_floor_is_mandatory_even_when_a_fallback_exists(signed, monkeypatch, tmp_path, damage):
    folder, key = signed
    policy = predictor.load_floor()
    path = tmp_path / "local-policy.json"
    if damage == "none":
        path = None
    elif damage != "missing":
        field, value = {"opening": ("limited_services", []), "labels": ("labelled_horizons", []),
                        "policy": ("released_recipe", "curve_daily_time_slot")}[damage]
        path.write_text(json.dumps({**policy, field: value}), encoding="utf-8")
    monkeypatch.setattr(predictor, "FLOOR_FILE", path)
    with pytest.raises(BundleError):
        predictor.load_floor()
    with pytest.raises(UntrustedBundle):
        load_signed(folder, key, rehearsal=True)


def test_freshness_separates_a_running_service_from_a_useful_estimate(signed):
    folder, key = signed
    app = service.create_app(release_dir=folder, bundle_key=key, now=lambda: example.OBSERVED + pd.Timedelta(days=7))
    with TestClient(app) as api:
        assert api.get("/healthz").status_code == 200
        assert api.get("/readyz").json()["forecasts_withheld"]
        assert api.get("/api/v1/freshness").status_code == 503
        response = api.get("/api/v1/predictions", params={"service": "Pothole"}).json()
        assert not response["estimate"] and response["source"]["is_stale"]


def test_no_server_start_or_file_replacement_when_arguments_are_invalid(tmp_path, monkeypatch):
    monkeypatch.setattr("uvicorn.run", lambda *_args, **_kwargs: pytest.fail("must stop before serving"))
    keep = tmp_path / "keep.txt"
    keep.write_text("untouched", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        example.build_example(tmp_path)
    assert keep.read_text(encoding="utf-8") == "untouched"
    with pytest.raises(SystemExit):
        example.main(["--host", "0.0.0.0"])
    with pytest.raises(SystemExit):
        service.main(["--release-dir", str(tmp_path), "--key-file", str(keep)])
