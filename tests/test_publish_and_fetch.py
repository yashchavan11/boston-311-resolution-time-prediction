"""Tests for handing a bundle from the scheduled job to the running service."""

import io
import json
import sys
import tarfile
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from b311.bundle import load_bundle
from b311.ops.publish import POINTER, UntrustedBundle, pack, publish, signature, unpack, verify_pointer
from b311.release import build_bundle
from b311.serving.app import create_app
from b311.serving.fetch import fetch_once, folder_reader, http_reader
from tests.test_serving import CUTOFF, NOW, TOKEN, more_rows
from tests.test_target_and_features import cases_from, history_rows

KEY = b"shared-signing-key-for-tests"


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return cases_from(tmp_path_factory.mktemp("publish-world"), history_rows(days=140) + more_rows())


@pytest.fixture(scope="module")
def bundle_dir(world, tmp_path_factory):
    folder = tmp_path_factory.mktemp("built") / "bundle"
    build_bundle(world, folder, model_version="v1", recipe="service_curve_daily", as_of_time=CUTOFF)
    return folder


@pytest.fixture
def published(bundle_dir, tmp_path):
    out = tmp_path / "downloads"
    pointer = publish(bundle_dir, out, KEY, monitoring={"generated_at_utc": "2026-11-20T17:00:00Z", "alerts": {"open": []}})
    return out, pointer


class TestPublish:
    def test_archive_is_reproducible_and_signed(self, bundle_dir, published):
        out, pointer = published
        assert pack(bundle_dir) == pack(bundle_dir), "the same bundle always packs to the same bytes"
        assert sorted(p.name for p in out.iterdir()) == sorted([POINTER, pointer["archive"], "monitoring.json"])
        assert pointer["signature"] == signature(KEY, pointer["archive_sha256"], pointer["manifest_sha256"], pointer["bundle_id"])
        assert pointer["manifest_sha256"] == load_bundle(bundle_dir).manifest_sha256
        verify_pointer(pointer, KEY)

    def test_fetch_verifies_and_unpacks(self, published, tmp_path):
        out, pointer = published
        folder = fetch_once(folder_reader(out), KEY, tmp_path / "cache", current_bundle_id=None)
        assert load_bundle(folder).bundle_id == pointer["bundle_id"]
        assert fetch_once(folder_reader(out), KEY, tmp_path / "cache", current_bundle_id=pointer["bundle_id"]) is None, "nothing to do when it is already loaded"

    def test_wrong_key_is_refused(self, published, tmp_path):
        out, _ = published
        with pytest.raises(UntrustedBundle):
            fetch_once(folder_reader(out), b"someone else's key", tmp_path / "cache", None)
        with pytest.raises(ValueError):
            signature(b"", "a", "b", "c")

    def test_swapped_archive_is_refused(self, published, tmp_path):
        out, pointer = published
        (out / pointer["archive"]).write_bytes(pack_with({"manifest.json": b"{}"}))
        with pytest.raises(UntrustedBundle):
            fetch_once(folder_reader(out), KEY, tmp_path / "cache", None)
        assert not any((tmp_path / "cache").glob("*/manifest.json")), "nothing is left behind from a refused archive"

    def test_edited_pointer_is_refused(self, published, tmp_path):
        out, pointer = published
        for field, value in (("archive_sha256", "0" * 64), ("manifest_sha256", "0" * 64), ("bundle_id", "another"), ("archive", "../evil.tar.gz"), ("signature", "")):
            (out / POINTER).write_text(json.dumps({**pointer, field: value}))
            with pytest.raises(UntrustedBundle):
                fetch_once(folder_reader(out), KEY, tmp_path / f"cache-{field}", None)

    @pytest.mark.parametrize("member", ["../escape.json", "/etc/passwd", "notes.pkl", "sub/manifest.json"])
    def test_archive_with_anything_but_bundle_files_is_refused(self, tmp_path, member):
        data = pack_with({"manifest.json": b"{}", member: b"x"})
        import hashlib
        pointer = {"bundle_id": "x", "archive": "bundle-x.tar.gz", "archive_sha256": hashlib.sha256(data).hexdigest(), "manifest_sha256": "0" * 64}
        with pytest.raises(UntrustedBundle):
            unpack(data, pointer, tmp_path / "t")
        assert not (tmp_path / "escape.json").exists()

    def test_links_inside_an_archive_are_refused(self, tmp_path):
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            info = tarfile.TarInfo("manifest.json"); info.type = tarfile.SYMTYPE; info.linkname = "/etc/passwd"
            archive.addfile(info)
        data = buffer.getvalue()
        import hashlib
        with pytest.raises(UntrustedBundle):
            unpack(data, {"bundle_id": "x", "archive": "a.tar.gz", "archive_sha256": hashlib.sha256(data).hexdigest(), "manifest_sha256": "0" * 64}, tmp_path / "t")

    def test_only_https_downloads(self):
        with pytest.raises(ValueError):
            http_reader("http://example.test/bundles")


def pack_with(files):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, data in files.items():
            info = tarfile.TarInfo(name); info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


class TestServiceFollowsPublishedBundles:
    def app(self, out, tmp_path, monkeypatch):
        monkeypatch.setenv("B311_BUNDLE_CACHE", str(tmp_path / "service-cache"))
        return create_app(None, admin_token=TOKEN, now=lambda: NOW, bundle_source=folder_reader(out), bundle_key=KEY, start_refresher=False)

    def test_starts_from_the_published_bundle(self, published, tmp_path, monkeypatch):
        out, pointer = published
        client = TestClient(self.app(out, tmp_path, monkeypatch))
        assert client.get("/readyz").json()["bundle_id"] == pointer["bundle_id"]
        assert client.get("/api/v1/predictions", params={"service": "Pothole"}).status_code == 200

    def test_picks_up_a_new_bundle_and_ignores_a_forged_one(self, world, published, tmp_path, monkeypatch):
        out, first = published
        app = self.app(out, tmp_path, monkeypatch)
        client = TestClient(app)
        newer = tmp_path / "newer"
        build_bundle(world, newer, model_version="v1", recipe="service_curve_daily", as_of_time=CUTOFF + pd.Timedelta(days=1))
        second = publish(newer, out, KEY)
        assert app.state.refresher.check() is True
        assert client.get("/readyz").json()["bundle_id"] == second["bundle_id"] != first["bundle_id"]
        assert app.state.refresher.check() is False, "the same bundle is not loaded twice"
        # Someone who can write to the download folder, but has no key, points the service at another archive.
        (out / POINTER).write_text(json.dumps({**second, "bundle_id": "forged", "signature": "f" * 64}))
        assert app.state.refresher.check() is False
        assert client.get("/readyz").json()["bundle_id"] == second["bundle_id"], "the service keeps the bundle it trusts"
        metrics = client.get("/admin/metrics", headers={"X-Admin-Token": TOKEN}).json()
        assert "signature" in metrics["last_bundle_error"] and metrics["counters"]["bundle_refresh_failed"] == 1
        assert client.get("/api/v1/predictions", params={"service": "Pothole"}).status_code == 200

    def test_unreachable_download_location_leaves_the_service_not_ready_but_alive(self, tmp_path, monkeypatch):
        client = TestClient(self.app(tmp_path / "nothing-published-yet", tmp_path, monkeypatch))
        assert client.get("/healthz").status_code == 200 and client.get("/readyz").status_code == 503

    def test_operator_dashboard(self, published, tmp_path, monkeypatch):
        out, pointer = published
        client = TestClient(self.app(out, tmp_path, monkeypatch))
        assert client.get("/admin/dashboard").status_code == 403
        client.get("/api/v1/predictions", params={"service": "Pothole"})
        body = client.get("/admin/dashboard", headers={"X-Admin-Token": TOKEN}).json()
        assert body["bundle"]["bundle_id"] == pointer["bundle_id"] and body["service"]["ready"] is True
        assert body["monitoring"]["generated_at_utc"] == "2026-11-20T17:00:00Z" and "calibration_off" in body["alert_rules"]
        assert "answer_supported" not in body["service"]["counters"]
        assert client.app.state.metrics.snapshot()["counters"]["answer_supported"] == 1
        page = client.get("/ops")
        assert page.status_code == 200 and "Operator page" in page.text and "noindex" in page.text
