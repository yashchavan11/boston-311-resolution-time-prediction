"""Exercise permitted CKAN transfer boundaries with synthetic URLs and local responses."""
from __future__ import annotations

import hashlib

import pytest

from b311 import catalog
from b311.ops import source_evidence as source
from tests.test_snapshot import FakeResponse, FakeSession
from tests.test_source_evidence import fixture_source

ORIGINAL = "https://data.boston.gov/dataset/example/resource/id/download/sample.csv"
PREFIX = "/mock-storage/resources/"
STORAGE = "https://s3.amazonaws.com:443" + PREFIX + "id/sample.csv?fixture=true"


def staged(target, code=200):
    hop = FakeResponse(b"", status=302)
    hop.headers["Location"] = target
    return FakeSession({ORIGINAL: hop, target: FakeResponse(b"invented", status=code)})


@pytest.mark.parametrize("netloc", ["s3.amazonaws.com", "s3.amazonaws.com:443"])
def test_explicit_verified_redirect_requires_the_same_resource_and_filename(monkeypatch, netloc):
    target = STORAGE.replace("s3.amazonaws.com:443", netloc)
    fail = staged(target)
    with pytest.raises(ValueError):
        catalog.city_get(fail, ORIGINAL, resource_id="id")
    assert fail.calls == [ORIGINAL]
    monkeypatch.setattr(catalog, "STORAGE_PREFIX_SHA256", hashlib.sha256(PREFIX.encode()).hexdigest())
    transport = staged(target)
    assert catalog.city_get(transport, ORIGINAL, resource_id="id").body == b"invented"
    assert transport.calls == [ORIGINAL, target]
    with pytest.raises(ValueError):
        catalog.city_get(transport, target, resource_id="id")
    with pytest.raises(ValueError):
        catalog.city_get(transport, ORIGINAL)  # catalog cannot leave the City origin


@pytest.mark.parametrize("bad", [
    STORAGE.replace("https:", "http:"), STORAGE.replace("443", "444"),
    STORAGE.replace("s3.", "other."), STORAGE.replace("mock-storage", "other-storage"),
    STORAGE.replace("/resources/", "/another/"), STORAGE.replace("/id/", "/elsewhere/"),
    STORAGE.replace("/id/", "/id%2F/"), STORAGE.replace("sample.csv", "different.csv"),
    STORAGE.replace("sample.csv", "../sample.csv"), STORAGE.split("?")[0],
    STORAGE + "#attention", STORAGE.replace("s3.", "fake@s3."),
    STORAGE.replace("sample.csv", "sample%2ecsv"), STORAGE.replace("amazonaws.com", "amazonaws.com.example.net"),
])
def test_unreviewed_redirect_rejected_before_second_request(monkeypatch, bad):
    monkeypatch.setattr(catalog, "STORAGE_PREFIX_SHA256", hashlib.sha256(PREFIX.encode()).hexdigest())
    transport = staged(bad)
    with pytest.raises(ValueError):
        catalog.city_get(transport, ORIGINAL, resource_id="id")
    assert transport.calls == [ORIGINAL]


@pytest.mark.parametrize("code", [301, 302, 303, 307, 308, 206, 403, 500])
def test_storage_is_terminal_and_requires_complete_success(monkeypatch, code):
    monkeypatch.setattr(catalog, "STORAGE_PREFIX_SHA256", hashlib.sha256(PREFIX.encode()).hexdigest())
    transport = staged(STORAGE, code)
    with pytest.raises(ValueError):
        catalog.city_get(transport, ORIGINAL, resource_id="id")
    assert transport.calls == [ORIGINAL, STORAGE]


def test_original_inventory_netloc_and_new_signed_host_are_distinct_shapes():
    assert "s3.amazonaws.com:443" in source.LEGACY_NETLOCS
    assert "s3.amazonaws.com:443" not in source.TRANSFER_HOSTS
    inventory, provenance = fixture_source()
    entry = inventory["resources"][0]
    evidence = provenance[source.FIELD]
    evidence["download_host"] = "s3.amazonaws.com"
    source.validate(evidence, provenance["snapshot_id"], provenance["snapshot_content_hash"])
    with pytest.raises(source.UnverifiedSource):
        source.require_resource(evidence, entry)
    source.require_resource(evidence, dict(entry, download_host=evidence["download_host"]))
