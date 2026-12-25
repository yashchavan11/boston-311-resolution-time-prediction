"""One locally signed example exercises the ordinary resident interface end to end."""
import os
import pytest
from fastapi.testclient import TestClient

from b311.serving import predictor
from b311.ops.job_checks import Refused, assess
from benchmarks.service import invented_release as example


def test_real_release_path_has_safe_controls_and_no_preview_capabilities(tmp_path, monkeypatch):
    monkeypatch.setattr(predictor, "FLOOR_FILE", example.ROOT / "b311" / "release_floor.json")
    monkeypatch.setenv("B311_LOOKUP", "synthetic")
    monkeypatch.setenv("B311_OPEN_REQUESTS", "counted")
    monkeypatch.setenv("B311_ADMIN_TOKEN", "example-only")
    # A process-wide environment clear can break sibling Git operations on
    # Windows even after the Python mapping appears to have been restored.
    monkeypatch.setattr(os.environ, "clear", lambda: pytest.fail("Do not clear the environment"))
    app = example.build_example(tmp_path)
    with TestClient(app) as api:
        config = api.get("/static/config.js").text
        assert example.NOTICE in config and "fixture:true" in config
        ready = api.get("/readyz").json()
        model = api.get("/api/v1/model").json()
        expected = {"bundle_id": app.state.expected_publication, "model_version": "local-example",
                    "recipe": "blend_slot_curve_joint_gbm", "data_cutoff": str(example.STAMP)}
        expected["manifest_sha256"] = ready["manifest_sha256"]
        assert ready["data_origin"] == model["data_origin"] == "example"
        assert ready["manifest_sha256"] == model["manifest_sha256"] == app.state.service.predictor.bundle.manifest_sha256
        assert not model["evaluation"] and "historical_reference" not in model
        with pytest.raises(Refused):
            assess(expected, ready, model, example.FIXED_UTC)
        opts = api.get("/api/v1/options").json()
        assert opts["resident_interface"] == "filing-1" and opts["data_origin"] == "example"
        assert opts["synthetic"] is False and opts["features"]["lookup"] == "off" and opts["features"]["open_requests"] == "off"
        assert api.get("/api/v1/lookups/samples").status_code == 404
        assert api.get("/api/v1/open-requests").status_code == 404
        assert api.get("/admin/metrics", headers={"X-Admin-Token": "example-only"}).status_code == 403
        for name in ("Pothole", "Needle Pickup", "Illegal Graffiti", "Example with no display evidence"):
            response = api.get("/api/v1/predictions", params={"service": name})
            assert response.status_code == 200
            result = response.json()
            assert result["bundle_id"] == expected["bundle_id"] and result["synthetic"] is False
            assert result["data_origin"] == "example" and result["source"]["name"] == "Invented example records"
            assert "from the City's public records" not in response.text
            assert result["answer"]["headline"] and result["next"]["label"]
            assert result["what_happened_so_far"] is result["evidence"] is result["closure_kinds"] is None
            if name in ("Illegal Graffiti", "Example with no display evidence"):
                assert result["estimate"] is None
            else:
                assert result["estimate"] is not None
        assert not (tmp_path / "bundle" / "open_requests.json").exists()


def test_example_cannot_write_over_existing_files_or_bind_to_the_network(tmp_path):
    keep = tmp_path / "keep.txt"
    keep.write_text("unchanged", encoding="utf8")
    with pytest.raises(ValueError, match="empty"):
        example.build_example(tmp_path)
    assert keep.read_text(encoding="utf8") == "unchanged"
    with pytest.raises(SystemExit):
        example.main(["--host", "0.0.0.0"])
