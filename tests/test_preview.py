"""The preview for review: the product's own pages replaying answers recorded on an invented city.

A preview is shown to people before anything is deployed, so two things
must hold. It shows what the service really says, because the answers are
written by the service's own code. And it can never hold anything about a
real request, because the builder refuses answers that were not recorded on
the invented city.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "service"))
sys.path.insert(0, str(ROOT / "deploy"))

import build_preview
import invented_city


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    out = tmp_path_factory.mktemp("recorded") / "answers.json"
    assert invented_city.main(["record", str(out), "--now", "2026-12-10T10:00"]) == 0
    return out


@pytest.fixture(scope="module")
def preview(recorded, tmp_path_factory):
    out = tmp_path_factory.mktemp("built") / "preview"
    assert build_preview.main([str(recorded), str(out)]) == 0
    return out


class TestWhatWasRecorded:
    def test_every_question_the_preview_offers_has_an_answer_written_by_the_service(self, recorded):
        data = json.loads(recorded.read_text(encoding="utf-8"))
        names = [service["name"] for service in data["options"]["services"]]
        assert data["options"]["model_version"] == "invented-city" and data["options"]["features"] == {
            "open_requests": "standin", "lookup": "synthetic", "reference_example": "BCS-00123456", "open_requests_validated": False, "open_main_line": "comparison"}
        assert sorted(data["predictions"]) == sorted(f"{name}|" for name in names)
        assert len(data["open_requests"]) == len(names) * 61 and data["today"] == "2026-12-10" and data["earliest_day"] == "2026-10-11"
        for sample in data["samples"]["samples"]:
            assert sample["reference"] in data["lookups"]
        assert {entry["status"] for entry in data["lookups"].values()} == {200, 422, 503}

    def test_the_recorded_lookups_show_every_situation_the_brief_lists(self, recorded):
        lookups = json.loads(recorded.read_text(encoding="utf-8"))["lookups"]
        seen = set()
        for entry in lookups.values():
            body = entry["body"]
            if entry["status"] != 200:
                seen.add(body["error"]["code"]); continue
            seen.add(body["result"])
            if body["request"]:
                seen.add("status:" + body["request"]["status"])
            if body["source"] and body["source"]["is_stale"]:
                seen.add("stale source")
            seen.add("kind:" + body["answer"]["kind"])
        for situation in ("found", "status:open", "status:closed", "status:reopened", "status:reassigned", "status:no_longer_listed", "kind:no_estimate",
                          "legacy_reference", "not_listed_yet", "not_found", "invalid_reference", "stale source", "lookup_unavailable", "samples_only"):
            assert situation in seen, situation

    def test_both_versions_of_an_open_request_s_answer_are_recorded_so_that_the_owner_can_compare_them(self, recorded):
        data = json.loads(recorded.read_text(encoding="utf-8"))
        middle = "Half of the requests like this were closed within "
        recommended = [entry["body"]["answer"] for entry in data["lookups"].values() if entry["status"] == 200]
        assert not any(answer["headline"].startswith(middle) or answer["headline"].startswith("About ") and "more" in answer["headline"] for answer in recommended)
        assert any((answer.get("contract") or {}).get("line") == "1+2" for answer in recommended), "the recommended answer is the two lines"
        other = data["with_a_number_of_days"]
        assert other["lookups"] and other["open_requests"], "the version with a number of days differs for some requests"
        for kind in ("lookups", "open_requests"):
            for key, entry in other[kind].items():
                answer = (entry["body"] if kind == "lookups" else entry)["answer"]
                assert answer["headline"].startswith(middle) and answer["sentences"][0] == "Many took much longer." and answer["contract"]["line"].startswith("days"), key
                assert key in data[kind], "only answers that differ are kept, each beside its recommended version"

    def test_no_recorded_answer_repeats_a_request_number(self, recorded):
        lookups = json.loads(recorded.read_text(encoding="utf-8"))["lookups"]
        for reference, entry in lookups.items():
            digits = "".join(ch for ch in reference if ch.isdigit())
            if len(digits) >= 6:
                assert digits not in json.dumps(entry["body"]), reference


class TestTheBuiltPreview:
    def test_it_is_the_product_s_own_pages_with_a_stand_in_for_the_network(self, preview):
        files = sorted(path.relative_to(preview).as_posix() for path in preview.rglob("*") if path.is_file())
        assert files == ["index.html", "methodology.html", "static/answers.json", "static/app.js", "static/config.js", "static/core.js",
                         "static/methodology.js", "static/preview.js", "static/styles.css"]
        for name in ("app.js", "core.js", "methodology.js", "styles.css"):
            assert (preview / "static" / name).read_bytes() == (ROOT / "b311" / "serving" / "static" / name).read_bytes(), f"{name} is the product's file, unchanged"

    def test_no_address_starts_at_a_root_the_preview_does_not_have(self, preview):
        for name in ("index.html", "methodology.html"):
            text = (preview / name).read_text(encoding="utf-8")
            assert 'href="/' not in text and 'src="/' not in text
            assert 'src="static/core.js"' in text and 'src="static/preview.js"' in text
            assert text.index("static/config.js") < text.index("static/core.js") < text.index("static/preview.js") < text.index(f"static/{'app' if name == 'index.html' else 'methodology'}.js")
            assert '<meta name="claude:search"' in text

    def test_it_says_what_it_is_at_the_top_of_the_page(self, preview):
        config = (preview / "static" / "config.js").read_text(encoding="utf-8")
        assert "Preview on invented requests, recorded 2026-12-10. Nothing here is a real request or a real estimate." in config and 'apiBase: ""' in config

    def test_the_switch_between_the_two_versions_belongs_to_the_preview_and_not_to_the_product(self, preview):
        stand_in = (preview / "static" / "preview.js").read_text(encoding="utf-8")
        assert "with_a_number_of_days" in stand_in and "Show the version with a number of days" in stand_in and "Show the recommended wording" in stand_in
        for name in ("app.js", "core.js", "index.html"):
            product = (ROOT / "b311" / "serving" / "static" / name).read_text(encoding="utf-8")
            assert "number of days" not in product and "preview-wording" not in product, name

    def test_answers_that_were_not_recorded_on_the_invented_city_are_refused(self, recorded, tmp_path):
        data = json.loads(recorded.read_text(encoding="utf-8"))
        data["options"]["model_version"] = "blend_slot_curve_joint_gbm-1"
        real = tmp_path / "real.json"
        real.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(SystemExit) as refused:
            build_preview.main([str(real), str(tmp_path / "out")])
        assert "never replay answers about real requests" in str(refused.value) and not (tmp_path / "out").exists()
