"""The preview for review: the product's own pages replaying answers recorded on an invented city.

A preview is shown to people before anything is deployed, so two things
must hold. It shows what the service really says, because the answers are
written by the service's own code. And it can never hold anything about a
real request, because the builder refuses answers that were not recorded on
the invented city.
"""

import json
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "service"))
sys.path.insert(0, str(ROOT / "deploy"))

import build_preview
import invented_city


def check_manual_choices(data):
    """All days, plus each available hour exactly where the form offers a time."""
    clock = datetime.fromisoformat(data["recorded_at_boston_time"])
    assert data["today"] == clock.date().isoformat()
    assert data["earliest_day"] == (clock.date() - timedelta(days=60)).isoformat()
    recorded = data["open_requests"]
    expected, older_choices = set(), set()
    for service in data["options"]["services"]:
        name = service["name"]
        for ago in range(61):
            day = (clock.date() - timedelta(days=ago)).isoformat()
            key = f"{name}|{day}"
            expected.add(key)
            daily = recorded[key]
            assert daily["request"]["issue"] == name and daily["request"]["reported_on"] == day
            assert daily["synthetic"] is True and daily["data_origin"] == "example"
            needs_time = (daily["alternative"] or {}).get("action") == "time"
            if ago > 1:
                older_choices.add(needs_time)
                if not needs_time:
                    continue
            for hour in range(clock.hour + 1 if ago == 0 else 24):
                hour_key = f"{key}|{hour:02d}"
                expected.add(hour_key)
                body = recorded[hour_key]
                if "error" in body:
                    assert body["error"]["code"] == "invalid_clock_time"
                    continue
                assert body["synthetic"] is True and body["data_origin"] == "example"
                assert body["request"]["issue"] == name and body["request"]["reported_on"] == day
                assert body["alternative"] is None
    assert older_choices == {True, False}
    assert set(recorded) == expected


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
    def test_the_demo_explains_the_accuracy_hold_and_the_unchecked_horizon(self, recorded):
        data = json.loads(recorded.read_text(encoding="utf-8"))
        blocked = data["predictions"]["Illegal Graffiti|"]
        assert blocked["estimate"] is None and blocked["answer"]["reason"] == "held_back"
        held = [data["lookups"][s["id"]]["body"]["answer"] for s in data["samples"]["samples"] if s["issue"] == "Illegal Graffiti"]
        assert any(answer.get("reason") == "held_back" and answer["stated"] is None for answer in held)
        points = data["predictions"]["Needle Pickup|"]["estimate"]["closed_within"]
        assert [p["days"] for p in points if p.get("validation")] == [30]

    def test_every_question_the_preview_offers_has_an_answer_written_by_the_service(self, recorded):
        data = json.loads(recorded.read_text(encoding="utf-8"))
        names = [service["name"] for service in data["options"]["services"]]
        assert data["options"]["model_version"] == "invented-city" and data["options"]["features"] == {
            "open_requests": "counted", "lookup": "synthetic", "open_requests_validated": False}
        assert sorted(data["predictions"]) == sorted(f"{name}|" for name in names)
        assert data["today"] == "2026-12-10"
        check_manual_choices(data)
        for sample in data["samples"]["samples"]:
            assert sample["id"] in data["lookups"] and "reference" not in sample
        assert {entry["status"] for entry in data["lookups"].values()} == {200, 503}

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
                if not body["request"]["status_is_from_today"]:
                    seen.add("older status")
            seen.add("screen:" + body["answer"]["contract"]["screen"])
        for situation in ("found", "status:open", "status:closed", "status:reopened", "status:reassigned", "no_longer_listed", "not_listed_yet",
                          "not_found", "older status", "lookup_unavailable", "screen:just_filed", "screen:unknown_status", "screen:weekly_estimate", "screen:primary_only", "screen:reopened",
                          "screen:unusual_wait", "screen:closed", "screen:data_out_of_date", "screen:issue_type", "screen:not_found"):
            assert situation in seen, situation

    def test_the_recorded_answers_keep_the_owner_s_structure(self, recorded):
        data = json.loads(recorded.read_text(encoding="utf-8"))
        answers = [entry["body"]["answer"] for entry in data["lookups"].values() if entry["status"] == 200] + [body["answer"] for body in data["open_requests"].values() if "answer" in body]
        weekly = [answer for answer in answers if (answer.get("contract") or {}).get("screen") == "weekly_estimate"]
        assert len(weekly) > 50
        for answer in answers:
            if (answer.get("contract") or {}).get("screen") == "just_filed":
                continue                                   # reported within the last hour: the answer for a new request, which may be a duration
            assert answer["shown"] is None and "more day" not in str(answer["headline"]) + str(answer["sentences"]), "no number of days to go, anywhere"
        for answer in weekly:
            assert len(answer["sentences"]) == 1 and answer["sentences"][0].endswith("were closed within the next week.")

    def test_no_recorded_answer_repeats_a_request_number(self, recorded):
        from b311.serving.lookup import SAMPLES
        text = recorded.read_text(encoding="utf-8")
        assert all(str(s.number) not in text for s in SAMPLES)
        assert '"reference"' not in text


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

    def test_it_says_what_it_is_at_the_top_of_the_page(self, preview):
        config = (preview / "static" / "config.js").read_text(encoding="utf-8")
        assert "Preview on an invented city, recorded 2026-12-10. No request here is real, and no figure says anything about Boston." in config and 'apiBase: ""' in config

    def test_a_scenario_that_was_not_recorded_is_refused(self, preview):
        stand_in = (preview / "static" / "preview.js").read_text(encoding="utf-8")
        assert "invalid_sample" in stand_in and "sent.reference" not in stand_in
        assert "Object.prototype.hasOwnProperty.call(recorded.lookups, sent.sample)" in stand_in

    def test_answers_that_were_not_recorded_on_the_invented_city_are_refused(self, recorded, tmp_path):
        data = json.loads(recorded.read_text(encoding="utf-8"))
        data["options"]["model_version"] = "blend_slot_curve_joint_gbm-1"
        real = tmp_path / "real.json"
        real.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(SystemExit) as refused:
            build_preview.main([str(real), str(tmp_path / "out")])
        assert "never replay answers about real requests" in str(refused.value) and not (tmp_path / "out").exists()


def test_preview_build_preserves_an_existing_workspace(recorded, tmp_path):
    out = tmp_path / "workspace"
    out.mkdir()
    keep = out / "keep.txt"
    keep.write_text("preserve", encoding="utf-8")
    with pytest.raises(SystemExit, match="empty folder"):
        build_preview.main([str(recorded), str(out)])
    assert keep.read_text(encoding="utf-8") == "preserve"


def test_saved_demo_does_not_offer_an_area_without_recorded_answers(preview):
    data = json.loads((preview / "static" / "answers.json").read_text(encoding="utf-8"))
    assert not data["options"]["neighborhoods"]
    assert set(data["model"]) == {"model_version", "data_cutoff_boston_time", "data_origin"}
    assert data["model"]["data_origin"] == "example"


def test_portable_has_no_fetch_and_every_displayed_choice_has_a_local_answer(tmp_path):
    out = tmp_path / "offline"
    assert invented_city.main(["portable", str(out), "--now", "2026-12-24T17:00"]) == 0
    assert (out / "index.html").exists() and (out / "methodology.html").exists()
    assert not (out / "static" / "answers.json").exists()
    js = (out / "static" / "preview.js").read_text(encoding="utf-8")
    assert "fetch(" not in js and "__INVENTED_ANSWERS__" not in js
    data = json.loads(json.loads(js.split("Promise.resolve(JSON.parse(", 1)[1].split(")).then(function (data)", 1)[0]))
    assert data["options"]["synthetic"] is True and data["today"] == "2026-12-24"
    check_manual_choices(data)
    assert (out / "static" / "preview.js").stat().st_size < 16 * 1024 * 1024
    assert data["options"]["neighborhoods"]
    for service in data["options"]["services"]:
        for area in ["", *data["options"]["neighborhoods"]]:
            answer = data["predictions"][service["name"] + "|" + area]
            assert answer["synthetic"] and answer["request"]["service"] == service["name"]
            assert (answer["request"]["neighborhood"] or "") == area
    assert len(data["lookups"]) == len(data["samples"]["samples"]) == 24
    assert "reference" not in json.dumps(data["samples"])
    node = shutil.which("node")
    if node:
        subprocess.run([node, str(ROOT / "tests" / "js" / "saved_preview.cjs"), str(out)], check=True, timeout=30)
    with pytest.raises(SystemExit, match="empty folder"):
        invented_city.main(["portable", str(out)])


@pytest.mark.parametrize("change", ["unexpected", "nested", "flag", "partial", "text", "error", "source", "hour", "missing-hour"])
def test_bad_or_mixed_recordings_do_not_create_a_preview(recorded, tmp_path, change):
    data = json.loads(recorded.read_text(encoding="utf-8"))
    if change == "unexpected":
        data["private"] = {}
    elif change == "nested":
        data["lookups"]["offline"]["body"]["error"]["reference"] = "never copy"
    elif change == "flag":
        data["options"]["features"]["open_requests_validated"] = True
    elif change == "text":
        data["predictions"]["Pothole|"]["answer"]["headline"] = "Unverified text"
    elif change == "error":
        data["lookups"]["offline"]["body"]["error"]["message"] = "Unverified text"
    elif change == "source":
        data["model"]["data_origin"] = "city"
    elif change in {"hour", "missing-hour"}:
        rows = data["open_requests"]
        yesterday = (datetime.fromisoformat(data["today"]).date() - timedelta(days=1)).isoformat()
        key = next(k for k, row in rows.items() if k.count("|") == 1 and k.split("|")[1] < yesterday
                   and (row["alternative"] or {}).get("action") == "time") + "|00"
        if change == "hour":
            rows[key]["data_origin"] = "city"
        else:
            del rows[key]
    else:
        data["predictions"].pop(next(iter(data["predictions"])))
    with pytest.raises(SystemExit):
        build_preview.build(data, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("field", ["samples", "lookups", "open_requests"])
def test_an_incomplete_recording_is_refused_before_replay(recorded, tmp_path, field):
    data = json.loads(recorded.read_text(encoding="utf-8"))
    if field == "samples":
        data["samples"]["samples"] = [None]
    else:
        data[field][next(iter(data[field]))] = None
    with pytest.raises(SystemExit, match="malformed"):
        build_preview.build(data, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_recording_preserves_prior_file_and_refuses_naive_clock_mistakes(tmp_path):
    held = tmp_path / "stay.json"
    held.write_text("retain", encoding="utf8")
    with pytest.raises(SystemExit, match="new path"):
        invented_city.main(["record", str(held)])
    assert held.read_text(encoding="utf8") == "retain"
    with pytest.raises(SystemExit, match="Boston local time"):
        invented_city.main(["portable", str(tmp_path / "wrong"), "--now", "2026-12-10T10:00Z"])


def _reply(status, body):
    return SimpleNamespace(get=lambda *_args, **_kwargs: SimpleNamespace(status_code=status, json=lambda: body))


@pytest.mark.parametrize(("day", "hour"), [("2026-03-08", 2), ("2026-11-01", 1)])
def test_a_skipped_or_repeated_boston_hour_can_only_record_the_clock_refusal(day, hour):
    from b311.serving.app import ERRORS

    status, message = ERRORS["invalid_clock_time"]
    body = {"error": {"code": "invalid_clock_time", "message": message, "field": "reported_at"}}
    assert invented_city._manual_answer(_reply(status, body), "Pothole", day, hour) == body
    for unexpected in (_reply(200, body), _reply(status, {"error": {**body["error"], "message": "Other"}})):
        with pytest.raises(SystemExit, match="clock-change"):
            invented_city._manual_answer(unexpected, "Pothole", day, hour)
    with pytest.raises(SystemExit, match="manual answer"):
        invented_city._manual_answer(_reply(status, body), "Pothole", day, hour + 1)


@pytest.mark.parametrize("change", [
    {"synthetic": False}, {"data_origin": "city"}, {"model_version": "unverified"},
    {"result": "found"}, {"request": {"issue": "other"}}, {"alternative": {"action": "time"}},
])
def test_an_hour_never_uses_an_unverified_or_unresolved_answer(change):
    day = "2026-12-24"
    body = {"synthetic": True, "data_origin": "example", "model_version": "invented-city", "result": "described",
            "request": {"issue": "Pothole", "reported_on": day}, "answer": {}, "alternative": None, **change}
    with pytest.raises(SystemExit):
        invented_city._manual_answer(_reply(200, body), "Pothole", day, 12)


def test_invented_service_is_loopback_only(monkeypatch):
    monkeypatch.setattr("uvicorn.run", lambda *_args, **_kwargs: pytest.fail("The guard must refuse before startup"))
    with pytest.raises(SystemExit, match="loopback"):
        invented_city.main(["serve", "--host", "0.0.0.0"])
