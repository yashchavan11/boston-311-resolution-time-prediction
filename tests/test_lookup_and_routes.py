"""Looking a request up by its number, on invented requests, and the routes the redesigned pages use.

What is pinned here:

* a typed request number is read by one rule, shared with the page's script (tests/data/reference_numbers.json);
* every situation the lookup must handle gives the right kind of answer;
* privacy: the number is never repeated in an answer, an error, a log line or a counter, it travels only in the body
  of a POST, and an answer holds no address, no location and no team;
* both new parts of the product are off unless a deployment asks for them, and no setting looks up a real request;
* limits, bad input and a page hosted on another address are handled as the page expects.

Everything runs on the invented city (tests/resident_world.py).
"""

import json
import logging
import re
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from b311.serving import lookup as lk
from b311.serving.app import create_app
from tests.resident_world import resident_bundle, resident_cases

T = pd.Timestamp
NOW = T("2026-12-10 13:00")
CASES = json.loads((Path(__file__).resolve().parent / "data" / "reference_numbers.json").read_text(encoding="utf-8"))
SERVICES = [{"name": "Pothole", "status": "supported"}, {"name": "Illegal Parking", "status": "supported"}, {"name": "Sidewalk Repair", "status": "supported"},
            {"name": "Needle Pickup", "status": "supported"}, {"name": "Illegal Graffiti", "status": "limited"}, {"name": "Bridge Maintenance", "status": "unsupported"}]


@pytest.fixture(scope="module")
def bundle_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("invented-city")
    resident_bundle(folder / "bundle", resident_cases(folder / "raw", NOW), NOW)
    return folder / "bundle"


def app_for(bundle_dir, **settings):
    given = dict(admin_token="admin", now=lambda: NOW, open_requests="standin", lookup="synthetic", rate_limit_per_minute=10_000, lookup_rate_limit_per_minute=10_000)
    given.update(settings)
    return TestClient(create_app(bundle_dir, **given))


@pytest.fixture
def client(bundle_dir):
    return app_for(bundle_dir)


def look(client, reference, **more):
    return client.post("/api/v1/lookups", json={"reference": reference, **more})


# ---------------------------------------------------------------------------
# Reading a request number
# ---------------------------------------------------------------------------

class TestReadingARequestNumber:
    @pytest.mark.parametrize("case", CASES["accepted"], ids=lambda c: repr(c["typed"]))
    def test_accepted_forms(self, case):
        read = lk.parse_reference(case["typed"])
        assert (read.kind, read.canonical) == (case["kind"], case["canonical"])

    @pytest.mark.parametrize("case", CASES["refused"], ids=lambda c: repr(c["typed"]))
    def test_refused_forms_and_why(self, case):
        with pytest.raises(lk.InvalidReference) as refused:
            lk.parse_reference(case["typed"])
        assert refused.value.reason == case["reason"]
        assert case["typed"].strip() == "" or case["typed"] not in str(refused.value), "the reason never repeats what was typed"

    @pytest.mark.parametrize("not_text", [None, 90000103, 9.5, ["BCS-90000103"], {"reference": "BCS-90000103"}, b"BCS-90000103"])
    def test_only_text_is_read(self, not_text):
        with pytest.raises(lk.InvalidReference):
            lk.parse_reference(not_text)

    def test_digits_of_other_scripts_are_not_digits_here(self):
        # The page's script and the service must agree, and their languages do not agree on what a digit is.
        with pytest.raises(lk.InvalidReference):
            lk.parse_reference("BCS-\u0669\u0660\u0660\u0660\u0660\u0661\u0660\u0663")


# ---------------------------------------------------------------------------
# The index of invented requests
# ---------------------------------------------------------------------------

class TestTheInventedRequests:
    def index(self):
        return lk.SyntheticIndex(SERVICES, lambda: NOW, lambda: NOW - pd.Timedelta(hours=4, minutes=30))

    def test_no_invented_number_could_be_a_real_one(self):
        assert lk.SYNTHETIC_FIRST >= 90_000_000 and all(sample.number >= lk.SYNTHETIC_FIRST for sample in lk.SAMPLES)
        assert len({sample.number for sample in lk.SAMPLES}) == len(lk.SAMPLES)
        index = self.index()
        for number in (1, 430_000, 999_999, 12_345_678, lk.SYNTHETIC_FIRST - 1):
            assert index.find(lk.Reference(lk.NEW_SYSTEM, number, f"BCS-{number:08d}")) is None, "a number that could be real is never answered for"

    def test_each_sample_is_as_old_as_its_label_says_at_any_time_of_asking(self):
        for hour in (0, 4, 11, 23):
            now = T("2026-12-10") + pd.Timedelta(hours=hour, minutes=17)
            index = lk.SyntheticIndex(SERVICES, lambda: now, lambda: now - pd.Timedelta(hours=5))
            nine_days = index.find(lk.parse_reference("BCS-90000103"))
            assert (now.normalize() - nine_days.opened_at.normalize()).days == 9 and nine_days.closed_at is None
            closed = index.find(lk.parse_reference("BCS-90000107"))
            assert closed.closed_at is not None and closed.closed_at > closed.opened_at and closed.closure_class == "resolved"

    def test_samples_take_an_issue_type_the_bundle_has_and_are_left_out_when_it_has_none(self):
        index = self.index()
        listed = {sample["reference"]: sample["shows"] for sample in index.samples()}
        assert "BCS-90000113" in listed and index.find(lk.parse_reference("BCS-90000113")).service == "Bridge Maintenance"
        assert index.find(lk.parse_reference("BCS-90000114")).service == "Illegal Graffiti"
        bare = lk.SyntheticIndex([{"name": "Pothole", "status": "supported"}], lambda: NOW, lambda: NOW)
        assert "BCS-90000113" not in {sample["reference"] for sample in bare.samples()} and bare.find(lk.parse_reference("BCS-90000113")) is None

    def test_the_sample_that_shows_an_unreadable_index_raises_as_a_real_one_would(self):
        with pytest.raises(lk.LookupUnavailable):
            self.index().find(lk.parse_reference("BCS-90000121"))


# ---------------------------------------------------------------------------
# Every situation, through the service
# ---------------------------------------------------------------------------

SITUATIONS = [
    # reference, result, request status, kind of answer, contract rule
    ("BCS-90000101", "found", "open", "open_request", 8),               # a newly filed request
    ("BCS-90000103", "found", "open", "open_request", 8),               # an existing open request
    ("BCS-90000107", "found", "closed", "closed_request", 1),           # a closed request
    ("BCS-90000108", "found", "closed", "closed_request", 1),           # closed with no work recorded
    ("BCS-90000109", "found", "closed", "closed_request", 1),           # closed by a hand-off
    ("BCS-90000110", "found", "reopened", "no_estimate", None),         # a reopened request
    ("BCS-90000111", "found", "reassigned", "open_request", 8),         # a request being reassigned
    ("BCS-90000112", "found", "no_longer_listed", "lookup_miss", None), # gone from the latest file
    ("BCS-90000113", "found", "open", "no_estimate", 3),                # an unsupported issue type
    ("BCS-90000114", "found", "open", "no_estimate", 3),                # an issue type with counts only
    ("BCS-90000104", "found", "open", "open_request", 5),               # open beyond 30 days
    ("BCS-90000115", "found", "open", "open_request", 7),               # an unusually long wait
    ("BCS-90000116", "found", "open", "open_request", 6),               # too few earlier requests waited this long
    ("999900001234", "legacy_reference", None, "lookup_miss", None),    # an old legacy reference
    ("BCS-90001234", "not_listed_yet", None, "lookup_miss", 4),         # too recent to be in the file
    ("BCS-90000500", "not_found", None, "lookup_miss", None),           # not in the file
    ("BCS-00123456", "samples_only", None, "lookup_miss", None),        # a number that could be real
]


class TestEverySituation:
    @pytest.mark.parametrize("reference,result,status,kind,rule", SITUATIONS, ids=[s[0] for s in SITUATIONS])
    def test_the_answer_is_of_the_right_kind(self, client, reference, result, status, kind, rule):
        reply = look(client, reference)
        body = reply.json()
        assert reply.status_code == 200 and body["kind"] == "lookup" and body["synthetic"] is True and body["result"] == result
        assert (body["request"] or {}).get("status") == status and body["answer"]["kind"] == kind
        assert (body["answer"].get("contract") or {}).get("rule") == rule
        assert body["answer"]["headline"] and body["next"] and all(step.get("url", "https://").startswith("https://") for step in body["next"])
        assert "not affiliated" in body["disclaimer"] and body["answered_at_boston_time"] == "2026-12-10T13:00:00"

    def test_an_invalid_number_is_a_documented_error_with_a_reason_from_a_fixed_list(self, client):
        for typed, reason in (("BCS-12", "wrong_length"), ("hello there", "not_a_reference"), ("", "empty"), ("x" * 41, "too_long")):
            reply = look(client, typed)
            assert reply.status_code == 422 and reply.json()["error"] == {
                "code": "invalid_reference", "message": "That does not look like a Boston 311 request number. New numbers look like BCS-00123456.",
                "field": "reference", "reason": reason}

    def test_stale_records_are_said_to_be_stale_and_the_answer_still_given(self, client):
        body = look(client, "BCS-90000120").json()
        assert body["source"]["is_stale"] is True and body["source"]["is_expired"] is False and body["source"]["age_hours"] == 80.0
        assert body["answer"]["caveats"][0] == "The City's records are older than usual, so this request may have changed since."
        assert "as of Dec 7, 5:00 AM" in body["request"]["facts"][1][1]

    def test_an_index_that_cannot_be_read_is_a_503_that_says_nothing_about_the_request(self, client):
        reply = look(client, "BCS-90000121")
        assert reply.status_code == 503 and reply.headers["retry-after"] == "60"
        assert reply.json()["error"] == {"code": "lookup_unavailable", "message": "The lookup is not available right now. Nothing is known about the request either way."}

    def test_a_miss_never_says_the_request_does_not_exist_and_always_offers_the_city_and_the_fallback(self, client):
        for reference in ("BCS-90000500", "BCS-90001234", "999900001234"):
            body = look(client, reference).json()
            words = " ".join(body["answer"]["sentences"]).lower()
            assert "does not exist" not in words.replace("does not mean the request does not exist", "") and "invalid" not in words
            assert {"label": "Tell us what you reported instead", "action": "describe"} in body["next"]
            assert any(step.get("url") == "https://311.boston.gov/" for step in body["next"])
        assert {"label": "See how long new requests take", "action": "planning"} in look(client, "BCS-90001234").json()["next"]

    def test_a_closed_request_says_that_closed_is_not_fixed_and_how_to_report_again(self, client):
        body = look(client, "BCS-90000108").json()
        assert body["answer"]["headline"].startswith("Closed on ") and "no work recorded" in body["answer"]["sentences"][0]
        assert body["answer"]["sentences"][1] == "Closed in the City's records does not always mean the problem is fixed."
        assert body["next_note"] == "If the problem is still there, you can report it again or call 311 or 617-635-4500."


# ---------------------------------------------------------------------------
# Privacy
# ---------------------------------------------------------------------------

ALLOWED_REQUEST_FIELDS = {"issue", "reported_on", "reported_text", "city_status", "status", "status_text", "closed_on", "facts"}


class TestPrivacy:
    def test_no_answer_and_no_error_repeats_the_number(self, client):
        for typed in [s[0] for s in SITUATIONS] + ["BCS-90000121", "BCS-12", "BCS-9000010x", "#bcs 9000 0103"]:
            reply = look(client, typed, request_id="request-id-0001")
            digits = "".join(ch for ch in typed if ch.isdigit())
            assert len(digits) < 6 or digits not in reply.text.replace("BCS-00123456", ""), typed
            assert "9000 0103" not in reply.text

    def test_an_answer_holds_the_least_that_explains_itself(self, client):
        for reference, result, *_ in SITUATIONS:
            body = look(client, reference).json()
            if body["request"] is not None:
                assert set(body["request"]) <= ALLOWED_REQUEST_FIELDS, reference
            text = json.dumps(body).lower()
            for never in ("address", "latitude", "longitude", "neighborhood", "zip", "ward", "team", "department", "photo", "description", "match_key"):
                assert f'"{never}' not in text, (reference, never)

    def test_the_number_reaches_no_log_line_and_no_counter(self, client, caplog):
        with caplog.at_level(logging.DEBUG):
            look(client, "BCS-90000103"); look(client, "BCS-90000500"); look(client, "bcs-12"); look(client, "999900001234")
        logged = " ".join(record.getMessage() for record in caplog.records)
        assert "route=/api/v1/lookups" in logged
        for piece in ("90000103", "90000500", "9999", "bcs", "BCS"):
            assert piece not in logged, piece
        counters = client.get("/admin/metrics", headers={"X-Admin-Token": "admin"}).json()
        assert counters["counters"]["lookup_found"] == 1 and counters["counters"]["lookup_not_found"] == 1 and counters["counters"]["lookup_invalid"] == 1
        assert counters["counters"]["lookup_legacy_reference"] == 1
        for piece in ("90000103", "90000500", "9999"):
            assert piece not in json.dumps(counters)

    def test_answers_about_open_requests_are_counted_by_rule_and_by_lines_shown_and_by_nothing_about_the_request(self, client):
        # The contract asks that it can be seen later which rule decided how often, and how often each line was shown.
        for reference in ("BCS-90000103", "BCS-90000104", "BCS-90000107", "BCS-90000116", "BCS-90000114", "BCS-90001234"):
            assert look(client, reference).status_code == 200
        assert client.get("/api/v1/open-requests", params={"service": "Pothole", "reported_on": "2026-12-04"}).status_code == 200
        counters = client.get("/admin/metrics", headers={"X-Admin-Token": "admin"}).json()["counters"]
        counted = {name: count for name, count in counters.items() if name.startswith(("open_rule_", "open_lines_"))}
        assert counted == {"open_rule_8": 2, "open_lines_1_2": 2, "open_rule_5": 1, "open_lines_1": 1, "open_rule_1": 1, "open_rule_6": 1, "open_rule_3": 1, "open_rule_4": 1}
        for name in counters:
            assert re.fullmatch(r"[a-z0-9_]+", name), f"a counter is a fixed name and never text from a request: {name!r}"

    def test_the_number_travels_only_in_the_body_of_a_post(self, client):
        assert client.get("/api/v1/lookups", params={"reference": "BCS-90000103"}).status_code == 405
        assert client.get("/api/v1/lookups/BCS-90000103").status_code == 404
        assert look(client, "BCS-90000103").headers["cache-control"] == "no-store"

    def test_a_lookup_is_never_a_statement_about_who_made_the_request(self, client):
        body = look(client, "BCS-90000103").json()
        said = json.dumps(body).lower()
        for word in ("your request", "you reported", "owner", "account", "verified"):
            assert word not in said, word


# ---------------------------------------------------------------------------
# Off unless asked for
# ---------------------------------------------------------------------------

class TestOffUnlessADeploymentAsks:
    def test_by_default_neither_part_is_offered_and_the_page_is_told_so(self, bundle_dir, monkeypatch):
        monkeypatch.delenv("B311_LOOKUP", raising=False); monkeypatch.delenv("B311_OPEN_REQUESTS", raising=False)
        plain = TestClient(create_app(bundle_dir, admin_token="admin", now=lambda: NOW))
        assert plain.get("/api/v1/options").json()["features"] == {"open_requests": "off", "lookup": "off", "reference_example": "BCS-00123456", "open_requests_validated": None,
                                                                   "open_main_line": None}
        for reply in (look(plain, "BCS-90000103"), plain.get("/api/v1/lookups/samples"), plain.get("/api/v1/open-requests", params={"service": "Pothole", "reported_on": "2026-12-04"})):
            assert reply.status_code == 404 and reply.json()["error"]["code"] == "not_enabled"
        assert plain.get("/api/v1/predictions", params={"service": "Pothole"}).json()["answer"]["headline"].startswith("About ")

    def test_the_environment_can_switch_each_part_on(self, bundle_dir, monkeypatch):
        monkeypatch.setenv("B311_LOOKUP", "synthetic"); monkeypatch.setenv("B311_OPEN_REQUESTS", " StandIn ")
        on = TestClient(create_app(bundle_dir, admin_token="admin", now=lambda: NOW))
        assert on.get("/api/v1/options").json()["features"]["lookup"] == "synthetic" and look(on, "BCS-90000103").status_code == 200
        assert on.get("/api/v1/open-requests", params={"service": "Pothole", "reported_on": "2026-12-04"}).status_code == 200

    def test_an_open_request_leads_with_the_two_recommended_lines_unless_the_owner_chose_a_number_of_days(self, bundle_dir, monkeypatch):
        monkeypatch.delenv("B311_OPEN_MAIN_LINE", raising=False)
        recommended = app_for(bundle_dir)
        assert recommended.get("/api/v1/options").json()["features"]["open_main_line"] == "comparison"
        answer = look(recommended, "BCS-90000102").json()["answer"]
        assert answer["contract"] == {"version": "0.2", "rule": 8, "line": "1+2"} and answer["headline"] == "This is a usual wait for this kind of request."
        assert answer["shown"] is None and answer["numbers"]["median_more_days"] is None and "within a week, and" in answer["sentences"][1]
        monkeypatch.setenv("B311_OPEN_MAIN_LINE", "Days")
        chosen = app_for(bundle_dir)
        assert chosen.get("/api/v1/options").json()["features"]["open_main_line"] == "days"
        answer = look(chosen, "BCS-90000102").json()["answer"]
        assert answer["contract"]["line"] == "days+1+2" and answer["headline"].startswith("Half of the requests like this were closed within ")
        assert answer["sentences"][0] == "Many took much longer." and not answer["headline"].startswith("About")
        described = chosen.get("/api/v1/open-requests", params={"service": "Pothole", "reported_on": "2026-12-08"}).json()["answer"]
        assert described["contract"]["line"] == "days+1+2", "the choice holds for a request described by hand too"

    @pytest.mark.parametrize("name,value", [("B311_LOOKUP", "real"), ("B311_LOOKUP", "on"), ("B311_LOOKUP", "true"), ("B311_OPEN_REQUESTS", "validated"), ("B311_OPEN_REQUESTS", "1"),
                                            ("B311_OPEN_MAIN_LINE", "date"), ("B311_OPEN_MAIN_LINE", "number")])
    def test_no_setting_looks_up_a_real_request_and_a_mistyped_one_stops_the_start(self, bundle_dir, monkeypatch, name, value):
        monkeypatch.setenv(name, value)
        with pytest.raises(RuntimeError):
            create_app(bundle_dir, admin_token="admin", now=lambda: NOW)

    def test_with_open_requests_off_a_found_request_gets_its_facts_and_no_estimate(self, bundle_dir):
        only_lookup = app_for(bundle_dir, open_requests="off")
        body = look(only_lookup, "BCS-90000103").json()
        assert body["result"] == "found" and body["answer"]["reason"] == "not_switched_on" and body["request"]["status"] == "open"


# ---------------------------------------------------------------------------
# Limits and bad input
# ---------------------------------------------------------------------------

class TestLimitsAndBadInput:
    def test_lookups_have_their_own_tighter_limit_and_estimates_are_not_held_up_by_it(self, bundle_dir):
        limited = app_for(bundle_dir, lookup_rate_limit_per_minute=3)
        codes = [look(limited, "BCS-90000103").status_code for _ in range(5)]
        assert codes == [200, 200, 200, 429, 429]
        blocked = look(limited, "BCS-90000103")
        assert blocked.json()["error"]["code"] == "rate_limited" and int(blocked.headers["retry-after"]) >= 1
        assert limited.get("/api/v1/predictions", params={"service": "Pothole"}).status_code == 200
        assert look(limited, "not a number").status_code == 429, "a refused try counts too, so guessing is slowed like looking"

    def test_six_times_the_minute_s_allowance_is_the_hour_s(self, bundle_dir):
        app = create_app(bundle_dir, admin_token="admin", now=lambda: NOW, lookup="synthetic", lookup_rate_limit_per_minute=7)
        per_minute, per_hour = app.state.lookup_limiters
        assert (per_minute.limit, per_minute.window, per_hour.limit, per_hour.window) == (7, 60.0, 42, 3600.0)

    @pytest.mark.parametrize("body", [b"", b"not json", b"[]", b'"BCS-90000103"', b'{"reference": 90000103}', b'{"number": "BCS-90000103"}', b"\xff\xfe"])
    def test_a_body_that_is_not_what_was_asked_for_is_refused_without_being_repeated(self, client, body):
        reply = client.post("/api/v1/lookups", content=body, headers={"Content-Type": "application/json"})
        assert reply.status_code == 422 and reply.json()["error"]["code"] == "invalid_body" and "90000103" not in reply.text

    def test_a_long_body_is_refused_before_it_is_read_as_a_number(self, client):
        reply = client.post("/api/v1/lookups", content=json.dumps({"reference": "BCS-90000103", "padding": "x" * 600}), headers={"Content-Type": "application/json"})
        assert reply.status_code == 422 and reply.json()["error"]["code"] == "input_too_long"

    def test_the_id_sent_with_a_question_comes_back_unchanged_and_anything_else_does_not(self, client):
        assert look(client, "BCS-90000103", request_id="AbC123_def-4567").json()["request_id"] == "AbC123_def-4567"
        for bad in ("short", "has spaces in it", "<script>alert(1)</script>", "x" * 41, 12345678, None):
            assert look(client, "BCS-90000103", request_id=bad).json()["request_id"] is None
        described = client.get("/api/v1/open-requests", params={"service": "Pothole", "reported_on": "2026-12-04", "request_id": "AbC123_def-4567"}).json()
        assert described["request_id"] == "AbC123_def-4567"

    @pytest.mark.parametrize("params,code,field", [
        ({"reported_on": "2026-12-04"}, "missing_service", "service"),
        ({"service": "Dragons", "reported_on": "2026-12-04"}, "unknown_service", "service"),
        ({"service": "Pothole"}, "invalid_date", "reported_on"),
        ({"service": "Pothole", "reported_on": "last Tuesday"}, "invalid_date", "reported_on"),
        ({"service": "Pothole", "reported_on": "2026-12-11"}, "invalid_date", "reported_on"),
        ({"service": "Pothole", "reported_on": "2024-12-09"}, "invalid_date", "reported_on"),
        ({"service": "Pothole", "reported_on": "2026-13-45"}, "invalid_date", "reported_on"),
        ({"service": "x" * 121, "reported_on": "2026-12-04"}, "input_too_long", None),
    ])
    def test_a_described_request_with_bad_input_gets_a_documented_error(self, client, params, code, field):
        reply = client.get("/api/v1/open-requests", params=params)
        assert reply.status_code == 422 and reply.json()["error"]["code"] == code and reply.json()["error"].get("field") == field
        assert "Dragons" not in reply.text and "Tuesday" not in reply.text

    def test_a_described_request_echoes_what_it_answered_for(self, client):
        body = client.get("/api/v1/open-requests", params={"service": "Pothole", "reported_on": "2026-12-04"}).json()
        assert body["kind"] == "open_request" and body["synthetic"] is False and body["result"] == "described"
        assert (body["request"]["issue"], body["request"]["reported_on"]) == ("Pothole", "2026-12-04")


# ---------------------------------------------------------------------------
# A page hosted on another address
# ---------------------------------------------------------------------------

class TestAPageOnAnotherAddress:
    ORIGIN = {"Origin": "https://b311-staging.onrender.com"}

    def test_the_browser_s_question_before_a_lookup_is_answered_for_that_route_only(self, client):
        ask = {**self.ORIGIN, "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"}
        reply = client.options("/api/v1/lookups", headers=ask)
        assert reply.status_code == 204 and reply.headers["access-control-allow-origin"] == "*"
        assert reply.headers["access-control-allow-methods"] == "POST" and reply.headers["access-control-allow-headers"] == "Content-Type"
        assert "access-control-allow-origin" not in client.options("/admin/reload", headers=ask).headers
        assert client.options("/api/v1/predictions", headers=ask).status_code == 405

    def test_the_lookup_s_answer_may_be_read_by_that_page_and_admin_answers_may_not(self, client):
        assert client.post("/api/v1/lookups", json={"reference": "BCS-90000103"}, headers=self.ORIGIN).headers["access-control-allow-origin"] == "*"
        assert client.get("/api/v1/open-requests", params={"service": "Pothole", "reported_on": "2026-12-04"}, headers=self.ORIGIN).headers["access-control-allow-origin"] == "*"
        assert "access-control-allow-origin" not in client.post("/admin/reload", headers={**self.ORIGIN, "X-Admin-Token": "admin"}).headers

    def test_a_narrowed_list_of_pages_is_respected_for_the_lookup_too(self, bundle_dir, monkeypatch):
        monkeypatch.setenv("B311_ALLOWED_ORIGINS", "https://b311-staging.onrender.com")
        narrow = app_for(bundle_dir)
        ask = {"Access-Control-Request-Method": "POST"}
        allowed = narrow.options("/api/v1/lookups", headers={**self.ORIGIN, **ask})
        assert allowed.headers["access-control-allow-origin"] == "https://b311-staging.onrender.com" and allowed.headers["vary"] == "Origin"
        other = narrow.options("/api/v1/lookups", headers={"Origin": "https://elsewhere.example", **ask})
        assert other.status_code == 204 and "access-control-allow-origin" not in other.headers


# ---------------------------------------------------------------------------
# What the page is told for a request not yet made
# ---------------------------------------------------------------------------

class TestARequestNotYetMade:
    def test_the_one_line_sits_beside_everything_the_route_already_returned(self, client):
        body = client.get("/api/v1/predictions", params={"service": "Pothole"}).json()
        assert {"estimate", "notes", "closure_kinds", "evidence", "status", "model_version"} <= set(body), "nothing the route returned before is gone"
        assert body["answer"]["kind"] == "new_request" and body["answer"]["headline"].startswith("About ")
        assert body["answer"]["shown"]["low_days"] <= body["estimate"]["typical_days"] < body["answer"]["shown"]["high_days"], "the line shown is the estimate's own typical time, in words"
        assert body["source"]["is_stale"] is False and body["next"] == [{"label": "Report it to Boston 311", "url": "https://www.boston.gov/departments/boston-311"}]
        assert body["next_note"] == "This site never files a request. Reporting is done with the City."

    def test_a_slow_type_gets_no_number_of_days_and_a_thin_one_no_estimate(self, client):
        slow = client.get("/api/v1/predictions", params={"service": "Sidewalk Repair"}).json()
        assert slow["answer"]["headline"] == "More than a month" and slow["estimate"]["typical_days"] is None
        counts = client.get("/api/v1/predictions", params={"service": "Illegal Graffiti"}).json()
        assert counts["answer"]["kind"] == "no_estimate" and counts["answer"]["reason"] == "too_new" and counts["refine"]["neighborhood"]["offered"] is False
        assert client.get("/api/v1/predictions", params={"service": "Bridge Maintenance"}).json()["answer"]["reason"] == "too_few"

    def test_the_neighborhood_is_offered_only_where_it_would_change_the_line_shown(self, client, bundle_dir):
        # The counting recipe of the invented city does not look at the neighborhood, so the line is the same everywhere and nothing is offered.
        body = client.get("/api/v1/predictions", params={"service": "Pothole"}).json()
        assert body["refine"] == {"neighborhood": {"offered": False, "chosen": None}}
        chosen = client.get("/api/v1/predictions", params={"service": "Pothole", "neighborhood": "Roxbury"}).json()
        assert chosen["refine"]["neighborhood"] == {"offered": False, "chosen": "Roxbury"} and chosen["answer"]["headline"] == body["answer"]["headline"]
        # Make one neighborhood slower in the table the service reads, and the question appears.
        app = create_app(bundle_dir, admin_token="admin", now=lambda: NOW)
        predictor = app.state.service.predictor
        table = predictor.table_at(NOW.floor("5min"))
        table.loc[("Pothole", "Roxbury"), "typical_days"] = float(table.loc[("Pothole", ""), "typical_days"]) + 9.0
        differs = TestClient(app).get("/api/v1/predictions", params={"service": "Pothole"}).json()
        assert differs["refine"]["neighborhood"]["offered"] is True

    def test_the_page_gets_the_busiest_issue_types_as_shortcuts(self, client):
        options = client.get("/api/v1/options").json()
        assert options["common_services"][0] == "Illegal Parking" and len(options["common_services"]) == 6
        assert "Illegal Graffiti" not in options["common_services"] and "Bridge Maintenance" not in options["common_services"], "only types that get an estimate"
