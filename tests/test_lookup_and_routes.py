"""Only named examples and manual dates work in the isolated preview."""
import json
import logging

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from b311.serving import lookup as lk
from b311.serving.app import create_app
from b311.bundle import load_bundle
from b311.open_method import OpenMethod
from b311.serving.predictor import Predictor
from tests.resident_world import resident_bundle, resident_cases

T = pd.Timestamp
NOW = T("2026-12-10 13:00")
DONE = "Closed means the City has ended the case. It does not always mean the work was done."
# The generated example keys are internal to this test and the synthetic adapter.
def digits(name="pothole"):
    return lk.EXAMPLE_INPUTS[name]


def generated_reference(name="pothole"):
    return "BCS-" + digits(name)


SERVICES = [{"name": "Pothole", "status": "supported"}, {"name": "Illegal Parking", "status": "supported"}, {"name": "Sidewalk Repair", "status": "supported"},
            {"name": "Needle Pickup", "status": "supported"}, {"name": "Illegal Graffiti", "status": "limited"}, {"name": "Bridge Maintenance", "status": "unsupported"}]


@pytest.fixture(scope="module")
def bundle_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("invented-city")
    resident_bundle(folder / "bundle", resident_cases(folder / "invented", NOW), NOW)
    return folder / "bundle"


def app_for(bundle_dir, **settings):
    given = dict(isolated_preview=True, now=lambda: NOW, open_requests="counted",
                 lookup="synthetic", rate_limit_per_minute=10_000, lookup_rate_limit_per_minute=10_000)
    given.update(settings)
    return TestClient(create_app(bundle_dir, **given))


@pytest.fixture
def client(bundle_dir):
    return app_for(bundle_dir)


def look(client, sample, **more):
    return client.post("/api/v1/lookups", json={"sample": sample, **more})

class TestTheInventedRequests:
    def index(self):
        return lk.SyntheticIndex(SERVICES, lambda: NOW, lambda: NOW - pd.Timedelta(hours=4, minutes=30))

    def test_no_invented_number_could_be_a_real_one(self):
        assert lk.SYNTHETIC_FIRST >= 9 * 10**7
        assert all(sample.number >= lk.SYNTHETIC_FIRST for sample in lk.SAMPLES)
        assert len({sample.number for sample in lk.SAMPLES}) == len(lk.SAMPLES)
        index = self.index()
        for number in (1, 10**5, 10**6, 10**7, lk.SYNTHETIC_FIRST - 1):
            assert index.find(lk.Reference(lk.NEW_SYSTEM, number, "unused")) is None

    def test_each_sample_is_as_old_as_its_label_says_at_any_time_of_asking(self):
        for hour in (0, 4, 11, 23):
            now = T("2026-12-10") + pd.Timedelta(hours=hour, minutes=17)
            index = lk.SyntheticIndex(SERVICES, lambda: now, lambda: now - pd.Timedelta(hours=5))
            nine_days = index.find(lk.parse_reference(digits("longer")))
            assert (nine_days.as_of - nine_days.opened_at).days == 9 and nine_days.closed_at is None
            closed = index.find(lk.parse_reference(digits("resolved")))
            assert closed.closed_at is not None and closed.closed_at > closed.opened_at and closed.closure_class == "resolved"

    def test_samples_take_an_issue_type_the_bundle_has_and_are_left_out_when_it_has_none(self):
        index = self.index()
        listed = {sample["id"] for sample in index.examples()}
        assert "unsupported" in listed and index.find(lk.parse_reference(digits("unsupported"))).service == "Bridge Maintenance"
        assert index.find(lk.parse_reference(digits("limited"))).service == "Illegal Graffiti"
        bare = lk.SyntheticIndex([{"name": "Pothole", "status": "supported"}], lambda: NOW, lambda: NOW)
        assert "unsupported" not in {sample["id"] for sample in bare.examples()}
        assert bare.find(lk.parse_reference(digits("unsupported"))) is None

    def test_an_unreadable_index_produces_no_result(self):
        with pytest.raises(lk.LookupUnavailable):
            self.index().find(lk.parse_reference(digits("offline")))


# ---------------------------------------------------------------------------
# Every situation, through the service
# ---------------------------------------------------------------------------

SITUATIONS = [
    # Named invented scenario, result, status, answer kind, rule, screen.
    ("just-filed", "found", "open", "new_request", 4, "just_filed"),
    ("pothole", "found", "open", "open_request", 9, "weekly_estimate"),
    ("longer", "found", "open", "open_request", 9, "weekly_estimate"),
    ("resolved", "found", "closed", "closed_request", 1, "closed"),
    ("noted", "found", "closed", "closed_request", 1, "closed"),
    ("transferred", "found", "closed", "closed_request", 1, "closed"),
    ("reopened", "found", "reopened", "open_request", 10, "reopened"),
    ("reassigned", "found", "reassigned", "open_request", 9, "weekly_estimate"),
    ("removed", "no_longer_listed", None, "lookup_miss", None, "not_found"),
    ("unsupported", "found", "open", "no_estimate", 3, "issue_type"),
    ("limited", "found", "open", "no_estimate", 3, "issue_type"),
    ("over-month", "found", "open", "open_request", 6, "unusual_wait"),
    ("parking", "found", "open", "open_request", 6, "unusual_wait"),
    ("delayed", "found", "open", "open_request", 6, "unusual_wait"),
    ("new-service", "found", "open", "open_request", 8, "primary_only"),
    ("old-file", "found", "open", "no_estimate", 2, "data_out_of_date"),
    ("expired", "found", "open", "no_estimate", 2, "data_out_of_date"),
    ("pending", "not_listed_yet", None, "lookup_miss", None, "not_found"),
    ("missing", "not_found", None, "lookup_miss", None, "not_found"),
    ("unknown", "unknown_status", None, "no_estimate", None, "unknown_status"),
]


class TestEverySituation:
    @pytest.mark.parametrize("reference,result,status,kind,rule,screen", SITUATIONS, ids=[s[0] for s in SITUATIONS])
    def test_the_answer_is_of_the_right_kind(self, client, reference, result, status, kind, rule, screen):
        reply = look(client, reference)
        body = reply.json()
        assert reply.status_code == 200 and body["kind"] == "lookup" and body["synthetic"] is True and body["result"] == result
        assert (body["request"] or {}).get("status") == status and body["answer"]["kind"] == kind
        assert (body["answer"]["contract"]["rule"], body["answer"]["contract"]["screen"]) == (rule, screen)
        assert body["answer"]["headline"].endswith(".") and body["next"] == {"label": "Track your request with Boston 311", "url": "https://311.boston.gov/"}
        assert "not affiliated" in body["disclaimer"].lower() and body["answered_at_boston_time"] == "2026-12-10T13:00:00"

    def test_only_named_examples_are_accepted(self, client):
        for sample in ("unlisted", "hello there", "", "x" * 41, str(lk.SAMPLES[0].number)):
            reply = look(client, sample)
            assert reply.status_code == 422 and reply.json()["error"]["code"] == "invalid_sample"
        for fields in ({"reference": "private"}, {"reference": "private", "sample": "pothole"}, {"other": "private", "sample": "pothole"}):
            refused = client.post("/api/v1/lookups", json=fields)
            assert refused.status_code == 422 and "private" not in refused.text

    def test_an_older_status_is_worded_as_of_its_day_and_never_as_the_status_now(self, client):
        body = look(client, "old-file").json()
        assert body["source"]["is_stale"] is True and body["source"]["is_expired"] is False and body["source"]["is_from_today"] is False
        assert body["request"]["status_as_of"] == "2026-12-07" and body["request"]["status_is_from_today"] is False
        assert body["answer"]["status_line"] == "Open as of December 7"
        assert body["answer"]["stated"] is None and body["alternative"]["action"] == "describe"
        folded = [block["text"] for block in body["answer"]["details"] if block["type"] == "text"]
        assert "The example records were last updated on December 7, so the status and the days are counted to that date." in folded
        assert body["source"]["name"] == "Invented example records"
        outdated = look(client, "expired").json()["answer"]
        assert outdated["status_line"] == "Open as of December 5" and outdated["sentences"] == []

    def test_an_index_that_cannot_be_read_is_a_503_that_says_nothing_about_the_request(self, client):
        reply = look(client, "offline")
        assert reply.status_code == 503 and reply.headers["retry-after"] == "60"
        assert reply.json()["error"] == {"code": "lookup_unavailable", "message": "The lookup is not available right now. Nothing is known about the request either way."}

    def test_a_miss_never_says_the_request_does_not_exist_and_offers_the_manual_path(self, client):
        for reference in ("missing", "pending"):
            body = look(client, reference).json()
            assert body["answer"]["headline"] == "We could not find this request in the City's latest file."
            assert body["answer"]["sentences"] == ["New requests take about a day to appear there, and some never do."]
            assert {"type": "text", "text": "Not finding a request here does not mean it does not exist."} in body["answer"]["details"]
            assert body["alternative"] == {"label": "Enter the issue type and the day instead", "action": "describe"}

    def test_a_request_the_city_stopped_listing_gets_nothing_back_but_that(self, client):
        body = look(client, "removed").json()
        assert body["request"] is None and body["source"] is None, "the City may have withdrawn the record on purpose"
        assert "Pothole" not in str(body) and "in progress" not in str(body).lower() and "still open" not in str(body)
        assert body["answer"]["sentences"] == ["It was listed until December 7. We do not know why it is no longer listed, so please check with Boston 311."]

    def test_a_transfer_is_visible_without_opening_details(self, client):
        answer = look(client, "transferred").json()["answer"]
        assert answer["status_line"] == "Transferred to another team" and answer["stated"] is None

    def test_a_closed_request_says_that_closed_is_not_done_and_what_the_city_recorded_behind_the_fold(self, client):
        body = look(client, "noted").json()
        assert body["answer"]["headline"] == "The City's records show this request as closed on November 29."
        assert body["answer"]["sentences"] == ["Closed means the City has ended the case. It does not always mean the work was done."]
        folded = [block["text"] for block in body["answer"]["details"] if block["type"] == "text"]
        assert "The City's record marks it noted. Noted means it was acknowledged, with no work recorded." in folded and "It was open for 1 day." in folded
        assert folded[-1] == "If the problem is still there, you can report it to Boston 311 again."


class TestOlderRecords:
    """A closed request can be opened again. The answer says which day it speaks for once the file is stale, and at every age after that."""

    @pytest.fixture(scope="class")
    def predictor(self, bundle_dir):
        return Predictor(load_bundle(bundle_dir))

    def answer(self, predictor, record):
        class One:
            synthetic = False
            def updated_at(self): return NOW - pd.Timedelta(hours=4)
            def highest_number(self): return 1_000_000
            def numbers_per_day(self): return 700.0
            def find(self, reference): return record
        return lk.answer_lookup(str(lk.SAMPLES[0].number), index=One(), services=predictor.services, method=OpenMethod(predictor.bundle.open_requests), now=NOW)

    @pytest.mark.parametrize("hours,said", [(4, "The City's records show"), (30, "The City's records show"), (60, "The City's records of December 8 show"),
                                            (120, "The City's records of December 5 show"), (400, "The City's records of November 23 show")])
    def test_a_closed_answer_names_the_day_of_its_records_at_every_age_past_stale(self, predictor, hours, said):
        body = self.answer(predictor, lk.CaseRecord("Pothole", NOW - pd.Timedelta(days=30), NOW - pd.Timedelta(hours=hours), "Closed", closed_at=NOW - pd.Timedelta(days=20), closure_class="resolved"))
        assert body["answer"]["headline"] == f"{said} this request as closed on November 20."

    def test_a_request_just_filed_is_answered_as_a_new_one_only_within_its_first_hour(self, predictor):
        asked = []
        new = lk.display.new_request_answer({"closed_within": [{"days": 7, "probability": 0.62}], "typical_days": None, "range_days": {}, "longest_horizon_days": 7}, "supported", show="share")
        method = OpenMethod(predictor.bundle.open_requests)
        index = lambda age: type("One", (), {"synthetic": False, "updated_at": lambda s: NOW, "highest_number": lambda s: 10**9, "numbers_per_day": lambda s: None,
                                             "find": lambda s, r: lk.CaseRecord("Pothole", NOW - age, NOW)})()
        young = lk.answer_lookup(digits(), index=index(pd.Timedelta(minutes=40)), services=predictor.services, method=method, now=NOW, new_answer_for=lambda name: asked.append(name) or new)
        assert young["answer"]["contract"]["screen"] == "just_filed" and asked == ["Pothole"] and young["answer"]["status_line"] == "Open for less than a day"
        later = lk.answer_lookup(digits(), index=index(pd.Timedelta(hours=5)), services=predictor.services, method=method, now=NOW, new_answer_for=lambda name: asked.append(name) or new)
        assert later["answer"]["contract"]["rule"] == 9 and asked == ["Pothole"], "from one hour on the answer for a new request is not even built"

    def test_today_s_status_and_age_are_both_measured_at_the_file_time(self, predictor):
        opened = NOW - pd.Timedelta(days=9, hours=2)
        today = self.answer(predictor, lk.CaseRecord("Pothole", opened, NOW - pd.Timedelta(hours=4)))
        assert today["answer"]["status_line"] == "Open for 8 days" and today["answer"]["numbers"]["age_days"] == round(9 - 2 / 24, 3)
        older = self.answer(predictor, lk.CaseRecord("Pothole", opened, NOW - pd.Timedelta(hours=30)))
        assert older["answer"]["status_line"] == "Open as of December 9"
        assert older["answer"]["stated"] is None and older["answer"]["reason"] == "data_too_old", "these curves were counted after the known status"
        assert older["alternative"]["action"] == "describe"


# ---------------------------------------------------------------------------
# Privacy
# ---------------------------------------------------------------------------

ALLOWED_REQUEST_FIELDS = {"issue", "reported_on", "city_status", "status", "status_as_of", "status_is_from_today", "closed_on"}


class TestPrivacy:
    def test_no_answer_and_no_error_repeats_an_identifier(self, client):
        menu = client.get("/api/v1/lookups/samples").json()["samples"]
        assert all(set(option) == {"id", "issue", "shows"} for option in menu)
        for option in menu:
            reply = look(client, option["id"], request_id="request-id-0001")
            assert reply.status_code == (503 if option["id"] == "offline" else 200)
            assert all(str(s.number) not in reply.text for s in lk.SAMPLES)
            assert "reference" not in reply.json()

    def test_an_answer_holds_the_least_that_explains_itself(self, client):
        for reference, result, *_ in SITUATIONS:
            body = look(client, reference).json()
            if body["request"] is not None:
                assert set(body["request"]) <= ALLOWED_REQUEST_FIELDS, reference
            text = json.dumps(body).lower()
            for never in ("address", "latitude", "longitude", "neighborhood", "zip", "ward", "team", "department", "photo", "description", "match_key", "opened_at"):
                assert f'"{never}' not in text, (reference, never)

    def test_the_number_reaches_no_log_line_and_no_counter(self, client, caplog):
        with caplog.at_level(logging.DEBUG):
            look(client, "pothole")
            look(client, "missing")
            look(client, "unlisted-private")
            client.post("/api/v1/lookups", json={"reference": "private-example"})
        logged = " ".join(record.getMessage() for record in caplog.records)
        assert "route=/api/v1/lookups" in logged
        assert client.get("/admin/metrics").status_code == 404
        internal = client.app.state.metrics.snapshot()["counters"]
        for key in ("lookup_found", "lookup_not_found", "lookup_invalid", "invalid_body"):
            assert internal[key] == 1
        for piece in ("pothole", "unlisted-private", "private-example"):
            assert piece not in logged and piece not in json.dumps(internal)

    def test_examples_are_post_only_and_never_cached(self, client):
        assert client.get("/api/v1/lookups", params={"sample": "delayed"}).status_code == 405
        assert client.get("/api/v1/lookups/pothole").status_code == 404
        assert look(client, "pothole").headers["cache-control"] == "no-store"

    def test_a_lookup_is_never_a_statement_about_who_made_the_request(self, client):
        body = look(client, "longer").json()
        said = json.dumps({key: value for key, value in body.items() if key != "next"}).lower()           # the button is the owner's wording, and leads to the City
        for word in ("your request", "you reported", "you told us", "owner", "account", "verified"):
            assert word not in said, word


# ---------------------------------------------------------------------------
# Off unless asked for
# ---------------------------------------------------------------------------
class TestLimitsAndBadInput:
    def test_lookups_have_their_own_tighter_limit_and_estimates_are_not_held_up_by_it(self, bundle_dir):
        limited = app_for(bundle_dir, lookup_rate_limit_per_minute=3)
        codes = [look(limited, "longer").status_code for _ in range(5)]
        assert codes == [200, 200, 200, 429, 429]
        blocked = look(limited, "longer")
        assert blocked.json()["error"]["code"] == "rate_limited" and int(blocked.headers["retry-after"]) >= 1
        assert limited.get("/api/v1/predictions", params={"service": "Pothole"}).status_code == 200
        assert look(limited, "not a number").status_code == 429, "what cannot be read as a number is held to the same limit"

    def test_a_try_that_was_refused_does_not_use_up_the_hour(self, bundle_dir):
        # Measured by the independent review: sixty tries in a minute got ten answers, and then the visitor was refused for the rest of the hour.
        app = create_app(bundle_dir, isolated_preview=True, now=lambda: NOW, lookup="synthetic", lookup_rate_limit_per_minute=3)
        per_minute, per_hour = app.state.lookup_limiters
        moment = [1000.0]
        per_minute.clock = per_hour.clock = lambda: moment[0]
        visitor = TestClient(app)
        assert [look(visitor, "longer").status_code for _ in range(30)].count(200) == 3
        moment[0] += 61.0
        assert [look(visitor, "longer").status_code for _ in range(30)].count(200) == 3, "a minute later the next three are answered"
        for _ in range(4):
            moment[0] += 61.0
            for _ in range(5): look(visitor, "longer")
        moment[0] += 61.0
        assert look(visitor, "longer").status_code == 429, "eighteen answers in the hour is six times the minute's allowance, and then it is the hour that holds"

    def test_six_times_the_minute_s_allowance_is_the_hour_s(self, bundle_dir):
        app = create_app(bundle_dir, isolated_preview=True, now=lambda: NOW, lookup="synthetic", lookup_rate_limit_per_minute=7)
        per_minute, per_hour = app.state.lookup_limiters
        assert (per_minute.limit, per_minute.window, per_hour.limit, per_hour.window) == (7, 60.0, 42, 3600.0)

    @pytest.mark.parametrize("case", range(7))
    def test_a_body_that_is_not_what_was_asked_for_is_refused_without_being_repeated(self, client, case):
        body = (b"", b"not json", b"[]", json.dumps(generated_reference()).encode(),
                json.dumps({"reference": int(digits())}).encode(), json.dumps({"number": generated_reference()}).encode(),
                bytes((255, 254)))[case]
        reply = client.post("/api/v1/lookups", content=body, headers={"Content-Type": "application/json"})
        assert reply.status_code == 422 and reply.json()["error"]["code"] == "invalid_body" and digits() not in reply.text

    def test_a_long_body_is_refused_before_it_is_read_as_a_number(self, client):
        reply = client.post("/api/v1/lookups", json={"reference": generated_reference(), "padding": "x" * 600})
        assert reply.status_code == 422 and reply.json()["error"]["code"] == "input_too_long"

    def test_a_body_with_no_length_stated_is_given_up_at_the_limit_and_the_rest_is_never_read(self, bundle_dir):
        # Measured by the independent review: a 157 MB body with no length stated was read whole before it was refused, and took the
        # service from 174 to 325 MB. The service is asked here without a client in between, so that every piece it asks for is counted.
        import asyncio

        app = create_app(bundle_dir, isolated_preview=True, now=lambda: NOW, lookup="synthetic")
        asked, sent = [], []

        async def receive():
            asked.append(1)
            return {"type": "http.request", "body": b'{"reference": "' + b"9" * 65_536, "more_body": len(asked) < 2_400}

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http", "path": "/api/v1/lookups", "raw_path": b"/api/v1/lookups",
                 "query_string": b"", "headers": [(b"host", b"testserver"), (b"content-type", b"application/json"), (b"transfer-encoding", b"chunked")],
                 "client": ("127.0.0.1", 5000), "server": ("testserver", 80), "root_path": "", "app": app}
        asyncio.run(app(scope, receive, send))
        assert sent[0]["status"] == 422 and b"input_too_long" in b"".join(m.get("body", b"") for m in sent)
        assert len(asked) <= 3, f"{len(asked)} pieces of 64 kB were read, and one is already past the limit"

    def test_the_id_sent_with_a_question_comes_back_unchanged_and_one_that_is_not_random_text_is_refused(self, client):
        assert look(client, "longer", request_id="AbC123_def-4567").json()["request_id"] == "AbC123_def-4567"
        assert look(client, "longer").json()["request_id"] is None and look(client, "longer", request_id=None).json()["request_id"] is None
        for bad in ("short", "has spaces in it", "<script>alert(1)</script>", "x" * 41, int(digits())):
            reply = look(client, "longer", request_id=bad)
            assert reply.status_code == 422 and reply.json()["error"]["code"] == "invalid_request_id" and str(bad) not in reply.text
        described = client.get("/api/v1/open-requests", params={"service": "Pothole", "reported_on": "2026-12-04", "request_id": "AbC123_def-4567"}).json()
        assert described["request_id"] == "AbC123_def-4567"

    @pytest.mark.parametrize("style", range(5))
    def test_a_request_number_in_the_place_of_the_id_is_refused_and_never_repeated(self, client, style):
        number = (generated_reference(), digits(), "bcs" + digits(), "9" * 12, "BCS-" + digits()[:4] + "-" + digits()[4:])[style]
        reply = look(client, "yesterday", request_id=number)
        assert reply.status_code == 422 and reply.json()["error"]["code"] == "invalid_request_id" and number not in reply.text
        described = client.get("/api/v1/open-requests", params={"service": "Pothole", "reported_on": "2026-12-04", "request_id": number})
        assert described.status_code == 422 and number not in described.text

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

    def test_a_time_of_day_is_read_as_a_time_and_never_as_one_still_to_come(self, client):
        def ask(day, time):
            return client.get("/api/v1/open-requests", params={"service": "Missed Waste Pick-up", "reported_on": day, "reported_at": time})
        assert ask("2026-12-10", "08:00").json()["answer"]["numbers"]["age_days"] == 0.208 and ask("2026-12-10", "13:00").status_code == 200
        for day, time in (("2026-12-10", "13:01"), ("2026-12-10", "25:00"), ("2026-12-10", "8:00"), ("2026-12-10", "noon"), ("2026-12-09", "12:60")):
            reply = ask(day, time)
            assert reply.status_code == 422 and reply.json()["error"] == {"code": "invalid_clock_time", "field": "reported_at",
                                                                         "message": "Choose a past Boston time. If the clocks changed at that hour, leave the time blank."}, (day, time)

    def test_a_described_request_echoes_what_it_answered_for(self, client):
        body = client.get("/api/v1/open-requests", params={"service": "Pothole", "reported_on": "2026-12-04"}).json()
        assert body["kind"] == "open_request" and body["synthetic"] is True and body["result"] == "described"
        assert (body["request"]["issue"], body["request"]["reported_on"]) == ("Pothole", "2026-12-04")


# ---------------------------------------------------------------------------
# Estimates for a new request
# ---------------------------------------------------------------------------

class TestARequestNotYetMade:
    def test_a_checked_type_gets_its_duration_and_no_historical_count_or_group_fraction(self, client):
        body = client.get("/api/v1/predictions", params={"service": "Missed Waste Pick-up"}).json()
        assert body["closure_kinds"] is body["evidence"] is body["what_happened_so_far"] is None
        assert body["answer"]["kind"] == "new_request" and body["answer"]["headline"] == "About a day"
        assert body["answer"]["shown"]["low_days"] <= body["estimate"]["typical_days"] < body["answer"]["shown"]["high_days"], "the line shown is the estimate's own typical time, in words"
        assert body["answer"]["sentences"] == ["We expect about half of similar requests to close by then. Some take longer.", DONE] and body["answer"]["stated"] is None
        assert body["next"] == {"label": "Report it to Boston 311", "url": "https://www.boston.gov/departments/boston-311"}

    def test_a_type_whose_sentence_was_checked_gets_the_sentence_and_one_nobody_checked_no_number(self, client):
        pothole = client.get("/api/v1/predictions", params={"service": "Pothole"}).json()["answer"]
        assert pothole["headline"] == "About 6 in 10 requests like this are closed within a week." and pothole["shown"] is None and pothole["sentences"] == [DONE]
        assert pothole["stated"] == {"text": "about 6 in 10", "within_days": 7, "low_share": 0.55, "high_share": 0.65}
        quick = client.get("/api/v1/predictions", params={"service": "Illegal Parking"}).json()["answer"]
        assert quick["headline"] == "About 9 in 10 requests like this are closed within a day.", "it closes in hours, and its duration did not pass the check"
        slow = client.get("/api/v1/predictions", params={"service": "Sidewalk Repair"}).json()
        assert slow["answer"]["headline"] == "Very few requests like this are closed within a week." and slow["estimate"]["typical_days"] is None
        unchecked = client.get("/api/v1/predictions", params={"service": "Abandoned Vehicles"}).json()
        assert unchecked["answer"]["reason"] == "not_checked" and unchecked["refine"]["neighborhood"]["offered"] is False
        assert unchecked["estimate"] is None, "the API also withholds a number when we cannot justify one"

    def test_the_list_that_ships_is_the_research_s_and_an_unnamed_type_gets_no_number(self):
        from b311.serving import app as service
        checks = service.load_display_checks()
        durations, sentences = checks["typical_duration"], checks["share_sentence"]
        assert len(durations) == 5 and len(sentences) == 17 and not set(durations) & set(sentences) and "Illegal Graffiti" not in durations + sentences
        assert checks["status"].startswith("Exploratory") and "remains unverified" in checks["status"]
        assert "separate prospective study" in checks["status"]
        # Pin the actual names from the reviewed strict and sentence decisions. This test
        # needs no City data or downloadable reports.
        assert set(durations) == {"Improper Trash Storage", "Missed Waste Pick-up", "Needle Pickup", "Sticker Request", "Trash Placed Out Early"}
        assert set(sentences) == {
            "Construction Debris", "Dead Animal General", "Domestic Animal Issue", "Fallen Tree or Branches",
            "Illegal Dumping or Disposal", "Illegal Parking", "Illegally Blocked Sidewalk", "Litter & Debris", "Other",
            "Overflowing Trash", "Park Groundskeeping", "Pothole", "Pruning Request", "Sidewalk Repair", "Street Light Outage",
            "Utility Contractor Complaints", "Wild Animal Issue",
        }
        assert service.new_request_form(checks, "Needle Pickup") == "duration" and service.new_request_form(checks, "Pothole") == "share"
        for unclear in (None, {}, checks):
            assert service.new_request_form(unclear, "An issue type added next month") == "no_number"

    def test_a_type_held_back_or_too_thin_gets_a_sentence_that_says_why(self, client):
        counts = client.get("/api/v1/predictions", params={"service": "Illegal Graffiti"}).json()
        assert counts["answer"]["kind"] == "no_estimate" and counts["answer"]["reason"] == "too_new" and counts["refine"]["neighborhood"]["offered"] is False
        assert client.get("/api/v1/predictions", params={"service": "Bridge Maintenance"}).json()["answer"]["reason"] == "too_few"

    def test_the_neighborhood_is_offered_only_where_it_would_change_the_line_shown(self, client, bundle_dir):
        # The counting recipe of the invented city does not look at the neighborhood, so the line is the same everywhere and nothing is offered.
        body = client.get("/api/v1/predictions", params={"service": "Pothole"}).json()
        assert body["refine"] == {"neighborhood": {"offered": False, "chosen": None}}
        chosen = client.get("/api/v1/predictions", params={"service": "Pothole", "neighborhood": "Roxbury"}).json()
        assert chosen["refine"]["neighborhood"] == {"offered": False, "chosen": "Roxbury"} and chosen["answer"]["headline"] == body["answer"]["headline"]
        # Make one neighborhood slower in the table the service reads, and the question appears: for a duration, and for a share.
        for service, column, change in (("Missed Waste Pick-up", "typical_days", 9.0), ("Pothole", "closed_within_7d", -0.3)):
            app = create_app(bundle_dir, isolated_preview=True, now=lambda: NOW)
            table = app.state.service.predictor.table_at(NOW.floor("5min"))
            table.loc[(service, "Roxbury"), column] = float(table.loc[(service, ""), column]) + change
            differs = TestClient(app).get("/api/v1/predictions", params={"service": service}).json()
            assert differs["refine"]["neighborhood"]["offered"] is True, service

    def test_the_page_gets_the_busiest_issue_types_as_shortcuts(self, client):
        options = client.get("/api/v1/options").json()
        assert options["common_services"][0] == "Illegal Parking" and len(options["common_services"]) == 6
        assert "Illegal Graffiti" not in options["common_services"] and "Bridge Maintenance" not in options["common_services"], "only types that get an estimate"


class TestResidentDisclosure:
    def test_route_suppresses_all_group_counts_even_on_older_bundles(self, client):
        predictor = client.app.state.service.predictor
        demo = "do-not-display"
        for item in predictor.bundle.options["services"]:
            item.update(extra=demo, recent_cases_closed={}, recent_cases_old_enough={}, closure_kinds={"closed_cases": demo},
                        what_happened_so_far=[{"closed": demo, "of": demo, "days": 1}])
        for item in predictor.bundle.evidence.values():
            item["cases_on_record"] = demo
        for path in ("options", "model", "predictions?service=Pothole", "predictions?service=Illegal%20Graffiti",
                     "predictions?service=Bridge%20Maintenance", "open-requests?service=Pothole&reported_on=2026-12-08"):
            reply = client.get("/api/v1/" + path)
            assert reply.status_code == 200
            assert demo not in reply.text
            assert "recent_cases" not in reply.text and "cases_on_record" not in reply.text

    @pytest.mark.parametrize("advance", [-10, 105])
    def test_future_and_expired_sources_do_not_give_numbers(self, bundle_dir, advance):
        now = NOW + pd.Timedelta(hours=advance)
        client = app_for(bundle_dir, now=lambda: now)
        assert client.get("/api/v1/freshness").status_code == 503
        assert client.get("/readyz").json()["forecasts_withheld"]
        body = client.get("/api/v1/predictions", params={"service": "Pothole"}).json()
        assert body["source"]["is_expired"] and body["estimate"] is None
        assert body["answer"]["kind"] == "no_estimate"

    def test_every_threshold_is_applied_before_serialization(self, client):
        table = client.app.state.service.predictor.table_at(NOW.floor("5min"))
        table.loc[("Needle Pickup", ""), "typical_days"] = 1 / 24
        body = client.get("/api/v1/predictions", params={"service": "Needle Pickup"}).json()
        assert body["answer"]["headline"] == "About an hour"
        for day, probability in ((1, 0.6496), (3, 0.68), (7, 0.72), (14, 0.77), (30, 0.80)):
            table.loc[("Pothole", ""), f"closed_within_{day}d"] = probability
        body = client.get("/api/v1/predictions", params={"service": "Pothole"}).json()
        assert body["answer"]["stated"]["within_days"] == 3 and body["estimate"]["typical_days"] is None



class TestPreviewIsolation:
    @pytest.mark.parametrize("day,time", [("2026-03-08", "02:30"), ("2026-11-01", "01:30")])
    def test_ambiguous_or_missing_boston_hour_without_an_offset_is_not_a_precise_moment(self, client, day, time):
        response = client.get("/api/v1/open-requests", params={"service": "Pothole", "reported_on": day, "reported_at": time})
        assert response.status_code == 422 and response.json()["error"]["code"] == "invalid_clock_time"

    @pytest.mark.parametrize("damage", ["empty", "clock", "edge", "missing", "text", "counts", "weekday", "since", "wrong-service"])
    def test_corrupt_optional_data_disables_only_the_open_forecast(self, client, damage):
        predictor = client.app.state.service.predictor
        data = predictor.bundle.open_requests
        service = data["types"]["Pothole"]
        if damage == "empty":
            data.clear()
        if damage == "clock":
            data["counted_to"] = "2000-03-01 00:00"
        if damage == "edge":
            data["edges_days"][0] = -1
        if damage == "missing":
            data["ratio"].clear()
        if damage == "text":
            data["ratio"]["less_than_a_day"] = "1"
        if damage == "counts":
            service["filed_at_least_days_ago"][-1] = 10**9
        if damage == "weekday":
            service["weekday"].pop()
        if damage == "since":
            service["on_record_since"] = "not a date"
        if damage == "wrong-service":
            data["types"]["Illegal Graffiti"] = service
        assert client.get("/api/v1/options").json()["features"]["open_requests"] == "off"
        assert client.get("/api/v1/open-requests").status_code == 404
        assert client.get("/api/v1/predictions", params={"service": "Pothole"}).json()["answer"]["kind"] == "new_request"


    @pytest.mark.parametrize("days", [3, 30])
    def test_a_date_crossing_an_age_cap_never_gets_an_imputed_exact_age(self, client, days):
        date = (NOW - pd.Timedelta(days=days)).date().isoformat()
        body = client.get("/api/v1/open-requests", params={"service": "Sidewalk Repair", "reported_on": date}).json()
        assert "numbers" not in body["answer"]
        if days == 30:
            assert body["answer"]["stated"] is None and body["alternative"]["action"] == "time"

    def test_a_fresh_case_status_cannot_rescue_expired_method_data(self, client):
        predictor = client.app.state.service.predictor
        method = OpenMethod(predictor.bundle.open_requests)
        method.counted_to = (NOW - pd.Timedelta(days=5)).isoformat()
        answer = lk.answer_open("Pothole", NOW - pd.Timedelta(days=3), NOW, status_line="Open", services=predictor.services,
                                method=method, source=lk.source_block(NOW, NOW))
        assert answer["contract"]["rule"] == 2 and not answer["sentences"]
