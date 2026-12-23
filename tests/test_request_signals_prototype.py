"""Tests for the local prototype of the request-signals research: one optional question, and a skip that changes nothing.

The artifact used here is invented. No real number or request is in it.
"""

import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.request_signals.prototype import engine
from benchmarks.request_signals.prototype.app import create_app

BOSTON = ZoneInfo("America/New_York")
TUESDAY_10AM = datetime(2026, 11, 17, 10, 0, tzinfo=BOSTON)


def block(one_day, three, seven, eight_any, cases, special=None):
    hours = {f"{k}|{p}": eight_any for k in range(4) for p in range(6)}
    hours.update(special or {})
    return {"cases": cases, "1 day": one_day, "3 days": three, "7 days": seven, "hours8_any": eight_any, "hours8": hours}


def artifact():
    return {
        "label": "Invented numbers for a test.", "data_as_of": "22 November 2026, 08:30", "snapshot": {}, "built_at_utc": "2026-12-23T00:00:00Z",
        "services": {
            "Litter & Debris": {
                "status": "supported", "base": block(0.82, 0.90, 0.93, 0.40, 12000, {"0|2": 0.55, "3|2": 0.20}),
                "question": {"id": "place", "text": "Where is it?", "pilot": False,
                             "choices": {"street": {"label": "On a street or sidewalk"}, "park": {"label": "In a park or other open space"}}},
                "place": {"street": block(0.84, 0.91, 0.93, 0.42, 11300, {"0|2": 0.57}), "park": block(0.56, 0.80, 0.88, 0.20, 650, {"0|2": 0.25})},
            },
            "Illegal Parking": {
                "status": "supported", "base": block(0.90, 0.92, 0.93, 0.78, 8000),
                "question": {"id": "blocked", "text": "An invented second question?", "pilot": True, "basis": "invented",
                             "choices": {"first": {"label": "An invented first choice", "requests": 500, "closed_within_8_hours": 0.85, "log_odds_8h": 1.0},
                                         "second": {"label": "An invented second choice", "requests": 200, "closed_within_8_hours": 0.55, "log_odds_8h": -1.0}}},
            },
            "Pothole": {"status": "supported", "base": block(0.27, 0.45, 0.62, 0.10, 2500), "question": None},
            "Odd Curve": {"status": "supported", "base": block(0.30, 0.25, 0.60, 0.50, 500), "question": None},
            "Illegal Graffiti": {"status": "limited", "message": "No forecast is shown for this issue type, because its forecasts missed the last accuracy check."},
            "Snow Plowing": {"status": "unsupported"},
        },
    }


@pytest.fixture()
def prototype():
    return engine.Prototype(artifact())


@pytest.fixture()
def pause_lifted(monkeypatch):
    """The second kind of question is switched off twice over. Its mechanism is still tested, with both switches off for the test and invented numbers."""
    from benchmarks.request_signals import pause

    monkeypatch.setattr(pause, "RESIDENT_CONTENT_PAUSED", False)
    monkeypatch.setattr(pause, "PILOT_QUESTION_WITHDRAWN", False)


def test_skipping_the_question_gives_exactly_the_answer_without_it(prototype):
    plain = prototype.estimate("Litter & Debris", TUESDAY_10AM)
    for skipped in (None, "", "skip"):
        again = prototype.estimate("Litter & Debris", TUESDAY_10AM, answer=skipped)
        assert again["chances"] == plain["chances"] == plain["without_your_answer"] and again["answer_used"] is None
    assert plain["chances"] == {"8 hours": 0.55, "1 day": 0.82, "3 days": 0.9, "7 days": 0.93}      # the Tuesday-morning cell, not the average


def test_an_answer_changes_the_estimate_and_says_what_it_rests_on(prototype):
    park = prototype.estimate("Litter & Debris", TUESDAY_10AM, answer="park")
    assert park["chances"] == {"8 hours": 0.25, "1 day": 0.56, "3 days": 0.8, "7 days": 0.88}
    assert park["without_your_answer"]["1 day"] == 0.82 and park["answer_used"]["requests_behind_it"] == 650 and not park["answer_used"]["pilot"]
    assert park["note"] is None
    street = prototype.estimate("Litter & Debris", TUESDAY_10AM, answer="street")
    assert street["chances"]["1 day"] == 0.84 and street["chances"]["8 hours"] == 0.57


def test_the_question_stays_off_when_only_the_pause_is_lifted(monkeypatch):
    from benchmarks.request_signals import pause

    monkeypatch.setattr(pause, "RESIDENT_CONTENT_PAUSED", False)
    loaded = engine.Prototype(artifact())
    assert any("Illegal Parking" in line and "separate research decision" in line for line in loaded.withdrawn)
    assert {o["service"]: o["question"] for o in loaded.options()}["Illegal Parking"] is None


def test_a_question_built_from_descriptions_is_switched_off_while_the_pause_is_on(prototype):
    assert any("Illegal Parking" in line and "withdrawn" in line for line in prototype.withdrawn)
    offered = {o["service"]: o["question"] for o in prototype.options()}
    assert offered["Illegal Parking"] is None and offered["Litter & Debris"] is not None          # the place question is untouched
    plain = prototype.estimate("Illegal Parking", TUESDAY_10AM)
    assert plain["chances"] == plain["without_your_answer"] and plain["answer_used"] is None and plain["note"] is None
    assert prototype.estimate("Illegal Parking", TUESDAY_10AM, answer="first")["status"] == "invalid"


def test_with_the_pause_lifted_that_kind_of_answer_moves_the_eight_hour_figure_only_and_is_labelled(pause_lifted):
    prototype = engine.Prototype(artifact())
    base = prototype.estimate("Illegal Parking", TUESDAY_10AM)
    up = prototype.estimate("Illegal Parking", TUESDAY_10AM, answer="first")
    down = prototype.estimate("Illegal Parking", TUESDAY_10AM, answer="second")
    assert up["chances"]["8 hours"] > base["chances"]["8 hours"] > down["chances"]["8 hours"]
    assert up["answer_used"]["pilot"] and "pilot" in up["note"].lower() and up["answer_used"]["requests_behind_it"] == 500
    assert down["chances"]["1 day"] == base["chances"]["1 day"] and down["chances"]["7 days"] == base["chances"]["7 days"]
    # the first choice pushes the 8-hour chance above the stored 1-day chance of 0.90: the later horizons are lifted to it, never shown below
    assert up["chances"]["1 day"] >= up["chances"]["8 hours"] and up["chances"]["7 days"] >= up["chances"]["3 days"] >= up["chances"]["1 day"]


def test_chances_never_fall_as_the_horizon_grows(prototype):
    odd = prototype.estimate("Odd Curve", TUESDAY_10AM)["chances"]
    assert list(odd.values()) == sorted(odd.values()) and odd == {"8 hours": 0.5, "1 day": 0.5, "3 days": 0.5, "7 days": 0.6}


def test_what_is_not_supported_gets_no_number(prototype):
    limited = prototype.estimate("Illegal Graffiti", TUESDAY_10AM)
    assert limited["status"] == "limited" and "chances" not in limited and "accuracy check" in limited["message"]
    none = prototype.estimate("Snow Plowing", TUESDAY_10AM)
    assert none["status"] == "unsupported" and "chances" not in none
    unknown = prototype.estimate("Not A Service", TUESDAY_10AM)
    assert unknown["status"] == "unknown" and "chances" not in unknown
    wrong = prototype.estimate("Litter & Debris", TUESDAY_10AM, answer="first")
    assert wrong["status"] == "invalid" and "chances" not in wrong
    no_question = prototype.estimate("Pothole", TUESDAY_10AM, answer="park")
    assert no_question["status"] == "invalid"


def test_every_answer_says_what_it_is_and_points_at_the_city(prototype):
    for service in ("Litter & Debris", "Illegal Graffiti", "Not A Service"):
        out = prototype.estimate(service, TUESDAY_10AM)
        assert "not a City of Boston service" in out["notice"] and out["official"].startswith("https://www.boston.gov/")


@pytest.mark.parametrize("moment, cell", [
    (datetime(2026, 11, 17, 10, 0, tzinfo=BOSTON), "0|2"),      # Tuesday morning
    (datetime(2026, 11, 20, 19, 0, tzinfo=BOSTON), "1|5"),      # Friday evening
    (datetime(2026, 11, 21, 5, 59, tzinfo=BOSTON), "2|0"),      # Saturday before 6
    (datetime(2026, 11, 22, 12, 0, tzinfo=BOSTON), "3|3"),      # Sunday noon
    (datetime(2026, 11, 26, 9, 0, tzinfo=BOSTON), "3|2"),       # Thanksgiving, a Thursday: with Sunday
    (datetime(2026, 11, 25, 16, 0, tzinfo=BOSTON), "1|4"),      # the Wednesday before it: with Friday
    (datetime(2026, 11, 1, 1, 30, tzinfo=BOSTON), "3|0"),       # the night the clocks go back
    (datetime(2026, 3, 8, 3, 30, tzinfo=BOSTON), "3|0"),        # the night they go forward
])
def test_the_hour_of_the_week_follows_the_boston_calendar(moment, cell):
    assert engine.cell_of(moment) == cell


def test_a_utc_moment_is_read_on_the_boston_clock():
    assert engine.cell_of(datetime(2026, 11, 17, 15, 0, tzinfo=ZoneInfo("UTC"))) == "0|2"          # 10 am in Boston in winter
    assert engine.cell_of(datetime(2026, 7, 14, 3, 0, tzinfo=ZoneInfo("UTC"))) == "0|5"            # 11 pm Monday in Boston in summer


def test_an_artifact_without_its_parts_is_refused():
    with pytest.raises(ValueError):
        engine.Prototype({"services": {}})


# ---------------------------------------------------------------------------
# The local page and its three routes
# ---------------------------------------------------------------------------

@pytest.fixture()
def client(tmp_path):
    from fastapi.testclient import TestClient
    path = tmp_path / "artifact.json"
    path.write_text(json.dumps(artifact()), encoding="utf-8")
    return TestClient(create_app(path))


def test_the_routes_answer_and_store_nothing(client):
    options = client.get("/api/options")
    assert options.status_code == 200 and options.headers["cache-control"] == "no-store"
    names = {t["service"]: t for t in options.json()["issue_types"]}
    assert names["Litter & Debris"]["question"]["id"] == "place" and names["Pothole"]["question"] is None
    plain = client.get("/api/estimate", params={"service": "Litter & Debris"})
    park = client.get("/api/estimate", params={"service": "Litter & Debris", "answer": "park"})
    assert plain.status_code == park.status_code == 200 and park.json()["chances"]["1 day"] == 0.56
    assert plain.json()["answer_used"] is None and plain.headers["cache-control"] == "no-store"
    assert client.get("/api/estimate", params={"service": "Not A Service"}).status_code == 404
    assert client.get("/api/estimate", params={"service": "Litter & Debris", "answer": "first"}).status_code == 422
    assert client.get("/api/estimate").status_code == 422                                     # the issue type is required
    assert client.get("/api/estimate", params={"service": "x" * 500}).status_code == 422       # and bounded
    assert client.post("/api/estimate", json={"service": "Pothole"}).status_code == 405        # nothing can be sent to it
    assert client.get("/docs").status_code == 404


def test_the_page_loads_nothing_from_elsewhere_and_labels_its_fields(client):
    page = client.get("/")
    assert page.status_code == 200 and "frame-ancestors 'none'" in page.headers["content-security-policy"]
    html = page.text
    outside = set(re.findall(r"https?://[^\s\"'<>)]+", html))
    assert outside == {"https://www.boston.gov/departments/boston-311"}                       # one link, to the official service
    assert not re.search(r"<(script|link|img|iframe)[^>]+(src|href)=", html)                  # no script, style sheet, image or frame from anywhere
    assert 'type="file"' not in html and "<textarea" not in html and 'type="text"' not in html   # no upload and no free text
    assert '<label for="service">' in html and 'aria-live="polite"' in html and "Skip this question" in html
    assert "innerHTML" not in html                                                             # what the API returns is only ever set as text
    assert "not a City of Boston service" in html


# ---------------------------------------------------------------------------
# Rollback: a question whose numbers are missing is withdrawn, and the answer is the one from before the question existed
# ---------------------------------------------------------------------------

def test_a_question_without_usable_numbers_is_withdrawn_and_the_old_answer_returns(pause_lifted):
    whole = engine.Prototype(artifact())
    before = whole.estimate("Litter & Debris", TUESDAY_10AM)["without_your_answer"]
    for damage in ("missing cells", "empty cell", "impossible chance"):
        broken = artifact()
        entry = broken["services"]["Litter & Debris"]
        if damage == "missing cells":
            del entry["place"]                                  # the place layer was not available when the artifact was built
        elif damage == "empty cell":
            entry["place"]["park"]["cases"] = 0
        else:
            entry["place"]["park"]["1 day"] = 1.7
        prototype = engine.Prototype(broken)
        assert prototype.withdrawn and "Litter & Debris" in prototype.withdrawn[0]
        offered = {o["service"]: o["question"] for o in prototype.options()}
        assert offered["Litter & Debris"] is None and offered["Illegal Parking"] is not None      # the other question is untouched
        plain = prototype.estimate("Litter & Debris", TUESDAY_10AM)
        assert plain["chances"] == before and plain["answer_used"] is None
        assert prototype.estimate("Litter & Debris", TUESDAY_10AM, answer="park")["status"] == "invalid"   # the answer can no longer be given
    assert whole.withdrawn == []


def test_a_broken_adjustment_of_the_second_kind_is_withdrawn_too(pause_lifted):
    broken = artifact()
    broken["services"]["Illegal Parking"]["question"]["choices"]["first"]["log_odds_8h"] = float("nan")
    prototype = engine.Prototype(broken)
    assert any("Illegal Parking" in line for line in prototype.withdrawn)
    assert prototype.estimate("Illegal Parking", TUESDAY_10AM)["chances"] == engine.Prototype(artifact()).estimate("Illegal Parking", TUESDAY_10AM)["without_your_answer"]


# ---------------------------------------------------------------------------
# A request that is already open: a separate answer, from the curves of the issue type and the weekday of filing
# ---------------------------------------------------------------------------

from benchmarks.request_signals.counting import EDGES          # the twenty points of a curve

FRIDAY_NOON = datetime(2026, 11, 13, 12, 0, tzinfo=BOSTON)
NEIGHBORHOODS = ["Dorchester", "Roxbury"]


def steady(rate_closed, rate_exit=0.0):
    """Curves with constant chances per day of closing and of being handed off: the chance from here is then the same at every age."""
    total = rate_closed + rate_exit
    gone = [1.0 - math.exp(-total * t) for t in EDGES]
    return {"closed": [g * rate_closed / total for g in gone], "exits": [g * rate_exit / total for g in gone]}


def two_kinds(share_quick=0.6, quick=2.0, slow=0.005):
    """Most requests close within a day and the rest take many months, as in the City's file: who is still open changes with the wait."""
    return {"closed": [share_quick * (1 - math.exp(-quick * t)) + (1 - share_quick) * (1 - math.exp(-slow * t)) for t in EDGES], "exits": [0.0] * len(EDGES)}


def open_artifact():
    built = artifact()
    built["open_question"] = {"edges_days": [float(e) for e in EDGES], "horizons_days": [1, 3, 7], "neighborhoods": NEIGHBORHOODS,
                              "rescale": {"weekday": {"1": 1.0, "3": 1.0, "7": 0.9}, "weekday_and_neighborhood": {"1": 1.0, "3": 1.0, "7": 1.0}},
                              "minimum_requests_for_a_neighborhood": 50, "checked_for_days_open": [1.0, 30.0], "basis": "invented",
                              "what_the_neighborhood_is_worth": {"better_by_pct": 0.2, "interval_pct": [0.1, 0.3], "requests_moments_scored": 70000}}
    built["services"]["Pothole"]["open"] = {
        "weekday": {str(day): {"cases": 400, **steady(0.10)} for day in range(7)},
        "neighborhood": {"Dorchester": {"4": {"cases": 80, **steady(0.30)}}},              # only Fridays from Dorchester have enough requests
    }
    built["services"]["Litter & Debris"]["open"] = {"weekday": {str(day): {"cases": 9, **two_kinds()} for day in range(7)}, "neighborhood": {}}
    return built


@pytest.fixture()
def opened():
    return engine.Prototype(open_artifact())


def after(days, start=FRIDAY_NOON):
    from datetime import timedelta
    return start + timedelta(days=days)


def test_an_open_request_is_answered_from_where_it_stands(opened):
    out = opened.open_estimate("Pothole", FRIDAY_NOON, now=after(5))
    assert out["status"] == "supported" and out["kind"] == "already open" and out["days_open"] == 5.0
    assert out["chances"]["1 day"] == pytest.approx(1 - math.exp(-0.1), abs=0.001) and out["chances"]["3 days"] == pytest.approx(1 - math.exp(-0.3), abs=0.001)
    assert out["chances"]["7 days"] == pytest.approx(0.9 * (1 - math.exp(-0.7)), abs=0.001)             # times what the last eight weeks showed
    assert out["still_open_at_this_age"] == pytest.approx(math.exp(-0.5), abs=0.001) and out["requests_behind_it"] == 400
    # The middle is read off the same rescaled forecast: 45% by day 7 and 57% by day 10, so half are closed a little after day 8.
    # Read off the unrescaled curve it would be day 6.9, before the 7 days by which the page says 45% are closed.
    assert out["middle_more_days"] == pytest.approx(8.2, abs=0.15) and out["checked"] and out["note"] is None
    assert out["neighborhood_used"] is None and out["without_neighborhood"] == out["chances"]
    assert "not a City of Boston service" in out["notice"]


def test_the_answer_for_a_new_request_is_never_reused(opened):
    out = opened.open_estimate("Litter & Debris", FRIDAY_NOON, now=after(5))
    fresh = opened.estimate("Litter & Debris", FRIDAY_NOON)["without_your_answer"]
    assert out["a_new_request_is_told"]["7 days"] == fresh["7 days"] == 0.93                    # shown only as the figure that does not apply
    assert out["chances"]["7 days"] < 0.05 < fresh["7 days"]                                    # the quick ones are gone: about 0.03 from here
    assert out["chances"]["7 days"] == pytest.approx(0.9 * (1 - math.exp(-0.005 * 7)), abs=0.003)
    assert out["middle_more_days"] is None                                                      # half of them are not closed within any time the curve covers
    assert out["closed_within_30_more_days"] == pytest.approx(0.9 * (1 - math.exp(-0.15)), abs=0.005)        # the 7-day ratio is held beyond 7 days
    assert out["requests_behind_it"] is None                                                    # nine requests on record: the count is not shown


def test_a_neighborhood_is_used_where_enough_requests_stand_behind_it(opened):
    there = opened.open_estimate("Pothole", FRIDAY_NOON, now=after(3), neighborhood="Dorchester")
    assert there["chances"]["1 day"] == pytest.approx(1 - math.exp(-0.3), abs=0.001) and there["without_neighborhood"]["1 day"] == pytest.approx(1 - math.exp(-0.1), abs=0.001)
    assert there["neighborhood_used"] == {"neighborhood": "Dorchester", "changed_the_answer": True, "requests_behind_it": 80, "measured_gain_pct": 0.2, "why_not": None}
    thin = opened.open_estimate("Pothole", FRIDAY_NOON, now=after(3), neighborhood="Roxbury")              # in the list, and no cell with enough requests
    assert thin["chances"] == thin["without_neighborhood"] and not thin["neighborhood_used"]["changed_the_answer"] and "Fewer than 50" in thin["neighborhood_used"]["why_not"]
    other_day = opened.open_estimate("Pothole", after(1), now=after(4), neighborhood="Dorchester")          # filed on a Saturday: no cell for that weekday
    assert other_day["chances"] == other_day["without_neighborhood"] and not other_day["neighborhood_used"]["changed_the_answer"]
    for skipped in (None, "", "skip"):
        assert opened.open_estimate("Pothole", FRIDAY_NOON, now=after(3), neighborhood=skipped)["neighborhood_used"] is None
    assert opened.open_estimate("Pothole", FRIDAY_NOON, now=after(3), neighborhood="Somewhere typed in")["status"] == "invalid"


def test_what_cannot_be_answered_gets_words_and_no_number(opened):
    future = opened.open_estimate("Pothole", after(2), now=FRIDAY_NOON)
    assert future["status"] == "invalid" and "chances" not in future
    just_now = opened.open_estimate("Pothole", FRIDAY_NOON, now=after(0.02))
    assert just_now["status"] == "out_of_range" and "new request" in just_now["message"] and "chances" not in just_now
    too_old = opened.open_estimate("Pothole", FRIDAY_NOON, now=after(85))
    assert too_old["status"] == "out_of_range" and "chances" not in too_old
    outside = opened.open_estimate("Pothole", FRIDAY_NOON, now=after(45))
    assert outside["status"] == "supported" and not outside["checked"] and "outside that range" in outside["note"]
    young = opened.open_estimate("Pothole", FRIDAY_NOON, now=after(0.5))
    assert young["status"] == "supported" and not young["checked"] and young["days_open"] == 0.5
    assert opened.open_estimate("Illegal Graffiti", FRIDAY_NOON, now=after(5))["status"] == "limited"
    assert opened.open_estimate("Snow Plowing", FRIDAY_NOON, now=after(5))["status"] == "unsupported"
    assert opened.open_estimate("Not A Service", FRIDAY_NOON, now=after(5))["status"] == "unknown"
    assert opened.open_estimate("Illegal Parking", FRIDAY_NOON, now=after(5))["status"] == "unavailable"      # supported, and without curves in this build
    old_build = engine.Prototype(artifact())
    assert old_build.open_estimate("Pothole", FRIDAY_NOON, now=after(5))["status"] == "unavailable" and old_build.neighborhoods() == []


def test_a_curve_with_nobody_left_open_gives_no_number(opened):
    built = open_artifact()
    emptied = {"cases": 400, "closed": [1.0] * len(EDGES), "exits": [0.0] * len(EDGES)}
    built["services"]["Pothole"]["open"]["weekday"]["4"] = emptied
    out = engine.Prototype(built).open_estimate("Pothole", FRIDAY_NOON, now=after(5))
    assert out["status"] == "out_of_range" and "chances" not in out


def test_the_filing_time_is_read_on_the_boston_clock_across_a_clock_change(opened):
    before = datetime(2026, 10, 30, 12, 0)                                      # a Friday, no time zone given: Boston wall clock
    now = datetime(2026, 11, 2, 12, 0, tzinfo=BOSTON)                           # the clocks went back on 1 November
    out = opened.open_estimate("Pothole", before, now=now)
    assert out["days_open"] == pytest.approx(3 + 1 / 24, abs=0.01) and out["filed"].startswith("Friday 30 October 2026")
    utc = opened.open_estimate("Pothole", datetime(2026, 11, 13, 17, 0, tzinfo=ZoneInfo("UTC")), now=after(5))
    assert utc["days_open"] == 5.0 and utc["filed"] == "Friday 13 November 2026, 12:00"


def test_chances_from_here_never_fall_as_the_horizon_grows():
    built = open_artifact()
    built["open_question"]["rescale"]["weekday"] = {"1": 1.5, "3": 0.5, "7": 0.5}            # ratios that would put 3 days below 1 day
    out = engine.Prototype(built).open_estimate("Pothole", FRIDAY_NOON, now=after(5))
    values = list(out["chances"].values())
    assert values == sorted(values) and values[0] == pytest.approx(1.5 * (1 - math.exp(-0.1)), abs=0.001) and values[1] == values[0]


def test_the_open_route_takes_a_date_a_time_and_a_listed_neighborhood_and_nothing_else(tmp_path):
    from datetime import timedelta
    from fastapi.testclient import TestClient
    path = tmp_path / "artifact.json"
    path.write_text(json.dumps(open_artifact()), encoding="utf-8")
    client = TestClient(create_app(path))
    assert client.get("/api/options").json()["neighborhoods"] == NEIGHBORHOODS
    five_days_ago = (datetime.now(tz=BOSTON) - timedelta(days=5)).strftime("%Y-%m-%dT%H:%M")
    good = client.get("/api/open", params={"service": "Pothole", "filed": five_days_ago})
    assert good.status_code == 200 and good.headers["cache-control"] == "no-store"
    body = good.json()
    assert body["status"] == "supported" and body["days_open"] == pytest.approx(5.0, abs=0.05) and set(body["chances"]) == {"1 day", "3 days", "7 days"}
    assert client.get("/api/open", params={"service": "Pothole", "filed": five_days_ago, "neighborhood": "Roxbury"}).status_code == 200
    assert client.get("/api/open", params={"service": "Pothole", "filed": five_days_ago, "neighborhood": "12 Any Street"}).status_code == 422
    for bad in ("yesterday", "2026-13-40T99:99", "2026-11-13", "2026-11-13T12:00:00", "2026-11-13T12:00 and more"):
        assert client.get("/api/open", params={"service": "Pothole", "filed": bad}).status_code == 422, bad
    tomorrow = (datetime.now(tz=BOSTON) + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M")
    assert client.get("/api/open", params={"service": "Pothole", "filed": tomorrow}).status_code == 422
    assert client.get("/api/open", params={"service": "Pothole"}).status_code == 422                     # the filing time is required
    assert client.get("/api/open", params={"service": "Not A Service", "filed": five_days_ago}).status_code == 404
    assert client.get("/api/open", params={"service": "Snow Plowing", "filed": five_days_ago}).json()["status"] == "unsupported"
    assert client.post("/api/open", json={"service": "Pothole", "filed": five_days_ago}).status_code == 405


def test_the_page_keeps_a_new_request_and_an_open_one_apart(client):
    html = client.get("/").text
    assert 'id="mode-new"' in html and 'id="mode-open"' in html and 'id="result"' in html and 'id="open-result"' in html
    assert '<label for="filed-date">' in html and '<label for="filed-time">' in html and '<label for="neighborhood">' in html
    assert 'type="date"' in html and 'type="time"' in html
    assert "does not apply to yours" in html                                                   # the new-request figure is named as the wrong one
    assert "case number" in html                                                               # and says what is not asked for
