"""A request that is already open: the contract's rules and words, and the method behind its numbers, as the product uses them.

``b311/open_screens.py``           the research's contract as code, version 0.4.2, copied unchanged. The sentences were
                                   scored by calling it, so a change here would show what nobody scored.
``b311/open_method.py``            the research's remaining-time method, copied unchanged. It counts its numbers from the
                                   City's file once a day, and the bundle carries them.
``b311/serving/open_contract.py``  how the product applies the contract: which screen a request gets, and what stands around
                                   the contract's words. Each of its rules has a test named after it.
``b311/serving/remaining.py``      joins the two for one request, and decides the moment its age is counted to.
``b311/serving/lookup.py``         rules 1 to 3, which are decided before any curve is read.

Everything runs on invented requests. ``tests/data/open_request_cases.json`` comes from the research too: 91 invented
requests, the invented numbers they are read from, and the screen each must get.
"""

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from b311 import open_method, open_screens
from b311.bundle import load_bundle
from b311.open_method import OpenMethod, Reading
from b311.release import build_bundle
from b311.serving import display, open_contract as contract
from b311.serving.lookup import answer_described, answer_open, source_block
from b311.serving.predictor import Predictor
from b311.serving.remaining import elapsed_days, open_request
from tests.resident_world import resident_bundle, resident_cases

T = pd.Timestamp
NOW = T("2026-12-10 13:00")
UNCHECKED = {"id": "a-method", "validated": False, "label": "a method"}
CHECKED = {"id": "checked", "validated": True, "label": None}
WEEKLY_LINE = "About 3 in 10 similar requests that were still open this long were closed within the next week."
DONE = "Closed means the City has ended the case. It does not always mean the work was done."
READING = Reading(age=9.2, still_open=0.31, closed_by_now=0.62, stayed_open=4000.0, days_on_record=400.0, week=0.28)
SHARED = json.loads((Path(__file__).resolve().parent / "data" / "open_request_cases.json").read_text(encoding="utf-8"))


def given(**changes):
    read = {name: changes.pop(name) for name in list(changes) if name in Reading._fields}
    base = dict(status_line="Open for 9 days", method=UNCHECKED)
    base.update(changes)
    return contract.answer(READING._replace(**read), **base)


def above_the_fold(answer):
    """Every word of the default screen, as one string: the page adds the issue type, the reference and one button."""
    steps = answer["steps"] or {"intro": "", "quotes": []}
    return " ".join(part for part in [answer["status_line"] or "", answer["headline"], *answer["sentences"], *answer["caveats"], steps["intro"], *steps["quotes"]] if part)


def folded(answer):
    """The sentences under "More details", in order."""
    return [block["text"] for block in answer["details"] if block["type"] == "text"]


def screen(answer):
    return answer["contract"]["rule"], answer["contract"]["screen"]


class TestTheScoredWordsAreTheShownWords:
    @pytest.mark.parametrize("module,digest", [(open_screens, "7be9e1dd64f6c5c80bb8c9fcb747bf7671f629da569da7e083fb5dec4d8c1efb"),
                                               (open_method, "23c1d9a15e25927bdb507fed4f5b034e684fbe1f07e6e4b05ec81babe3bea37d")])
    def test_the_contract_and_the_method_are_exact_copies_of_what_was_scored(self, module, digest):
        # benchmarks/request_signals/ on research/request-signals at f44cf1a. A new version means new copies and new hashes here, never an edit of a copy.
        copied = Path(module.__file__).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(copied).hexdigest() == digest and open_screens.VERSION == contract.VERSION == "0.4.2"

    @pytest.mark.parametrize("case", SHARED["cases"], ids=[case["name"] for case in SHARED["cases"]])
    def test_the_research_s_own_requests_get_the_same_words_from_the_product(self, case):
        method, theirs, situation = OpenMethod(SHARED["numbers"]), case["screen"], case["situation"]
        filed, known = (pd.Timestamp(case[name]).tz_convert("America/New_York").to_pydatetime() for name in ("filed_at", "known_open_at"))
        assert method.screen(case["service"], filed, known, **situation) == theirs, "the copy answers as it did there"
        if theirs["rule"] < 4 or not situation.get("may_compare", True):
            return                                          # closed, too old, no forecast, or a season: decided and worded elsewhere (lookup.py, SEASONAL_PRIMARY)
        if theirs["rule"] == 10:
            again = contract.reopened(status_line="x", method=UNCHECKED)
            assert (again["headline"], again["sentences"], folded(again)) == (theirs["primary"], [theirs["explanation"]], theirs["details"]) and again["contract"]["rule"] == 10
            return
        mine = contract.answer(method.read(case["service"], filed, known), status_line="x", method=UNCHECKED, withheld=bool(situation.get("estimate_paused")))
        assert mine["contract"]["rule"] == theirs["rule"]
        if theirs["rule"] > 4:
            assert mine["headline"] == theirs["primary"] and mine["sentences"] == [line for line in (theirs["weekly"], theirs["explanation"]) if line]
            assert [line for line in folded(mine) if line not in (contract.WHY["withheld"],)] == theirs["details"], "the same lines under More details, in the same order"


# ---------------------------------------------------------------------------
# Which screen a request gets
# ---------------------------------------------------------------------------

class TestTheRulesInOrder:
    def test_rule_4_a_request_reported_within_the_last_hour_is_a_new_request(self):
        new = display.new_request_answer({"closed_within": [{"days": 7, "probability": 0.62}], "typical_days": 5.0, "range_days": {"low": 1.0, "high": None},
                                          "longest_horizon_days": 7}, "supported", show=display.DURATION)
        answer = given(age=0.01, status_line="Open for less than a day", new_request_answer=new)
        assert screen(answer) == (4, "just_filed") and answer["headline"] == "About 5 days" and answer["status_line"] == "Open for less than a day"
        assert answer["sentences"] == [display.TYPICAL_MEANS, DONE]
        assert folded(answer)[0] == contract.JUST_FILED_SENTENCE and answer["details"][-1] == display.METHOD_LINK
        without = given(age=0.01, status_line="Open for less than a day")
        assert screen(without) == (4, "too_early") and without["headline"] == "It is too early to compare this request with others."
        no_estimate = given(age=0.01, new_request_answer=display.no_estimate_answer("too_few"))
        assert screen(no_estimate) == (4, "too_early"), "an issue type without an estimate for new requests has nothing to show here either"

    @pytest.mark.parametrize("typical,meaning", [
        (0.03, display.UNDER_AN_HOUR_MEANS), (1 / 24, display.TYPICAL_MEANS), (0.6, display.TYPICAL_MEANS),
    ])
    def test_just_filed_duration_keeps_its_interpretation_and_explains_the_rule_once(self, typical, meaning):
        filing = display.new_request_answer({"closed_within": [{"days": 1, "probability": 0.7}], "typical_days": typical},
                                            "supported", show=display.DURATION)
        answer = given(age=0.02, new_request_answer=filing, record_lines=["Entered by hand."])
        assert screen(answer) == (4, "just_filed")
        assert answer["shown"] == filing["shown"] and answer["headline"] == filing["headline"]
        assert answer["sentences"] == filing["sentences"] == [meaning, DONE]
        assert contract.JUST_FILED_SENTENCE not in above_the_fold(answer)
        assert folded(answer).count(contract.JUST_FILED_SENTENCE) == 1 and "Entered by hand." in folded(answer)
        assert contract.JUST_FILED_SENTENCE not in folded(filing) and answer["details"][-1] == display.METHOD_LINK

    def test_just_filed_frequency_keeps_the_reason_visible(self):
        filing = display.new_request_answer({"closed_within": [{"days": 7, "probability": 0.63}]}, "supported", show=display.SHARE)
        answer = given(age=0.02, new_request_answer=filing)
        assert screen(answer) == (4, "just_filed") and answer["stated"] == filing["stated"]
        assert answer["sentences"] == [contract.JUST_FILED_SENTENCE, DONE]
        assert contract.JUST_FILED_SENTENCE not in folded(answer)

    def test_rule_5_beyond_30_days_the_primary_answer_alone(self):
        answer = given(age=45.0, status_line="Open for 45 days", still_open=0.4, closed_by_now=0.55)
        assert screen(answer) == (5, "primary_only") and answer["headline"] == "This is taking longer than usual."
        assert answer["sentences"] == [] and answer["steps"] is None and answer["caveats"] == []
        assert folded(answer)[1] == "We have not checked our estimates for requests open more than 30 days."

    def test_rule_5_a_wait_beyond_30_days_that_is_also_much_longer_than_usual_gets_the_honest_explanation(self):
        answer = given(age=45.0, status_line="Open for 45 days", still_open=0.15, closed_by_now=0.8)
        assert screen(answer) == (6, "unusual_wait") and answer["headline"] == "This has been open much longer than usual."
        assert answer["sentences"] == [open_screens.UNUSUAL_WHY] and answer["steps"]["quotes"] == list(contract.CITY_QUOTES)

    def test_rule_6_an_unusually_long_wait_gets_an_explanation_and_next_steps_and_no_number(self):
        answer = given(still_open=0.2, closed_by_now=0.75)
        assert screen(answer) == (6, "unusual_wait") and answer["tone"] == "much_longer"
        assert answer["headline"] == "This has been open much longer than usual."
        assert answer["sentences"] == ["Our estimates for waits this long have not been reliable, so we do not show one."]
        assert answer["steps"] == {"intro": contract.CITY_STEPS_INTRO, "quotes": list(contract.CITY_QUOTES), "source": {"label": "Boston 311 on boston.gov", "url": contract.CITY_PAGE}}
        own_words = " ".join([answer["headline"], *answer["sentences"], *answer["caveats"]])       # the City's quoted hours say "seven days a week"
        assert not re.search(r"\d+ in 10|week|month", own_words), "no number and no forecast"
        assert screen(given(still_open=0.2001)) == (9, "weekly_estimate"), "just above one in five there is an estimate"

    def test_rule_7_too_few_earlier_requests_waited_this_long(self):
        answer = given(stayed_open=99.0)
        assert screen(answer) == (7, "primary_only") and answer["sentences"] == [] and folded(answer)[1] == "Too few similar requests have waited this long to estimate from."
        assert screen(given(stayed_open=100.0)) == (9, "weekly_estimate")

    def test_rule_8_an_issue_type_new_on_record_gets_the_primary_answer_alone(self):
        answer = given(days_on_record=41.9)
        assert screen(answer) == (8, "primary_only") and answer["sentences"] == []
        assert folded(answer)[1] == "This kind of request is new in the City's current system, so we cannot estimate it yet."
        assert screen(given(days_on_record=42.0)) == (9, "weekly_estimate")

    def test_a_request_open_less_than_a_day_gets_the_weekly_estimate_too_from_one_hour_on(self):
        assert given(age=1.0 / 24.0, still_open=0.9, week=0.93)["sentences"] == [
            "About 9 in 10 similar requests that were still open this long were closed within the next week."]
        assert screen(given(age=0.0416, still_open=0.9))[0] == 4

    def test_rule_9_the_primary_answer_and_one_weekly_estimate(self):
        answer = given()
        assert screen(answer) == (9, "weekly_estimate") and answer["status_line"] == "Open for 9 days"
        assert answer["headline"] == "This is taking longer than usual." and answer["sentences"] == [WEEKLY_LINE] and answer["steps"] is None
        assert answer["stated"] == {"text": "about 3 in 10", "within_days": 7, "low_share": 0.25, "high_share": 1.0}, "the highest wording at this age stands for everything above it too"
        assert answer["shown"] is None, "no duration"

    def test_the_rules_are_tried_in_the_contract_s_order(self):
        assert screen(given(age=45.0, stayed_open=10.0, still_open=0.4))[0] == 5
        assert screen(given(age=12.0, stayed_open=10.0, still_open=0.01))[0] == 6, "the unusual wait comes before too little history"
        assert screen(given(age=0.5, stayed_open=10.0, still_open=0.4, days_on_record=10.0))[0] == 7
        assert screen(given(age=0.0, stayed_open=10.0, still_open=1.0))[0] == 4

    def test_only_rule_4_ever_uses_the_answer_for_a_new_request(self):
        def never(name):
            raise AssertionError("the answer for a new request was built for a request that is not new")
        new = display.new_request_answer({"closed_within": [{"days": 7, "probability": 0.62}], "typical_days": None, "range_days": {}, "longest_horizon_days": 7}, "supported", show=display.SHARE)
        for changes in (dict(), dict(age=0.5), dict(age=45.0), dict(still_open=0.1), dict(stayed_open=10.0), dict(days_on_record=3.0)):
            answer = given(new_request_answer=new, **changes)
            assert answer["headline"] != new["headline"] and "new request" not in str(answer).lower()
        method, service = OpenMethod(SHARED["numbers"]), "Invented quick"
        now = T("2027-01-20 14:00")
        def ask(opened, known, asked=None):
            return open_request(method, service, opened, known, status_line="x", asked_at=asked, new_answer_for=never)
        ask(now - pd.Timedelta(days=3), now)
        # Minutes old when the City's file was written, and hours old when somebody asks: it is not a new request any more.
        later = ask(now - pd.Timedelta(hours=6), now - pd.Timedelta(hours=5, minutes=30), now)
        assert later["reason"] == "status_too_early" and "numbers" not in later
        contradictory = ask(now - pd.Timedelta(hours=2), now - pd.Timedelta(hours=3), now)
        assert contradictory["reason"] == "inconsistent_status" and "numbers" not in contradictory
        with pytest.raises(AssertionError):
            ask(now - pd.Timedelta(minutes=20), now)


class TestTheDefaultScreen:
    """What the owner asked for on 24 December 2026: one primary answer, one weekly estimate where supported, and nothing else."""

    EVERY = (dict(), dict(still_open=0.8, closed_by_now=0.1), dict(still_open=0.1), dict(age=45.0), dict(age=45.0, still_open=0.1), dict(age=0.5),
             dict(stayed_open=10.0), dict(days_on_record=10.0), dict(week=0.7), dict(week=0.02), dict(withheld=True))

    @pytest.mark.parametrize("changes", EVERY)
    def test_it_holds_no_number_of_days_to_go_no_month_and_no_second_share(self, changes):
        answer = given(**changes)
        shown = above_the_fold(answer)
        assert "more day" not in shown and "more week" not in shown and "month" not in str(answer) and "%" not in shown and "closed by now" not in shown
        assert len(re.findall(r"in 10|very few", shown.lower())) <= 1, shown
        assert answer["shown"] is None

    @pytest.mark.parametrize("changes", EVERY)
    def test_nothing_folded_repeats_a_sentence_of_the_default_screen(self, changes):
        answer = given(**changes)
        shown = above_the_fold(answer)
        for line in folded(answer):
            assert line not in shown and not set(re.split(r"(?<=[.])\s", line)) & set(answer["sentences"]), line

    @pytest.mark.parametrize("changes", EVERY)
    def test_no_answer_promises_blames_or_tells_a_resident_to_escalate(self, changes):
        text = str(given(**changes)).lower()
        for word in ("will be closed", "we promise", "guarantee", "negligen", "fault", "escalate", "complain", "you should", "you must", "delay is", "because the city failed"):
            assert word not in text, word

    def test_under_more_details_each_thing_is_said_once_and_in_the_contract_s_order(self):
        record = ["It was reported on Monday, December 1.", "The file is current to Dec 10, 8:30 AM."]
        assert folded(given(record_lines=record)) == ["About 6 in 10 requests of this kind are closed by now.",
                                                      "This is counted from past requests of the same kind. It is not a promise by the City.", DONE, *record]
        assert given()["details"][-1] == display.METHOD_LINK, "and last the way to how it is made"
        assert folded(given(still_open=0.1, closed_by_now=0.88, record_lines=record)) == ["About 9 in 10 requests of this kind are closed by now.", DONE, *record], "no estimate, so nothing about one"

    def test_a_figure_from_a_method_not_yet_checked_on_new_requests_says_so_beside_it(self):
        assert given()["caveats"] == ["Preview: checked on past requests only, not yet on new ones."]
        assert given(method=CHECKED)["caveats"] == [] and given(method=CHECKED)["method"]["validated"] is True
        assert given(still_open=0.1)["caveats"] == [], "where no figure is shown there is nothing to qualify"

    def test_the_estimate_is_withheld_while_the_method_runs_too_high(self):
        withheld = given(withheld=True)
        assert screen(withheld) == (9, "primary_only") and withheld["sentences"] == [] and contract.WHY["withheld"] in folded(withheld)
        uncounted = given(week=None)
        assert screen(uncounted) == (9, "primary_only") and contract.WHY["not_counted"] in folded(uncounted)


class TestTheWordsThatWereScored:
    @pytest.mark.parametrize("share,tone,line", [
        (1.0, "usual", "This is a usual wait for this kind of request."), (0.5001, "usual", "This is a usual wait for this kind of request."),
        (0.5, "longer", "This is taking longer than usual."), (0.2001, "longer", "This is taking longer than usual."),
        (0.2, "much_longer", "This has been open much longer than usual."), (0.0, "much_longer", "This has been open much longer than usual."),
    ])
    def test_the_three_primary_answers(self, share, tone, line):
        answer = given(still_open=share)
        assert (answer["tone"], answer["headline"]) == (tone, line)

    @pytest.mark.parametrize("age,chance,words", [
        (9.0, 0.0499, "Very few"), (9.0, 0.05, "About 1 in 10"), (9.0, 0.15, "About 2 in 10"), (9.0, 0.28, "About 3 in 10"), (9.0, 0.95, "About 3 in 10"),
        (3.0, 0.55, "About 6 in 10"), (3.0, 0.9, "About 6 in 10"), (3.001, 0.55, "About 3 in 10"), (1.0, 0.9, "About 6 in 10"), (0.99, 0.9, "About 9 in 10"), (0.5, 0.99, "About 9 in 10"),
    ])
    def test_the_weekly_sentence_and_the_highest_wording_at_each_age(self, age, chance, words):
        assert given(age=age, week=chance)["sentences"] == [f"{words} similar requests that were still open this long were closed within the next week."]

    @pytest.mark.parametrize("age,p,expected", [
        (0.5, 0.99, (0.85, 0.95)), (2.0, 0.90, (0.55, 0.65)), (8.0, 0.80, (0.25, 0.35)),
        (2.0, 0.049, (0.0, 0.05)), (1.0, 0.05, (0.05, 0.15)),
    ])
    def test_observed_frequency_is_graded_without_an_age_cap(self, age, p, expected):
        stated = given(age=age, week=p)["stated"]
        assert contract._observed_weekly_band(stated["text"]) == expected
        assert stated["low_share"] <= p <= stated["high_share"], "keep the original forecast mapping"
        if age == 8.0:
            low, high = contract._observed_weekly_band(stated["text"])
            assert stated["high_share"] == 1.0 and not (low <= 0.8 < high)
        with pytest.raises(ValueError):
            contract._observed_weekly_band("unknown")

    def test_every_worded_chance_lies_in_the_range_its_words_stand_for(self):
        for age in (0.5, 2.0, 9.0):
            for step in range(0, 1001):
                words, low, high = contract.estimate_words(step / 1000.0, age)
                assert low - 1e-12 <= step / 1000.0 <= high + 1e-12, (age, step, words, low, high)

    def test_the_city_s_words_are_quoted_exactly_and_linked_to_its_page(self):
        # Read on 24 December 2026 from https://www.boston.gov/departments/boston-311. The first quote is the start of a longer sentence.
        assert contract.CITY_QUOTES == ("Contact us by calling 3-1-1 or 617-635-4500",
                                        "The 311 Constituent Service Center is open 24 hours a day, seven days a week, and 365 days a year.")
        assert contract.CITY_PAGE == "https://www.boston.gov/departments/boston-311"


class TestTheStatusLine:
    @pytest.mark.parametrize("opened,now,line", [
        ("2026-12-10 11:00", "2026-12-10 13:00", "Open for less than a day"), ("2026-12-09 14:00", "2026-12-10 13:00", "Open for less than a day"),
        ("2026-12-09 10:00", "2026-12-10 13:00", "Open for 1 day"), ("2026-12-08 23:30", "2026-12-10 13:00", "Open for 1 day"),
        ("2026-12-01 23:30", "2026-12-10 00:10", "Open for 8 days"),
    ])
    def test_days_use_elapsed_time_just_like_the_estimate(self, opened, now, line):
        opened, now = T(opened), T(now)
        assert contract.status_line(opened, now, elapsed_days(opened, now)) == line

    def test_an_older_status_says_which_day_it_is_for_and_counts_to_that_day(self):
        opened, file_day, now = T("2026-12-01 10:00"), T("2026-12-07 08:30"), T("2026-12-10 13:00")
        assert contract.status_line(opened, file_day, elapsed_days(opened, file_day), as_of=True, now=now) == "Open as of December 7"
        assert contract.status_line(T("2025-12-30 10:00"), T("2025-12-31 08:30"), 0.9, as_of=True, now=T("2026-01-02")) == "Open as of December 31, 2025"


class TestAnIssueTypeThatDependsOnTheTimeOfYear:
    """Section 10 of the contract: graffiti removal pauses from mid-November to the end of March, and the curves do not know it."""

    @pytest.mark.parametrize("opened,asked,expected", [
        ("2026-07-01", "2026-07-10", contract.NO_ESTIMATE),          # summer: the wait may be compared, and nothing is estimated
        ("2026-11-01", "2026-11-14", contract.NO_ESTIMATE),          # the day before the pause
        ("2026-11-01", "2026-11-15", contract.NO_COMPARISON),        # the pause has begun while the request waits
        ("2026-12-01", "2026-12-10", contract.NO_COMPARISON),
        ("2027-03-31", "2027-03-31", contract.NO_COMPARISON),        # its last day
        ("2027-03-30", "2027-04-05", contract.NO_COMPARISON),        # asked after the pause, about a wait that began inside it
        ("2027-04-01", "2027-04-05", contract.NO_ESTIMATE),
        ("2025-11-01", "2026-04-15", contract.NO_COMPARISON),        # a wait that ran over the whole pause
        ("2026-04-01", "2026-11-14", contract.NO_ESTIMATE),          # the whole season between two pauses
    ])
    def test_which_part_is_left_out_follows_the_days_the_request_has_waited(self, opened, asked, expected):
        assert contract.left_out("Illegal Graffiti", T(opened).date(), T(asked).date()) == expected

    def test_no_other_issue_type_is_touched(self):
        assert contract.left_out("Pothole", T("2026-12-01").date(), T("2026-12-10").date()) is None
        assert list(contract.SEASONAL_TYPES) == ["Illegal Graffiti"], "the contract names one issue type. Another needs the research's word"

    def test_inside_the_pause_there_is_no_primary_answer_about_the_wait(self):
        answer = given(leave_out=contract.NO_COMPARISON)
        assert screen(answer) == (0, "issue_type") and answer["headline"] == contract.SEASONAL_PRIMARY and answer["sentences"] == [] and answer["tone"] == "none"
        for never in ("closed by now", "usual", "week", "in 10"):
            assert never not in str(answer).replace(contract.WHY["seasonal"], ""), never

    def test_outside_the_pause_the_primary_answer_stands_alone(self):
        answer = given(leave_out=contract.NO_ESTIMATE)
        assert screen(answer) == (0, "primary_only") and answer["sentences"] == [] and contract.WHY["seasonal"] in folded(answer)
        for rule_out in (dict(age=45.0), dict(stayed_open=10.0), dict(still_open=0.1)):
            assert screen(given(leave_out=contract.NO_ESTIMATE, **rule_out)) == (0, "primary_only"), "it decides before the rules about long, unusual and thin waits"
        assert given(age=0.01, leave_out=contract.NO_COMPARISON)["contract"]["rule"] == 4, "a request less than an hour old is still a new one"
        with pytest.raises(ValueError):
            given(leave_out="everything")


class TestWhatIsCounted:
    def test_an_answer_is_counted_by_the_rule_that_decided_and_the_screen_and_by_nothing_about_the_request(self):
        assert contract.counter_names(given()) == ["open_rule_9", "open_screen_weekly_estimate"]
        assert contract.counter_names(given(still_open=0.1)) == ["open_rule_6", "open_screen_unusual_wait"]
        assert contract.counter_names(contract.tag(display.no_estimate_answer("data_too_old"), 2, contract.OUT_OF_DATE)) == ["open_rule_2", "open_screen_data_out_of_date"]
        assert contract.counter_names(contract.tag(display.lookup_miss_answer("not_found"), None, contract.NOT_FOUND)) == ["open_screen_not_found"]
        assert contract.counter_names(display.no_estimate_answer("not_switched_on")) == [], "no rule was reached, so nothing is counted"
        for name in contract.counter_names(given()):
            assert re.fullmatch(r"[a-z0-9_]+", name)

    def test_every_rule_and_every_screen_has_a_name(self):
        assert sorted(contract.RULES) == list(range(0, 11)) and len(set(contract.SCREENS)) == len(contract.SCREENS)
        with pytest.raises(ValueError):
            contract.tag({}, 1, "a screen nobody knows")


# ---------------------------------------------------------------------------
# The method, in the bundle and in the service
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def world(tmp_path_factory):
    folder = tmp_path_factory.mktemp("invented-city")
    cases = resident_cases(folder / "raw", NOW)
    resident_bundle(folder / "bundle", cases, NOW)
    return folder, cases


@pytest.fixture(scope="module")
def predictor(world):
    return Predictor(load_bundle(world[0] / "bundle"))


@pytest.fixture(scope="module")
def method(predictor):
    return OpenMethod(predictor.bundle.open_requests)


class TestTheMethodInTheProduct:
    def ask(self, method, service, ago, **more):
        return open_request(method, service, NOW - ago, NOW, status_line="Open for some days", **more)

    def test_its_numbers_can_reach_no_public_release(self, world, predictor, tmp_path):
        # They hold curves for small groups of requests. A build leaves them out unless it is asked, and the publisher refuses a bundle that has them.
        from b311.ops import publish
        plain = build_bundle(world[1], tmp_path / "plain", model_version="invented-city", recipe="curve_daily_time_slot", as_of_time=predictor.bundle.data_cutoff)
        assert "open_requests.json" not in plain["files"] and not (tmp_path / "plain" / "open_requests.json").exists()
        with pytest.raises(ValueError, match="unexpected file in bundle: open_requests.json"):
            publish.pack(predictor.bundle.folder)
        with pytest.raises(ValueError):
            publish.publish(predictor.bundle.folder, tmp_path / "out", b"a key")
        assert not list((tmp_path / "out").glob("*")), "and nothing was written to the publish folder"

    def test_the_build_counts_them_for_the_types_that_get_a_forecast(self, predictor, method):
        supported = {entry["name"] for entry in predictor.bundle.options["services"] if entry["status"] == "supported"}
        assert set(method.types) == supported and "Illegal Graffiti" not in supported and "open_requests.json" in predictor.bundle.manifest["files"]
        assert method.validated is False and method.counted_to == predictor.bundle.data_cutoff.strftime("%Y-%m-%d %H:%M"), "counted to the same moment as everything else in the bundle"

    def test_its_chances_are_what_the_invented_requests_really_do(self, method):
        # The invented city says how its requests behave, so the truth can be simulated: potholes still open after so many days, closed within seven more.
        rng = np.random.default_rng(311)
        n = 300_000
        draw = rng.random(n)
        closes = np.select([draw < 0.50, draw < 0.72, draw < 0.78], [rng.uniform(1, 7, n), rng.uniform(7, 24, n), rng.uniform(2 / 24, 2, n)], default=np.inf)
        handed = np.where((draw >= 0.78) & (draw < 0.85), rng.uniform(2 / 24, 3, n), np.inf)
        ends = np.minimum(closes, handed)
        for age in (2.0, 5.0, 9.0, 14.0):
            still = ends > age
            truth = float((still & (closes <= age + 7.0)).sum() / still.sum())
            read = method.read("Pothole", (NOW - pd.Timedelta(days=age)).to_pydatetime(), NOW.to_pydatetime())
            assert read.week == pytest.approx(truth, abs=0.12), (age, read.week, truth)
            assert read.still_open == pytest.approx(float(still.mean()), abs=0.05)

    def test_which_figures_an_answer_holds_follows_the_screen(self, method):
        usual = self.ask(method, "Pothole", pd.Timedelta(days=2))
        week = method.read("Pothole", (NOW - pd.Timedelta(days=2)).to_pydatetime(), NOW.to_pydatetime()).week
        assert screen(usual) == (9, "weekly_estimate") and usual["headline"] == "This is a usual wait for this kind of request."
        assert usual["numbers"] == {"age_days": 2.0} and usual["sentences"] == [open_screens.weekly_sentence(week, 2.0)]
        for service, ago, rule in (("Illegal Parking", pd.Timedelta(days=2), 6), ("Sidewalk Repair", pd.Timedelta(days=40), 5), ("Abandoned Vehicles", pd.Timedelta(days=5), 8)):
            answer = self.ask(method, service, ago)
            assert answer["contract"]["rule"] == rule and set(answer["numbers"]) == {"age_days"}, "no figure is left in the answer for someone to read"

    @pytest.mark.parametrize("days", [1 / 24, 1, 2, 7, 29, 40])
    def test_no_effective_count_or_uncapped_chance_is_returned(self, method, days):
        answer = self.ask(method, "Pothole", pd.Timedelta(days=days))
        assert set(answer["numbers"]) == {"age_days"}
        assert not {"still_open", "stayed_open", "week", "closed_by_now"} & set(answer)

    def test_a_status_from_an_older_file_is_read_at_the_age_it_had_then(self, method):
        opened, file_time = NOW - pd.Timedelta(days=9), NOW - pd.Timedelta(days=3)
        answer = open_request(method, "Pothole", opened, file_time, status_line="x", asked_at=NOW)
        week = method.read("Pothole", opened.to_pydatetime(), file_time.to_pydatetime()).week
        assert answer["numbers"]["age_days"] == 6.0 and answer["sentences"] == [open_screens.weekly_sentence(week, 6.0)]

    def test_elapsed_time_is_measured_on_the_clock_that_never_jumps(self):
        # The clocks go back on 1 November 2026: that day has 25 hours. A wall-clock subtraction would say exactly two days.
        assert elapsed_days(T("2026-10-31 12:00"), T("2026-11-02 12:00")) == pytest.approx(2 + 1 / 24)
        assert elapsed_days(T("2026-03-07 12:00"), T("2026-03-09 12:00")) == pytest.approx(2 - 1 / 24), "and forward on 8 March: 23 hours"

    def test_an_issue_type_the_contract_leaves_out_gets_no_figure_even_when_the_product_forecasts_it(self, method, monkeypatch):
        # Today the product gives Illegal Graffiti no forecast at all, so rule 3 answers first. This is the day after that changes:
        # an issue type with curves of its own, named by the contract as one whose wait depends on the time of year.
        monkeypatch.setitem(contract.SEASONAL_TYPES, "Pothole", ((11, 15), (3, 31)))
        winter = self.ask(method, "Pothole", pd.Timedelta(days=2))
        assert screen(winter) == (0, "issue_type")
        assert winter["numbers"] == {"age_days": 2.0}

    def test_with_the_part_switched_off_there_is_no_estimate_and_no_rule_was_reached(self):
        answer = open_request(None, "Pothole", NOW - pd.Timedelta(days=2), NOW, status_line="Open for 2 days")
        assert answer["kind"] == "no_estimate" and answer["reason"] == "not_switched_on" and "contract" not in answer

    def test_a_fault_in_this_part_costs_nobody_the_day_s_estimates_for_new_requests(self, world, tmp_path, monkeypatch):
        def broken(*args, **more):
            raise RuntimeError("something about one request, which must not reach the bundle")
        monkeypatch.setattr(open_method, "build", broken)
        manifest = resident_bundle(tmp_path / "bundle", world[1], NOW)
        assert manifest["provenance"]["open_requests"] == "not built: RuntimeError" and "open_requests.json" not in manifest["files"]
        without = load_bundle(tmp_path / "bundle")
        assert without.open_requests is None and Predictor(without).predict("Pothole", None, NOW)["estimate"] is not None


class TestWhatIsDecidedBeforeAnyCurveIsRead:
    def answer(self, predictor, method, service, hours_old):
        return answer_open(service, NOW - pd.Timedelta(days=2), NOW, status_line="Open for 2 days", services=predictor.services, method=method,
                           source=source_block(NOW - pd.Timedelta(hours=hours_old), NOW))

    def test_rule_2_records_past_the_freshness_limit_give_no_estimate_whatever_the_request(self, predictor, method):
        answer = self.answer(predictor, method, "Pothole", 100)
        assert screen(answer) == (2, "data_out_of_date") and answer["headline"] == "Our copy of the City's records is out of date, so we cannot estimate this request right now."
        assert answer["sentences"] == [] and answer["status_line"] == "Open for 2 days"

    def test_rule_3_an_issue_type_without_a_forecast_gets_one_sentence_that_says_why(self, predictor, method):
        for service, reason in (("Illegal Graffiti", "too_new"), ("Bridge Maintenance", "too_few")):
            answer = self.answer(predictor, method, service, 5)
            assert screen(answer) == (3, "issue_type") and answer["reason"] == reason and answer["sentences"] == []


    def test_rule_10_a_reopened_request_is_told_so_and_neither_compared_nor_estimated(self, predictor, method):
        for as_of, line in ((False, "Open again"), (True, "Open as of December 7")):
            answer = answer_open("Pothole", NOW - pd.Timedelta(days=20), NOW, status_line=contract.reopened_status_line(T("2026-12-07"), as_of=as_of, now=NOW),
                                 services=predictor.services, method=method, source=source_block(NOW - pd.Timedelta(hours=5), NOW), reopened=True)
            assert screen(answer) == (10, "reopened") and answer["status_line"] == line and answer["headline"] == "The City closed this request and later opened it again."
            assert answer["sentences"] == ["Our comparisons count from the day a request was first filed, so they do not fit a request that was closed in between."]
            assert answer["steps"]["quotes"] == list(contract.CITY_QUOTES) and "numbers" not in answer and "in 10" not in str(answer)


class TestARequestDescribedByHand:
    @pytest.fixture
    def describe(self, predictor, method):
        return lambda service, day, now=NOW, **more: answer_described(service, T(day), now, services=predictor.services, method=method, data_cutoff=predictor.bundle.data_cutoff, **more)

    def test_it_says_that_its_status_was_not_checked(self, describe):
        body = describe("Pothole", "2026-12-04")
        assert body["result"] == "described" and body["answer"]["status_line"] == "Open since December 4" and "numbers" not in body["answer"]
        assert "You told us it was reported on Friday, December 4. We did not check the City's records for this request." in folded(body["answer"])
        assert body["next"] == {"label": "Track your request with Boston 311", "url": "https://311.boston.gov/"}

    def test_with_a_time_the_contract_s_rules_apply_from_the_first_hour_on(self, describe):
        five_hours = describe("Missed Waste Pick-up", "2026-12-10", at_time=(8, 0))
        assert screen(five_hours["answer"]) == (9, "weekly_estimate") and five_hours["answer"]["status_line"] == "Open for less than a day" and five_hours["answer"]["numbers"]["age_days"] == 0.208
        late_yesterday = describe("Missed Waste Pick-up", "2026-12-09", at_time=(20, 0))
        assert late_yesterday["answer"]["status_line"] == "Open for less than a day" and late_yesterday["answer"]["headline"] == "This is a usual wait for this kind of request."
        early_yesterday = describe("Missed Waste Pick-up", "2026-12-09", at_time=(2, 0))
        assert early_yesterday["answer"]["status_line"] == "Open for 1 day" and early_yesterday["answer"]["headline"] == "This is taking longer than usual.", "the hour changes the answer"

    def test_without_a_time_today_and_yesterday_get_only_what_holds_at_every_hour(self, describe):
        def never(name):
            raise AssertionError("the answer for a new request was built for a request that may be hours old")
        today = describe("Sidewalk Repair", "2026-12-10", new_answer_for=never)
        assert today["answer"]["headline"] == contract.UNKNOWN_TIME_PRIMARY
        assert today["alternative"]["action"] == "time", "it may be less than an hour old"
        slow = describe("Sidewalk Repair", "2026-12-09", new_answer_for=never)
        assert slow["answer"]["headline"] == "This is a usual wait for this kind of request."
        assert slow["answer"]["status_line"] == "Open since yesterday"
        assert slow["answer"]["sentences"] == ["Very few similar requests that were still open this long were closed within the next week."]
        assert slow["alternative"] is None
        differs = describe("Missed Waste Pick-up", "2026-12-09", new_answer_for=never)
        assert differs["answer"]["contract"]["screen"] == "too_early" and differs["answer"]["headline"] == contract.UNKNOWN_TIME_PRIMARY
        assert differs["alternative"] == {"label": "Add the time you filed", "action": "time"} and contract.WHY["hour_unknown"] in folded(differs["answer"])

    def test_where_only_the_estimate_depends_on_the_hour_the_primary_answer_stands_alone(self, predictor):
        class Changing:
            id, validated, label = "changing", False, "a method whose estimate falls within the first hours"
            def has(self, service): return True
            def read(self, service, filed_at, known_open_at):
                age = elapsed_days(filed_at, known_open_at)
                return Reading(age, 0.9, 0.05, 4000.0, 400.0, 0.9 if 0.848 < age < 0.850 else 0.4)
        body = answer_described("Pothole", T("2026-12-09"), NOW, services=predictor.services, method=Changing(), data_cutoff=predictor.bundle.data_cutoff)
        answer = body["answer"]
        assert answer["headline"] == "This is a usual wait for this kind of request." and answer["contract"] == {"version": "0.4.2", "rule": None, "screen": "primary_only"}
        assert answer["sentences"] == [] and answer["caveats"] == [] and answer["stated"] is None and "numbers" not in answer
        assert folded(answer)[0] == contract.WHY["hour_unknown"] and not any("in 10" in line or "Very few" in line for line in folded(answer))
        assert body["alternative"]["action"] == "time"

    def test_before_one_in_the_morning_a_request_reported_today_is_a_new_request_whatever_the_minute(self, describe):
        new = display.new_request_answer({"closed_within": [{"days": 7, "probability": 0.62}], "typical_days": None, "range_days": {}, "longest_horizon_days": 7}, "supported", show=display.SHARE)
        # The test bundle was built on December 10 at 08:30, so use the next midnight.
        body = describe("Pothole", "2026-12-11", now=T("2026-12-11 00:20"), new_answer_for=lambda name: new)
        assert screen(body["answer"]) == (4, "just_filed") and body["answer"]["headline"] == new["headline"]


@pytest.mark.parametrize("service", ["Pothole", "Sidewalk Repair", "Needle Pickup", "Street Light Outage"])
@pytest.mark.parametrize("day,after", [
    ("2026-03-08", 1), ("2026-11-01", 3), ("2026-11-01", 7), ("2026-11-03", 30),
    ("2026-11-14", 2), ("2026-11-19", 4), ("2026-12-02", 1), ("2026-12-03", 5)
])
def test_fast_date_only_wording_is_identical_to_checking_every_possible_minute(method, service, day, after):
    from b311.serving.lookup import _same_week

    class Exhaustive:
        read = method.read

    start = T(day)
    minutes = pd.date_range(start, start + pd.Timedelta(days=1), inclusive="left", freq="min", tz="America/New_York")
    known = (start + pd.Timedelta(days=after, hours=12, minutes=35)).to_pydatetime()
    youngest = method.read(service, minutes[-1].to_pydatetime(), known).age
    first = method.read(service, start.to_pydatetime(), known)
    wording = open_screens.weekly_sentence(first.week, first.age)
    assert _same_week(method, service, minutes, known, youngest, wording) == _same_week(Exhaustive(), service, minutes, known, youngest, wording)
    assert not _same_week(method, service, minutes, known, youngest, "A sentence nobody was given.")
