"""A request that is already open: the contract's rules and words, the arithmetic behind them, and the stand-in method.

Three files are held to account here.

``b311/serving/open_contract.py``  the product's copy of the research's contract, version 0.3: which screen a request
                                   gets and in which words. Each of its rules has a test named after it.
``b311/serving/remaining.py``      the arithmetic "of those still open now, what share is closed within the next week",
                                   checked against simulated requests whose true behaviour is known, and the stand-in
                                   method that reads the bundle's counting curves.
``b311/serving/lookup.py``         rules 1 to 3, which are decided before any curve is read, and the moment a status is
                                   known for.

Everything runs on invented requests.
"""

import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from b311.bundle import load_bundle
from b311.features import calendar_features
from b311.serving import display, open_contract as contract
from b311.serving.lookup import answer_described, answer_open, source_block
from b311.serving.predictor import Predictor
from b311.serving.remaining import CountingGivenOpen, OpenCurves, elapsed_days, open_request
from b311.target import BIN_EDGES_DAYS
from tests.resident_world import resident_bundle, resident_cases

T = pd.Timestamp
NOW = T("2026-12-10 13:00")
STAND_IN = {"id": "stand-in", "validated": False, "label": "a stand-in"}
CHECKED = {"id": "checked", "validated": True, "label": None}
WEEKLY_LINE = "About 3 in 10 similar requests that were still open this long were closed within the next week."


def given(**changes):
    base = dict(age_days=9.2, status_line="Open for 9 days", open_share=0.31, closed_share=0.62, stayed_open=4000.0, week_chance=0.28, month_chance=0.59, method=STAND_IN)
    base.update(changes)
    return contract.answer(**base)


def above_the_fold(answer):
    """Every word of the default screen, as one string: the page adds the issue type, the reference and one button."""
    steps = answer["steps"] or {"intro": "", "quotes": []}
    return " ".join(part for part in [answer["status_line"] or "", answer["headline"], *answer["sentences"], *answer["caveats"], steps["intro"], *steps["quotes"]] if part)


def folded(answer):
    """The sentences under "More details", in order."""
    return [block["text"] for block in answer["details"] if block["type"] == "text"]


def screen(answer):
    return answer["contract"]["rule"], answer["contract"]["screen"]


# ---------------------------------------------------------------------------
# Which screen a request gets
# ---------------------------------------------------------------------------

class TestTheRulesInOrder:
    def test_rule_4_a_request_reported_within_the_last_hour_is_a_new_request(self):
        new = display.new_request_answer({"closed_within": [{"days": 7, "probability": 0.62}], "typical_days": 5.0, "range_days": {"low": 1.0, "high": None},
                                          "longest_horizon_days": 7}, "supported", typical_validated=True)
        answer = given(age_days=0.01, status_line="Open for less than a day", new_request_answer=new)
        assert screen(answer) == (4, "just_filed") and answer["headline"] == "About 5 days" and answer["status_line"] == "Open for less than a day"
        assert answer["sentences"] == [contract.JUST_FILED_SENTENCE], "it says why the answer for a new request stands here"
        without = given(age_days=0.01, status_line="Open for less than a day")
        assert screen(without) == (4, "too_early") and without["headline"] == "It is too early to compare this request with others."
        no_estimate = given(age_days=0.01, new_request_answer=display.no_estimate_answer("too_few"))
        assert screen(no_estimate) == (4, "too_early"), "an issue type without an estimate for new requests has nothing to show here either"

    def test_rule_5_beyond_30_days_the_primary_answer_alone(self):
        answer = given(age_days=45.0, status_line="Open for 45 days", open_share=0.4, closed_share=0.55)
        assert screen(answer) == (5, "primary_only") and answer["headline"] == "This is taking longer than usual."
        assert answer["sentences"] == [] and answer["steps"] is None and answer["caveats"] == []
        assert folded(answer)[-1] == contract.WHY["beyond_30_days"]

    def test_rule_5_a_wait_beyond_30_days_that_is_also_much_longer_than_usual_gets_the_honest_explanation(self):
        answer = given(age_days=45.0, status_line="Open for 45 days", open_share=0.15, closed_share=0.8)
        assert screen(answer) == (5, "unusual_wait") and answer["headline"] == "This has been open much longer than usual."
        assert answer["sentences"] == [contract.UNUSUAL_EXPLANATION] and answer["steps"]["quotes"] == list(contract.CITY_QUOTES)

    def test_rule_6_an_unusually_long_wait_gets_an_explanation_and_next_steps_and_no_number(self):
        answer = given(open_share=0.2, closed_share=0.75)
        assert screen(answer) == (6, "unusual_wait") and answer["tone"] == "much_longer"
        assert answer["headline"] == "This has been open much longer than usual." and answer["sentences"] == [contract.UNUSUAL_EXPLANATION]
        assert answer["steps"] == {"intro": contract.CITY_STEPS_INTRO, "quotes": list(contract.CITY_QUOTES), "source": {"label": "Boston 311 on boston.gov", "url": contract.CITY_PAGE}}
        own_words = " ".join([answer["headline"], *answer["sentences"], *answer["caveats"]])       # the City's quoted hours say "seven days a week"
        assert not re.search(r"\d+ in 10|week|month", own_words), "no number and no forecast"
        assert screen(given(open_share=0.2001)) == (9, "weekly_estimate"), "just above one in five there is an estimate"

    def test_rule_7_too_few_earlier_requests_waited_this_long(self):
        answer = given(stayed_open=99.0)
        assert screen(answer) == (7, "primary_only") and answer["sentences"] == [] and folded(answer)[-1] == contract.WHY["too_few"]
        assert screen(given(stayed_open=100.0)) == (9, "weekly_estimate")
        assert screen(given(stayed_open=None)) == (9, "weekly_estimate"), "a method that cannot count them is not held back by this rule"

    def test_rule_8_under_one_day_the_primary_answer_alone(self):
        answer = given(age_days=0.5, status_line="Open for less than a day", open_share=0.8, closed_share=0.18)
        assert screen(answer) == (8, "primary_only") and answer["headline"] == "This is a usual wait for this kind of request."
        assert answer["sentences"] == [] and folded(answer)[-1] == contract.WHY["under_a_day"]
        assert screen(given(age_days=1.0)) == (9, "weekly_estimate")

    def test_rule_9_the_primary_answer_and_one_weekly_estimate(self):
        answer = given()
        assert screen(answer) == (9, "weekly_estimate") and answer["status_line"] == "Open for 9 days"
        assert answer["headline"] == "This is taking longer than usual." and answer["sentences"] == [WEEKLY_LINE] and answer["steps"] is None
        assert answer["stated"] == {"text": "about 3 in 10", "within_days": 7, "low_share": 0.25, "high_share": 0.35}, "and the words can be scored for what they stand for"
        assert answer["shown"] is None, "no duration"

    def test_the_rules_are_tried_in_the_contract_s_order(self):
        assert screen(given(age_days=45.0, stayed_open=10.0, open_share=0.4))[0] == 5
        assert screen(given(age_days=12.0, stayed_open=10.0, open_share=0.01))[0] == 6, "the unusual wait comes before too little history"
        assert screen(given(age_days=0.5, stayed_open=10.0, open_share=0.4))[0] == 7
        assert screen(given(age_days=0.5, stayed_open=5000.0, open_share=0.4))[0] == 8
        assert screen(given(age_days=0.0, stayed_open=10.0, open_share=1.0))[0] == 4

    def test_only_rule_4_ever_uses_the_answer_for_a_new_request(self):
        def never(name):
            raise AssertionError("the answer for a new request was built for a request that is not new")
        new = display.new_request_answer({"closed_within": [{"days": 7, "probability": 0.62}], "typical_days": None, "range_days": {}, "longest_horizon_days": 7}, "supported")
        for changes in (dict(), dict(age_days=0.5), dict(age_days=45.0), dict(open_share=0.1), dict(stayed_open=10.0)):
            answer = given(new_request_answer=new, **changes)
            assert answer["headline"] != new["headline"] and "new request" not in str(answer).lower()
        method = type("Method", (), {"id": "m", "validated": True, "label": None, "curves": lambda self, s, o: WHOLE, "service_curves": lambda self, s: WHOLE,
                                     "earlier_requests": lambda self, s, a: 5000.0})()
        open_request(method, "Pothole", NOW - pd.Timedelta(days=3), NOW, new_answer_for=never)
        with pytest.raises(AssertionError):
            open_request(method, "Pothole", NOW - pd.Timedelta(minutes=20), NOW, new_answer_for=never)


class TestTheDefaultScreen:
    """What the owner asked for on 24 December 2026: one primary answer, one weekly estimate where supported, and nothing else."""

    EVERY = (dict(), dict(open_share=0.8, closed_share=0.1), dict(open_share=0.1), dict(age_days=45.0), dict(age_days=45.0, open_share=0.1), dict(age_days=0.5),
             dict(stayed_open=10.0), dict(week_chance=0.7, month_chance=0.9), dict(week_chance=0.02, month_chance=0.04), dict(withheld=True), dict(reopened=True))

    @pytest.mark.parametrize("changes", EVERY)
    def test_it_holds_no_number_of_days_to_go_no_month_and_no_second_share(self, changes):
        answer = given(**changes)
        shown = above_the_fold(answer)
        assert "more day" not in shown and "more week" not in shown and "month" not in shown and "%" not in shown and "closed by now" not in shown
        assert len(re.findall(r"in 10|very few|more than half", shown.lower())) <= 1, shown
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
        assert folded(given(record_lines=["It was reported on Monday, December 1.", "The file is current to Dec 10, 8:30 AM."])) == [
            "a stand-in It is not a promise by the City.", "About 6 in 10 requests of this kind are closed by now.",
            "About 6 in 10 similar requests that were still open this long were closed within the next month.",
            "Closed in the City's records does not always mean the problem is fixed.",
            "It was reported on Monday, December 1.", "The file is current to Dec 10, 8:30 AM."]
        assert given()["details"][-1] == display.METHOD_LINK, "and last the way to how it is made"
        unusual = folded(given(open_share=0.1, closed_share=0.88))
        assert not any("month" in line or "week" in line for line in unusual), "no forecast is hidden behind the fold either"

    def test_a_figure_from_a_stand_in_says_so_beside_it_and_a_validated_one_does_not(self):
        assert given()["caveats"] == ["Preview: this figure comes from a stand-in method that has not been validated."]
        assert given(method=CHECKED)["caveats"] == [] and given(method=CHECKED)["method"]["validated"] is True
        assert folded(given(method=CHECKED))[0] == "This is counted from past requests of the same type. It is not a promise by the City."
        assert given(open_share=0.1)["caveats"] == [], "where no figure is shown there is nothing to qualify"

    def test_the_estimate_is_withheld_while_the_method_runs_too_high_or_when_the_request_was_reopened(self):
        withheld = given(withheld=True)
        assert screen(withheld) == (9, "primary_only") and withheld["sentences"] == [] and folded(withheld)[-1] == contract.WHY["withheld"]
        reopened = given(reopened=True, status_line=contract.REOPENED)
        assert screen(reopened) == (0, "primary_only") and reopened["sentences"] == [] and folded(reopened)[-1] == contract.WHY["reopened"]
        uncounted = given(week_chance=None)
        assert screen(uncounted) == (9, "primary_only") and folded(uncounted)[-1] == contract.WHY["not_counted"]


class TestTheWordsThatWillBeScored:
    @pytest.mark.parametrize("share,tone,line", [
        (1.0, "usual", "This is a usual wait for this kind of request."), (0.5001, "usual", "This is a usual wait for this kind of request."),
        (0.5, "longer", "This is taking longer than usual."), (0.2001, "longer", "This is taking longer than usual."),
        (0.2, "much_longer", "This has been open much longer than usual."), (0.0, "much_longer", "This has been open much longer than usual."),
    ])
    def test_the_three_primary_answers(self, share, tone, line):
        assert contract.PRIMARY[contract.band(share)] == (tone, line)

    @pytest.mark.parametrize("chance,sentence", [
        (0.0, "Very few similar requests that were still open this long were closed within the next week."),
        (0.0499, "Very few similar requests that were still open this long were closed within the next week."),
        (0.05, "About 1 in 10 similar requests that were still open this long were closed within the next week."),
        (0.1499, "About 1 in 10 similar requests that were still open this long were closed within the next week."),
        (0.15, "About 2 in 10 similar requests that were still open this long were closed within the next week."),
        (0.28, WEEKLY_LINE),
        (0.6499, "About 6 in 10 similar requests that were still open this long were closed within the next week."),
        (0.65, "More than half of similar requests that were still open this long were closed within the next week."),
        (1.0, "More than half of similar requests that were still open this long were closed within the next week."),
    ])
    def test_the_weekly_sentence_word_for_word(self, chance, sentence):
        assert contract.estimate_sentence(chance) == sentence

    def test_every_worded_chance_lies_in_the_range_its_words_stand_for(self):
        for step in range(0, 1001):
            chance = step / 1000.0
            words, low, high = contract.estimate_words(chance)
            assert low - 1e-12 <= chance <= high + 1e-12, (chance, words, low, high)

    def test_the_city_s_words_are_quoted_exactly_and_linked_to_its_page(self):
        # Read on 24 December 2026 from https://www.boston.gov/departments/boston-311. The first quote is the start of a longer sentence.
        assert contract.CITY_QUOTES == ("Contact us by calling 3-1-1 or 617-635-4500",
                                        "The 311 Constituent Service Center is open 24 hours a day, seven days a week, and 365 days a year.")
        assert contract.CITY_PAGE == "https://www.boston.gov/departments/boston-311"


class TestTheStatusLine:
    @pytest.mark.parametrize("opened,now,line", [
        ("2026-12-10 11:00", "2026-12-10 13:00", "Open for less than a day"), ("2026-12-09 14:00", "2026-12-10 13:00", "Open for less than a day"),
        ("2026-12-09 10:00", "2026-12-10 13:00", "Open for 1 day"), ("2026-12-08 23:30", "2026-12-10 13:00", "Open for 2 days"),
        ("2026-12-01 23:30", "2026-12-10 00:10", "Open for 9 days"),
    ])
    def test_days_are_counted_on_the_calendar_once_a_day_has_passed(self, opened, now, line):
        opened, now = T(opened), T(now)
        assert contract.status_line(opened, now, elapsed_days(opened, now)) == line

    def test_an_older_status_says_which_day_it_is_for_and_counts_to_that_day(self):
        opened, file_day, now = T("2026-12-01 10:00"), T("2026-12-07 08:30"), T("2026-12-10 13:00")
        assert contract.status_line(opened, file_day, elapsed_days(opened, file_day), as_of=True, now=now) == "Open for 6 days as of December 7"
        assert contract.status_line(T("2025-12-30 10:00"), T("2025-12-31 08:30"), 0.9, as_of=True, now=T("2026-01-02")) == "Open for less than a day as of December 31, 2025"


class TestAnIssueTypeThatDependsOnTheTimeOfYear:
    """Section 9 of the contract: graffiti removal pauses from mid-November to the end of March, and the curves do not know it."""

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
        assert screen(answer) == (0, "primary_only") and answer["sentences"] == [] and folded(answer)[-1] == contract.WHY["seasonal"]
        for rule_out in (dict(age_days=45.0), dict(stayed_open=10.0), dict(open_share=0.1)):
            assert screen(given(leave_out=contract.NO_ESTIMATE, **rule_out)) == (0, "primary_only"), "it decides before the rules about long, unusual and thin waits"
        assert given(age_days=0.01, leave_out=contract.NO_COMPARISON)["contract"]["rule"] == 4, "a request less than an hour old is still a new one"
        with pytest.raises(ValueError):
            given(leave_out="everything")


class TestWhatIsCounted:
    def test_an_answer_is_counted_by_the_rule_that_decided_and_the_screen_and_by_nothing_about_the_request(self):
        assert contract.counter_names(given()) == ["open_rule_9", "open_screen_weekly_estimate"]
        assert contract.counter_names(given(open_share=0.1)) == ["open_rule_6", "open_screen_unusual_wait"]
        assert contract.counter_names(contract.tag(display.no_estimate_answer("data_too_old"), 2, contract.OUT_OF_DATE)) == ["open_rule_2", "open_screen_data_out_of_date"]
        assert contract.counter_names(contract.tag(display.lookup_miss_answer("not_found"), None, contract.NOT_FOUND)) == ["open_screen_not_found"]
        assert contract.counter_names(display.no_estimate_answer("not_switched_on")) == [], "no rule was reached, so nothing is counted"
        for name in contract.counter_names(given()):
            assert re.fullmatch(r"[a-z0-9_]+", name)

    def test_every_rule_and_every_screen_has_a_name(self):
        assert sorted(contract.RULES) == list(range(0, 10)) and len(set(contract.SCREENS)) == len(contract.SCREENS)
        with pytest.raises(ValueError):
            contract.tag({}, 1, "a screen nobody knows")


# ---------------------------------------------------------------------------
# The arithmetic
# ---------------------------------------------------------------------------

def exponential_hazards(rate_closed, rate_left=0.0):
    """Per-interval chances for requests that close at a constant daily rate, and are handed off at another."""
    edges = np.concatenate([[0.0], np.asarray(BIN_EDGES_DAYS)])
    widths = np.diff(edges)
    leave_any = 1.0 - np.exp(-(rate_closed + rate_left) * widths)
    return leave_any * rate_closed / (rate_closed + rate_left), leave_any * rate_left / (rate_closed + rate_left)


WHOLE = OpenCurves.from_hazards(*exponential_hazards(0.1))       # an issue type whose requests close at a steady rate


class TestTheArithmetic:
    def test_at_the_grid_s_own_ages_the_curves_are_the_counted_ones_and_the_three_shares_add_up(self):
        curves = OpenCurves.from_hazards(*exponential_hazards(0.2, 0.05))
        for age in list(BIN_EDGES_DAYS) + [0.03, 0.7, 2.5, 11.0, 33.3, 89.9]:
            at = curves.at(age)
            assert at["open"] + at["closed"] + at["left"] == pytest.approx(1.0, abs=1e-12)
            assert at["open"] == pytest.approx(math.exp(-0.25 * age), abs=1e-9), "between grid points the share still open follows the constant rate"
            assert at["closed"] == pytest.approx((1 - math.exp(-0.25 * age)) * 0.8, abs=1e-9)
        assert curves.at(0.0) == {"open": 1.0, "closed": 0.0, "left": 0.0} and curves.at(500.0)["open"] == pytest.approx(math.exp(-0.25 * 90))

    def test_a_constant_closing_rate_has_no_memory_so_the_chance_for_the_next_week_is_the_same_at_every_age(self):
        curves = OpenCurves.from_hazards(*exponential_hazards(0.1))
        for age in (0.5, 1.0, 3.3, 7.0, 15.0, 29.0):
            assert curves.chance_closed_between(age, age + 7.0) == pytest.approx(1 - math.exp(-0.7), abs=1e-9)

    def test_no_chance_is_given_past_the_end_of_the_grid(self):
        quick = OpenCurves.from_hazards(*exponential_hazards(0.5))
        assert quick.chance_closed_between(80.0, 95.0) is None and quick.chance_closed_between(5.0, 4.0) is None

    def test_against_simulated_requests_whose_true_behaviour_is_known(self):
        # Two kinds of request mixed together, as in life: most close within days, some take months, and some are handed off.
        rng = np.random.default_rng(311)
        n = 400_000
        quick = rng.random(n) < 0.7
        closes = np.where(quick, rng.exponential(2.0, n), rng.exponential(60.0, n))
        handed = rng.exponential(40.0, n)
        time, closed = np.minimum(closes, handed), closes <= handed
        edges = np.concatenate([[0.0], np.asarray(BIN_EDGES_DAYS)])
        hazard_closed, hazard_left = [], []
        for start, end in zip(edges[:-1], edges[1:]):
            at_risk = time > start
            hazard_closed.append(float((at_risk & (time <= end) & closed).sum() / at_risk.sum()))
            hazard_left.append(float((at_risk & (time <= end) & ~closed).sum() / at_risk.sum()))
        curves = OpenCurves.from_hazards(hazard_closed, hazard_left)
        for age, more in ((1.0, 2.0), (5.0, 7.0), (5.0, 2.0), (9.3, 30.0), (20.0, 7.0), (2.5, 1.0)):
            still_open = time > age
            truth = float((still_open & closed & (time <= age + more)).sum() / still_open.sum())
            assert curves.chance_closed_between(age, age + more) == pytest.approx(truth, abs=0.01), (age, more)
            assert curves.at(age)["open"] == pytest.approx(float(still_open.mean()), abs=0.005)
        # The forecast for a new request, shown to a request five days old, would be far off. This is the mistake the whole file exists to avoid.
        new_request = curves.chance_closed_between(0.0, 7.0)
        given_open_five_days = curves.chance_closed_between(5.0, 12.0)
        assert new_request > 2 * given_open_five_days

    def test_chances_that_are_not_probabilities_are_refused(self):
        good_closed, good_left = exponential_hazards(0.1)
        for closed, left in ((good_closed[:-1], good_left[:-1]), (good_closed + 1.0, good_left), (-good_closed, good_left), (good_closed * np.nan, good_left)):
            with pytest.raises(ValueError):
                OpenCurves.from_hazards(closed, left)

    def test_elapsed_time_is_measured_on_the_clock_that_never_jumps(self):
        # The clocks go back on 1 November 2026: that day has 25 hours. A wall-clock subtraction would say exactly two days.
        assert elapsed_days(T("2026-10-31 12:00"), T("2026-11-02 12:00")) == pytest.approx(2 + 1 / 24)
        assert elapsed_days(T("2026-03-07 12:00"), T("2026-03-09 12:00")) == pytest.approx(2 - 1 / 24), "and forward on 8 March: 23 hours"
        assert elapsed_days(T("2026-12-01 09:00"), T("2026-12-10 09:00")) == pytest.approx(9.0)


# ---------------------------------------------------------------------------
# The stand-in method, on the invented city
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def predictor(tmp_path_factory):
    folder = tmp_path_factory.mktemp("invented-city")
    resident_bundle(folder / "bundle", resident_cases(folder / "raw", NOW), NOW)
    return Predictor(load_bundle(folder / "bundle"))


@pytest.fixture(scope="module")
def method(predictor):
    return CountingGivenOpen.from_predictor(predictor)


class TestTheStandIn:
    def test_it_reads_the_very_curves_the_evaluated_counting_model_forecasts_from(self, predictor, method):
        opened = T("2026-12-04 10:20")
        features = calendar_features(pd.Series([opened]))
        features.insert(0, "service", "Pothole")
        evaluated = predictor.model.counting.predict_cif(features)[0]
        np.testing.assert_allclose(method.curves("Pothole", opened).closed[1:], evaluated, rtol=0, atol=1e-12)

    def test_it_says_of_itself_that_it_is_not_validated(self, method):
        assert method.validated is False and method.id.startswith("standin-") and "stand-in method that has not been validated" in method.label

    def test_the_type_s_own_curve_ignores_the_time_of_filing_and_the_filing_curve_does_not(self, method):
        whole = method.service_curves("Illegal Parking")
        weekday, weekend = method.curves("Illegal Parking", T("2026-12-08 10:00")), method.curves("Illegal Parking", T("2026-12-06 03:00"))
        assert not np.allclose(weekday.closed, weekend.closed) and not np.allclose(whole.closed, weekday.closed)

    def test_how_many_earlier_requests_waited_this_long_is_an_estimate_from_two_totals(self, predictor, method):
        facts = predictor.bundle.evidence["Pothole"]
        assert method.earlier_requests("Pothole", 0.0) == facts["cases_on_record"]
        assert method.earlier_requests("Pothole", 14.0) == pytest.approx(facts["cases_on_record"] - facts["opened_last_28_days"] / 2)
        assert method.earlier_requests("An issue type nobody has heard of", 3.0) is None

    def test_a_bundle_without_counting_curves_has_no_stand_in(self):
        class NoCounting:
            model = type("M", (), {"counting": None})()
        assert CountingGivenOpen.from_predictor(NoCounting()) is None

    def test_which_figures_an_answer_holds_follows_the_screen(self, method):
        usual = open_request(method, "Pothole", NOW - pd.Timedelta(days=2), NOW)
        assert screen(usual) == (9, "weekly_estimate") and usual["headline"] == "This is a usual wait for this kind of request."
        curves, expected = method.curves("Pothole", NOW - pd.Timedelta(days=2)), usual["numbers"]["chance_within_more_days"]
        assert set(expected) == {7, 30} and expected[7] == round(curves.chance_closed_between(2.0, 9.0), 3)
        assert usual["sentences"] == [contract.estimate_sentence(curves.chance_closed_between(2.0, 9.0))]
        unusual = open_request(method, "Illegal Parking", NOW - pd.Timedelta(days=2), NOW)
        assert screen(unusual) == (6, "unusual_wait") and unusual["numbers"]["chance_within_more_days"] == {}, "no figure is left in the answer for someone to read"
        old = open_request(method, "Pothole", NOW - pd.Timedelta(days=40), NOW)
        assert old["contract"]["rule"] == 5 and old["numbers"]["chance_within_more_days"] == {}
        thin = open_request(method, "Needle Pickup", NOW - pd.Timedelta(hours=26), NOW)
        assert thin["numbers"]["earlier_requests_that_waited_this_long"] in (None, 10, 20, 30), "and a count is rounded, and never given under 11"

    def test_a_status_from_an_older_file_is_counted_to_that_file(self, method):
        opened, file_time = NOW - pd.Timedelta(days=9), NOW - pd.Timedelta(days=3)
        answer = open_request(method, "Pothole", opened, file_time, as_of=True, asked_at=NOW)
        assert answer["status_line"] == "Open for 6 days as of December 7" and answer["numbers"]["age_days"] == 6.0
        assert answer["sentences"] == [contract.estimate_sentence(method.curves("Pothole", opened).chance_closed_between(6.0, 13.0))]

    def test_an_issue_type_the_contract_leaves_out_gets_no_figure_even_when_the_product_forecasts_it(self, method, monkeypatch):
        # Today the product gives Illegal Graffiti no forecast at all, so rule 3 answers first. This is the day after that changes:
        # an issue type with curves of its own, named by the contract as one whose wait depends on the time of year.
        monkeypatch.setitem(contract.SEASONAL_TYPES, "Pothole", ((11, 15), (3, 31)))
        winter = open_request(method, "Pothole", NOW - pd.Timedelta(days=2), NOW)
        assert screen(winter) == (0, "issue_type")
        assert winter["numbers"] == {"age_days": 2.0, "open_share_at_this_age": None, "closed_share_at_this_age": None,
                                     "earlier_requests_that_waited_this_long": None, "chance_within_more_days": {}}, "no figure is left in the answer for someone to read"
        summer_now = T("2026-07-10 13:00")
        summer = open_request(method, "Pothole", summer_now - pd.Timedelta(days=2), summer_now)
        assert screen(summer) == (0, "primary_only") and summer["numbers"]["chance_within_more_days"] == {}

    def test_with_the_part_switched_off_there_is_no_estimate_and_no_rule_was_reached(self):
        answer = open_request(None, "Pothole", NOW - pd.Timedelta(days=2), NOW)
        assert answer["kind"] == "no_estimate" and answer["reason"] == "not_switched_on" and "contract" not in answer


class TestWhatIsDecidedBeforeAnyCurveIsRead:
    def test_rule_2_records_past_the_freshness_limit_give_no_estimate_whatever_the_request(self, predictor, method):
        source = source_block(NOW - pd.Timedelta(hours=100), NOW)
        answer = answer_open("Pothole", NOW - pd.Timedelta(days=2), NOW, services=predictor.services, method=method, source=source)
        assert screen(answer) == (2, "data_out_of_date") and answer["headline"] == "Our copy of the City's records is out of date, so we cannot estimate this request right now."
        assert answer["sentences"] == [] and answer["status_line"] == "Open for 2 days"

    def test_rule_3_an_issue_type_without_a_forecast_gets_one_sentence_that_says_why(self, predictor, method):
        source = source_block(NOW - pd.Timedelta(hours=5), NOW)
        limited = answer_open("Illegal Graffiti", NOW - pd.Timedelta(days=2), NOW, services=predictor.services, method=method, source=source)
        assert screen(limited) == (3, "issue_type") and limited["reason"] == "too_new" and limited["sentences"] == []
        thin = answer_open("Bridge Maintenance", NOW - pd.Timedelta(days=2), NOW, services=predictor.services, method=method, source=source)
        assert screen(thin) == (3, "issue_type") and thin["reason"] == "too_few"

    def test_a_request_described_by_hand_says_that_its_status_was_not_checked(self, predictor, method):
        body = answer_described("Pothole", T("2026-12-04"), NOW, services=predictor.services, method=method, data_cutoff=predictor.bundle.data_cutoff)
        assert body["result"] == "described" and body["answer"]["status_line"] == "Open for 6 days"
        assert "You told us it was reported on Friday, December 4. We did not check the City's records for this request." in folded(body["answer"])
        yesterday = answer_described("Pothole", T("2026-12-09"), NOW, services=predictor.services, method=method, data_cutoff=predictor.bundle.data_cutoff)
        assert yesterday["answer"]["status_line"] == "Open for 1 day" and yesterday["answer"]["numbers"]["age_days"] >= 1.0, "from yesterday back it is past the first day"

    def test_a_request_described_as_reported_today_is_never_given_the_estimate_for_a_new_one(self, predictor, method):
        quick = answer_described("Illegal Parking", NOW.normalize(), NOW, services=predictor.services, method=method, data_cutoff=predictor.bundle.data_cutoff)
        assert screen(quick["answer"]) == (8, "too_early") and quick["answer"]["headline"] == "It is too early to compare this request with others."
        assert contract.WHY["day_only"] in folded(quick["answer"])
        slow = answer_described("Sidewalk Repair", NOW.normalize(), NOW, services=predictor.services, method=method, data_cutoff=predictor.bundle.data_cutoff)
        assert screen(slow["answer"]) == (8, "primary_only") and slow["answer"]["headline"] == "This is a usual wait for this kind of request.", "where the answer is the same at every hour"
        assert quick["answer"]["status_line"] == slow["answer"]["status_line"] == "Open for less than a day"
        midnight = answer_described("Sidewalk Repair", T("2026-12-10"), T("2026-12-10 00:20"), services=predictor.services, method=method, data_cutoff=predictor.bundle.data_cutoff)
        assert midnight["answer"]["kind"] == "open_request" and "new request" not in str(midnight["answer"]), "twenty minutes after midnight it is still a request already made"

    def test_the_next_step_is_the_city_s_own_and_there_is_one(self, predictor, method):
        body = answer_described("Pothole", T("2026-11-20"), NOW, services=predictor.services, method=method, data_cutoff=predictor.bundle.data_cutoff)
        assert body["next"] == {"label": "Track your request with Boston 311", "url": "https://311.boston.gov/"} and body["alternative"] is None
