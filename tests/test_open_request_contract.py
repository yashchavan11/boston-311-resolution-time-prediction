"""A request that is already open: the contract's rules, the arithmetic behind them, and the stand-in method.

Three files are held to account here.

``b311/serving/open_contract.py``  the product's copy of the research's contract, version 0.2: when an estimate may be
                                   shown and in which words. Each of its rules has a test named after it.
``b311/serving/remaining.py``      the arithmetic "of those still open now, what share is closed within d more days",
                                   checked against simulated requests whose true behaviour is known, and the stand-in
                                   method that reads the bundle's counting curves.
``b311/serving/lookup.py``         rules 1 to 3, which are decided before any curve is read.

Everything runs on invented requests.
"""

import math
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
CHECKED = {"id": "checked", "validated": True, "label": "a checked method"}


def given(**changes):
    base = dict(age_days=9.2, opening="Open for 9 days.", open_share=0.31, closed_share=0.62, stayed_open=4000.0, median_more_days=4.2,
                chances={1: 0.1, 3: 0.3, 7: 0.6, 30: 0.8}, method=STAND_IN)
    base.update(changes)
    return contract.answer(**base)


def said(answer):
    return " ".join([answer["headline"], *answer["sentences"]])


class TestTheRulesInOrder:
    def test_rule_4_a_request_less_than_an_hour_old_gets_the_answer_for_a_new_request(self):
        new = display.new_request_answer({"closed_within": [{"days": 7, "probability": 0.62}], "typical_days": 5.0, "range_days": {"low": 1.0, "high": None},
                                          "longest_horizon_days": 7}, "supported")
        answer = given(age_days=0.01, new_request_answer=new)
        assert answer["contract"] == {"version": "0.2", "rule": 4, "line": None} and answer["headline"] == "About 5 days"
        assert answer["sentences"][0] == contract.TOO_NEW and answer["kind"] == "new_request"
        without = given(age_days=0.01)
        assert without["contract"]["rule"] == 4 and without["kind"] == "no_estimate" and without["headline"] == "Too new to compare"

    def test_rule_5_beyond_30_days_only_how_the_wait_compares(self):
        answer = given(age_days=45.0, opening="Open for 45 days.", open_share=0.17, closed_share=0.76)
        assert answer["contract"] == {"version": "0.2", "rule": 5, "line": "1"}
        assert answer["headline"] == "This is taking longer than most comparable requests." and answer["shown"] is None
        assert answer["sentences"] == ["Open for 45 days. About 8 in 10 are closed by now.", contract.TOO_OLD]
        assert answer["caveats"] == [] and not any(block["type"] == "chances" for block in answer["details"])

    def test_rule_6_too_few_earlier_requests_waited_this_long(self):
        answer = given(stayed_open=99.0)
        assert answer["contract"] == {"version": "0.2", "rule": 6, "line": None} and answer["headline"] == "Not enough history to estimate"
        assert answer["sentences"] == ["Open for 9 days.", contract.TOO_FEW] and answer["tone"] == "none" and answer["shown"] is None
        assert given(stayed_open=100.0)["contract"]["rule"] == 8, "a hundred is enough since version 0.2 (it was three hundred)"
        assert given(stayed_open=None)["contract"]["rule"] == 8, "a method that cannot count them is not held back by this rule"

    def test_rule_6_never_gives_an_exact_count_under_eleven(self):
        block = [b for b in given(stayed_open=4.0)["details"] if b["title"] == "How this wait compares"][0]
        assert block["rows"][1] == ["Earlier requests of this type that waited this long", "fewer than 11"]
        block = [b for b in given(stayed_open=1234.0)["details"] if b["title"] == "How this wait compares"][0]
        assert block["rows"][1][1] == "about 1,230", "and larger ones are rounded to the ten"

    def test_rule_7_at_most_one_in_five_still_open_gets_no_estimate(self):
        answer = given(open_share=0.2, closed_share=0.75)
        assert answer["contract"] == {"version": "0.2", "rule": 7, "line": "1"} and answer["shown"] is None
        assert answer["headline"] == "This is taking longer than most comparable requests."
        assert answer["sentences"] == ["Open for 9 days. About 8 in 10 are closed by now.", contract.TOO_UNUSUAL]
        assert "more day" not in said(answer) and "within a week" not in said(answer)
        assert given(open_share=0.21)["contract"]["rule"] == 8, "just above one in five there is an estimate"

    def test_rule_7_the_most_unusual_waits_are_called_that(self):
        answer = given(open_share=0.03, closed_share=0.96)
        assert answer["contract"]["rule"] == 7 and answer["tone"] == "much_longer"
        assert answer["headline"] == "This request has been open unusually long."
        assert answer["sentences"][0] == "Open for 9 days. More than 19 in 20 of this kind are closed by now."

    def test_the_rules_are_tried_in_the_contract_s_order(self):
        # Old, thin and unusual at once: the first rule that applies decides.
        assert given(age_days=45.0, stayed_open=10.0, open_share=0.01)["contract"]["rule"] == 5
        assert given(age_days=12.0, stayed_open=10.0, open_share=0.01)["contract"]["rule"] == 6
        assert given(age_days=12.0, stayed_open=5000.0, open_share=0.01)["contract"]["rule"] == 7
        assert given(age_days=0.0, stayed_open=10.0, open_share=1.0)["contract"]["rule"] == 4

    def test_rule_8_the_recommended_answer_is_two_lines_and_no_number_of_days(self):
        answer = given()
        assert answer["contract"] == {"version": "0.2", "rule": 8, "line": "1+2"}
        assert answer["headline"] == "This is taking longer than most requests of this kind." and answer["tone"] == "longer" and answer["assessment"] is None
        assert answer["sentences"] == ["Open for 9 days. About 6 in 10 are closed by now.",
                                       "About 6 in 10 requests like this are closed within a week, and about 8 in 10 within a month."]
        assert answer["shown"] is None and "more day" not in said(answer) and "more week" not in said(answer)
        chances = answer["details"][0]
        assert chances["title"] == "Chance the City marks it closed, given it is still open"
        assert [row["label"] for row in chances["rows"]] == ["Within 1 more day", "Within 3 more days", "Within 7 more days"], "the numbers behind the words stay behind the fold"

    def test_rule_8_a_usual_wait_reads_as_one(self):
        answer = given(open_share=0.8, closed_share=0.15, chances={1: 0.01, 3: 0.03, 7: 0.08, 30: 0.27}, still_open_in_a_month=0.7)
        assert answer["headline"] == "This is a usual wait for this kind of request." and answer["tone"] == "usual"
        assert answer["sentences"] == ["Open for 9 days.", "About 1 in 10 requests like this are closed within a week, and about 3 in 10 within a month. Most are still open a month from now."]

    def test_most_are_still_open_is_said_only_when_it_is_true_of_the_share_still_open(self):
        # Fewer than half are closed within the month, and many of the rest are handed to another team: then most are not "still open".
        handed_off = given(open_share=0.8, chances={1: 0.01, 3: 0.03, 7: 0.08, 30: 0.27}, still_open_in_a_month=0.45)
        assert contract.MOST_STILL_OPEN not in said(handed_off)
        not_known = given(open_share=0.8, chances={1: 0.01, 3: 0.03, 7: 0.08, 30: 0.27})
        assert contract.MOST_STILL_OPEN in said(not_known), "a method that cannot tell is taken at the contract's word"
        assert contract.MOST_STILL_OPEN not in said(given(chances={1: 0.1, 3: 0.3, 7: 0.4, 30: 0.5}, still_open_in_a_month=0.9)), "half or more closed within the month"

    def test_a_number_of_days_is_shown_only_by_the_owner_s_decision_and_only_as_the_middle_it_is(self):
        days = given(main_line="days")
        assert days["contract"] == {"version": "0.2", "rule": 8, "line": "days+1+2"}
        assert days["headline"] == "Half of the requests like this were closed within 4 more days."
        assert days["sentences"] == ["Many took much longer.", "Open for 9 days. This is taking longer than most requests of this kind. About 6 in 10 are closed by now.",
                                     "About 6 in 10 requests like this are closed within a week, and about 8 in 10 within a month."]
        assert days["assessment"] == "Longer than most" and days["shown"] == {"text": "4 more days", "unit": "day", "count": 4, "low_days": 3.5, "high_days": 4.5}
        no_middle = given(main_line="days", median_more_days=None)
        assert no_middle["contract"]["line"] == "1+2" and no_middle["shown"] is None, "where the curve names no middle within 30 days there is no number to show"
        for rule_out in (dict(age_days=45.0), dict(stayed_open=10.0), dict(open_share=0.1)):
            answer = given(main_line="days", **rule_out)
            assert answer["shown"] is None and "more day" not in said(answer), "never outside rule 8"
        with pytest.raises(ValueError):
            given(main_line="date")

    def test_about_n_more_days_alone_is_never_the_answer(self):
        for main_line in contract.MAIN_LINES:
            for median in (0.4, 2.0, 9.0, 12.0, 20.0, 29.0, None):
                for share in (0.9, 0.4, 0.15, 0.02):
                    answer = given(main_line=main_line, median_more_days=median, open_share=share)
                    assert not answer["headline"].lower().startswith("about"), answer["headline"]
                    assert "about" not in (answer["shown"] or {}).get("text", "")

    def test_a_method_whose_chances_are_running_high_can_hold_line_two_back(self):
        paused = given(line_two_paused=True)
        assert paused["contract"] == {"version": "0.2", "rule": 8, "line": "1"} and paused["sentences"] == ["Open for 9 days. About 6 in 10 are closed by now."]
        assert "within a week" not in said(paused) and paused["headline"] == "This is taking longer than most requests of this kind."

    def test_every_estimate_says_it_is_no_commitment_and_a_stand_in_says_what_it_is(self):
        assert given()["caveats"] == ["An estimate from past requests, not a commitment by the City. Preview: the method behind this has not been validated yet."]
        checked = given(method=CHECKED)
        assert checked["caveats"] == ["An estimate from past requests, not a commitment by the City."] and checked["method"]["validated"] is True
        about = [block for block in given()["details"] if block["title"] == "About this estimate"][0]["text"]
        assert "checked on past requests only" in about and "stand-in" in about

    def test_the_estimate_for_a_new_request_is_never_put_beside_an_open_request(self):
        for answer in (given(), given(main_line="days"), given(open_share=0.8), given(age_days=45.0), given(open_share=0.1)):
            text = str(answer)
            assert "new request" not in text and "Typical time" not in text


class TestTheWordsOfTheTwoLines:
    @pytest.mark.parametrize("open_share,closed_share,band,label,first,second", [
        (0.51, 0.4, 1, "A usual wait", "This is a usual wait for this kind of request.", None),
        (0.5, 0.42, 2, "Longer than most", "This is taking longer than most requests of this kind.", "About 4 in 10 are closed by now."),
        (0.21, 0.7, 2, "Longer than most", "This is taking longer than most requests of this kind.", "About 7 in 10 are closed by now."),
        (0.2, 0.7, 3, "Longer than most", "This is taking longer than most comparable requests.", "About 7 in 10 are closed by now."),
        (0.05, 0.9, 3, "Longer than most", "This is taking longer than most comparable requests.", "About 9 in 10 are closed by now."),
        (0.049, 0.951, 4, "Unusually long", "This request has been open unusually long.", "More than 19 in 20 of this kind are closed by now."),
        (0.03, 0.72, 4, "Unusually long", "This request has been open unusually long.", "About 7 in 10 are closed by now."),
    ])
    def test_line_1_how_unusual_the_wait_is_comes_from_the_share_still_open(self, open_share, closed_share, band, label, first, second):
        line = contract.wait_line(open_share, closed_share)
        assert (line["band"], line["label"], line["lines"][0]) == (band, label, first)
        assert (line["lines"][1] if len(line["lines"]) > 1 else None) == second

    def test_closed_by_now_is_said_from_the_closed_share_and_not_from_everything_that_is_no_longer_open(self):
        # A third of this type is handed to another team. Those requests are not open, and they are not closed either.
        assert contract.wait_line(0.3, 0.37)["lines"][1] == "About 4 in 10 are closed by now."
        # So "more than 19 in 20 are closed" is said only when that many were marked closed, however few are still open.
        assert "19 in 20" not in " ".join(contract.wait_line(0.01, 0.6)["lines"])

    @pytest.mark.parametrize("week,month,sentence", [
        (0.02, 0.04, "Very few requests like this are closed within a week, and very few within a month."),
        (0.049, 0.05, "Very few requests like this are closed within a week, and about 1 in 10 within a month."),
        (0.05, 0.14, "About 1 in 10 requests like this are closed within a week, and about 1 in 10 within a month."),
        (0.18, 0.33, "About 2 in 10 requests like this are closed within a week, and about 3 in 10 within a month."),
        (0.47, 0.52, "About 5 in 10 requests like this are closed within a week, and about 5 in 10 within a month."),
        (0.64, 0.84, "About 6 in 10 requests like this are closed within a week, and about 8 in 10 within a month."),
        (0.65, 0.85, "More than half of requests like this are closed within a week, and about 8 in 10 or more within a month."),
        (0.95, 0.99, "More than half of requests like this are closed within a week, and about 8 in 10 or more within a month."),
    ])
    def test_line_2_two_chances_in_the_words_that_were_checked(self, week, month, sentence):
        assert contract.two_chances(week, month) == sentence

    def test_line_2_never_words_a_chance_higher_than_was_seen_often_enough_to_check(self):
        for week in (0.66, 0.8, 0.99):
            assert "7 in 10" not in contract.two_chances(week, 0.9).split(",")[0] and "more than half" in contract.two_chances(week, 0.9).lower()
        assert "9 in 10" not in contract.two_chances(0.3, 0.93)

    @pytest.mark.parametrize("days,words", [
        (0.0, "1 more day"), (1.49, "1 more day"), (1.5, "2 more days"), (4.2, "4 more days"), (10.49, "10 more days"),
        (10.5, "2 more weeks"), (17.49, "2 more weeks"), (17.5, "3 more weeks"), (24.49, "3 more weeks"), (24.5, "another month"), (30.0, "another month"),
    ])
    def test_a_number_of_days_keeps_the_steps_of_version_0_1(self, days, words):
        shown = contract.shown_more(days)
        assert shown.phrase == words and shown.low_days <= days < shown.high_days


class TestAnIssueTypeThatDependsOnTheTimeOfYear:
    """Section 7 of the contract: graffiti removal pauses from mid-November to the end of March, and the curves do not know it."""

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

    def test_inside_the_pause_the_wait_is_not_compared_and_nothing_is_estimated(self):
        answer = given(leave_out=contract.NO_COMPARISON, main_line="days")
        assert answer["contract"] == {"version": "0.2", "rule": 3, "line": None} and answer["headline"] == "No estimate for this type yet"
        assert answer["sentences"] == ["Open for 9 days.", contract.SEASONAL] and answer["tone"] == "none" and answer["shown"] is None
        assert [block["title"] for block in answer["details"]] == ["What closed means"], "not the share behind a comparison either"
        text = str(answer)
        for never in ("closed by now", "usual wait", "longer than most", "within a week", "more day", "still open after this long"):
            assert never not in text, never

    def test_outside_the_pause_the_wait_is_compared_and_nothing_is_estimated(self):
        for main_line in contract.MAIN_LINES:
            answer = given(leave_out=contract.NO_ESTIMATE, main_line=main_line)
            assert answer["contract"] == {"version": "0.2", "rule": 3, "line": "1"} and answer["shown"] is None
            assert answer["headline"] == "This is taking longer than most requests of this kind."
            assert answer["sentences"] == ["Open for 9 days. About 6 in 10 are closed by now.", contract.SEASONAL]
            assert "within a week" not in said(answer) and not any(block["type"] == "chances" for block in answer["details"])

    def test_a_request_less_than_an_hour_old_is_still_answered_as_a_new_one(self):
        assert given(age_days=0.01, leave_out=contract.NO_COMPARISON)["contract"]["rule"] == 4

    def test_it_decides_before_the_rules_about_long_thin_and_unusual_waits(self):
        for rule_out in (dict(age_days=45.0), dict(stayed_open=10.0), dict(open_share=0.1)):
            assert given(leave_out=contract.NO_ESTIMATE, **rule_out)["contract"]["rule"] == 3
            assert given(leave_out=contract.NO_COMPARISON, **rule_out)["contract"]["rule"] == 3
        with pytest.raises(ValueError):
            given(leave_out="everything")


class TestWhatIsCounted:
    def test_an_answer_is_counted_by_the_rule_that_decided_and_the_lines_shown(self):
        assert contract.counter_names(given()) == ["open_rule_8", "open_lines_1_2"]
        assert contract.counter_names(given(main_line="days")) == ["open_rule_8", "open_lines_days_1_2"]
        assert contract.counter_names(given(line_two_paused=True)) == ["open_rule_8", "open_lines_1"]
        assert contract.counter_names(given(age_days=45.0)) == ["open_rule_5", "open_lines_1"]
        assert contract.counter_names(given(stayed_open=10.0)) == ["open_rule_6"]
        assert contract.counter_names(contract.tag(display.no_estimate_answer("data_too_old"), 2)) == ["open_rule_2"]
        assert contract.counter_names(display.no_estimate_answer("not_switched_on")) == [], "no rule was reached, so nothing is counted"

    def test_every_rule_has_a_name(self):
        assert sorted(contract.RULES) == [1, 2, 3, 4, 5, 6, 7, 8]


# ---------------------------------------------------------------------------
# The arithmetic
# ---------------------------------------------------------------------------

def exponential_hazards(rate_closed, rate_left=0.0):
    """Per-interval chances for requests that close at a constant daily rate, and are handed off at another."""
    edges = np.concatenate([[0.0], np.asarray(BIN_EDGES_DAYS)])
    widths = np.diff(edges)
    leave_any = 1.0 - np.exp(-(rate_closed + rate_left) * widths)
    return leave_any * rate_closed / (rate_closed + rate_left), leave_any * rate_left / (rate_closed + rate_left)


class TestTheArithmetic:
    def test_at_the_grid_s_own_ages_the_curves_are_the_counted_ones_and_the_three_shares_add_up(self):
        curves = OpenCurves.from_hazards(*exponential_hazards(0.2, 0.05))
        for age in list(BIN_EDGES_DAYS) + [0.03, 0.7, 2.5, 11.0, 33.3, 89.9]:
            at = curves.at(age)
            assert at["open"] + at["closed"] + at["left"] == pytest.approx(1.0, abs=1e-12)
            assert at["open"] == pytest.approx(math.exp(-0.25 * age), abs=1e-9), "between grid points the share still open follows the constant rate"
            assert at["closed"] == pytest.approx((1 - math.exp(-0.25 * age)) * 0.8, abs=1e-9)
        assert curves.at(0.0) == {"open": 1.0, "closed": 0.0, "left": 0.0} and curves.at(500.0)["open"] == pytest.approx(math.exp(-0.25 * 90))

    def test_a_constant_closing_rate_has_no_memory_so_the_middle_of_the_remaining_time_is_the_same_at_every_age(self):
        curves = OpenCurves.from_hazards(*exponential_hazards(0.1))
        for age in (0.5, 1.0, 3.3, 7.0, 15.0, 29.0):
            assert curves.median_more(age, 30.0) == pytest.approx(math.log(2) / 0.1, abs=1e-3)
            assert curves.chance_closed_between(age, age + 7.0) == pytest.approx(1 - math.exp(-0.7), abs=1e-9)

    def test_no_middle_is_named_when_fewer_than_half_close_within_the_window_or_the_grid_ends(self):
        slow = OpenCurves.from_hazards(*exponential_hazards(0.01))
        assert slow.median_more(5.0, 30.0) is None and slow.chance_closed_between(5.0, 35.0) == pytest.approx(1 - math.exp(-0.3), abs=1e-9)
        quick = OpenCurves.from_hazards(*exponential_hazards(0.5))
        assert quick.median_more(89.5, 30.0) is None, "half a day before the grid ends there is nothing left to read"
        assert quick.chance_closed_between(80.0, 95.0) is None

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
        assert method.validated is False and method.id.startswith("standin-") and "not validated" in method.label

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

    def test_an_ordinary_wait_gets_an_estimate_and_an_unusual_one_does_not(self, method):
        usual = open_request(method, "Pothole", NOW - pd.Timedelta(days=2), NOW)
        assert usual["contract"] == {"version": "0.2", "rule": 8, "line": "1+2"} and usual["method"]["validated"] is False
        assert usual["headline"] == "This is a usual wait for this kind of request." and "within a week, and" in usual["sentences"][1]
        assert usual["numbers"]["median_more_days"] is None, "a number of days is not given unless the owner chose to show one"
        assert set(usual["numbers"]["chance_within_more_days"]) == {1, 3, 7, 30}
        days = open_request(method, "Pothole", NOW - pd.Timedelta(days=2), NOW, main_line="days")
        assert days["contract"]["line"] == "days+1+2" and days["headline"].startswith("Half of the requests like this were closed within ")
        assert days["numbers"]["median_more_days"] is not None and days["sentences"][0] == "Many took much longer."
        unusual = open_request(method, "Illegal Parking", NOW - pd.Timedelta(days=2), NOW, main_line="days")
        assert unusual["contract"]["rule"] == 7 and unusual["shown"] is None
        assert unusual["numbers"]["median_more_days"] is None and unusual["numbers"]["chance_within_more_days"] == {}, "no number is left in the answer for someone to read"
        thin = open_request(method, "Needle Pickup", NOW - pd.Timedelta(days=3), NOW)
        assert thin["contract"]["rule"] == 6 and thin["numbers"]["earlier_requests_that_waited_this_long"] in (None, 10, 20, 30)
        old = open_request(method, "Pothole", NOW - pd.Timedelta(days=40), NOW)
        assert old["contract"]["rule"] == 5 and old["numbers"]["chance_within_more_days"] == {}
        slow = open_request(method, "Sidewalk Repair", NOW - pd.Timedelta(days=12), NOW, main_line="days")
        assert slow["contract"] == {"version": "0.2", "rule": 8, "line": "1+2"} and slow["sentences"][-1].endswith(contract.MOST_STILL_OPEN)

    def test_the_chance_for_a_month_ahead_and_the_share_still_open_then_are_read_off_the_same_curves(self, method):
        opened = NOW - pd.Timedelta(days=12)
        curves = method.curves("Sidewalk Repair", opened)
        answer = open_request(method, "Sidewalk Repair", opened, NOW)
        assert answer["numbers"]["chance_within_more_days"][30] == round(curves.chance_closed_between(12.0, 42.0), 3)
        assert curves.at(42.0)["open"] / curves.at(12.0)["open"] > 0.5, "which is why this answer may say that most are still open a month from now"

    def test_an_issue_type_the_contract_leaves_out_gets_no_figure_even_when_the_product_forecasts_it(self, method, monkeypatch):
        # Today the product gives Illegal Graffiti no forecast at all, so rule 3 answers first. This is the day after that changes:
        # an issue type with curves of its own, named by the contract as one whose wait depends on the time of year.
        monkeypatch.setitem(contract.SEASONAL_TYPES, "Pothole", ((11, 15), (3, 31)))
        winter = open_request(method, "Pothole", NOW - pd.Timedelta(days=2), NOW, main_line="days")
        assert winter["contract"] == {"version": "0.2", "rule": 3, "line": None} and winter["headline"] == "No estimate for this type yet"
        assert winter["numbers"] == {"age_days": 2.0, "open_share_at_this_age": None, "earlier_requests_that_waited_this_long": None,
                                     "median_more_days": None, "chance_within_more_days": {}}, "no figure is left in the answer for someone to read"
        summer_now = T("2026-07-10 13:00")
        summer = open_request(method, "Pothole", summer_now - pd.Timedelta(days=2), summer_now, main_line="days")
        assert summer["contract"] == {"version": "0.2", "rule": 3, "line": "1"} and summer["sentences"][-1] == contract.SEASONAL
        assert summer["numbers"]["open_share_at_this_age"] is not None and summer["numbers"]["chance_within_more_days"] == {}
        assert summer["numbers"]["median_more_days"] is None and summer["shown"] is None

    def test_with_the_part_switched_off_there_is_no_estimate_and_no_rule_was_reached(self):
        answer = open_request(None, "Pothole", NOW - pd.Timedelta(days=2), NOW)
        assert answer["kind"] == "no_estimate" and answer["reason"] == "not_switched_on" and "contract" not in answer


class TestTheRulesDecidedBeforeAnyCurveIsRead:
    def test_rule_2_data_that_is_too_old_gives_no_estimate_whatever_the_request(self, predictor, method):
        source = source_block(NOW - pd.Timedelta(hours=100), NOW)
        answer = answer_open("Pothole", NOW - pd.Timedelta(days=2), NOW, services=predictor.services, method=method, source=source)
        assert answer["contract"]["rule"] == 2 and answer["reason"] == "data_too_old" and answer["kind"] == "no_estimate"

    def test_rule_3_an_issue_type_without_a_forecast_gets_the_product_s_existing_message(self, predictor, method):
        source = source_block(NOW - pd.Timedelta(hours=5), NOW)
        limited = answer_open("Illegal Graffiti", NOW - pd.Timedelta(days=2), NOW, services=predictor.services, method=method, source=source)
        assert limited["contract"]["rule"] == 3 and limited["reason"] == "too_new"
        thin = answer_open("Bridge Maintenance", NOW - pd.Timedelta(days=2), NOW, services=predictor.services, method=method, source=source)
        assert thin["contract"]["rule"] == 3 and thin["reason"] == "too_few"

    def test_a_request_described_by_hand_says_that_its_status_was_not_checked(self, predictor, method):
        body = answer_described("Pothole", T("2026-12-04"), NOW, services=predictor.services, method=method, data_cutoff=predictor.bundle.data_cutoff)
        assert body["result"] == "described" and body["request"]["status_text"] == "Not checked"
        assert ["City's status", "Not checked. This takes your word that it is still open."] in body["request"]["facts"]
        assert body["answer"]["sentences"][0].startswith("Open for 6 days.")

    def test_a_request_described_as_reported_today_is_answered_as_a_new_one(self, predictor, method):
        new = display.no_estimate_answer("too_few")
        body = answer_described("Pothole", NOW.normalize(), NOW, services=predictor.services, method=method, data_cutoff=predictor.bundle.data_cutoff,
                                new_answer_for=lambda name: dict(new, headline=f"the answer for a new {name}", sentences=["first", "second"]))
        assert body["answer"]["contract"]["rule"] == 4 and body["answer"]["headline"] == "the answer for a new Pothole"
        assert body["answer"]["sentences"] == [contract.TOO_NEW, "first"]

    def test_the_follow_up_offered_for_a_long_wait_is_the_city_s_own_and_blames_nobody(self, predictor, method):
        body = answer_described("Pothole", T("2026-11-28"), NOW, services=predictor.services, method=method, data_cutoff=predictor.bundle.data_cutoff)
        assert body["answer"]["tone"] in ("longer", "much_longer")
        assert [step["url"] for step in body["next"]] == ["https://311.boston.gov/", "https://www.boston.gov/departments/boston-311"]
        assert body["next_note"] == "The City says you can follow a request with its tracking number, and reach Boston 311 by calling 311 or 617-635-4500."
        said = " ".join([body["answer"]["headline"], *body["answer"]["sentences"], body["next_note"]]).lower()
        for word in ("escalate", "complain", "negligen", "fault", "should", "must"):
            assert word not in said, word
