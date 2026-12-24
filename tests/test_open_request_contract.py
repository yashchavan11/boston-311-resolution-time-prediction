"""A request that is already open: the contract's rules, the arithmetic behind them, and the stand-in method.

Three files are held to account here.

``b311/serving/open_contract.py``  the product's copy of the research's contract, version 0.1: when a number may be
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
                chances={1: 0.1, 3: 0.3, 7: 0.6}, chance_within_window=0.8, method=STAND_IN)
    base.update(changes)
    return contract.answer(**base)


class TestTheRulesInOrder:
    def test_rule_4_a_request_less_than_an_hour_old_gets_the_answer_for_a_new_request(self):
        new = display.new_request_answer({"closed_within": [{"days": 7, "probability": 0.62}], "typical_days": 5.0, "range_days": {"low": 1.0, "high": None},
                                          "longest_horizon_days": 7}, "supported")
        answer = given(age_days=0.01, new_request_answer=new)
        assert answer["contract"] == {"version": "0.1", "rule": 4, "line": None} and answer["headline"] == "About 5 days"
        assert answer["sentences"][0] == contract.TOO_NEW and answer["kind"] == "new_request"
        without = given(age_days=0.01)
        assert without["contract"]["rule"] == 4 and without["kind"] == "no_estimate" and without["headline"] == "Too new to compare"

    def test_rule_5_beyond_30_days_only_how_the_wait_compares(self):
        answer = given(age_days=45.0, opening="Open for 45 days.", open_share=0.17, closed_share=0.76)
        assert answer["contract"] == {"version": "0.1", "rule": 5, "line": "C"}
        assert answer["headline"] == "This is taking longer than most comparable requests." and answer["shown"] is None
        assert answer["sentences"] == ["Open for 45 days. About 8 in 10 are closed by now.", contract.TOO_OLD]
        assert answer["caveats"] == [] and not any(block["type"] == "chances" for block in answer["details"])

    def test_rule_6_too_few_earlier_requests_waited_this_long(self):
        answer = given(stayed_open=299.0)
        assert answer["contract"] == {"version": "0.1", "rule": 6, "line": None} and answer["headline"] == "Not enough history to estimate"
        assert answer["sentences"] == ["Open for 9 days.", contract.TOO_FEW] and answer["tone"] == "none" and answer["shown"] is None
        assert given(stayed_open=300.0)["contract"]["rule"] == 8, "three hundred is enough"
        assert given(stayed_open=None)["contract"]["rule"] == 8, "a method that cannot count them is not held back by this rule"

    def test_rule_6_never_gives_an_exact_count_under_eleven(self):
        block = [b for b in given(stayed_open=4.0)["details"] if b["title"] == "How this wait compares"][0]
        assert block["rows"][1] == ["Earlier requests of this type that waited this long", "fewer than 11"]
        block = [b for b in given(stayed_open=1234.0)["details"] if b["title"] == "How this wait compares"][0]
        assert block["rows"][1][1] == "about 1,230", "and larger ones are rounded to the ten"

    def test_rule_7_at_most_one_in_five_still_open_gets_no_number(self):
        answer = given(open_share=0.2, closed_share=0.75)
        assert answer["contract"] == {"version": "0.1", "rule": 7, "line": "C"} and answer["shown"] is None
        assert answer["headline"] == "This is taking longer than most comparable requests."
        assert answer["sentences"] == ["Open for 9 days. About 8 in 10 are closed by now.", contract.TOO_UNUSUAL]
        assert "more day" not in " ".join([answer["headline"], *answer["sentences"]])
        assert given(open_share=0.21)["contract"]["rule"] == 8, "just above one in five there is an estimate"

    def test_rule_7_the_most_unusual_waits_are_called_that(self):
        answer = given(open_share=0.03, closed_share=0.9)
        assert answer["contract"]["rule"] == 7 and answer["tone"] == "much_longer"
        assert answer["headline"] == "This request has been open unusually long."
        assert answer["sentences"][0] == "Open for 9 days. Fewer than 1 in 20 of this kind are still open after this long."

    def test_the_rules_are_tried_in_the_contract_s_order(self):
        # Old, thin and unusual at once: the first rule that applies decides.
        assert given(age_days=45.0, stayed_open=10.0, open_share=0.01)["contract"]["rule"] == 5
        assert given(age_days=12.0, stayed_open=10.0, open_share=0.01)["contract"]["rule"] == 6
        assert given(age_days=12.0, stayed_open=5000.0, open_share=0.01)["contract"]["rule"] == 7
        assert given(age_days=0.0, stayed_open=10.0, open_share=1.0)["contract"]["rule"] == 4

    def test_rule_8_line_a_a_number_of_further_days(self):
        answer = given()
        assert answer["contract"] == {"version": "0.1", "rule": 8, "line": "A"}
        assert answer["headline"] == "About 4 more days" and answer["tone"] == "longer" and answer["assessment"] == "Longer than most"
        assert answer["sentences"] == ["Open for 9 days. This is taking longer than most requests of this kind. About 6 in 10 are closed by now.", contract.HALF]
        assert answer["shown"] == {"text": "about 4 more days", "unit": "day", "count": 4, "low_days": 3.5, "high_days": 4.5}
        chances = answer["details"][0]
        assert chances["title"] == "Chance the City marks it closed, given it is still open"
        assert [row["label"] for row in chances["rows"]] == ["Within 1 more day", "Within 3 more days", "Within 7 more days"]

    def test_rule_8_line_b_no_number_when_most_are_still_open_a_month_on(self):
        answer = given(open_share=0.8, closed_share=0.15, median_more_days=None, chance_within_window=0.27)
        assert answer["contract"] == {"version": "0.1", "rule": 8, "line": "B"} and answer["shown"] is None
        assert answer["headline"] == "Most requests like this are still open a month from now."
        assert answer["sentences"] == ["Open for 9 days. This is a usual wait for this kind of request.", "About 3 in 10 are closed within a month."]

    def test_every_estimate_says_it_is_no_commitment_and_a_stand_in_says_what_it_is(self):
        assert given()["caveats"] == ["An estimate from past requests, not a commitment by the City. Preview: the method behind this has not been validated yet."]
        checked = given(method=CHECKED)
        assert checked["caveats"] == ["An estimate from past requests, not a commitment by the City."] and checked["method"]["validated"] is True
        about = [block for block in given()["details"] if block["title"] == "About this estimate"][0]["text"]
        assert "checked on past requests only" in about and "stand-in" in about

    def test_the_estimate_for_a_new_request_is_never_put_beside_an_open_request(self):
        for answer in (given(), given(open_share=0.8, median_more_days=None), given(age_days=45.0), given(open_share=0.1)):
            text = str(answer)
            assert "new request" not in text and "Typical time" not in text


class TestTheWordsOfLineA:
    @pytest.mark.parametrize("days,words", [
        (0.0, "about 1 more day"), (1.49, "about 1 more day"), (1.5, "about 2 more days"), (4.2, "about 4 more days"), (10.49, "about 10 more days"),
        (10.5, "about 2 more weeks"), (17.49, "about 2 more weeks"), (17.5, "about 3 more weeks"), (24.49, "about 3 more weeks"), (24.5, "about a month more"),
        (30.0, "about a month more"),
    ])
    def test_the_steps_are_the_contract_s(self, days, words):
        shown = contract.shown_more(days)
        assert shown.phrase == words and shown.low_days <= days < shown.high_days and shown.phrase.startswith("about")

    @pytest.mark.parametrize("open_share,closed_share,band,label,first,second", [
        (0.51, 0.4, 1, "A usual wait", "This is a usual wait for this kind of request.", None),
        (0.5, 0.42, 2, "Longer than most", "This is taking longer than most requests of this kind.", "About 4 in 10 are closed by now."),
        (0.21, 0.7, 2, "Longer than most", "This is taking longer than most requests of this kind.", "About 7 in 10 are closed by now."),
        (0.2, 0.7, 3, "Longer than most", "This is taking longer than most comparable requests.", "About 7 in 10 are closed by now."),
        (0.05, 0.9, 3, "Longer than most", "This is taking longer than most comparable requests.", "About 9 in 10 are closed by now."),
        (0.049, 0.9, 4, "Unusually long", "This request has been open unusually long.", "Fewer than 1 in 20 of this kind are still open after this long."),
    ])
    def test_how_unusual_the_wait_is_comes_from_the_share_still_open(self, open_share, closed_share, band, label, first, second):
        line = contract.wait_line(open_share, closed_share)
        assert (line["band"], line["label"], line["lines"][0]) == (band, label, first)
        assert (line["lines"][1] if len(line["lines"]) > 1 else None) == second

    def test_closed_by_now_is_said_from_the_closed_share_and_not_from_everything_that_is_no_longer_open(self):
        # A third of this type is handed to another team. Those requests are not open, and they are not closed either.
        line = contract.wait_line(0.3, 0.37)
        assert line["lines"][1] == "About 4 in 10 are closed by now."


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

    def test_an_ordinary_wait_gets_a_number_and_an_unusual_one_does_not(self, method):
        usual = open_request(method, "Pothole", NOW - pd.Timedelta(days=2), NOW)
        assert usual["contract"]["rule"] == 8 and usual["contract"]["line"] == "A" and usual["numbers"]["median_more_days"] is not None
        assert usual["headline"].startswith("About ") and usual["method"]["validated"] is False
        unusual = open_request(method, "Illegal Parking", NOW - pd.Timedelta(days=2), NOW)
        assert unusual["contract"]["rule"] == 7 and unusual["shown"] is None
        assert unusual["numbers"]["median_more_days"] is None and unusual["numbers"]["chance_within_more_days"] == {}, "no number is left in the answer for someone to read"
        thin = open_request(method, "Needle Pickup", NOW - pd.Timedelta(days=3), NOW)
        assert thin["contract"]["rule"] == 6 and thin["numbers"]["earlier_requests_that_waited_this_long"] in (None, 10, 20, 30)
        old = open_request(method, "Pothole", NOW - pd.Timedelta(days=40), NOW)
        assert old["contract"]["rule"] == 5 and old["numbers"]["chance_within_more_days"] == {}
        slow = open_request(method, "Sidewalk Repair", NOW - pd.Timedelta(days=12), NOW)
        assert slow["contract"] == {"version": "0.1", "rule": 8, "line": "B"} and slow["headline"] == contract.LINE_B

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
