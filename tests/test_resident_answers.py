"""The one primary answer a resident reads, and the words around it (b311/serving/display.py).

These tests pin the wording rules: which duration and which share get which
words, when no duration is shown, and what stays folded under "More
details". They use hand-made inputs. No model and no City data are involved.
"""

import math
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from b311.serving import display as d
from b311.serving import open_contract as contract

T = pd.Timestamp
SHAPE = {"kind", "status_line", "headline", "tone", "sentences", "steps", "caveats", "details", "shown", "stated"}
STAND_IN = {"id": "stand-in", "validated": False, "label": "a preview method"}


def folded(answer):
    return [block["text"] for block in answer["details"] if block["type"] == "text"]


def estimate(points, typical=None, low=None, high=None, longest=30, notes=None):
    notes = notes or {}
    return {"closed_within": [{"days": days, "probability": p, **({"validation": notes[days]} if days in notes else {})} for days, p in points],
            "typical_days": typical, "range_days": {"low": low, "high": high}, "longest_horizon_days": longest}


class TestTheWordsForADuration:
    @pytest.mark.parametrize("days,words", [
        (0.0, "under an hour"), (0.5 / 24, "under an hour"), (1 / 24, "about an hour"), (1.4 / 24, "about an hour"), (1.5 / 24, "about 2 hours"),
        (3 / 24, "about 3 hours"), (19.4 / 24, "about 19 hours"), (19.5 / 24, "about a day"), (1.0, "about a day"), (1.49, "about a day"),
        (1.5, "about 2 days"), (2.5, "about 3 days"), (5.01, "about 5 days"), (13.49, "about 13 days"), (13.5, "about 2 weeks"),
        (17.49, "about 2 weeks"), (17.5, "about 3 weeks"), (24.49, "about 3 weeks"), (24.5, "about a month"), (30.0, "about a month"),
        (44.9, "about a month"), (45.0, "about 2 months"), (90.0, "about 3 months"),
    ])
    def test_each_duration_gets_its_words(self, days, words):
        assert d.shown_duration(days).phrase == words

    @pytest.mark.parametrize("words", [d.shown_duration])
    def test_every_value_lies_inside_what_its_words_stand_for_and_the_steps_leave_no_gap(self, words):
        # An evaluation asks "was the outcome inside what the words stand for", so the ranges must tile the line.
        previous = None
        value = 0.0
        while value < 130.0:
            shown = words(value)
            assert shown.low_days <= value < shown.high_days, (value, shown)
            if previous is not None and shown.phrase != previous.phrase:
                assert shown.low_days == pytest.approx(previous.high_days), "a new step starts where the last one ended"
                assert shown.low_days >= previous.low_days, "the words never go back to a shorter duration"
            previous = shown
            value += 1 / 96
        assert d.shown_duration(5.0).as_dict() == {"text": "about 5 days", "unit": "day", "count": 5, "low_days": 4.5, "high_days": 5.5}

    @pytest.mark.parametrize("bad", [None, -0.1, float("nan"), float("inf"), True])
    def test_something_that_is_not_a_duration_is_refused(self, bad):
        with pytest.raises((ValueError, TypeError)):
            d.shown_duration(bad)

    def test_halves_round_up_where_python_would_round_to_even(self):
        assert round(2.5) == 2 and d.shown_duration(2.5).phrase == "about 3 days"

    @pytest.mark.parametrize("low,high,words", [
        (1.0, 12.0, "in 1 to 12 days"), (1.0, 21.0, "in a day to 3 weeks"), (2.0, 12.0, "in 2 to 12 days"), (0.01, 12.0, "within 12 days"), (2 / 24, 4 / 24, "in 2 to 4 hours"),
        (3 / 24, 2.0, "in 3 hours to 2 days"), (3.0, 3.2, "in about 3 days"), (5.0, 20.0, "in 5 days to 3 weeks"),
    ])
    def test_a_range_is_said_as_briefly_as_it_allows(self, low, high, words):
        assert d.span_phrase(d.shown_duration(low), d.shown_duration(high)) == words

    @pytest.mark.parametrize("age,words", [(0.01, "less than an hour"), (1 / 24, "1 hour"), (5.2 / 24, "5 hours"), (0.99, "24 hours"), (1.0, "1 day"),
                                           (1.49, "1 day"), (8.75, "9 days"), (1200.0, "1,200 days")])
    def test_how_long_a_request_has_been_open(self, age, words):
        assert d.elapsed_phrase(age) == words


class TestTheWordsForAShare:
    @pytest.mark.parametrize("share,words", [(0.0, "very few"), (0.0499, "very few"), (0.05, "about 1 in 10"), (0.149, "about 1 in 10"), (0.15, "about 2 in 10"), (0.5, "about 5 in 10"),
                                             (0.62, "about 6 in 10"), (0.94, "about 9 in 10"), (0.95, "almost all"), (1.0, "almost all")])
    def test_each_share_gets_its_words(self, share, words):
        assert d.share_words(share)[0] == words

    def test_every_share_lies_inside_what_its_words_stand_for(self):
        for step in range(0, 1001):
            share = step / 1000.0
            words, low, high = d.share_words(share)
            assert low - 1e-12 <= share <= high + 1e-12, (share, words, low, high)
        for bad in (-0.01, 1.01):
            with pytest.raises(ValueError):
                d.share_words(bad)

    def test_a_stated_share_carries_what_an_evaluation_needs(self):
        assert d.stated_share(0.62, 7) == {"text": "about 6 in 10", "within_days": 7, "low_share": 0.55, "high_share": 0.65}


class TestARequestNotYetMade:
    CURVE = [(1, 0.1), (3, 0.3), (7, 0.62), (14, 0.8), (30, 0.93)]

    def test_where_the_duration_was_validated_it_is_the_whole_answer(self):
        answer = d.new_request_answer(estimate(self.CURVE, typical=5.01, low=1.0, high=21.0), "supported", typical_validated=True)
        assert set(answer) == SHAPE and answer["kind"] == "new_request" and answer["headline"] == "About 5 days" and answer["tone"] == "neutral"
        assert answer["sentences"] == ["That is the typical time until the City marks a request like this closed."] and answer["caveats"] == []
        assert answer["shown"] == {"text": "about 5 days", "unit": "day", "count": 5, "low_days": 4.5, "high_days": 5.5} and answer["stated"] is None
        assert "Most are closed in a day to 3 weeks." in folded(answer), "the spread stays, folded"

    def test_everywhere_else_one_checked_share_and_no_duration(self):
        answer = d.new_request_answer(estimate(self.CURVE, typical=5.01, low=1.0, high=21.0), "supported")
        assert set(answer) == SHAPE and answer["headline"] == "About 6 in 10 requests like this are closed within a week." and answer["sentences"] == []
        assert answer["shown"] is None and answer["stated"] == {"text": "about 6 in 10", "within_days": 7, "low_share": 0.55, "high_share": 0.65}
        assert "Most are closed in" not in " ".join(folded(answer)), "nor under More details: a duration that was not validated is not shown anywhere"

    def test_the_share_is_for_the_first_time_by_which_at_least_half_are_closed(self):
        quick = d.new_request_answer(estimate([(1, 0.97), (3, 0.99)], longest=3), "supported")
        assert quick["headline"] == "Almost all requests like this are closed within a day."
        three = d.new_request_answer(estimate([(1, 0.05), (3, 0.51), (7, 0.6)], longest=7), "supported")
        assert three["headline"] == "About 5 in 10 requests like this are closed within 3 days."
        slow = d.new_request_answer(estimate([(1, 0.01), (3, 0.03), (7, 0.08), (14, 0.15), (30, 0.31)]), "supported")
        assert slow["headline"] == "About 3 in 10 requests like this are closed within a month.", "where no checked time reaches one half, the longest one"
        rare = d.new_request_answer(estimate([(1, 0.0), (3, 0.01), (7, 0.02), (14, 0.03)], longest=14), "supported")
        assert rare["headline"] == "Very few requests like this are closed within 2 weeks."

    def test_a_figure_that_has_not_had_its_final_check_never_leads_while_a_checked_one_can(self):
        note = {30: "The 30-day figure is validated on development data only."}
        curve = estimate([(1, 0.0), (3, 0.1), (7, 0.2), (14, 0.4), (30, 0.7)], typical=19.0, low=3.0, high=None, notes=note)
        for validated in (True, False):
            answer = d.new_request_answer(curve, "supported", typical_validated=validated)
            assert answer["headline"] == "About 4 in 10 requests like this are closed within 2 weeks." and answer["shown"] is None, "19 days rests on the 30-day figure"
        chances = [block for block in answer["details"] if block["type"] == "chances"][0]
        assert chances["rows"][-1] == {"label": "Within 30 days", "share": 0.7, "text": "70%", "note": note[30]}, "the full label stays on the figure itself"
        only = d.new_request_answer(estimate([(30, 0.7)], notes=note), "supported")
        assert only["headline"].endswith("within a month.") and only["caveats"] == ["Less certain: this figure has not had its final check yet."]

    def test_the_folded_details_hold_the_chances_the_kinds_of_closure_and_the_evidence(self):
        kinds = {"closed_cases": 1234, "resolved": 0.91, "noted": 0.06, "transferred": 0.02, "not_stated": 0.001}
        evidence = {"cases_on_record": 4321, "on_record_since": "5 Nov 2026", "opened_last_28_days": 321, "open_now": 55}
        answer = d.new_request_answer(estimate([(1, 0.1), (3, 0.3), (7, 0.62)], typical=5.0, low=1.0, high=None, longest=7), "supported", closure_kinds=kinds, evidence=evidence,
                                      data_note="The City's records behind this are older than usual.")
        assert [block.get("title", block["type"]) for block in answer["details"]] == ["text", "Share marked closed, by time since reporting", "text", "What this is based on", "text", "text", "link"]
        assert folded(answer)[0] == "This estimate comes from the City's public records of past requests of this type. It is not a promise by the City."
        kinds_line = folded(answer)[1]
        assert kinds_line.startswith("Of 1,234 recent requests of this type that the City closed: 91% were marked resolved; 6% were marked noted")
        assert "passed to another team, which this estimate does not count as closed" in kinds_line and "gave no reason" not in kinds_line
        assert answer["details"][3]["rows"] == [["Requests of this type on record", "4,321"], ["In the City's new system since", "5 Nov 2026"],
                                                ["Opened in the last 28 days", "321"], ["Open right now", "55"]]
        assert folded(answer)[-1] == "The City's records behind this are older than usual." and answer["details"][-1] == d.METHOD_LINK

    @pytest.mark.parametrize("status,held_back,words,reason", [
        ("limited", False, "too new in the City's system", "too_new"), ("limited", True, "missed their last accuracy check", "held_back"),
        ("unsupported", False, "too few recent requests", "too_few"), ("unavailable", False, "out of date", "data_too_old_new"),
    ])
    def test_no_estimate_is_one_sentence_that_says_why(self, status, held_back, words, reason):
        counts = [{"days": 1, "closed": 40, "of": 200}, {"days": 3, "closed": 90, "of": 180}]
        answer = d.new_request_answer(None, status, held_back=held_back, counts=counts if status == "limited" else None)
        assert set(answer) == SHAPE | {"reason"} and answer["kind"] == "no_estimate" and words in answer["headline"] and answer["reason"] == reason
        assert answer["tone"] == "none" and answer["shown"] is None and answer["sentences"] == [] and answer["headline"].count(".") == 1
        if status == "limited":
            block = answer["details"][0]
            assert block["rows"] == [["Marked closed within 1 day", "40 of 200 recent requests old enough to tell"], ["Marked closed within 3 days", "90 of 180 recent requests old enough to tell"]]
            assert "not a forecast" in answer["details"][1]["text"]


class TestARequestTheCityHasClosed:
    NOW = T("2026-12-10 13:00")

    @pytest.mark.parametrize("closed_at,day", [("2026-12-10 09:00", "December 10"), ("2026-12-04 10:00", "December 4"), ("2025-12-31 10:00", "December 31, 2025")])
    def test_a_closure_is_a_past_event_so_it_gets_its_date(self, closed_at, day):
        answer = d.closed_request_answer("resolved", 4.2, T(closed_at), self.NOW)
        assert set(answer) == SHAPE and answer["kind"] == "closed_request" and answer["tone"] == "closed"
        assert answer["headline"] == f"The City's records show this request as closed on {day}."
        assert answer["sentences"] == ["Closed means the City has ended the case. It does not always mean the work was done."], "closed and done are told apart on the default screen"

    @pytest.mark.parametrize("kind", ["resolved", "noted", "transferred", "referred", "duplicate", "invalid", "scheduled_automation", "unclassified", "a class added later"])
    def test_how_the_city_recorded_it_stays_folded_and_none_claims_a_repair(self, kind):
        answer = d.closed_request_answer(kind, 4.2, T("2026-12-04 10:00"), self.NOW)
        how = folded(answer)[0]
        assert how.startswith("The City's record") and "fixed" not in how and "repaired" not in how and "It was open for 4 days." in folded(answer)
        if kind == "noted":
            assert "no work recorded" in how
        if kind == "transferred":
            assert "another team or system" in how and "resolved" not in how

    def test_every_miss_is_a_sentence_and_a_reason_and_none_says_the_request_does_not_exist(self):
        for kind in d.LOOKUP_MISS:
            answer = d.lookup_miss_answer(kind, details=[d.MISS_IS_NOT_ABSENCE], last_listed="December 7")
            assert set(answer) == SHAPE | {"reason"} and answer["kind"] == "lookup_miss" and answer["reason"] == kind and len(answer["sentences"]) == 1
            said = " ".join([answer["headline"], *answer["sentences"]]).lower()
            assert "does not exist" not in said and "invalid" not in said, kind
        assert folded(d.lookup_miss_answer("not_found", details=[d.MISS_IS_NOT_ABSENCE])) == ["Not finding a request here does not mean it does not exist."]


class TestRulesThatHoldForEveryAnswer:
    def all_answers(self):
        note = {30: "not checked yet"}
        for validated in (True, False):
            yield d.new_request_answer(estimate([(1, 0.1), (3, 0.3), (7, 0.62), (14, 0.8), (30, 0.93)], typical=5.0, low=1.0, high=21.0, notes=note), "supported", typical_validated=validated)
        yield d.new_request_answer(estimate([(1, 0.0), (3, 0.1), (7, 0.2), (14, 0.3), (30, 0.4)], notes=note), "supported")
        for status in ("limited", "unsupported", "unavailable"):
            yield d.new_request_answer(None, status)
        for share in (0.9, 0.3, 0.1, 0.02):
            for chance in (None, 0.02, 0.28, 0.7):
                for age, stayed in ((9.0, 5000.0), (9.0, 60.0), (45.0, 5000.0), (0.5, 5000.0)):
                    yield contract.answer(age_days=age, status_line="Open for some days", open_share=share, closed_share=1 - share, stayed_open=stayed,
                                          week_chance=chance, month_chance=chance, method=STAND_IN)
        for reason in d.NO_ESTIMATE:
            yield d.no_estimate_answer(reason)

    def test_no_answer_about_the_future_names_a_date_and_none_promises_a_repair(self):
        month = re.compile("|".join(d.MONTHS) + r"|\b(Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day\b|\b20\d\d\b")
        for answer in self.all_answers():
            text = " ".join([answer["headline"], *answer["sentences"], *answer["caveats"]])
            assert not month.search(text), text
            assert not re.search(r"\b(will be|guarantee|promise[sd]?)\b", text, flags=re.I), text       # "not a promise by the City" is said under More details
            assert answer["headline"] and answer["tone"] in d.TONES and all(isinstance(s, str) and s for s in answer["sentences"])

    def test_the_primary_answer_is_one_sentence_or_one_duration_and_little_stands_under_it(self):
        for answer in self.all_answers():
            assert len(answer["headline"]) <= 110 and answer["headline"].count(". ") == 0, answer["headline"]
            assert len(answer["sentences"]) <= 1 and len(answer["caveats"]) <= 1, answer

    def test_no_answer_shows_a_percentage_or_a_second_figure_above_the_fold(self):
        for answer in self.all_answers():
            text = " ".join([answer["headline"], *answer["sentences"], *answer["caveats"]])
            assert "%" not in text and len(re.findall(r"\d+ in 10", text)) <= 1, text
