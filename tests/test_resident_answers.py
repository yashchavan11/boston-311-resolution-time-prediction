"""The one line a resident reads, and the words around it (b311/serving/display.py).

These tests pin the wording rules: which duration gets which words, when no
duration is shown, and what the page is told beside the main line. They use
hand-made inputs. No model and no City data are involved.
"""

import math
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from b311.serving import display as d

T = pd.Timestamp
SHAPE = {"kind", "headline", "tone", "assessment", "sentences", "caveats", "details", "shown"}
STAND_IN = {"id": "stand-in", "validated": False, "label": "a preview method"}
VALIDATED = {"id": "checked", "validated": True, "label": "a checked method"}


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

    @pytest.mark.parametrize("days,words", [
        (0.0, "less than a day"), (0.49, "less than a day"), (0.5, "about another day"), (1.49, "about another day"), (1.5, "about 2 more days"),
        (4.2, "about 4 more days"), (13.5, "about 2 more weeks"), (20.0, "about 3 more weeks"), (28.0, "about another month"), (60.0, "about 2 more months"),
    ])
    def test_how_much_longer_is_coarser_below_a_day(self, days, words):
        assert d.shown_remaining(days).phrase == words

    @pytest.mark.parametrize("words", [d.shown_duration, d.shown_remaining])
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

    @pytest.mark.parametrize("share,words", [(0.0, "very few"), (0.05, "very few"), (0.06, "about 1 in 10"), (0.31, "about 3 in 10"), (0.45, "about half"),
                                             (0.54, "about half"), (0.55, "about 6 in 10"), (0.94, "about 9 in 10"), (0.95, "almost all"), (1.0, "almost all")])
    def test_a_share_in_everyday_words(self, share, words):
        assert d.in_ten(share) == words

    def test_a_share_as_the_subject_of_a_sentence_keeps_its_grammar(self):
        assert d.requests_like_this(0.3) == "about 3 in 10 requests like this"
        assert d.requests_like_this(0.5) == "about half of requests like this"
        assert d.requests_like_this(0.99) == "almost all requests like this"

    def test_dates_do_not_depend_on_the_machine_s_language(self):
        moment = T("2026-12-04 08:05")
        assert d.day_text(moment) == "Friday, December 4" and d.short_day(moment) == "Dec 4" and d.moment_text(moment) == "Dec 4, 8:05 AM"
        assert d.moment_text(T("2026-12-04 00:30")) == "Dec 4, 12:30 AM" and d.moment_text(T("2026-12-04 12:00")) == "Dec 4, 12:00 PM"
        assert d.moment_text(T("2026-12-04 23:59")) == "Dec 4, 11:59 PM"

    @pytest.mark.parametrize("age,words", [(0.01, "less than an hour"), (1 / 24, "1 hour"), (5.2 / 24, "5 hours"), (0.99, "24 hours"), (1.0, "1 day"),
                                           (1.49, "1 day"), (8.75, "9 days"), (1200.0, "1,200 days")])
    def test_how_long_a_request_has_been_open(self, age, words):
        assert d.elapsed_phrase(age) == words


class TestARequestNotYetMade:
    def test_a_typical_time_is_the_main_line(self):
        answer = d.new_request_answer(estimate([(1, 0.1), (3, 0.3), (7, 0.62), (14, 0.8), (30, 0.93)], typical=5.01, low=1.0, high=21.0), "supported")
        assert set(answer) == SHAPE and answer["kind"] == "new_request" and answer["headline"] == "About 5 days" and answer["tone"] == "neutral"
        assert answer["sentences"] == ["That is the typical time for the City to mark a request like this closed.", "Most are closed in a day to 3 weeks."]
        assert answer["caveats"] == [] and answer["shown"] == {"text": "about 5 days", "unit": "day", "count": 5, "low_days": 4.5, "high_days": 5.5}

    def test_without_an_upper_end_it_says_how_many_are_not_closed_in_time_and_never_calls_them_open(self):
        # Some of those requests were handed to another team. They are not closed and not open either.
        answer = d.new_request_answer(estimate([(1, 0.05), (3, 0.51), (7, 0.6), (14, 0.65), (30, 0.7)], typical=2.9, low=1.2, high=None), "supported")
        assert answer["headline"] == "About 3 days" and answer["sentences"][1] == "About 3 in 10 are not marked closed within 30 days."
        assert "still open" not in " ".join(answer["sentences"])

    def test_no_typical_time_means_the_main_line_says_more_than_the_longest_horizon(self):
        answer = d.new_request_answer(estimate([(1, 0.01), (3, 0.03), (7, 0.08), (14, 0.15), (30, 0.31)]), "supported")
        assert answer["headline"] == "More than a month" and answer["shown"] is None
        assert answer["sentences"] == ["Most requests like this are not marked closed within 30 days.", "About 3 in 10 are."]
        shorter = d.new_request_answer(estimate([(1, 0.01), (3, 0.03), (7, 0.08), (14, 0.15)], longest=14), "supported")
        assert shorter["headline"] == "More than 14 days"

    def test_a_figure_that_has_not_had_its_final_check_is_marked_only_where_the_main_line_rests_on_it(self):
        note = {30: "The 30-day figure is validated on development data only."}
        resting = d.new_request_answer(estimate([(1, 0.0), (3, 0.1), (7, 0.2), (14, 0.4), (30, 0.7)], typical=19.0, low=3.0, high=None, notes=note), "supported")
        assert resting["headline"] == "About 3 weeks" and resting["caveats"] == ["Less certain: the 30-day figure has not had its final check yet."]
        not_resting = d.new_request_answer(estimate([(1, 0.1), (3, 0.3), (7, 0.62), (14, 0.8), (30, 0.93)], typical=5.0, low=1.0, high=21.0, notes=note), "supported")
        assert not_resting["caveats"] == [], "five days rests on the 7-day figure, which was checked"
        beyond = d.new_request_answer(estimate([(1, 0.0), (3, 0.1), (7, 0.2), (14, 0.3), (30, 0.4)], notes=note), "supported")
        assert beyond["headline"] == "More than a month" and beyond["caveats"] == ["Less certain: the 30-day figure has not had its final check yet."]
        chances = [block for block in resting["details"] if block["type"] == "chances"][0]
        assert chances["rows"][-1] == {"label": "Within 30 days", "share": 0.7, "text": "70%", "note": note[30]}, "the full label stays on the figure itself"

    def test_the_folded_details_hold_the_chances_the_kinds_of_closure_and_the_evidence(self):
        kinds = {"closed_cases": 1234, "resolved": 0.91, "noted": 0.06, "transferred": 0.02, "not_stated": 0.001}
        evidence = {"cases_on_record": 4321, "on_record_since": "5 Nov 2026", "opened_last_28_days": 321, "open_now": 55}
        answer = d.new_request_answer(estimate([(1, 0.1), (3, 0.3), (7, 0.62)], typical=5.0, low=1.0, high=None, longest=7), "supported", closure_kinds=kinds, evidence=evidence)
        titles = [block["title"] for block in answer["details"]]
        assert titles == ["Chance the City has marked it closed", "What closed has meant for this type", "What this is based on", "What closed means"]
        text = answer["details"][1]["text"]
        assert text.startswith("Of 1,234 recent requests of this type that the City closed: 91% were marked resolved; 6% were marked noted")
        assert "passed to another team, which this estimate does not count as closed" in text and "gave no reason" not in text
        assert answer["details"][2]["rows"] == [["Requests of this type on record", "4,321"], ["In the City's new system since", "5 Nov 2026"],
                                                ["Opened in the last 28 days", "321"], ["Open right now", "55"]]

    @pytest.mark.parametrize("status,held_back,headline,reason", [
        ("limited", False, "No estimate yet", "too_new"), ("limited", True, "No estimate for this type", "held_back"),
        ("unsupported", False, "Not enough information", "too_few"), ("unavailable", False, "No estimate right now", "data_too_old"),
    ])
    def test_no_estimate_says_why(self, status, held_back, headline, reason):
        counts = [{"days": 1, "closed": 40, "of": 200}, {"days": 3, "closed": 90, "of": 180}]
        answer = d.new_request_answer(None, status, held_back=held_back, counts=counts if status == "limited" else None)
        assert set(answer) == SHAPE | {"reason"} and answer["kind"] == "no_estimate" and answer["headline"] == headline and answer["reason"] == reason
        assert answer["tone"] == "none" and answer["shown"] is None and len(answer["sentences"]) == 1
        if status == "limited":
            block = answer["details"][0]
            assert block["rows"] == [["Marked closed within 1 day", "40 of 200 recent requests old enough to tell"], ["Marked closed within 3 days", "90 of 180 recent requests old enough to tell"]]
            assert "not a forecast" in answer["details"][1]["text"]


class TestARequestThatIsStillOpen:
    def answer(self, **changes):
        given = dict(age_days=9.2, open_share=0.31, median_more_days=4.2, chance_within_more={1: 0.1, 3: 0.3, 7: 0.6, 30: 0.8}, window_days=30, covered=True,
                     method=STAND_IN, typical_new_days=5.0)
        given.update(changes)
        return d.open_request_answer(**given)

    def test_the_main_line_is_how_much_longer_and_the_label_says_how_the_wait_compares(self):
        answer = self.answer()
        assert set(answer) == SHAPE | {"method"} and answer["kind"] == "open_request"
        assert answer["headline"] == "About 4 more days" and answer["tone"] == "longer" and answer["assessment"] == "Longer than usual"
        assert answer["sentences"] == ["Open for 9 days.", "Only about 3 in 10 requests like this are still open at this point."]
        assert answer["shown"]["text"] == "about 4 more days" and answer["method"] == STAND_IN

    @pytest.mark.parametrize("share,age,tone,label,comparison", [
        (0.83, 2.0, "usual", "Within the usual wait", "About 8 in 10 requests like this are still open at this point."),
        (0.5, 2.0, "usual", "Within the usual wait", "About half of requests like this are still open at this point."),
        (0.62, 21.0, "usual", "A long wait is usual here", "About 6 in 10 requests like this are still open at this point."),
        (0.49, 2.0, "longer", "Longer than usual", "Only about half of requests like this are still open at this point."),
        (0.1, 2.0, "longer", "Longer than usual", "Only about 1 in 10 requests like this are still open at this point."),
        (0.09, 2.0, "much_longer", "Much longer than usual", "Fewer than 1 in 10 requests like this are still open at this point."),
        (0.01, 2.0, "much_longer", "Much longer than usual", "Very few requests like this are still open at this point."),
    ])
    def test_the_comparison_comes_from_the_share_of_similar_requests_still_open(self, share, age, tone, label, comparison):
        answer = self.answer(open_share=share, age_days=age)
        assert (answer["tone"], answer["assessment"], answer["sentences"][1]) == (tone, label, comparison)

    def test_a_method_that_is_not_validated_says_so_on_the_answer_and_a_validated_one_does_not(self):
        preview = self.answer()
        assert preview["caveats"] == ["Preview estimate: the method behind it is not validated yet."]
        assert any(block["title"] == "About this estimate" and "not been validated" in block["text"] for block in preview["details"])
        checked = self.answer(method=VALIDATED)
        assert checked["caveats"] == [] and not any(block["title"] == "About this estimate" for block in checked["details"])

    def test_when_the_curve_names_no_middle_the_main_line_says_what_it_does_support(self):
        answer = self.answer(median_more_days=None, chance_within_more={1: 0.02, 3: 0.05, 7: 0.1, 30: 0.27})
        assert answer["headline"] == "Probably more than a month" and answer["shown"] is None
        assert answer["sentences"][-1] == "Of those still open now, about 3 in 10 are marked closed within the next 30 days."

    def test_a_request_older_than_the_method_covers_gets_the_comparison_and_no_number(self):
        answer = self.answer(age_days=45.0, covered=False, median_more_days=None, chance_within_more={})
        assert answer["headline"] == "Longer than usual" and answer["assessment"] is None, "the label is not repeated under itself"
        assert answer["sentences"] == ["Open for 45 days.", "Only about 3 in 10 requests like this are still open at this point.",
                                       "We can't estimate how much longer for a request that has been open this long."]
        assert answer["caveats"] == [] and answer["shown"] is None and not any(block["type"] == "chances" for block in answer["details"])

    def test_a_quick_request_last_seen_open_a_day_ago_is_probably_closed_by_now(self):
        answer = self.answer(open_share=0.02, age_days=0.9, median_more_days=0.0, closed_since_update=0.8, updated_text="Dec 9, 8:30 AM")
        assert answer["headline"] == "Probably closed by now" and answer["tone"] == "neutral" and answer["assessment"] is None
        assert answer["sentences"] == ["It was still open when the City's records were last updated (Dec 9, 8:30 AM).",
                                       "Most requests like this that were open at that point have been marked closed since."]
        not_yet = self.answer(closed_since_update=0.3, updated_text="Dec 9, 8:30 AM")
        assert not_yet["headline"] == "About 4 more days"

    def test_a_request_described_by_its_day_alone_says_how_long_in_its_own_words(self):
        assert self.answer(opening="Open since yesterday.", age_days=1.1)["sentences"][0] == "Open since yesterday."

    def test_the_details_give_the_chances_given_still_open_and_the_comparison_with_a_new_request(self):
        answer = self.answer()
        chances = answer["details"][0]
        assert chances["title"] == "Chance the City marks it closed, given it is still open"
        assert [row["label"] for row in chances["rows"]] == ["Within 1 more day", "Within 3 more days", "Within 7 more days", "Within 30 more days"]
        assert answer["details"][1]["rows"] == [["Typical time for a new request of this type", "about 5 days"], ["Requests like this still open at this point", "31%"]]


class TestARequestTheCityHasClosed:
    NOW = T("2026-12-10 13:00")

    @pytest.mark.parametrize("closed_at,headline", [("2026-12-10 09:00", "Closed today"), ("2026-12-09 23:50", "Closed yesterday"),
                                                    ("2026-12-04 10:00", "Closed on Dec 4"), ("2025-12-31 10:00", "Closed on Dec 31, 2025")])
    def test_a_closure_is_a_past_event_so_it_gets_its_date(self, closed_at, headline):
        answer = d.closed_request_answer("resolved", 4.2, T(closed_at), self.NOW)
        assert set(answer) == SHAPE and answer["kind"] == "closed_request" and answer["tone"] == "closed" and answer["headline"] == headline

    @pytest.mark.parametrize("kind", ["resolved", "noted", "transferred", "referred", "duplicate", "invalid", "scheduled_automation", "unclassified", "a class added later"])
    def test_every_kind_of_closure_has_words_and_none_claims_a_repair(self, kind):
        sentence = d.closed_request_answer(kind, 4.2, T("2026-12-04 10:00"), self.NOW)["sentences"][0]
        assert "after 4 days" in sentence and "fixed" not in sentence and "repaired" not in sentence
        if kind == "noted":
            assert "no work recorded" in sentence
        if kind == "transferred":
            assert "another team or system" in sentence and "resolved" not in sentence

    def test_a_number_that_was_not_found(self):
        for kind in d.LOOKUP_MISS:
            words = {"updated": "Dec 10, 8:30 AM", "last_listed": "Monday, December 7", "last_status": "still open"}
            answer = d.lookup_miss_answer(kind, **words)
            assert set(answer) == SHAPE | {"reason"} and answer["kind"] == "lookup_miss" and answer["reason"] == kind and len(answer["sentences"]) == 2
        assert "does not mean the request does not exist" in d.lookup_miss_answer("not_found", updated="x")["sentences"][1]


class TestRulesThatHoldForEveryAnswer:
    def all_answers(self):
        note = {30: "not checked yet"}
        yield d.new_request_answer(estimate([(1, 0.1), (3, 0.3), (7, 0.62), (14, 0.8), (30, 0.93)], typical=5.0, low=1.0, high=21.0, notes=note), "supported")
        yield d.new_request_answer(estimate([(1, 0.0), (3, 0.1), (7, 0.2), (14, 0.3), (30, 0.4)], notes=note), "supported")
        for status in ("limited", "unsupported", "unavailable"):
            yield d.new_request_answer(None, status)
        for share in (0.9, 0.3, 0.02):
            for median in (None, 0.2, 4.0, 20.0):
                for covered in (True, False):
                    yield d.open_request_answer(age_days=9.0, open_share=share, median_more_days=median, chance_within_more={30: 0.4}, window_days=30,
                                                covered=covered, method=STAND_IN)
        for reason in d.NO_ESTIMATE:
            yield d.no_estimate_answer(reason)

    def test_no_answer_about_the_future_names_a_date_and_none_promises_a_repair(self):
        month = re.compile("|".join(d.MONTHS) + r"|\b(Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day\b|\b20\d\d\b")
        for answer in self.all_answers():
            text = " ".join([answer["headline"], *answer["sentences"], *answer["caveats"]])
            assert not month.search(text), text
            assert not re.search(r"\b(will be|guarantee|promise[sd]?)\b", text, flags=re.I), text
            assert answer["headline"] and answer["tone"] in d.TONES and all(isinstance(s, str) and s for s in answer["sentences"])

    def test_the_main_line_is_short_enough_to_read_at_a_glance(self):
        for answer in self.all_answers():
            assert len(answer["headline"]) <= 40, answer["headline"]
            assert len(answer["sentences"]) <= 3
