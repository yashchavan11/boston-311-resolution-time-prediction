"""The contract as code, and the scoring of its sentences. Invented numbers only."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmarks.request_signals import open_screens as screens
from benchmarks.request_signals import open_wording as wording
from benchmarks.request_signals import report_fields
from benchmarks.request_signals import still_open as so
from benchmarks.request_signals.counting import EDGES

CONTRACT = (Path(__file__).resolve().parents[1] / "docs" / "product" / "open_request_contract.md").read_text(encoding="utf-8")


def invented_curves(rows=40, seed=3):
    """Closing and hand-off curves that behave like real ones: they only rise, and together stay under one."""
    rng = np.random.default_rng(seed)
    hazards = rng.dirichlet([1.2, 0.2, 6.0], size=(rows, len(EDGES)))
    still = np.cumprod(hazards[:, :, 2], axis=1)
    before = np.concatenate([np.ones((rows, 1)), still[:, :-1]], axis=1)
    return np.cumsum(before * hazards[:, :, 0], axis=1), np.cumsum(before * hazards[:, :, 1], axis=1)


# ---- reading a curve ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("age", [1 / 48, 1 / 24, 3 / 24, 0.5, 0.9, 1.0, 1.7, 4.0, 6.3, 12.0, 29.9, 30.0, 89.0, 90.0, 200.0])
def test_the_plain_functions_give_the_numbers_of_the_study(age):
    closed, handed_off = invented_curves()
    expected_closed, expected_open = so.at_time(closed, handed_off, age)
    expected = so.chance_from_here(closed, handed_off, age, 7.0)
    for i in range(len(closed)):
        got_closed, got_open = screens.shares_at(EDGES, closed[i], handed_off[i], age)
        assert got_closed == pytest.approx(expected_closed[i], abs=1e-12)
        assert got_open == pytest.approx(expected_open[i], abs=1e-12)
        chance = screens.chance_closed_within(EDGES, closed[i], handed_off[i], age, 7.0)
        assert (chance is None and np.isnan(expected[i])) or chance == pytest.approx(expected[i], abs=1e-12)


def test_nothing_is_closed_at_filing_and_no_chance_is_given_where_nothing_is_left_open():
    closed, handed_off = invented_curves(1)
    assert screens.shares_at(EDGES, closed[0], handed_off[0], 0.0) == (0.0, 1.0)
    all_closed = [1.0] * len(EDGES)
    assert screens.chance_closed_within(EDGES, all_closed, [0.0] * len(EDGES), 2.0, 7.0) is None


# ---- which screen ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("given, rule", [
    (dict(age=9, still_open=0.4, stayed_open=500, closed=True, out_of_date=True, type_has_estimate=False), 1),
    (dict(age=9, still_open=0.4, stayed_open=500, out_of_date=True, type_has_estimate=False), 2),
    (dict(age=9, still_open=0.4, stayed_open=500, type_has_estimate=False), 3),
    (dict(age=0.04, still_open=0.99, stayed_open=500), 4),
    (dict(age=1 / 24, still_open=0.99, stayed_open=500), 8),
    (dict(age=30.01, still_open=0.1, stayed_open=5), 5),
    (dict(age=30.0, still_open=0.2, stayed_open=5), 6),
    (dict(age=0.5, still_open=0.2, stayed_open=500), 6),
    (dict(age=9, still_open=0.201, stayed_open=99.9), 7),
    (dict(age=0.99, still_open=0.4, stayed_open=500), 8),
    (dict(age=1.0, still_open=0.4, stayed_open=100), 9),
    (dict(age=30.0, still_open=0.4, stayed_open=100), 9),
])
def test_the_first_rule_that_applies_decides(given, rule):
    if rule == 8 and screens.ESTIMATE_FROM_DAYS <= 1 / 24:
        rule = 9
    assert screens.choose(**given).rule == rule


def test_an_open_request_is_never_sent_to_the_answer_for_a_new_one_from_an_hour_on():
    for age in (1 / 24, 0.2, 1, 5, 30, 31, 400):
        for still_open in (0.0, 0.1, 0.3, 0.9):
            for stayed_open in (0, 50, 5000):
                assert screens.choose(age, still_open, stayed_open).screen != screens.JUST_FILED


# ---- the words ---------------------------------------------------------------------------------------------------------

def test_the_primary_answer_changes_at_a_half_and_at_a_fifth():
    said = [screens.primary_answer(share) for share in (1.0, 0.51, 0.5, 0.21, 0.2, 0.0)]
    assert said == [screens.USUAL_WAIT] * 2 + [screens.LONGER] * 2 + [screens.MUCH_LONGER] * 2


def test_the_weekly_sentence_says_what_happened_to_others_and_never_a_number_of_days():
    assert screens.weekly_sentence(0.31) == "About 3 in 10 similar requests that were still open this long were closed within the next week."
    assert screens.weekly_sentence(0.049).startswith("Very few similar requests")
    assert screens.weekly_sentence(0.05).startswith("About 1 in 10")
    for chance in np.linspace(0, 1, 101):
        sentence = screens.weekly_sentence(float(chance))
        assert "were closed" in sentence and "will" not in sentence.split()
        assert not re.search(r"\d+ (more )?days?", sentence)


def test_the_status_line_counts_whole_days_and_says_when_the_word_is_old():
    assert screens.status_line(0.9) == "Open for less than a day"
    assert screens.status_line(1.0) == "Open for 1 day"
    assert screens.status_line(9.96) == "Open for 9 days"
    assert screens.status_line(9.96, as_of="22 December") == "Open as of 22 December"


def test_a_screen_with_an_estimate_holds_one_answer_one_estimate_and_one_action():
    shown = screens.screen(9.3, 0.4, 800, 0.58, 0.31, 0.55)
    assert (shown["rule"], shown["status"], shown["primary"]) == (9, "Open for 9 days", screens.LONGER)
    assert shown["weekly"].startswith("About 3 in 10")
    assert shown["explanation"] is None
    assert shown["next_action"] == screens.NEXT_ACTION
    front = " ".join(str(shown[k]) for k in ("status", "primary", "weekly"))
    assert len(re.findall(r"\d+ in 10", front)) == 1 and "month" not in front
    assert shown["details"][0] == "About 6 in 10 requests of this kind are closed by now."
    assert "About 6 in 10 were closed within a month." in shown["details"]      # 0.55, a half rounded up


@pytest.mark.parametrize("given, rule", [
    (dict(age=9, still_open=0.1, stayed_open=800), 6), (dict(age=40, still_open=0.4, stayed_open=800), 5), (dict(age=9, still_open=0.4, stayed_open=20), 7),
    (dict(age=9, still_open=0.4, stayed_open=800, estimate_paused=True), 9), (dict(age=9, still_open=0.4, stayed_open=800, may_compare=False), 9),
    (dict(age=9, still_open=0.4, stayed_open=800, out_of_date=True), 2), (dict(age=9, still_open=0.4, stayed_open=800, closed=True, closed_on="22 December"), 1),
    (dict(age=9, still_open=0.4, stayed_open=800, type_has_estimate=False), 3)])
def test_no_other_screen_carries_an_estimate(given, rule):
    shown = screens.screen(closed_by_now=0.5, week=0.3, month=0.5, **given)
    assert shown["rule"] == rule and shown["weekly"] is None
    assert not any("were closed within" in line for line in shown["details"])


def test_an_unusually_long_wait_is_explained_without_a_number():
    shown = screens.screen(20, 0.04, 900, 0.95, 0.1, 0.2)
    assert shown["primary"] == screens.MUCH_LONGER and shown["explanation"] == screens.UNUSUAL_WHY
    assert not re.search(r"\d", shown["primary"] + shown["explanation"])


def test_the_month_is_never_said_to_be_less_likely_than_the_week():
    shown = screens.screen(9, 0.4, 800, 0.6, 0.42, 0.31)
    assert "About 4 in 10 were closed within a month." in shown["details"]


def test_nothing_shown_promises_blames_or_calls_closed_fixed():
    texts = [screens.UNUSUAL_WHY, screens.STALE_DATA, screens.CLOSED_MEANS, screens.NOT_A_PROMISE, *screens.WHY_NO_ESTIMATE.values(), screens.USUAL_WAIT, screens.LONGER, screens.MUCH_LONGER]
    texts += [f(float(c)) for c in np.linspace(0, 1, 21) for f in (screens.weekly_sentence, screens.monthly_sentence, screens.closed_by_now_sentence)]
    for text in texts:
        assert not re.search(r"\b(fixed|repaired|guarantee|will be|negligen|fault|escalate|complain)\b", text, re.I), text
        assert chr(8212) not in text


# ---- scoring the words ---------------------------------------------------------------------------------------------------

def test_a_sentence_holds_when_what_happened_gives_the_same_sentence():
    say = screens.weekly_sentence
    assert wording.holds(say(0.3), 0.26, say) and wording.holds(say(0.3), 0.34, say)
    assert not wording.holds(say(0.3), 0.36, say) and not wording.holds(say(0.3), 0.24, say)
    assert wording.holds(say(0.01), 0.049, say) and not wording.holds(say(0.01), 0.06, say)
    assert wording.holds(say(0.8), 0.52, say) and not wording.holds(say(0.8), 0.49, say)
    full = wording.full_weekly_sentence
    assert wording.holds(full(0.8), 0.76, full) and not wording.holds(full(0.8), 0.70, full)
    assert full(0.97).startswith("Nearly all") and full(0.5) == say(0.5)


def test_the_number_a_reader_takes_from_a_sentence():
    full = wording.full_weekly_sentence
    assert [wording.value_of(full(c)) for c in (0.01, 0.12, 0.5, 0.74, 0.99)] == [0.025, 0.1, 0.5, 0.7, 0.975]
    assert wording.value_of(screens.weekly_sentence(0.9)) == 0.8
    values = [wording.value_of(screens.weekly_sentence(float(c))) for c in np.linspace(0, 1, 101)]
    assert values == sorted(values)


def test_words_are_the_contract_s_own_for_every_chance():
    chances = np.array([0.3, 0.02, 0.3, 0.77])
    assert list(wording.words_of(chances, screens.weekly_sentence)) == [screens.weekly_sentence(float(c)) for c in chances]


def test_the_interval_moves_whole_weeks_so_that_repeated_moments_do_not_narrow_it():
    rng = np.random.default_rng(1)
    opened = pd.Series(pd.Timestamp("2026-08-03") + pd.to_timedelta(rng.integers(0, 84, 600), unit="D"))
    answer = (rng.random(600) < 0.3).astype(float)
    once = wording.interval(answer, opened)
    five_times = wording.interval(np.tile(answer, 5), pd.concat([opened] * 5, ignore_index=True))
    assert once == pytest.approx(five_times, abs=1e-12)
    assert once[0] < answer.mean() < once[1]


def test_the_distance_by_issue_type_does_not_let_two_wrong_types_cancel():
    service = np.array(["a"] * 600 + ["b"] * 600 + ["few"] * 10)
    answer = np.concatenate([np.repeat([1.0, 0.0], [300, 300]), np.repeat([1.0, 0.0], [60, 540]), np.ones(10)])
    said = np.full(len(answer), 0.3)
    distance, types = wording.distance_by_type(said, answer, service, np.ones(len(answer), dtype=bool))
    assert types == 2 and distance == pytest.approx(0.2)


def test_every_table_of_the_study_is_registered():
    for name in ("weekly_sentences", "under_a_day", "screens", "primary_answers", "by_period", "by_type", "details", "cost_of_words", "next_wait"):
        assert f"open_wording/{name}.csv" in report_fields.REGISTRY
    assert "open_wording" in report_fields.LEDGER
