"""Use synthetic calendars and two invented experts. No encoder or model loading."""
import numpy as np
import pandas as pd
import pytest

from b311.resident_lab.ensemble import DAY_NS, ForecastClock, INCUMBENT
from benchmarks.forecast_sensitivity import clock_error, compare_weighting, text_clock


@pytest.mark.parametrize("filed, checked, date_changed, offset_changed", [
    ("2027-01-03T22:59:59-05:00", "2027-01-04T00:00:30-05:00", True, False),
    ("2027-03-14T00:59:59-05:00", "2027-03-14T03:00:30-04:00", False, True),
    ("2027-11-07T00:59:59-04:00", "2027-11-07T01:00:30-05:00", False, True),
])
def test_check_clock_can_cross_midnight_or_a_boston_offset_change(filed, checked, date_changed, offset_changed):
    result = clock_error(pd.Timestamp(filed), pd.Timestamp(checked))
    assert result.lost_seconds == 299
    assert result.wrong_check_slot
    assert result.wrong_boston_date == result.ambiguous_boston_date == date_changed
    assert result.wrong_utc_offset == result.ambiguous_utc_offset == offset_changed


def test_the_same_observed_slot_can_be_ambiguous_even_without_error():
    filed = pd.Timestamp("2027-01-03T22:55:00-05:00")
    checked = pd.Timestamp("2027-01-03T23:59:59-05:00")
    correct = clock_error(filed, checked)
    shifted = clock_error(filed + pd.Timedelta(seconds=2), checked + pd.Timedelta(seconds=2))
    assert correct.ambiguous_boston_date and shifted.ambiguous_boston_date
    assert not correct.wrong_boston_date and shifted.wrong_boston_date
    assert correct.lost_seconds == 0 and not correct.wrong_check_slot


def test_clock_scope_is_explicit():
    start = pd.Timestamp("2027-01-03T12:00Z")
    with pytest.raises(ValueError):
        clock_error(start.tz_localize(None), start)
    with pytest.raises(ValueError):
        clock_error(start, start + pd.Timedelta(milliseconds=1))
    with pytest.raises(ValueError):
        clock_error(start, start - pd.Timedelta(seconds=1))
    with pytest.raises(ValueError):
        clock_error(start, start + pd.Timedelta(days=31))


def panel(reverse=False, second=14 * DAY_NS):
    # First fold: the challenger is good only where the text route is active.
    # Its advantage cancels on the entire fold, while the deployed fallback
    # makes its predictions irrelevant wherever no terms survive.
    fold = np.repeat([0, 1], 200)
    observed = np.array([DAY_NS, second + DAY_NS], dtype=np.int64)[fold]
    schedule = np.array([0, second], dtype=np.int64)[fold]
    clock = ForecastClock(observed, schedule, fold, np.ones(len(fold), bool))
    present = np.arange(len(fold)) % 200 < 100
    label = np.broadcast_to(np.arange(len(fold))[:, None] % 2, (len(fold), 3)).astype(float)
    useful = present.copy()
    if reverse:
        useful[fold == 1] = False
    agrees = np.where(useful[:, None], label, 1. - label)
    estimates = {INCUMBENT: np.full_like(label, .5), "alternative": .1 + .8 * agrees}
    return estimates, tuple(estimates), label, clock, present, (0, second)


@pytest.mark.parametrize("weekly", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_changing_only_the_weighting_population_can_help_or_hurt(weekly, reverse):
    args = panel(reverse)
    result = compare_weighting(*args, weekly=weekly, observed_until_ns=23 * DAY_NS)
    assert result.all_eligible_fit == pytest.approx(.25)
    assert (result.active_only_fit > result.all_eligible_fit) == reverse
    # Neither input mask was modified in place.
    assert args[3].usable.all() and args[4].sum() == 200


def test_a_label_on_the_fold_cutoff_cannot_influence_weights():
    equality = compare_weighting(*panel(second=8 * DAY_NS), weekly=True, observed_until_ns=20 * DAY_NS)
    visible = compare_weighting(*panel(second=8 * DAY_NS + 1), weekly=True, observed_until_ns=20 * DAY_NS)
    assert equality.active_only_fit == .25
    assert visible.active_only_fit < .25


def test_scoring_also_needs_full_follow_up_through_the_last_deadline():
    args = panel()
    at_end = compare_weighting(*args, weekly=True, observed_until_ns=22 * DAY_NS)
    later = compare_weighting(*args, weekly=True, observed_until_ns=22 * DAY_NS + 1)
    assert at_end.active_only_fit == .25
    assert later.active_only_fit < .25
    with pytest.raises(ValueError):
        compare_weighting(*args, weekly=True, observed_until_ns=14 * DAY_NS)


def test_no_usable_words_means_identical_fallback_predictions():
    estimates, names, truth, clock, terms, publications = panel()
    terms[:] = False
    result = compare_weighting(estimates, names, truth, clock, terms, publications,
                               weekly=False, observed_until_ns=23 * DAY_NS)
    assert result.all_eligible_fit == result.active_only_fit == .25


def test_a_term_cannot_reopen_an_ineligible_forecast_route():
    _, _, _, clock, present, _ = panel()
    clock.usable[0] = False
    limited = text_clock(clock, present)
    assert not limited.usable[0] and limited.usable[1]
    assert np.array_equal(limited.usable, clock.usable & present)
    with pytest.raises(ValueError):
        text_clock(clock, present[:-1])
    with pytest.raises(ValueError):
        text_clock(clock, present.astype(int))
