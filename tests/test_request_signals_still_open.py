"""The study of requests that are already open: the curve between its points, who is asked, and the queue inputs.

Every fixture here is invented.
"""
import numpy as np
import pandas as pd
import pytest

from b311.target import CLOSED, COMPETING, STILL_OPEN
from benchmarks.request_signals import still_open
from benchmarks.request_signals.counting import EDGES, chance_given_still_open
from benchmarks.request_signals.still_open import DAY_NS, NO_END

HOUR_NS = DAY_NS // 24


def curves(rate_closed=0.10, rate_exit=0.02):
    """A curve with constant chances per day of closing and of being handed off, at the twenty points."""
    t = np.array(EDGES)
    total = rate_closed + rate_exit
    gone = 1.0 - np.exp(-total * t)
    return (gone * rate_closed / total)[None, :], (gone * rate_exit / total)[None, :]


# ---- the curve between its points -----------------------------------------------------------------------------------------

def test_at_a_point_of_the_curve_the_curve_is_returned():
    closed, exits = curves()
    for k in (0, 5, 12, 19):
        c, s = still_open.at_time(closed, exits, EDGES[k])
        assert c[0] == pytest.approx(closed[0, k]) and s[0] == pytest.approx(1 - closed[0, k] - exits[0, k])


@pytest.mark.parametrize("t", [0.01, 0.2, 2.5, 8.0, 17.0, 37.5, 75.0])
def test_between_points_a_constant_chance_per_day_is_recovered_exactly(t):
    closed, exits = curves(0.10, 0.02)
    c, s = still_open.at_time(closed, exits, t)
    assert s[0] == pytest.approx(np.exp(-0.12 * t), rel=1e-9)
    assert c[0] == pytest.approx((1 - np.exp(-0.12 * t)) * 0.10 / 0.12, rel=1e-9)


def test_after_the_last_point_the_curve_is_held():
    closed, exits = curves()
    assert still_open.at_time(closed, exits, 400.0)[0][0] == closed[0, -1]


def test_given_still_open_a_constant_chance_does_not_depend_on_the_age():
    closed, exits = curves(0.10, 0.02)
    expected = (1 - np.exp(-0.12 * 3)) * 0.10 / 0.12
    for age in (1.0, 2.0, 5.0, 8.5, 21.0, 30.0):
        assert still_open.chance_from_here(closed, exits, age, 3.0)[0] == pytest.approx(expected, rel=1e-9)


def test_it_agrees_with_the_earlier_formula_where_both_times_are_points_of_the_curve():
    rng = np.random.default_rng(3)
    steps = rng.uniform(0.0, 0.04, size=(50, 20))
    closed = np.cumsum(steps, axis=1); exits = np.cumsum(steps * 0.2, axis=1)
    for age, until in ((1.0, 3.0), (3.0, 7.0), (5.0, 7.0), (7.0, 14.0), (14.0, 30.0)):
        mine = still_open.chance_from_here(closed, exits, age, until - age)
        assert np.allclose(mine, chance_given_still_open(closed, exits, age, until))


def test_nothing_left_open_gives_no_ratio():
    closed = np.ones((1, 20)); exits = np.zeros((1, 20))
    assert np.isnan(still_open.chance_from_here(closed, exits, 5.0, 3.0)[0])


def test_a_flat_stretch_gives_no_chance_and_no_error():
    closed = np.full((1, 20), 0.3); exits = np.full((1, 20), 0.1)
    assert still_open.chance_from_here(closed, exits, 2.5, 3.0)[0] == pytest.approx(0.0)


# ---- who is asked ------------------------------------------------------------------------------------------------------------

def test_a_request_is_asked_about_only_at_ages_it_reached_open():
    #                closed day 4     handed off day 2   open, watched 6 days   open, watched 0.5 days
    time_days = np.array([4.0, 2.0, 6.0, 0.5]); state = np.array([CLOSED, COMPETING, STILL_OPEN, STILL_OPEN]); follow = np.array([40.0, 40.0, 6.0, 0.5])
    table = still_open.landmark_rows(time_days, state, follow, ages=(1.0, 2.0, 3.0, 5.0))
    reached = {int(r): sorted(table.loc[table["row"] == r, "age"]) for r in range(4)}
    assert reached == {0: [1.0, 2.0, 3.0], 1: [1.0], 2: [1.0, 2.0, 3.0, 5.0], 3: []}


def test_answers_follow_the_calendar_rule_and_a_hand_off_is_not_a_closure():
    time_days = np.array([4.0, 2.5, 6.0]); state = np.array([CLOSED, COMPETING, STILL_OPEN]); follow = np.array([40.0, 40.0, 6.0])
    table = pd.DataFrame({"row": [0, 0, 1, 2, 2], "age": [1.0, 3.0, 2.0, 1.0, 5.0]})
    y = still_open.answers(table, time_days, state, follow, horizons=(1.0, 3.0))
    assert y["y1"].tolist()[:3] == [0.0, 1.0, 0.0]            # closed on day 4: not by day 2, yes by day 4; the hand-off is not a closure
    assert y["y3"].tolist()[:3] == [1.0, 1.0, 0.0]
    assert y["y1"].iloc[3] == 0.0 and y["y3"].iloc[3] == 0.0   # open and watched 6 days: at age 1 both answers are known and are no
    assert np.isnan(y["y3"].iloc[4]) and y["y1"].iloc[4] == 0.0  # at age 5 it could be watched one more day, not three


def test_fold_of_places_asking_moments():
    from b311.experiments import make_folds

    folds = make_folds()
    asked = pd.Series(pd.to_datetime(["2026-08-02 23:59", "2026-08-03 00:00", "2026-08-16 23:59", "2026-08-17 00:00", "2026-11-22 12:00", "2026-11-23 00:00"]))
    assert still_open.fold_of(asked, folds).tolist() == [-1, 0, 0, 1, 7, -1]


def test_chances_never_fall_as_the_horizon_grows():
    out = still_open.monotone([np.array([0.3, 0.1]), np.array([0.2, 0.4]), np.array([0.25, 0.3])])
    assert [o.tolist() for o in out] == [[0.3, 0.1], [0.3, 0.4], [0.3, 0.4]]


def test_the_comparator_rule():
    plain, weekday = "plain", "weekday"
    assert still_open.pick_comparator({plain: 0.1000, weekday: 0.0995}, plain, weekday) == weekday      # 0.5% better: the weekday curve
    assert still_open.pick_comparator({plain: 0.1000, weekday: 0.09995}, plain, weekday) == plain       # 0.05% better: a tie goes to the plain one
    assert still_open.pick_comparator({plain: 0.1000, weekday: 0.1010}, plain, weekday) == plain


# ---- the queue ---------------------------------------------------------------------------------------------------------------

def invented_queue(seed=0, n=400):
    rng = np.random.default_rng(seed)
    service = rng.integers(0, 3, size=n)
    opened = np.sort(rng.integers(0, 60 * DAY_NS, size=n))
    duration = rng.exponential(6.0, size=n)
    ended = opened + (duration * DAY_NS).astype("int64")
    never = rng.random(n) < 0.15
    ended[never] = NO_END
    closed = (rng.random(n) < 0.8) & ~never
    return service, opened, ended, closed, duration


def by_hand(service, opened, ended, closed, duration, case, age, cutoff):
    same = service == service[case]
    on_record = same & (opened <= cutoff)
    ended_by = (ended != NO_END) & (ended <= cutoff)
    open_now = on_record & ~ended_by
    before = open_now & (opened < min(opened[case], cutoff))
    this_old = same & closed & ended_by & (duration >= age)
    in7 = this_old & (ended > cutoff - 7 * DAY_NS); in28 = this_old & (ended > cutoff - 28 * DAY_NS)
    return [open_now.sum(), before.sum(), before.sum() / max(open_now.sum(), 1), in7.sum(), in28.sum(), in7.sum() / max(in7.sum() + before.sum(), 1)]


def test_the_queue_inputs_equal_a_count_by_hand():
    service, opened, ended, closed, duration = invented_queue()
    rng = np.random.default_rng(1)
    case = rng.integers(0, len(service), size=120)
    age = rng.choice([1.0, 3.0, 7.0], size=120)
    cutoff = (((opened[case] + (age * DAY_NS).astype("int64")) // DAY_NS) * DAY_NS + 8 * HOUR_NS + HOUR_NS // 2) - rng.integers(0, 2, size=120) * DAY_NS
    got = still_open.queue_features(service, opened, ended, closed, duration, case, age, cutoff)
    for i in range(120):
        assert got.iloc[i].tolist() == pytest.approx(by_hand(service, opened, ended, closed, duration, case[i], age[i], cutoff[i])), i


def test_a_cutoff_before_the_request_s_own_filing_counts_only_what_was_on_record():
    service = np.zeros(4, dtype="int64")
    opened = np.array([1, 2, 5, 6]) * DAY_NS
    ended = np.array([NO_END, 3 * DAY_NS, NO_END, NO_END])
    closed = np.array([False, True, False, False]); duration = np.array([0.0, 1.0, 0.0, 0.0])
    got = still_open.queue_features(service, opened, ended, closed, duration, np.array([3]), np.array([1.0]), np.array([4 * DAY_NS]))
    assert got["q_open_on_record"].iloc[0] == 1 and got["q_filed_before_and_open"].iloc[0] == 1      # only the first request: the third was filed after the cutoff


def test_rewriting_everything_after_the_cutoff_changes_nothing():
    service, opened, ended, closed, duration = invented_queue(seed=5)
    rng = np.random.default_rng(2)
    case = rng.integers(0, len(service), size=60)
    age = rng.choice([1.0, 5.0, 14.0], size=60)
    cutoff = np.full(60, 30 * DAY_NS + 8 * HOUR_NS)
    on_record = opened[case] <= cutoff
    case, age, cutoff = case[on_record], age[on_record], cutoff[on_record]
    before = still_open.queue_features(service, opened, ended, closed, duration, case, age, cutoff)

    later = (ended == NO_END) | (ended > cutoff[0])
    ended2, closed2, duration2 = ended.copy(), closed.copy(), duration.copy()
    ended2[later] = NO_END; closed2[later] = ~closed[later]; duration2[later] = 999.0          # every ending after the cutoff is unwritten or changed
    new = opened > cutoff[0]
    service2 = service.copy(); service2[new] = (service[new] + 1) % 3                            # requests filed after the cutoff move to another service
    after = still_open.queue_features(service2, opened, ended2, closed2, duration2, case, age, cutoff)
    pd.testing.assert_frame_equal(before, after)


def test_the_queue_inputs_are_what_their_names_say():
    assert still_open.QUEUE == list(still_open.queue_features(np.zeros(1, dtype="int64"), np.array([0]), np.array([NO_END]), np.array([False]), np.array([0.0]),
                                                              np.array([0]), np.array([1.0]), np.array([DAY_NS])).columns)


# ---- what the trial added: a third candidate for rule 1, the recent ratio, and the middle of the remaining time ----------------------

def test_a_later_candidate_replaces_an_earlier_one_only_when_it_is_clearly_better():
    headline = {"plain": 0.1000, "weekday": 0.09995, "rescaled": 0.0990}
    assert still_open.pick_comparator(headline, "plain", "weekday", "rescaled") == "rescaled"
    assert still_open.pick_comparator({**headline, "rescaled": 0.09993}, "plain", "weekday", "rescaled") == "plain"          # all within 0.1%: the simplest
    assert still_open.pick_comparator({"plain": 0.1, "weekday": 0.098, "rescaled": 0.09795}, "plain", "weekday", "rescaled") == "weekday"   # the third is not clearly better than the second
    assert still_open.pick_comparator({"plain": 0.1, "weekday": 0.101, "rescaled": 0.0995}, "plain", "weekday", "rescaled") == "rescaled"  # judged against the one standing, not the one before it


def test_the_recent_ratio_is_what_happened_over_what_was_forecast():
    forecast = np.full(400, 0.20); happened = np.zeros(400); happened[:60] = 1.0
    assert still_open.recent_ratio(forecast, happened) == pytest.approx(60 / 80)
    assert still_open.recent_ratio(forecast[:150], happened[:150]) == 1.0                    # too few rows to trust a ratio
    assert still_open.recent_ratio(forecast, np.ones(400)) == 1.5                            # never outside its limits
    assert still_open.recent_ratio(forecast, np.zeros(400)) == 0.5
    assert still_open.recent_ratio(np.zeros(400), happened) == 1.0                           # nothing was forecast: no ratio to take
    with_gaps = happened.copy(); with_gaps[300:] = np.nan                                    # answers not on record yet are left out on both sides
    assert still_open.recent_ratio(forecast, with_gaps) == pytest.approx(60 / (300 * 0.2))


@pytest.mark.parametrize("age", [1.0, 5.0, 14.0])
def test_the_middle_of_the_remaining_time_is_recovered_for_a_constant_chance(age):
    closed, exits = curves(0.10, 0.0)                                                         # every request closes in the end, at 10% a day
    assert still_open.median_more_days(closed, exits, age)[0] == pytest.approx(np.log(2) / 0.10, abs=0.25)


def test_no_middle_is_given_where_half_of_them_never_close_in_time():
    closed, exits = curves(0.004, 0.0)                                                        # 0.4% a day: under a quarter closed after 60 more days
    assert np.isnan(still_open.median_more_days(closed, exits, 3.0)[0])
    fast, _ = curves(5.0, 0.0)                                                                # nearly everything closes within hours
    assert 0 < still_open.median_more_days(fast, exits, 0.05)[0] < 0.5
    mostly_handed_off = curves(0.02, 0.30)                                                    # most leave by a hand-off: fewer than half are ever closed
    assert np.isnan(still_open.median_more_days(*mostly_handed_off, 1.0)[0])


def test_rows_of_several_ages_each_get_their_own_answer_and_a_coarser_curve_where_nothing_is_left():
    closed, exits = curves(0.10, 0.0)
    both = (np.vstack([closed, closed, closed]), np.vstack([exits, exits, exits]))
    ages = np.array([1.0, 7.0, 7.0])
    chance, coarser = still_open.given_still_open(*both, ages, 3.0, *both)
    assert chance == pytest.approx(1 - np.exp(-0.3), abs=1e-6) and not coarser.any()          # a constant chance does not depend on the age
    emptied = both[0].copy(); emptied[2] = 1.0                                               # the third row's own curve says every request is closed by the first hour
    slow = curves(0.02, 0.0)
    chance, coarser = still_open.given_still_open(emptied, both[1], ages, 3.0, np.vstack([slow[0]] * 3), np.vstack([slow[1]] * 3))
    assert coarser.tolist() == [False, False, True]
    assert chance[2] == pytest.approx(1 - np.exp(-0.06), abs=1e-6) and chance[0] == pytest.approx(1 - np.exp(-0.3), abs=1e-6)
    nothing, coarser = still_open.given_still_open(emptied, both[1], ages, 3.0, emptied, both[1])
    assert nothing[2] == 0.0 and coarser[2]                                                  # neither curve has anything left open: zero, never a guess


def test_ratios_are_joined_by_straight_lines_and_held_outside_the_known_horizons():
    on_grid = still_open.ratio_on([0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 30.0], [0.8, 1.0, 0.6])
    assert on_grid.tolist() == pytest.approx([0.8, 0.8, 0.9, 1.0, 0.8, 0.6, 0.6])


def test_the_middle_read_off_a_rescaled_forecast_comes_later_and_can_disappear():
    closed, exits = curves(0.10, 0.0)
    plain = still_open.median_more_days(closed, exits, 3.0)[0]
    same = still_open.median_more_days(closed, exits, 3.0, scale=np.ones((1, len(still_open.MEDIAN_GRID))))[0]
    later = still_open.median_more_days(closed, exits, 3.0, scale=still_open.ratio_on(still_open.MEDIAN_GRID, [0.8, 0.8, 0.8]))[0]
    assert plain == same and later > plain + 1.5                              # 80% of the chance: half are closed about three days later
    assert later == pytest.approx(-np.log(1 - 0.5 / 0.8) / 0.10, abs=0.6)
    never = still_open.median_more_days(closed, exits, 3.0, scale=still_open.ratio_on(still_open.MEDIAN_GRID, [0.4, 0.4, 0.4]))[0]
    assert np.isnan(never)                                                    # 40% of the chance never reaches one half
    two = np.vstack([closed, closed]), np.vstack([exits, exits])
    each = still_open.median_more_days(*two, 3.0, scale=np.vstack([np.ones(len(still_open.MEDIAN_GRID)), still_open.ratio_on(still_open.MEDIAN_GRID, [0.8, 0.8, 0.8])]))
    assert each[0] == plain and each[1] == later                              # one row of ratios per request


def test_the_history_behind_an_answer_counts_requests_filed_long_enough_before_the_cutoff():
    day = still_open.DAY_NS
    service = np.array([0, 0, 0, 0, 1, 1])
    opened = np.array([0, 1, 2, 10, 0, 5]) * day                                        # days on which each request was filed
    queries, ages, cutoffs = np.array([3, 3, 5, 0]), np.array([1.0, 7.0, 1.0, 3.0]), np.array([11, 11, 11, 2]) * day
    found = still_open.old_enough(service, opened, queries, ages, cutoffs)
    # asked on day 11: three requests of service 0 were filed at least a day earlier besides the one of day 10 itself, and three at least seven days earlier
    assert found.tolist() == [4.0, 3.0, 2.0, 0.0]                                        # the last: nothing was three days old on day 2
    late = still_open.old_enough(service, opened, np.array([1]), np.array([1.0]), np.array([1]) * day)
    assert late.tolist() == [1.0]                                                        # only the request of day 0 was a day old by day 1: what comes later is never counted


def test_the_bands_of_delay_and_of_history_cover_every_value_once():
    for value in (0.0, 0.03, 0.05, 0.051, 0.2, 0.21, 0.5, 0.51, 1.0):
        assert sum(1 for low, high, _ in still_open.DELAY_BANDS if low < value <= high) == 1, value
    for value in (0, 29.9, 30, 99, 100, 299.5, 300, 999, 1000, 250000):
        assert sum(1 for low, high, _ in still_open.SUPPORT_BANDS if low <= value < high) == 1, value


def test_a_wait_falls_in_one_band_of_delay_and_too_few_rows_fall_back_to_the_ratio_given():
    bands = still_open.delay_band(np.array([0.9, 0.5, 0.3, 0.2, 0.1, 0.05, 0.01, 0.0]))
    assert bands.tolist() == [0, 1, 1, 2, 2, 3, 3, 3]                               # 0 is the usual wait, 3 the most unusual
    few_forecast, few_happened = np.full(50, 0.2), np.zeros(50)
    assert still_open.recent_ratio(few_forecast, few_happened) == 1.0
    assert still_open.recent_ratio(few_forecast, few_happened, otherwise=0.8) == 0.8  # under 200 rows: the ratio it was handed, not one of its own
    assert still_open.recent_ratio(np.full(400, 0.2), np.zeros(400), otherwise=0.8) == 0.5
