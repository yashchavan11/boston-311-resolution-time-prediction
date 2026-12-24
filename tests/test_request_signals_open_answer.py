"""The pieces of the open-answer study that can be checked by hand. Invented numbers only."""
import numpy as np
import pytest

from benchmarks.request_signals import open_answer as oa
from benchmarks.request_signals import report_fields


# ---- chain_ratio: the ratio where the request is, pulled toward the level above ------------------------------------

def test_a_cell_without_history_takes_the_ratio_above_it():
    forecast = np.full(400, 0.5)
    happened = np.r_[np.ones(100), np.zeros(300)]                 # a quarter happened where a half was forecast: ratio 0.5
    use = np.r_[np.ones(400, dtype=bool)]
    cell = np.zeros(400, dtype="int64")
    cell[-1] = 1                                                  # one row in a cell of its own
    use[-1] = False                                               # and that row is not history
    ratio = oa.chain_ratio(forecast, happened, use, [cell], prior=20.0)
    top = 100 / (399 * 0.5)
    assert ratio[-1] == pytest.approx(top)                        # nothing known about the cell: the top ratio
    assert ratio[0] == pytest.approx((100 + 20 * top) / (399 * 0.5 + 20))


def test_a_cell_with_much_history_takes_its_own_ratio_and_a_thin_one_stays_near_its_parent():
    forecast = np.full(2000, 0.2)
    cell = np.r_[np.zeros(1000), np.ones(990), np.full(10, 2)].astype("int64")
    happened = np.zeros(2000)
    happened[:100] = 1                                            # cell 0: 100 of 1,000 where 200 were forecast, ratio 0.5
    happened[1000:1396] = 1                                       # cell 1: 396 of 990 where 198 were forecast, ratio 2
    happened[1990:] = 1                                           # cell 2: all 10 of 10 where 2 were forecast, ratio 5 on almost nothing
    ratio = oa.chain_ratio(forecast, happened, np.ones(2000, dtype=bool), [cell], prior=20.0, limits=(0.1, 3.0))
    top = happened.sum() / forecast.sum()
    assert ratio[0] == pytest.approx((100 + 20 * top) / (200 + 20))
    assert 0.5 < ratio[0] < 0.6                                   # close to its own 0.5
    assert ratio[1500] == pytest.approx((396 + 20 * top) / (198 + 20))
    assert ratio[1995] == pytest.approx((10 + 20 * top) / (2 + 20))
    assert abs(ratio[1995] - top) < abs(5.0 - top) / 3            # ten rows move it only a little way from the top ratio


def test_levels_are_nested_and_the_limits_hold():
    rng = np.random.default_rng(3)
    forecast = rng.uniform(0.05, 0.6, 3000)
    happened = (rng.uniform(size=3000) < forecast * 0.7).astype("float64")
    coarse = rng.integers(0, 3, 3000)
    fine = coarse * 4 + rng.integers(0, 4, 3000)
    ratio = oa.chain_ratio(forecast, happened, np.ones(3000, dtype=bool), [coarse, fine])
    assert (ratio >= 0.1).all() and (ratio <= 3.0).all()
    for code in np.unique(fine):
        assert np.ptp(ratio[fine == code]) == pytest.approx(0.0)   # one ratio per finest cell
    assert 0.55 < float(np.average(ratio)) < 0.85                  # near the 0.7 the numbers were drawn with


def test_too_little_history_gives_one_and_unknown_answers_are_left_out():
    forecast = np.full(50, 0.3)
    happened = np.zeros(50)
    assert (oa.chain_ratio(forecast, happened, np.ones(50, dtype=bool), [], minimum=200) == 1.0).all()      # fifty rows are no basis for a ratio
    cell = np.zeros(50, dtype="int64")
    with_cell = oa.chain_ratio(forecast, happened, np.ones(50, dtype=bool), [cell], prior=20.0, minimum=200)
    assert with_cell[0] == pytest.approx((0 + 20 * 1.0) / (15 + 20))      # the cell then starts from 1 and is pulled by what it saw
    forecast = np.full(600, 0.5)
    happened = np.r_[np.ones(300), np.full(300, np.nan)]          # half of the answers are not on record
    ratio = oa.chain_ratio(forecast, happened, np.ones(600, dtype=bool), [], minimum=200)
    assert ratio[0] == pytest.approx(300 / 150)                    # only the 300 known rows count on both sides


# ---- band_counts: request-days in a band of ages, and closings in it, from what had happened by a moment -------------

def test_request_days_and_closings_by_hand():
    # Four requests. Ages 2 to 5 days are the band. Days on one clock.
    opened = np.array([0.0, 0.0, 10.0, 20.0])
    ended = np.array([3.0, 10.0, np.inf, 21.0])                   # closed at age 3; closed at age 10; still open; handed off at age 1
    closed = np.array([True, True, False, False])
    exposure, events = oa.band_counts(opened, ended, closed, 2.0, 5.0, np.array([100.0]), window=1000.0)
    # request 1 spent age 2 to 3 in the band: 1 day, and closed in it. Request 2 spent 3 days and closed after the band.
    # Request 3 has spent 3 days by day 100. Request 4 never reached age 2.
    assert exposure[0] == pytest.approx(1.0 + 3.0 + 3.0)
    assert events[0] == 1.0


def test_nothing_after_the_moment_is_seen():
    opened = np.array([0.0, 0.0])
    ended = np.array([4.0, np.inf])
    closed = np.array([True, False])
    for later_end in (4.0, 4.5, 50.0, np.inf):                     # whatever happens to the first request after day 3.5 ...
        seen = oa.band_counts(opened, np.array([later_end, np.inf]), closed, 2.0, 5.0, np.array([3.5]), window=1000.0)
        assert seen[0][0] == pytest.approx(1.5 + 1.5)              # ... both had spent 1.5 days in the band by then
        assert seen[1][0] == 0.0                                   # and no closing had happened yet
    exposure, events = oa.band_counts(opened, ended, closed, 2.0, 5.0, np.array([4.0, 6.0]), window=1000.0)
    assert events.tolist() == [1.0, 1.0]
    assert exposure.tolist() == pytest.approx([2.0 + 2.0, 2.0 + 3.0])


def test_only_the_window_is_counted():
    opened = np.arange(0.0, 100.0, 1.0)                            # one request a day, each closed at age 4
    ended = opened + 4.0
    closed = np.ones(100, dtype=bool)
    exposure, events = oa.band_counts(opened, ended, closed, 2.0, 5.0, np.array([60.0]), window=10.0)
    assert events[0] == 10.0                                       # ten closings in ten days
    assert exposure[0] == pytest.approx(20.0)                      # each spends ages 2 to 4 in the band: two request-days a day
    rate = events[0] / exposure[0]
    assert rate == pytest.approx(0.5)


def test_a_hand_off_ends_the_time_in_the_band_and_is_no_closing():
    opened = np.array([0.0])
    exposure, events = oa.band_counts(opened, np.array([3.0]), np.array([False]), 2.0, 5.0, np.array([50.0]), window=100.0)
    assert exposure[0] == pytest.approx(1.0) and events[0] == 0.0


# ---- pace_chances: from recent closings per request-day to a chance ------------------------------------------------------

def test_with_nothing_observed_the_answer_is_the_other_forecast():
    prior = np.array([[0.10, 0.25, 0.40, 0.55, 0.70]])
    out = oa.pace_chances(np.zeros((1, 5)), np.zeros((1, 5)), prior)
    assert out[0] == pytest.approx(prior[0])


def test_with_a_great_deal_observed_the_answer_is_the_observed_rate():
    prior = np.array([[0.10, 0.25, 0.40, 0.55, 0.70]])
    length = np.array([1.0, 2.0, 4.0, 7.0, 16.0])
    exposure = np.full((1, 5), 1e9)
    events = exposure * 0.01                                       # one closing per hundred request-days at every age
    out = oa.pace_chances(exposure, events, prior)
    assert out[0] == pytest.approx(1.0 - np.exp(-0.01 * np.cumsum(length)), rel=1e-6)
    assert (np.diff(out[0]) > 0).all()


def test_fewer_recent_closings_than_the_other_forecast_implies_pull_the_answer_down():
    prior = np.array([[0.10, 0.25, 0.40, 0.55, 0.70]])
    exposure = np.array([[200.0, 400.0, 800.0, 1400.0, 3200.0]])
    none = oa.pace_chances(exposure, np.zeros((1, 5)), prior)
    assert (none[0] < prior[0]).all() and (none[0] > 0).all()


# ---- middle_on, days_shown, closed_within, tenths_shown --------------------------------------------------------------------

def test_the_middle_is_read_on_straight_lines():
    chances = np.array([[0.25, 0.50, 0.60, 0.70, 0.80],           # reaches one half exactly at day 3
                        [0.60, 0.70, 0.80, 0.90, 0.95],           # before the first day: a straight line from zero
                        [0.10, 0.20, 0.30, 0.40, 0.45],           # never
                        [0.10, 0.20, 0.30, 0.40, 0.60]])          # between day 14 and day 30
    out = oa.middle_on(chances)
    assert out[0] == pytest.approx(3.0)
    assert out[1] == pytest.approx(0.5 / 0.6)
    assert np.isnan(out[2])
    assert out[3] == pytest.approx(14.0 + 16.0 * 0.5)


def test_the_number_of_days_as_worded():
    middle = np.array([0.2, 1.49, 1.5, 2.49, 2.5, 10.49, 10.5, 17.49, 17.5, 24.49, 24.5, 30.0, 30.01, np.nan])
    shown = oa.days_shown(middle)
    assert shown[:12].tolist() == [1, 1, 2, 2, 3, 10, 14, 14, 21, 21, 30, 30]
    assert np.isnan(shown[12]) and np.isnan(shown[13])             # beyond a month, or no middle: no number


def test_closed_within_knows_what_it_cannot_know():
    remaining = np.array([2.0, 9.0, np.inf, np.inf, 1.0])
    watched = np.array([30.0, 30.0, 30.0, 3.0, 0.5])
    out = oa.closed_within(remaining, watched, np.array([4.0, 4.0, 4.0, 4.0, 4.0]))
    assert out[:3].tolist() == [1.0, 0.0, 0.0]                     # still open after four more days counts as not closed, never as left out
    assert np.isnan(out[3])                                        # watched for three days: four cannot be known
    assert np.isnan(out[4])
    assert np.isnan(oa.closed_within(remaining, watched, np.full(5, np.nan))).all()     # no number shown: nothing to check


def test_a_chance_in_words():
    chance = np.array([0.0, 0.049, 0.05, 0.149, 0.15, 0.449, 0.45, 0.949, 0.95, 1.0])
    assert oa.tenths_shown(chance).tolist() == [0, 0, 1, 1, 2, 4, 5, 9, 10, 10]


def test_bands_and_interpolation():
    assert oa.band_of(np.array([0.0, 0.019, 0.02, 0.5, 0.99, 1.0]), oa.FORECAST_BANDS).tolist() == [0, 0, 1, 6, 7, 7]
    weights = oa.interpolation_weights([0.5, 1.0, 2.0, 7.0, 10.5, 30.0, 60.0], oa.ALL_H)
    values = np.array([[1.0, 3.0, 7.0, 14.0, 30.0]])               # a quantity equal to the day itself
    assert (values @ weights.T)[0].tolist() == pytest.approx([1.0, 1.0, 2.0, 7.0, 10.5, 30.0, 30.0])     # held outside the knots
    assert weights.sum(axis=1) == pytest.approx(np.ones(7))


def test_rows_that_differ_only_in_their_rules_are_checked_for_what_subtraction_would_give():
    inside = np.zeros(1000, dtype=bool); inside[:500] = True
    outside = np.zeros(1000, dtype=bool); outside[:505] = True          # five more moments than the cell inside it
    wide = np.zeros(1000, dtype=bool); wide[:900] = True
    answer = np.zeros(1000); answer[::2] = 1.0
    assert oa.small_differences([("a", inside, answer), ("a", outside, answer)]) == ["a"]      # five moments could be subtracted out
    assert oa.small_differences([("a", inside, answer), ("b", outside, answer)]) == []         # rows that are never compared
    assert oa.small_differences([("a", inside, answer), ("a", wide, answer)]) == []            # 400 more, 200 of them closings
    few = np.zeros(1000); few[500:503] = 1.0                                                   # 400 more moments, three closings among them
    assert oa.small_differences([("a", inside, few), ("a", wide, few)]) == ["a"]
    most = np.ones(1000); most[500:504] = 0.0                                                  # four of the 400 are not closings
    assert oa.small_differences([("a", inside, most), ("a", wide, most)]) == ["a"]
    apart = np.zeros(1000, dtype=bool); apart[600:] = True
    assert oa.small_differences([("a", inside, answer), ("a", apart, answer)]) == []           # neither lies inside the other
    assert oa.small_differences([("a", inside, answer), ("a", inside.copy(), answer)]) == []   # the same moments: nothing to subtract


# ---- the study's own promises ----------------------------------------------------------------------------------------------------

def test_every_table_of_the_study_is_classified_and_the_run_is_in_the_ledger_list():
    tables = ["scores", "reliability", "delay_by_history", "ratios_by_fold", "by_period", "increments", "rehearsal_cohorts", "shown", "days_shown",
              "chance_words", "wait_statement", "stability"]
    for name in tables:
        assert f"open_answer/{name}.csv" in report_fields.REGISTRY, name
    assert "open_answer" in report_fields.LEDGER


def test_the_settings_are_the_ones_the_docstring_says_were_fixed():
    assert (oa.PRIOR_EVENTS, oa.PRIOR_REQUESTS, oa.RATIO_LIMITS, oa.WINDOW_DAYS) == (20.0, 50.0, (0.1, 3.0), 56.0)
    assert oa.BANDS == ((0.0, 1.0), (1.0, 3.0), (3.0, 7.0), (7.0, 14.0), (14.0, 30.0))
    assert [high for _, high in oa.BANDS] == list(oa.ALL_H)        # a band ends at every horizon that is forecast
    assert (oa.HISTORY_RULE, oa.DELAY_RULE, oa.LONGEST_NUMBER, oa.HISTORY_FLOOR) == (300.0, 0.2, 30.0, 100.0)


def test_tables_whose_totals_are_published_elsewhere_are_grouped_so_that_nothing_small_can_be_subtracted_out():
    # The crossed table: three bands by three, coarser than the two tables of the still-open study that publish its margins.
    assert [label for _, _, label in oa.CROSS_HISTORY] == ["under 100", "100 to 299", "300 or more"]
    assert [low for low, _, _ in oa.CROSS_DELAY] == [0.2, 0.05, -0.01]
    assert len(oa.CROSS_DELAY) < len(oa.so.DELAY_BANDS) and len(oa.CROSS_HISTORY) < len(oa.so.SUPPORT_BANDS)
    # The worded numbers of days: the wordings and their total are rows of one table, and the registry says so.
    spec = report_fields.REGISTRY["open_answer/days_shown.csv"]
    assert spec.rows_split == (("rows", ("forecast", "rules", "wait", "measure")),)
    assert oa.COHORTS == ((1.0, 3.0), (3.0, 7.0), (5.0, 7.0), (7.0, 14.0), (14.0, 30.0))
