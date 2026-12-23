"""Tests for the duration benchmark: the scoring rules, the two regression contenders, and the data rules.

The benchmark compares a number of days with a closing curve. That is only
fair if both are scored on something that exists for every case, by rules
that do not look at how a case ended when deciding whether it counts. These
tests pin those rules, on made-up cases whose right answer is known.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b311.asof import as_of
from b311.evaluate import interval_scores
from b311.experiments import Fold, prepare
from b311.pooled import LEGACY_FLAG, prepare_legacy
from b311.target import BIN_EDGES_DAYS, CLOSED, COMPETING, STILL_OPEN
from benchmarks.duration import score
from benchmarks.duration.data import BenchmarkData, ReservedDataFound, assert_development_only, fold_inputs, request_status
from benchmarks.duration.metrics import (
    average_estimate, capped_outcome, crps_curve, crps_number, curve_at, curve_range, error_summary, middle_estimate, outcome_groups, range_summary,
    share_of_total_error, yes_no_from_number,
)
from benchmarks.duration.models import CappedTimeRegressor, ClosedCaseRegressor
from tests.test_adapters import new_row
from tests.test_target_and_features import stamp
from tests.worlds import two_system_world

T = pd.Timestamp
EDGES = np.asarray(BIN_EDGES_DAYS, dtype="float64")


def outcomes_frame(rows):
    """rows: (time_days, state, follow_up_days)"""
    return pd.DataFrame(rows, columns=["time_days", "state", "follow_up_days"])


def random_curves(n, seed=0):
    """Valid closing curves: non-decreasing, between 0 and 1, some never reaching one half."""
    rng = np.random.default_rng(seed)
    steps = rng.gamma(0.4, 1.0, size=(n, len(EDGES)))
    ceiling = rng.uniform(0.2, 1.0, size=(n, 1))
    return np.cumsum(steps, axis=1) / steps.sum(axis=1, keepdims=True) * ceiling


def numeric_score(curve_row, closed_at, tau, points=200001):
    """The distribution score by brute force: the squared gap between forecast and truth, added up over a fine grid of moments."""
    grid = np.linspace(0.0, tau, points)
    forecast = np.interp(grid, np.concatenate([[0.0], EDGES]), np.concatenate([[0.0], curve_row]))
    truth = (grid >= closed_at).astype("float64")
    gap = (forecast - truth) ** 2
    return float(np.sum((gap[1:] + gap[:-1]) / 2.0) * (grid[1] - grid[0]))


# ---------------------------------------------------------------------------
# The outcome every forecast is scored against
# ---------------------------------------------------------------------------

class TestCappedOutcome:
    CASES = outcomes_frame([
        (2.5, CLOSED, 50.0),        # closed after two and a half days
        (40.0, CLOSED, 50.0),       # closed, but after the cap
        (50.0, STILL_OPEN, 50.0),   # never closed while watched
        (2.0, COMPETING, 50.0),     # handed off after two days
        (1.0, CLOSED, 3.0),         # closed after a day, opened three days before the data end
    ])

    def test_every_case_old_enough_has_a_value_and_none_is_dropped(self):
        capped, known, closed = capped_outcome(self.CASES, 7)
        assert known.tolist() == [True, True, True, True, False]
        assert capped[:4].tolist() == [2.5, 7.0, 7.0, 7.0]
        assert closed[:4].tolist() == [True, False, False, False]

    def test_whether_a_case_counts_depends_on_the_calendar_not_on_how_it_ended(self):
        # The last case closed within a day, so its answer to "how long, capped at 7 days?" is in fact known. It is
        # left out all the same: among cases three days old only the quick ones have a known answer, and keeping
        # them would fill the sample with quick cases.
        capped, known, _ = capped_outcome(self.CASES, 7)
        assert not known[4] and np.isnan(capped[4])
        altered = self.CASES.copy(); altered.loc[4, ["time_days", "state"]] = [3.0, STILL_OPEN]
        assert capped_outcome(altered, 7)[1].tolist() == known.tolist()

    def test_a_handed_off_case_counts_as_never_closed(self):
        capped, known, closed = capped_outcome(self.CASES, 30)
        assert known[3] and not closed[3] and capped[3] == 30.0
        # A forecast of "half a day" for it is wrong by 29.5 days, not excused.
        assert crps_number(np.array([0.5]), capped[3:4], 30)[0] == pytest.approx(29.5)

    def test_a_case_closed_after_the_cap_and_a_case_never_closed_look_the_same(self):
        capped, _, _ = capped_outcome(self.CASES, 30)
        assert capped[1] == capped[2] == 30.0

    def test_groups_say_what_happened_within_the_cap(self):
        groups = outcome_groups(self.CASES, 30)
        assert groups.tolist() == ["closed in 1 to 7 days", "still open after the cap", "still open after the cap",
                                   "handed off (never closed under this case)", None]


# ---------------------------------------------------------------------------
# One rule for a number and for a curve
# ---------------------------------------------------------------------------

class TestDistributionScore:
    def test_for_a_single_number_it_is_the_absolute_error(self):
        # The claim the whole comparison rests on, checked by brute force: turn the number into the curve
        # "certainly open before p, certainly closed after" and add up the squared gap over a fine grid.
        tau = 30.0
        for guess, truth in ((2.0, 5.5), (12.0, 0.3), (0.2, np.inf), (45.0, 10.0), (45.0, np.inf)):
            grid = np.linspace(0.0, tau, 600001)
            gap = ((grid >= guess).astype(float) - (grid >= truth).astype(float)) ** 2
            brute = float(np.sum((gap[1:] + gap[:-1]) / 2.0) * (grid[1] - grid[0]))
            capped_truth = min(truth, tau)
            assert crps_number(np.array([guess]), np.array([capped_truth]), tau)[0] == pytest.approx(brute, abs=1e-3)
            assert crps_number(np.array([guess]), np.array([capped_truth]), tau)[0] == pytest.approx(abs(min(guess, tau) - capped_truth))

    @pytest.mark.parametrize("tau", [7.0, 30.0])
    def test_for_a_curve_the_closed_form_equals_brute_force(self, tau):
        curves = random_curves(40, seed=1)
        rng = np.random.default_rng(2)
        closed_at = np.where(rng.random(40) < 0.7, rng.uniform(0.0, tau, 40), np.inf)
        closed_at[:3] = [EDGES[0], 1.0, tau]                    # exactly on interval ends
        closed = np.isfinite(closed_at) & (closed_at <= tau)
        capped = np.where(closed, closed_at, tau)
        fast = crps_curve(curves, capped, closed, tau)
        slow = np.array([numeric_score(curves[i], closed_at[i], tau) for i in range(40)])
        assert np.allclose(fast, slow, atol=2e-4)

    def test_a_curve_that_knows_the_answer_scores_zero_and_a_confident_wrong_one_scores_the_whole_wait(self):
        tau = 7.0
        closes_at_once = np.ones((1, len(EDGES)))
        never_closes = np.zeros((1, len(EDGES)))
        assert crps_curve(never_closes, np.array([tau]), np.array([False]), tau)[0] == pytest.approx(0.0)
        assert crps_curve(closes_at_once, np.array([tau]), np.array([False]), tau)[0] == pytest.approx(tau - EDGES[0] * 2 / 3, abs=1e-9)

    def test_an_honest_curve_beats_its_own_median_when_cases_are_split_between_quick_and_never(self):
        # 70% of cases close within the first hour, 30% never do. No single number can describe that. The best
        # single number (the median, about an hour) is wrong by the whole cap for three cases in ten.
        tau, n = 30.0, 4000
        rng = np.random.default_rng(3)
        quick = rng.random(n) < 0.7
        closed_at = np.where(quick, rng.uniform(0.0, EDGES[0], n), np.inf)
        capped = np.where(quick, closed_at, tau)
        curve = np.tile(np.full(len(EDGES), 0.7), (n, 1))
        as_curve = crps_curve(curve, capped, quick, tau).mean()
        as_number = crps_number(middle_estimate(curve, tau), capped, tau).mean()
        assert as_number == pytest.approx(0.3 * tau, rel=0.05)
        assert as_curve < 0.75 * as_number


class TestReadingACurve:
    def test_the_average_estimate_is_the_expected_capped_time(self):
        # Cases close evenly inside each interval, with a known share per interval, so the curve is exactly
        # straight between interval ends and the area above it must equal the simulated average.
        rng = np.random.default_rng(4)
        share = np.array([0.05] * 6 + [0.04] * 7 + [0.03, 0.03, 0.02, 0.02, 0.01, 0.01, 0.01])      # 0.71 close by day 90
        curve = np.cumsum(share)[None, :]
        starts = np.concatenate([[0.0], EDGES[:-1]])
        which = rng.choice(len(EDGES) + 1, size=400000, p=np.append(share, 1 - share.sum()))
        never = which == len(EDGES)
        inside = np.minimum(which, len(EDGES) - 1)
        closed_at = np.where(never, np.inf, starts[inside] + rng.random(len(which)) * (EDGES[inside] - starts[inside]))
        for tau in (7.0, 30.0):
            assert average_estimate(curve, tau)[0] == pytest.approx(np.minimum(closed_at, tau).mean(), abs=0.03)

    def test_the_middle_estimate_is_capped_and_is_the_cap_when_half_never_close(self):
        slow = np.full((1, len(EDGES)), 0.3)                       # 30% close at once, nobody after
        late = np.clip((EDGES / 40.0)[None, :], 0, 1)              # half closed by day 20
        assert middle_estimate(slow, 30)[0] == 30.0
        assert middle_estimate(late, 7)[0] == 7.0
        assert middle_estimate(late, 30)[0] == pytest.approx(20.0, abs=0.01)

    def test_a_curve_is_read_as_straight_lines_between_interval_ends(self):
        curve = np.cumsum(np.full(len(EDGES), 0.04))[None, :]
        assert curve_at(curve, 1.0)[0] == pytest.approx(curve[0, 5])
        assert curve_at(curve, 1.25)[0] == pytest.approx((curve[0, 5] + curve[0, 6]) / 2)
        assert curve_at(curve, 0.0)[0] == 0.0


class TestRanges:
    def test_a_case_not_closed_in_time_is_covered_only_by_an_open_ended_range(self):
        tau = 30.0
        capped = np.array([tau, tau, 4.0, 4.0])
        low = np.array([1.0, 1.0, 1.0, 5.0]); high = np.array([tau, 25.0, 10.0, 10.0])
        out = range_summary(low, high, capped, tau)
        assert out["coverage"] == pytest.approx(2 / 4)             # the open-ended range, and the closed case inside its range
        assert out["coverage_when_not_closed"] == pytest.approx(0.5)
        # An open-ended range claims everything above its lower end: 90%, not 80%.
        assert out["claimed_coverage"] == pytest.approx((0.9 + 0.8 * 3) / 4)

    @pytest.mark.parametrize("tau", [7.0, 30.0])
    def test_the_rule_for_two_numbers_agrees_with_the_product_rule_for_curves(self, tau):
        curves = random_curves(3000, seed=5)
        rng = np.random.default_rng(6)
        time = rng.uniform(0.0, 60.0, 3000)
        state = rng.choice([CLOSED, STILL_OPEN, COMPETING], size=3000, p=[0.7, 0.2, 0.1])
        outcomes = pd.DataFrame({"time_days": time, "state": state, "follow_up_days": 90.0})
        theirs = interval_scores(curves, outcomes, tau)
        capped, known, _ = capped_outcome(outcomes, tau)
        low, high = curve_range(curves, tau)
        mine = range_summary(low, high, capped, tau)
        assert mine["coverage"] == pytest.approx(theirs["coverage"], abs=1e-12)
        assert mine["claimed_coverage"] == pytest.approx(theirs["promised_coverage"], abs=1e-12)
        assert mine["mean_width_days"] == pytest.approx(theirs["mean_width_days"], abs=1e-9)


class TestSummaries:
    def test_error_summary(self):
        out = error_summary(np.array([1.0, 2.0, 30.0, 0.0]), np.array([2.0, 2.0, 0.0, 30.0]))
        assert out["mae"] == pytest.approx(61 / 4) and out["median_ae"] == pytest.approx(15.5)
        assert out["bias"] == pytest.approx(-1 / 4) and out["rmse"] == pytest.approx(np.sqrt((1 + 0 + 900 + 900) / 4))

    def test_a_number_is_read_as_a_certain_yes_or_no(self):
        out = yes_no_from_number(np.array([0.5, 2.9, 7.0, 40.0]), (1, 3, 7, 30))
        assert out["closed_within_1d"].tolist() == [1.0, 0.0, 0.0, 0.0]
        assert out["closed_within_7d"].tolist() == [1.0, 1.0, 1.0, 0.0]

    def test_share_of_total_error(self):
        out = share_of_total_error(np.array([29.0, 29.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]), np.array(["never"] * 2 + ["quick"] * 8))
        never = out.set_index("group").loc["never"]
        assert never["share_of_cases"] == pytest.approx(0.2) and never["share_of_total_error"] == pytest.approx(58 / 66)


class TestScoringTables:
    OUTCOMES = outcomes_frame([(2.0, CLOSED, 60.0), (60.0, STILL_OPEN, 60.0), (0.5, COMPETING, 60.0), (1.0, CLOSED, 10.0)])

    def test_a_number_is_scored_by_its_absolute_error_at_every_cap(self):
        frame = pd.DataFrame({"row": [0, 1, 2, 3], "pred_days": [1.0, 1.0, 1.0, 1.0], "fold": "f"})
        at_30 = score.case_scores(frame, self.OUTCOMES, 30)
        assert at_30["known"].tolist() == [True, True, True, False]
        assert at_30["distribution_score"].tolist()[:3] == [1.0, 29.0, 29.0]
        assert at_30["average"].isna().all() and at_30["high"].isna().all()
        at_7 = score.case_scores(frame, self.OUTCOMES, 7)
        assert at_7["known"].all() and at_7["distribution_score"].tolist() == [1.0, 6.0, 6.0, 0.0]

    def test_a_curve_and_a_capped_regression_are_recognised(self):
        curve = pd.DataFrame({"row": [0, 1], "cif": list(random_curves(2).astype("float32")), "fold": "f"})
        capped = pd.DataFrame({"row": [0, 1], "fold": "f", **{f"{name}_{cap}": [1.0, 29.0] for name in ("middle", "average", "low", "high") for cap in (7, 30)}})
        assert score.kind_of(curve) == "closing curve" and score.kind_of(capped) == "capped regression"
        assert score.case_scores(curve, self.OUTCOMES, 30)["average"].notna().all()
        # An estimate at the 30-day cap means "30 days or more", so it gives no yes or no at exactly 30 days.
        answers = score.yes_no(capped)
        assert answers["closed_within_30d"].isna().all() and answers["closed_within_7d"].tolist() == [1.0, 0.0]


# ---------------------------------------------------------------------------
# The two regression contenders
# ---------------------------------------------------------------------------

def two_services(n=1500, seed=7, legacy_share=0.5):
    """Two services with the same quick closures. One closes every case within the hour. The other closes one case in five and leaves the rest open."""
    rng = np.random.default_rng(seed)
    service = np.repeat(["always closes", "rarely closes"], n)
    closes = np.concatenate([np.ones(n, dtype=bool), rng.random(n) < 0.2])
    follow_up = rng.uniform(40.0, 200.0, 2 * n)
    time = np.where(closes, rng.uniform(0.01, 0.04, 2 * n), follow_up)
    features = pd.DataFrame({"service": service, "neighborhood": "Dorchester", "hour": rng.integers(0, 24, 2 * n).astype("float64"),
                             LEGACY_FLAG: (rng.random(2 * n) < legacy_share).astype("float64")})
    outcomes = pd.DataFrame({"time_days": time, "state": np.where(closes, CLOSED, STILL_OPEN).astype("int8"), "follow_up_days": follow_up})
    probe = pd.DataFrame({"service": ["always closes", "rarely closes"], "neighborhood": "Dorchester", "hour": 9.0, LEGACY_FLAG: 0.0})
    return features, outcomes, probe


class TestClosedCaseRegressor:
    def test_it_learns_only_from_cases_that_closed_within_90_days(self):
        features, outcomes, _ = two_services()
        outcomes.loc[0, "time_days"] = 120.0                           # closed, but after the study's 90-day limit
        model = ClosedCaseRegressor(library="lightgbm", n_rounds=30, threads=1).fit(features, outcomes)
        assert model.rows_offered == len(outcomes)
        assert model.trained_rows == int(((outcomes["state"] == CLOSED) & (outcomes["time_days"] <= 90)).sum())

    def test_a_service_that_rarely_closes_looks_as_quick_as_one_that_always_does(self):
        # The weakness the benchmark measures, in miniature. Both services close their closed cases within the
        # hour, so a model that sees closed cases only gives both the same answer.
        features, outcomes, probe = two_services()
        model = ClosedCaseRegressor(library="lightgbm", n_rounds=30, threads=1).fit(features, outcomes)
        always, rarely = model.predict_days(probe)
        assert always < 0.1 and rarely < 0.1

    def test_cases_that_did_not_close_cannot_change_it(self):
        features, outcomes, probe = two_services()
        model = ClosedCaseRegressor(library="lightgbm", n_rounds=30, threads=1).fit(features, outcomes)
        altered_x, altered_y = features.copy(), outcomes.copy()
        still_open = (outcomes["state"] != CLOSED).to_numpy()
        altered_x.loc[still_open, "hour"] = 23.0; altered_y.loc[still_open, "time_days"] *= 3.0; altered_y.loc[still_open, "follow_up_days"] *= 3.0
        again = ClosedCaseRegressor(library="lightgbm", n_rounds=30, threads=1).fit(altered_x, altered_y)
        assert np.array_equal(again.predict_days(probe), model.predict_days(probe))

    def test_the_matured_variant_also_drops_cases_opened_recently(self):
        features, outcomes, _ = two_services()
        model = ClosedCaseRegressor(library="lightgbm", matured_days=90.0, n_rounds=10, threads=1).fit(features, outcomes)
        expected = (outcomes["state"] == CLOSED) & (outcomes["time_days"] <= 90) & (outcomes["follow_up_days"] >= 90)
        assert model.trained_rows == int(expected.sum()) < int((outcomes["state"] == CLOSED).sum())

    def test_the_study_settings_are_the_published_ones(self):
        from benchmarks.duration.models import STUDY_CATBOOST, STUDY_MAX_DAYS
        assert STUDY_CATBOOST == {"iterations": 1000, "depth": 8, "learning_rate": 0.05, "l2_leaf_reg": 3.0, "loss_function": "MAE"}
        assert STUDY_MAX_DAYS == 90.0

    def test_with_catboost_it_behaves_the_same_way(self):
        pytest.importorskip("catboost")
        features, outcomes, probe = two_services(n=600)
        model = ClosedCaseRegressor(library="catboost", n_rounds=40, threads=1).fit(features, outcomes)
        always, rarely = model.predict_days(probe)
        assert model.trained_rows == int(((outcomes["state"] == CLOSED) & (outcomes["time_days"] <= 90)).sum())
        assert always < 0.1 and rarely < 0.1


class TestCappedTimeRegressor:
    def test_it_tells_the_two_services_apart(self):
        features, outcomes, probe = two_services()
        model = CappedTimeRegressor(cap_days=30.0, n_rounds=200, threads=1).fit(features, outcomes)
        forecast = model.predict(probe)
        assert forecast.loc[0, "middle_days"] < 0.5 and forecast.loc[1, "middle_days"] > 29.0
        # The true averages are about half an hour and 24 days (four cases in five sit at the 30-day cap).
        assert forecast.loc[0, "average_days"] < 3.0 and forecast.loc[1, "average_days"] == pytest.approx(0.8 * 30, abs=3.0)
        assert (forecast["low_days"] <= forecast["high_days"]).all() and forecast.loc[1, "high_days"] == 30.0

    def test_it_learns_from_every_case_old_enough_whatever_happened_to_it(self):
        features, outcomes, _ = two_services()
        outcomes.loc[:99, "follow_up_days"] = 12.0                     # one hundred cases opened twelve days before the training date
        model = CappedTimeRegressor(cap_days=30.0, n_rounds=10, threads=1).fit(features, outcomes)
        assert model.trained_rows == len(outcomes) - 100               # they are all closed, and still do not count for a 30-day cap
        week = CappedTimeRegressor(cap_days=7.0, n_rounds=10, threads=1).fit(features, outcomes)
        assert week.trained_rows == len(outcomes)

    def test_a_case_too_recent_for_the_cap_cannot_change_it(self):
        features, outcomes, probe = two_services()
        outcomes.loc[:99, "follow_up_days"] = 12.0
        model = CappedTimeRegressor(cap_days=30.0, n_rounds=10, threads=1).fit(features, outcomes)
        altered = outcomes.copy(); altered.loc[:99, "time_days"] = 11.0; altered.loc[:99, "state"] = STILL_OPEN
        again = CappedTimeRegressor(cap_days=30.0, n_rounds=10, threads=1).fit(features, altered)
        assert again.predict(probe).equals(model.predict(probe))

    def test_the_range_is_set_on_the_newest_new_system_cases_and_never_on_legacy_ones(self):
        features, outcomes, _ = two_services()
        model = CappedTimeRegressor(cap_days=30.0, n_rounds=10, threads=1).fit(features, outcomes)
        new_rows = int((features[LEGACY_FLAG] < 0.5).sum())
        assert model.calibration_rows == round(0.25 * new_rows)
        assert model.range_rows == model.trained_rows - model.calibration_rows
        only_legacy = features.assign(**{LEGACY_FLAG: 1.0})
        assert CappedTimeRegressor(cap_days=30.0, n_rounds=10, threads=1).fit(only_legacy, outcomes).calibration_rows == 0


# ---------------------------------------------------------------------------
# Data rules, on made-up cases of both systems
# ---------------------------------------------------------------------------

END = T("2026-10-19 00:00")            # the made-up cases stop here, well before the reserved period
FOLD = Fold("2026-09-07", T("2026-09-07"), T("2026-09-21"))


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return two_system_world(tmp_path_factory.mktemp("duration"), new_start="2026-06-01 10:00:00")


def benchmark_data(cases) -> BenchmarkData:
    dev = as_of(cases, END).reset_index(drop=True)
    prep = prepare(dev, development_end=END)
    return BenchmarkData(prep, prepare_legacy(dev, prep.cases, END), request_status(prep), {}, {})


@pytest.fixture(scope="module")
def inputs(world):
    return fold_inputs(benchmark_data(world), FOLD)


class TestDataRules:
    def test_a_table_with_anything_from_the_reserved_period_stops_the_run(self):
        fine = pd.DataFrame({"opened_at": [T("2026-11-22 23:59")], "closed_at": [T("2026-11-22 23:59:30")]})
        assert_development_only(fine, "a table")
        for late in (pd.DataFrame({"opened_at": [T("2026-11-23 00:00")], "closed_at": [pd.NaT]}),
                     pd.DataFrame({"opened_at": [T("2026-11-20 09:00")], "closed_at": [T("2026-11-23 00:00")]})):
            with pytest.raises(ReservedDataFound):
                assert_development_only(late, "a table")

    def test_every_contender_is_given_the_same_requests_and_the_same_training_date(self, world, inputs):
        data = benchmark_data(world)
        opened = data.prep.cases["opened_at"]
        assert np.array_equal(inputs.test_index, np.flatnonzero(((opened >= FOLD.train_cutoff) & (opened < FOLD.test_end)).to_numpy()))
        assert len(inputs.test_x) == len(inputs.test_x_flagged) == len(inputs.test_index) > 100
        assert (inputs.test_x_flagged[LEGACY_FLAG] == 0.0).all(), "a live request always comes from the new system"
        assert list(inputs.both_x.columns) == list(inputs.new_x.columns) + [LEGACY_FLAG]
        assert (inputs.both_x[LEGACY_FLAG] == 1.0).sum() > 1000 and (inputs.both_x[LEGACY_FLAG] == 0.0).sum() == len(inputs.new_x)

    def test_training_outcomes_are_what_was_known_at_the_training_date(self, inputs):
        # Nothing can have been watched for longer than it had existed on the training date.
        assert (inputs.new_y["time_days"] <= inputs.new_y["follow_up_days"] + 1e-9).all()
        assert inputs.new_y["follow_up_days"].min() > 0 and inputs.new_y["follow_up_days"].max() < 100

    def test_rewriting_everything_after_the_training_date_leaves_both_regressions_unchanged(self, world, inputs, tmp_path):
        """The brief's test for the two contenders added here: change later events and outcomes, and a forecast must not move."""
        cutoff = FOLD.train_cutoff
        altered = world.copy()
        late = altered["closed_at"].isna() | (altered["closed_at"] >= cutoff)
        altered.loc[late, "is_closed"] = True
        altered.loc[late, "closed_at"] = cutoff + pd.Timedelta(minutes=1)
        altered.loc[late, "closed_at_utc"] = altered.loc[late, "closed_at"].dt.tz_localize("America/New_York").dt.tz_convert("UTC")
        altered.loc[late, "closure_class"] = "resolved"
        extra = two_system_world(tmp_path, new_start="2026-06-01 10:00:00", extra_new_rows=[
            new_row(f"BCS-0095{i:04d}", stamp(END - pd.Timedelta(hours=30, minutes=i)), stamp(END - pd.Timedelta(hours=29, minutes=i))) for i in range(300)])
        altered = pd.concat([altered, extra[extra["case_id"].astype(str).str.startswith("BCS-0095")]], ignore_index=True)
        again = fold_inputs(benchmark_data(altered), FOLD)
        assert len(again.both_x) == len(inputs.both_x)
        # The requests to forecast are compared on the ones both worlds share, with their inputs as first computed.
        probe = inputs.test_x_flagged
        for make in (lambda: ClosedCaseRegressor(library="lightgbm", n_rounds=15, threads=1),):
            first, second = make().fit(inputs.both_x, inputs.both_y), make().fit(again.both_x, again.both_y)
            assert first.trained_rows == second.trained_rows
            assert np.array_equal(first.predict_days(probe), second.predict_days(probe)), "what happened after the training date reached the model"
        first = CappedTimeRegressor(cap_days=7.0, n_rounds=15, threads=1, min_calibration_rows=50).fit(inputs.both_x, inputs.both_y)
        second = CappedTimeRegressor(cap_days=7.0, n_rounds=15, threads=1, min_calibration_rows=50).fit(again.both_x, again.both_y)
        assert first.trained_rows == second.trained_rows and first.calibration_rows == second.calibration_rows > 0
        assert first.predict(probe).equals(second.predict(probe)), "what happened after the training date reached the model"

    def test_the_closed_case_regression_is_blind_to_what_the_capped_one_sees(self, inputs):
        closed_only = ClosedCaseRegressor(library="lightgbm", n_rounds=15, threads=1).fit(inputs.both_x, inputs.both_y)
        capped = CappedTimeRegressor(cap_days=7.0, n_rounds=15, threads=1, min_calibration_rows=50).fit(inputs.both_x, inputs.both_y)
        assert closed_only.trained_rows < capped.trained_rows <= capped.rows_offered == closed_only.rows_offered
