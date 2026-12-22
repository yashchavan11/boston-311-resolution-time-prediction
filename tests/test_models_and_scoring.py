"""Tests for the estimators, the scoring rules and the paired bootstrap."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from b311.evaluate import (
    brier, calibration_slope_intercept, calibration_table, closed_only_duration_scores, ece, horizon_scores,
    interval_scores, log_loss, quantile_days, restricted_duration_scores,
)
from b311.features import build_features, build_state, daily_cutoffs, feature_names
from b311.models import ColumnSubset, EmpiricalCurve, HazardGBM, HorizonCalibrator, HorizonGBM
from b311.target import BIN_EDGES_DAYS, CLOSED, COMPETING, STILL_OPEN, horizon_columns, horizon_labels, outcome_frame
from tests.test_adapters import new_row
from tests.test_target_and_features import DAY_D, cases_from, features_of, history_rows, scenario, stamp

T = pd.Timestamp


def synthetic(n=6000, seed=0):
    """Two services with very different closing speeds, observed for a random length of time."""
    rng = np.random.default_rng(seed)
    service = rng.choice(["fast", "slow"], size=n)
    true_time = np.where(service == "fast", rng.exponential(0.5, n), rng.exponential(12.0, n))
    watched = rng.uniform(1.0, 60.0, n)
    transferred = rng.random(n) < 0.05
    time = np.minimum(true_time, watched)
    state = np.where(true_time <= watched, np.where(transferred, COMPETING, CLOSED), STILL_OPEN)
    outcomes = pd.DataFrame({"time_days": time, "state": state.astype("int8"), "follow_up_days": watched})
    features = pd.DataFrame({"service": service, "neighborhood": rng.choice(["A", "B"], size=n), "hour": rng.integers(0, 24, n).astype(float)})
    return features, outcomes


# ---------------------------------------------------------------------------
# Scoring rules
# ---------------------------------------------------------------------------

class TestScoring:
    def test_brier_and_log_loss(self):
        assert brier([1.0, 0.0], [1, 0]) == 0.0
        assert brier([0.5, 0.5], [1, 0]) == pytest.approx(0.25)
        assert log_loss([0.5, 0.5], [1, 0]) == pytest.approx(np.log(2))
        assert brier([0.9, 0.1], [1, 0]) < brier([0.6, 0.4], [1, 0])

    def test_calibration_of_honest_and_overconfident_forecasts(self):
        rng = np.random.default_rng(1)
        p = rng.uniform(0.05, 0.95, 40000)
        y = (rng.random(40000) < p).astype(float)
        honest = calibration_slope_intercept(p, y)
        assert honest["slope"] == pytest.approx(1.0, abs=0.05) and honest["intercept"] == pytest.approx(0.0, abs=0.05)
        assert ece(p, y) < 0.01
        extreme = np.clip(0.5 + (p - 0.5) * 2.0, 0.01, 0.99)          # pushes forecasts toward 0 and 1
        assert calibration_slope_intercept(extreme, y)["slope"] < 0.8   # slope below 1 = overconfident
        assert ece(extreme, y) > ece(p, y)
        table = calibration_table(p, y)
        assert table["cases"].sum() == 40000 and (table["gap"].abs() < 0.03).all()

    def test_horizon_scores_use_only_known_answers(self):
        labels = pd.DataFrame({"closed_within_7d": [1.0, 0.0, np.nan, 1.0]})
        pred = pd.DataFrame({"closed_within_7d": [0.9, 0.2, 0.5, 0.7]})
        row = horizon_scores(pred, labels, horizons=(7,)).iloc[0]
        assert row["cases"] == 3 and row["pending"] == 1
        assert row["brier"] == pytest.approx((0.01 + 0.04 + 0.09) / 3)

    def test_quantiles(self):
        edges = (1.0, 2.0, 4.0)
        cif = np.array([[0.2, 0.6, 0.9], [0.05, 0.08, 0.09]])
        assert quantile_days(cif, 0.1, edges)[0] == pytest.approx(0.5)
        assert quantile_days(cif, 0.9, edges)[0] == pytest.approx(4.0)
        assert np.isnan(quantile_days(cif, 0.1, edges)[1])

    def test_restricted_error_includes_cases_that_never_closed(self):
        outcomes = pd.DataFrame({"time_days": [1.0, 20.0, 9.0, 2.0], "state": [CLOSED, CLOSED, STILL_OPEN, COMPETING],
                                 "follow_up_days": [30.0, 30.0, 9.0, 30.0]})
        pred = np.array([1.0, 3.0, 2.0, np.nan])
        r = restricted_duration_scores(pred, outcomes, tau=7.0)
        # All four were opened at least 7 days before the end. Restricted durations: 1, 7, 7, 7.
        assert r["cases"] == 4 and r["share_not_closed_within_tau"] == pytest.approx(0.75)
        assert r["mae"] == pytest.approx((0 + 4 + 5 + 0) / 4)
        closed_only = closed_only_duration_scores(pred, outcomes)
        assert closed_only["cases"] == 2 and closed_only["mae"] == pytest.approx((0 + 17) / 2)

    def test_restricted_error_leaves_out_young_cohorts_whatever_their_outcome(self):
        outcomes = pd.DataFrame({"time_days": [1.0, 3.0], "state": [CLOSED, STILL_OPEN], "follow_up_days": [3.0, 3.0]})
        assert restricted_duration_scores(np.array([1.0, 1.0]), outcomes, tau=7.0) == {"cases": 0}

    def test_interval_coverage(self):
        edges_n = len(BIN_EDGES_DAYS)
        cif = np.tile(np.linspace(0.05, 0.99, edges_n), (4, 1))
        lo, hi = quantile_days(cif, 0.1)[0], quantile_days(cif, 0.9)[0]
        outcomes = pd.DataFrame({"time_days": [lo + 0.01, hi + 5.0, lo / 2, (lo + hi) / 2], "state": [CLOSED] * 4,
                                 "follow_up_days": [120.0] * 4})
        s = interval_scores(cif, outcomes, tau=90.0)
        assert s["coverage"] == pytest.approx(0.5) and s["promised_coverage"] == pytest.approx(0.8)


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------

class TestEmpiricalCurve:
    def test_recovers_each_service_curve_despite_censoring_and_transfers(self):
        features, outcomes = synthetic(n=40000)
        model = EmpiricalCurve(group_column="service").fit(features, outcomes)
        ask = pd.DataFrame({"service": ["fast", "slow", "never seen"]})
        cols = horizon_columns(model.predict_cif(ask))
        # True chance of closing (not transferring) within h days: 0.95 * (1 - exp(-h / mean)).
        assert cols["closed_within_1d"][0] == pytest.approx(0.95 * (1 - np.exp(-1 / 0.5)), abs=0.02)
        assert cols["closed_within_7d"][1] == pytest.approx(0.95 * (1 - np.exp(-7 / 12.0)), abs=0.02)
        assert cols["closed_within_30d"][1] == pytest.approx(0.95 * (1 - np.exp(-30 / 12.0)), abs=0.02)
        # An unknown service gets the all-services curve, between the two.
        assert cols["closed_within_7d"][1] < cols["closed_within_7d"][2] < cols["closed_within_7d"][0]

    def test_small_groups_are_pulled_toward_the_overall_curve(self):
        features, outcomes = synthetic(n=20000)
        tiny_f = pd.DataFrame({"service": ["rare"] * 3, "neighborhood": ["A"] * 3, "hour": [1.0] * 3})
        tiny_o = pd.DataFrame({"time_days": [80.0] * 3, "state": [STILL_OPEN] * 3, "follow_up_days": [80.0] * 3})
        model = EmpiricalCurve(group_column="service").fit(pd.concat([features, tiny_f], ignore_index=True), pd.concat([outcomes, tiny_o], ignore_index=True))
        cols = horizon_columns(model.predict_cif(pd.DataFrame({"service": ["rare", "never seen"]})))
        # Three never-closing cases are not enough to claim "never closes".
        assert 0.3 < cols["closed_within_7d"][0] < cols["closed_within_7d"][1]

    def test_curve_never_decreases(self):
        features, outcomes = synthetic()
        cif = EmpiricalCurve().fit(features, outcomes).predict_cif(features.head(50))
        assert (np.diff(cif, axis=1) >= -1e-12).all() and cif.max() <= 1.0 and cif.min() >= 0.0


class TestGBMs:
    @pytest.fixture(scope="class")
    def fitted(self):
        features, outcomes = synthetic(n=12000)
        # A small model for the test: fewer rounds than in real use, so a larger step per round.
        return features, outcomes, HazardGBM(n_rounds=80, params={"num_threads": 2, "learning_rate": 0.2}).fit(features, outcomes)

    def test_hazard_model_learns_the_difference_between_services(self, fitted):
        """Averaged over inputs that do not matter, the model recovers each service's true curve."""
        _, _, model = fitted
        grid = pd.DataFrame({"neighborhood": ["A"] * 24 + ["B"] * 24, "hour": [float(h) for h in range(24)] * 2})
        fast = horizon_columns(model.predict_cif(grid.assign(service="fast")[["service", "neighborhood", "hour"]]))
        slow = horizon_columns(model.predict_cif(grid.assign(service="slow")[["service", "neighborhood", "hour"]]))
        assert fast["closed_within_1d"].mean() == pytest.approx(0.95 * (1 - np.exp(-2)), abs=0.02)
        assert slow["closed_within_7d"].mean() == pytest.approx(0.95 * (1 - np.exp(-7 / 12)), abs=0.03)
        assert slow["closed_within_30d"].mean() == pytest.approx(0.95 * (1 - np.exp(-30 / 12)), abs=0.03)
        cif = model.predict_cif(grid.assign(service="slow")[["service", "neighborhood", "hour"]])
        assert (np.diff(cif, axis=1) >= -1e-12).all()

    def test_trees_can_memorise_chance_patterns_in_small_groups(self, fitted):
        """A warning kept as a test. In this synthetic data the hour and the neighborhood mean nothing,
        yet the model's forecasts differ between hours, because it fits the luck of each small group.
        This is why model capacity is chosen by error on later, unseen weeks and never by fit."""
        _, _, model = fitted
        grid = pd.DataFrame({"service": ["fast"] * 48, "neighborhood": ["A"] * 24 + ["B"] * 24, "hour": [float(h) for h in range(24)] * 2})
        one_day = horizon_columns(model.predict_cif(grid))["closed_within_1d"]
        assert one_day.max() - one_day.min() > 0.03, "identical requests get visibly different forecasts"

    def test_unseen_category_does_not_crash(self, fitted):
        _, _, model = fitted
        ask = pd.DataFrame({"service": ["brand new"], "neighborhood": [None], "hour": [3.0]})
        cif = model.predict_cif(ask)
        assert np.isfinite(cif).all() and 0 <= cif.min() and cif.max() <= 1

    def test_same_seed_same_forecast(self):
        features, outcomes = synthetic(n=4000)
        a = HazardGBM(n_rounds=30, params={"num_threads": 1}).fit(features, outcomes).predict_cif(features.head(20))
        b = HazardGBM(n_rounds=30, params={"num_threads": 1}).fit(features, outcomes).predict_cif(features.head(20))
        np.testing.assert_allclose(a, b)

    def test_horizon_model_trains_only_on_cohorts_old_enough(self):
        features, outcomes = synthetic(n=12000)
        model = HorizonGBM(n_rounds=40, params={"num_threads": 2}).fit(features, outcomes)
        labels = horizon_labels(outcomes)
        for h in (1, 7, 30):
            assert model.trained_rows[h] == int((outcomes["follow_up_days"] >= h).sum()) == int(labels[f"closed_within_{h}d"].notna().sum())
        pred = model.predict_horizons(pd.DataFrame({"service": ["fast", "slow"], "neighborhood": ["A", "A"], "hour": [10.0, 10.0]}))
        assert pred["closed_within_1d"][0] > pred["closed_within_1d"][1]

    def test_column_subset(self):
        features, outcomes = synthetic(n=4000)
        model = ColumnSubset(HazardGBM(n_rounds=20, params={"num_threads": 1}), ["service", "hour"]).fit(features, outcomes)
        assert model.predict_cif(features.head(5)).shape == (5, len(BIN_EDGES_DAYS))

    def test_calibrator_fixes_a_systematic_error_and_keeps_horizons_ordered(self):
        rng = np.random.default_rng(5)
        truth = rng.uniform(0.1, 0.9, 20000)
        y = (rng.random(20000) < truth).astype(float)
        too_low = pd.DataFrame({"closed_within_1d": truth * 0.7, "closed_within_3d": truth * 0.7 - 0.05})
        labels = pd.DataFrame({"closed_within_1d": y, "closed_within_3d": y})
        fixed = HorizonCalibrator(horizons=(1, 3)).fit(too_low, labels).transform(too_low)
        assert brier(fixed["closed_within_1d"], y) < brier(too_low["closed_within_1d"], y)
        assert abs(fixed["closed_within_1d"].mean() - y.mean()) < 0.01
        assert (fixed["closed_within_3d"] >= fixed["closed_within_1d"] - 1e-12).all()


class TestForecastCannotSeeTheFuture:
    """The brief's test: a 9 am request, a 4 pm request and a later closure.

    A model is fitted once and frozen. Then everything after the 9 am
    request's information cutoff is rewritten, including that request's own
    outcome. Its forecast must not move.
    """

    def test_fixed_model_gives_the_same_forecast(self, tmp_path):
        base = scenario(tmp_path, "base")
        state = build_state(base, daily_cutoffs(base["opened_at"].min(), base["opened_at"].max()), valid_until=T("2026-11-22"))
        train = base[base["opened_at"] < T("2026-10-15")]
        train_requests = train[["service_raw", "neighborhood", "opened_at"]].rename(columns={"service_raw": "service"})
        model = HazardGBM(n_rounds=30, params={"num_threads": 1, "min_child_samples": 20}).fit(
            build_features(train_requests, state), outcome_frame(train, T("2026-10-15")).reset_index(drop=True))

        before = model.predict_cif(features_of(base, "BCS-00900001"))
        changed = scenario(
            tmp_path, "changed",
            later=[new_row("BCS-00900002", stamp(f"{DAY_D} 16:45:00"), stamp("2026-11-01 10:00:00"), closure_reason="Noted"),
                   *[new_row(f"BCS-0093{i:04d}", stamp(f"{DAY_D} 10:00:00"), stamp(f"{DAY_D} 10:20:00")) for i in range(200)]],
            outcome_of_a=("2026-11-15 08:00:00", "Transitioned"),
        )
        after = model.predict_cif(features_of(changed, "BCS-00900001"))
        np.testing.assert_array_equal(before, after)

    def test_forecast_does_change_when_the_past_changes(self, tmp_path):
        """The opposite check: the features are not simply constant."""
        base = scenario(tmp_path, "base")
        fewer = base[~((base["service_raw"].astype(str) == "Pothole") & (base["opened_at"] > T("2026-10-10")) & (base["opened_at"] < T("2026-10-19")))]
        a = features_of(base, "BCS-00900001"); b = features_of(fewer, "BCS-00900001")
        assert a["svc_opened_7d"].iloc[0] > b["svc_opened_7d"].iloc[0]
