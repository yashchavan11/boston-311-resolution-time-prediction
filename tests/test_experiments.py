"""Tests for the experiment harness, the support rule, the extra counting models and the legacy pooling rules."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from b311.config import FINAL_HOLDOUT_START, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, SUPPORT_MONTH_OLD_CASES, SUPPORT_WINDOW_DAYS
from b311.experiments import (
    Fold, asof_baseline_hazards, compare, decay_weights, fold_data, make_folds, prepare, primary_metric, run_models, run_refreshed_daily,
)
from b311.features import RATE_WINDOW_DAYS, build_state, daily_cutoffs, information_cutoff, support_status, support_table
from b311.models import (
    N_BINS, PRIOR_CLOSED, PRIOR_COMPETING, BoostedFromBaseline, EmpiricalCurve, HazardGBM, PretrainAdaptGBM, PriorCurve, QuantileGBM,
    StratifiedCurve, bin_counts, capped_days, time_slot, translate_curves,
)
from b311.pooled import LEGACY_FLAG, LegacyHistory, legacy_training_rows, service_start_dates, unreliable_from
from b311.target import CLOSED, COMPETING, STILL_OPEN, horizon_columns, outcome_frame
from tests.test_adapters import new_row
from tests.test_target_and_features import cases_from, history_rows, stamp

T = pd.Timestamp
END = T("2026-10-19")
FOLD = Fold("2026-09-15", T("2026-09-15"), T("2026-09-29"))


def history(tmp_path, name="h", extra=(), drop=()):
    rows = history_rows() + history_rows(service="Street Light Outage", neighborhood="Roxbury", id_base=50000)
    rows = [r for r in rows if r["case_id"] not in set(drop)] + list(extra)
    return cases_from(tmp_path, rows, name=f"{name}.csv")


# ---------------------------------------------------------------------------
# Folds
# ---------------------------------------------------------------------------

class TestFolds:
    def test_folds_are_two_weeks_apart_and_stop_before_the_holdout(self):
        folds = make_folds()
        assert [f.name for f in folds] == ["2026-08-03", "2026-08-17", "2026-08-31", "2026-09-14", "2026-09-28", "2026-10-12", "2026-10-26", "2026-11-09"]
        assert all(f.test_end - f.train_cutoff == pd.Timedelta(days=14) for f in folds)
        assert max(f.test_end for f in folds) == FINAL_HOLDOUT_START
        late = make_folds(first_cutoff="2026-11-16", last_cutoff="2026-11-16")
        assert late[0].test_end == FINAL_HOLDOUT_START, "a test window is cut at the holdout, never past it"

    def test_development_cannot_reach_into_the_holdout(self, tmp_path):
        cases = history(tmp_path, extra=[new_row("BCS-00990001", stamp("2026-11-24 09:00:00"), stamp("2026-11-24 10:00:00"))])
        with pytest.raises(ValueError):
            prepare(cases, development_end=FINAL_HOLDOUT_START + pd.Timedelta(days=7))
        prep = prepare(cases)
        assert (prep.cases["opened_at"] < FINAL_HOLDOUT_START).all() and "BCS-00990001" not in set(prep.cases["case_id"])

    def test_training_outcomes_are_what_was_known_at_the_cutoff(self, tmp_path):
        prep = prepare(history(tmp_path), development_end=END)
        train_x, train_y, test_index = fold_data(prep, FOLD)
        opened = prep.cases["opened_at"]
        assert len(train_x) == len(train_y) == int((opened < FOLD.train_cutoff).sum())
        assert ((opened.iloc[test_index] >= FOLD.train_cutoff) & (opened.iloc[test_index] < FOLD.test_end)).all()
        # A case opened the day before the cutoff that closes two days later: open at the cutoff, closed in the end.
        late = np.flatnonzero(((opened >= T("2026-09-14")) & (opened < FOLD.train_cutoff)).to_numpy())
        final = prep.outcomes.iloc[late]["state"].to_numpy()
        in_training = np.searchsorted(np.flatnonzero((opened < FOLD.train_cutoff).to_numpy()), late)   # training rows keep the order of the cases
        then = train_y.iloc[in_training]["state"].to_numpy()
        assert (final == CLOSED).sum() == 8 and (then == CLOSED).sum() == 0, "closures after the cutoff are not yet events"
        assert (then == STILL_OPEN).sum() == 10 and (then == COMPETING).sum() == 2, "the two transfers happened the same afternoon, before the cutoff"
        assert (train_y.iloc[in_training]["time_days"] < 1.0).all()

    def test_training_data_ignores_everything_after_the_cutoff(self, tmp_path):
        base = prepare(history(tmp_path, "a"), development_end=END)
        # Same history, but every case opened from the cutoff on is different, and a burst arrives after it.
        burst = [new_row(f"BCS-0095{i:04d}", stamp("2026-09-20 13:00:00"), stamp("2026-09-20 13:30:00")) for i in range(200)]
        changed = prepare(history(tmp_path, "b", extra=burst), development_end=END)
        _, y1, _ = fold_data(base, FOLD)
        x2, y2, _ = fold_data(changed, FOLD)
        order1 = base.cases.loc[base.cases["opened_at"] < FOLD.train_cutoff, "case_id"].to_numpy()
        order2 = changed.cases.loc[changed.cases["opened_at"] < FOLD.train_cutoff, "case_id"].to_numpy()
        assert (order1 == order2).all()
        pd.testing.assert_frame_equal(y1, y2)
        x1, _, _ = fold_data(base, FOLD)
        pd.testing.assert_frame_equal(x1, x2)

    def test_training_window(self, tmp_path):
        prep = prepare(history(tmp_path), development_end=END)
        x_all, _, _ = fold_data(prep, FOLD)
        x_win, y_win, _ = fold_data(prep, FOLD, train_window_days=14)
        assert 0 < len(x_win) < len(x_all) and len(x_win) == len(y_win)


class TestRefreshedDaily:
    def factory(self):
        return EmpiricalCurve(group_column="service")

    def test_forecast_uses_only_what_was_published_before_the_request(self, tmp_path):
        base = prepare(history(tmp_path, "a"), development_end=END)
        test_day = [new_row("BCS-00970001", stamp("2026-09-21 09:00:00"), stamp("2026-09-23 09:00:00"), service_name="Pothole", case_topic="Pothole")]
        one = prepare(history(tmp_path, "b", extra=test_day), development_end=END)
        # The same request with another outcome, and 300 quick cases arriving later that day and the day after.
        other = [new_row("BCS-00970001", stamp("2026-09-21 09:00:00"), "", service_name="Pothole", case_topic="Pothole")]
        later = [new_row(f"BCS-0098{i:04d}", stamp("2026-09-21 13:00:00"), stamp("2026-09-21 13:20:00")) for i in range(300)]
        two = prepare(history(tmp_path, "c", extra=other + later), development_end=END)

        def forecast(prep):
            pred = run_refreshed_daily(prep, [FOLD], self.factory, "curve", log=lambda *_: None)
            row = int(np.flatnonzero((prep.cases["case_id"] == "BCS-00970001").to_numpy())[0])
            return pred.loc[pred["row"] == row, [c for c in pred.columns if c.startswith("closed_within_")]].to_numpy()

        np.testing.assert_array_equal(forecast(one), forecast(two))
        assert len(base.cases) + 1 == len(one.cases)

    def test_every_test_case_is_forecast_once(self, tmp_path):
        prep = prepare(history(tmp_path), development_end=END)
        pred = run_refreshed_daily(prep, [FOLD], self.factory, "curve", log=lambda *_: None)
        _, _, test_index = fold_data(prep, FOLD)
        assert sorted(pred["row"]) == sorted(test_index)
        frozen = run_models(prep, [FOLD], {"frozen": self.factory}, log=lambda *_: None)
        assert sorted(frozen["row"]) == sorted(test_index)
        scores = primary_metric(prep, pd.concat([pred, frozen], ignore_index=True))
        assert set(scores["model"]) == {"curve", "frozen"} and (scores["primary_brier"].between(0, 0.5)).all()
        diff = compare(prep, pd.concat([pred, frozen], ignore_index=True), "curve", "frozen")
        assert diff["n_cases"] == scores["cases"].iloc[0] and diff["ci_low"] <= diff["difference"] <= diff["ci_high"]

    def test_decay_weights(self):
        opened = pd.Series(pd.to_datetime(["2026-09-15", "2026-08-16", "2026-07-17", "2026-09-20"]))
        w = decay_weights(opened, T("2026-09-15"), half_life_days=30)
        assert w.tolist() == pytest.approx([1.0, 0.5, 0.25, 1.0])

    def test_baseline_chances_as_of_each_case(self, tmp_path):
        prep = prepare(history(tmp_path), development_end=END)
        priors = asof_baseline_hazards(prep, self.factory, min_cases=50, log=lambda *_: None)
        assert list(priors.columns) == PRIOR_CLOSED + PRIOR_COMPETING and len(priors) == len(prep.cases)
        early = (prep.cases["opened_at"] < T("2026-08-03")).to_numpy()
        assert priors[early].isna().all().all(), "nothing was published before the first cases, so there is no baseline for them"
        ready = priors.dropna()
        assert len(ready) > 500 and ((ready >= 0) & (ready <= 1)).all().all()
        # The baseline of a case never changes when its own outcome does.
        row = int(np.flatnonzero((prep.cases["opened_at"] > T("2026-09-20")).to_numpy())[0])
        case_id = prep.cases["case_id"].iloc[row]
        swapped = history(tmp_path, "s", drop=[case_id], extra=[new_row(case_id, stamp(prep.cases["opened_at"].iloc[row]), "", service_name="Pothole", case_topic="Pothole")])
        again = prepare(swapped, development_end=END)
        row2 = int(np.flatnonzero((again.cases["case_id"] == case_id).to_numpy())[0])
        np.testing.assert_allclose(asof_baseline_hazards(again, self.factory, log=lambda *_: None).iloc[row2].to_numpy(), priors.iloc[row].to_numpy())


# ---------------------------------------------------------------------------
# Support rule
# ---------------------------------------------------------------------------

class TestSupport:
    def test_window_constant_matches_the_feature_code(self):
        assert SUPPORT_WINDOW_DAYS == RATE_WINDOW_DAYS

    def test_support_equals_the_counts_in_the_state_table_and_ignores_outcomes(self, tmp_path):
        cases = history(tmp_path, "a")
        cutoffs = daily_cutoffs(cases["opened_at"].min(), cases["opened_at"].max())
        support = support_table(cases, cutoffs)
        state = build_state(cases, cutoffs, valid_until=T("2026-11-22")).service
        for h in (1, 3, 7, 14, 30):
            both = support[[f"n_{h}d"]].join(state[[f"n_{h}d"]], lsuffix="_support", rsuffix="_state", how="inner")
            assert len(both) > 100 and (both[f"n_{h}d_support"] == both[f"n_{h}d_state"]).all()
        never_closed = cases.copy()
        never_closed["is_closed"] = False; never_closed["closed_at"] = pd.NaT; never_closed["closed_at_utc"] = pd.NaT
        pd.testing.assert_frame_equal(support, support_table(never_closed, cutoffs))

    def test_status_thresholds(self):
        def row(n1, n3, n7, n30):
            return {"n_1d": n1, "n_3d": n3, "n_7d": n7, "n_14d": n7, "n_30d": n30}
        table = pd.DataFrame([
            row(400, 380, 350, 120),      # plenty of everything
            row(400, 380, 350, 10),       # busy, but hardly anything a month old: a service that has just arrived
            row(400, 380, 99, 60),        # one headline horizon short
            row(60, 20, 0, 0),            # some evidence for the shortest horizon only
            row(29, 29, 29, 29),          # too little
        ])
        status = support_status(table, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, month_old_cases=SUPPORT_MONTH_OLD_CASES)
        assert status.tolist() == ["supported", "limited", "limited", "limited", "unsupported"]
        without_month_rule = support_status(table, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, month_old_cases=0)
        assert without_month_rule.tolist() == ["supported", "supported", "limited", "limited", "unsupported"]

    def test_a_service_that_just_arrived_is_not_supported(self, tmp_path):
        rows = history_rows() + history_rows(start="2026-10-07 08:00:00", days=12, per_day=20, service="Illegal Parking", id_base=70000)
        cases = cases_from(tmp_path, rows)
        support = support_table(cases, [T("2026-10-19 08:30:00")])
        status = support_status(support, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, month_old_cases=SUPPORT_MONTH_OLD_CASES)
        status.index = status.index.get_level_values("key")
        assert support.loc[(T("2026-10-19 08:30:00"), "Illegal Parking"), "n_7d"] >= 100
        assert status["Illegal Parking"] == "limited" and status["Pothole"] == "supported"


# ---------------------------------------------------------------------------
# Counting within service and time slot
# ---------------------------------------------------------------------------

def slot_features(hour, day, holiday=0.0, service="s", n=1):
    return pd.DataFrame({"service": [service] * n, "neighborhood": ["A"] * n, "hour": [float(hour)] * n, "day_of_week": [float(day)] * n,
                         "is_holiday": [float(holiday)] * n})


class TestTimeSlot:
    def test_slots(self):
        f = pd.concat([slot_features(8, 0), slot_features(16.5, 4), slot_features(17, 4), slot_features(3, 2), slot_features(12, 5),
                       slot_features(10, 2, holiday=1.0), slot_features(6.9, 1), slot_features(17, 3)], ignore_index=True)
        assert time_slot(f).tolist() == ["working_hours", "working_hours", "weekend_or_holiday", "weekday_off_hours", "weekend_or_holiday",
                                         "weekend_or_holiday", "weekday_off_hours", "weekday_off_hours"]

    def synthetic(self, n=9000, seed=0):
        rng = np.random.default_rng(seed)
        weekend = rng.random(n) < 0.3
        features = pd.DataFrame({"service": "s", "neighborhood": "A", "hour": np.where(weekend, 12.0, 10.0), "day_of_week": np.where(weekend, 5.0, 1.0),
                                 "is_holiday": 0.0})
        true_time = np.where(weekend, rng.exponential(6.0, n), rng.exponential(0.7, n))
        watched = rng.uniform(5.0, 60.0, n)
        outcomes = pd.DataFrame({"time_days": np.minimum(true_time, watched), "state": np.where(true_time <= watched, CLOSED, STILL_OPEN).astype("int8"),
                                 "follow_up_days": watched})
        return features, outcomes

    def test_stratified_curve_separates_weekday_from_weekend(self):
        features, outcomes = self.synthetic()
        model = StratifiedCurve(split="time_slot").fit(features, outcomes)
        from b311.target import horizon_columns
        weekday = horizon_columns(model.predict_cif(slot_features(10, 1)))["closed_within_1d"].iloc[0]
        weekend = horizon_columns(model.predict_cif(slot_features(12, 5)))["closed_within_1d"].iloc[0]
        assert weekday == pytest.approx(1 - np.exp(-1 / 0.7), abs=0.04) and weekend == pytest.approx(1 - np.exp(-1 / 6.0), abs=0.04)
        plain = horizon_columns(EmpiricalCurve().fit(features, outcomes).predict_cif(slot_features(10, 1)))["closed_within_1d"].iloc[0]
        assert weekend < plain < weekday

    def test_unseen_combination_falls_back_to_the_service_then_to_everything(self):
        features, outcomes = self.synthetic()
        model = StratifiedCurve(split="time_slot").fit(features, outcomes)
        service_only = EmpiricalCurve().fit(features, outcomes)
        off_hours = slot_features(3, 2)                                         # no training case at 3 am on a weekday
        np.testing.assert_allclose(model.predict_cif(off_hours), service_only.predict_cif(off_hours))
        unknown = slot_features(10, 1, service="never seen")
        np.testing.assert_allclose(model.predict_cif(unknown), service_only.predict_cif(unknown))

    def test_small_cell_is_pulled_toward_its_service(self):
        features, outcomes = self.synthetic()
        few = pd.concat([features, slot_features(3, 2, n=5)], ignore_index=True)
        few_outcomes = pd.concat([outcomes, pd.DataFrame({"time_days": [0.01] * 5, "state": [CLOSED] * 5, "follow_up_days": [30.0] * 5})], ignore_index=True)
        few_outcomes["state"] = few_outcomes["state"].astype("int8")
        model = StratifiedCurve(split="time_slot", split_prior_cases=50.0).fit(few, few_outcomes)
        from b311.target import horizon_columns
        cell = horizon_columns(model.predict_cif(slot_features(3, 2)))["closed_within_1d"].iloc[0]
        service = horizon_columns(model.service_curve.predict_cif(slot_features(3, 2)))["closed_within_1d"].iloc[0]
        assert service < cell < service + 0.15, "five instant closures cannot move the forecast far"


class TestBoostedFromBaseline:
    def test_with_nothing_left_to_learn_it_stays_at_the_baseline(self):
        rng = np.random.default_rng(0)
        n = 4000
        features = pd.DataFrame({"service": "s", "neighborhood": rng.choice(["A", "B"], n), "noise": rng.normal(size=n)})
        true_time = rng.exponential(3.0, n); watched = rng.uniform(5.0, 60.0, n)
        outcomes = pd.DataFrame({"time_days": np.minimum(true_time, watched), "state": np.where(true_time <= watched, CLOSED, STILL_OPEN).astype("int8"),
                                 "follow_up_days": watched})
        base = EmpiricalCurve().fit(features, outcomes)
        closed, competing = base.predict_hazards(features)
        with_priors = pd.concat([features, pd.DataFrame(closed, columns=PRIOR_CLOSED), pd.DataFrame(competing, columns=PRIOR_COMPETING)], axis=1)
        model = BoostedFromBaseline(n_rounds=40).fit(with_priors, outcomes)
        gap = np.abs(model.predict_cif(with_priors.iloc[:300]) - base.predict_cif(features.iloc[:300]))
        assert gap.mean() < 0.01 and gap.max() < 0.06
        assert "service" not in model.feature_columns and not set(PRIOR_CLOSED) & set(model.feature_columns)

    def test_it_learns_a_pattern_the_baseline_cannot_see(self):
        rng = np.random.default_rng(1)
        n = 8000
        slow = rng.random(n) < 0.5
        features = pd.DataFrame({"service": "s", "neighborhood": "A", "flag": slow.astype(float)})
        true_time = np.where(slow, rng.exponential(8.0, n), rng.exponential(0.5, n)); watched = rng.uniform(5.0, 60.0, n)
        outcomes = pd.DataFrame({"time_days": np.minimum(true_time, watched), "state": np.where(true_time <= watched, CLOSED, STILL_OPEN).astype("int8"),
                                 "follow_up_days": watched})
        base = EmpiricalCurve().fit(features, outcomes)
        closed, competing = base.predict_hazards(features)
        with_priors = pd.concat([features, pd.DataFrame(closed, columns=PRIOR_CLOSED), pd.DataFrame(competing, columns=PRIOR_COMPETING)], axis=1)
        model = BoostedFromBaseline(n_rounds=150).fit(with_priors, outcomes)
        from b311.target import horizon_columns
        day1 = horizon_columns(model.predict_cif(with_priors.iloc[:2000]))["closed_within_1d"].to_numpy()
        start = horizon_columns(base.predict_cif(features.iloc[:1]))["closed_within_1d"].iloc[0]
        assert 0.4 < start < 0.6, "the baseline cannot tell the two groups apart"
        # True values are 0.12 and 0.86. Small steps on purpose: it moves most of the way, not all of it.
        assert day1[slow[:2000]].mean() < 0.25 and day1[~slow[:2000]].mean() > 0.75


# ---------------------------------------------------------------------------
# Legacy pooling rules
# ---------------------------------------------------------------------------

def monthly_cases(kind, months, per_month, share_not_closed):
    rows = []
    for month in months:
        start = pd.Period(month).start_time
        for i in range(per_month):
            opened = start + pd.Timedelta(days=i % 27, hours=9)
            closes = i >= round(per_month * share_not_closed(pd.Period(month)))
            rows.append({"service_raw": kind, "opened_at": opened, "is_closed": closes, "closed_at": opened + pd.Timedelta(days=3) if closes else pd.NaT})
    return rows


class TestLegacyRules:
    MONTHS = [str(p) for p in pd.period_range("2021-01", "2025-06", freq="M")]

    def test_recording_break_is_dated_to_its_first_month(self):
        broken = monthly_cases("parking", self.MONTHS, 100, lambda m: 0.02 if m < pd.Period("2024-06") else 0.40)
        steady = monthly_cases("pothole", self.MONTHS, 100, lambda m: 0.05)
        blip = monthly_cases("tree", self.MONTHS, 100, lambda m: 0.60 if m in (pd.Period("2024-03"), pd.Period("2024-04")) else 0.20)
        slow = monthly_cases("sidewalk", self.MONTHS, 100, lambda m: 0.50 if m < pd.Period("2024-06") else 0.58)
        frame = pd.DataFrame(broken + steady + blip + slow)
        frame["closed_at"] = pd.to_datetime(frame["closed_at"])
        result = unreliable_from(frame)
        assert result == {"parking": T("2024-06-01")}, "two bad months are a blip; a slow service getting slightly slower is not a break"

    def test_small_months_are_skipped(self):
        frame = pd.DataFrame(monthly_cases("rare", self.MONTHS, 10, lambda m: 0.0 if m < pd.Period("2024-06") else 1.0))
        frame["closed_at"] = pd.to_datetime(frame["closed_at"])
        assert unreliable_from(frame) == {}

    def test_service_start_is_the_first_steady_week(self, tmp_path):
        rows = [new_row("BCS-00000001", stamp("2026-09-10 09:00:00"), service_name="Illegal Parking", case_topic="Illegal Parking")]
        rows += [new_row(f"BCS-0001{i:04d}", stamp(T("2026-10-12 08:00:00") + pd.Timedelta(hours=3 * i)), service_name="Illegal Parking", case_topic="Illegal Parking")
                 for i in range(40)]
        cases = cases_from(tmp_path, rows)
        starts = service_start_dates(cases, T("2026-11-01"))
        assert starts["Illegal Parking"] == T("2026-10-12"), "one stray case a month earlier does not start the service"
        assert service_start_dates(cases, T("2026-10-01")) == {}, "as seen on 1 October there was no steady intake yet"

    def test_legacy_outcomes_stop_where_recording_can_no_longer_be_trusted(self, tmp_path):
        cases = cases_from(tmp_path, [
            new_row("BCS-00000001", stamp("2026-08-01 09:00:00"), stamp("2026-08-03 09:00:00")),      # closed before trust ends: an event
            new_row("BCS-00000002", stamp("2026-08-05 09:00:00"), stamp("2026-08-20 09:00:00")),      # closed after trust ends: only "open until then"
            new_row("BCS-00000003", stamp("2026-08-06 09:00:00")),
            new_row("BCS-00000004", stamp("2026-09-20 09:00:00"), stamp("2026-09-21 09:00:00")),      # opened after the training cutoff
        ])
        features = pd.DataFrame({"service": cases["service_raw"].astype("object"), LEGACY_FLAG: 1.0})
        trusted = pd.Series([T("2026-08-10")] * 4)
        history_ = LegacyHistory(cases, features, trusted, {})
        x, y = legacy_training_rows(history_, T("2026-09-15"))
        assert len(x) == len(y) == 3 and (x[LEGACY_FLAG] == 1.0).all()
        assert y["state"].tolist() == [CLOSED, STILL_OPEN, STILL_OPEN]
        assert y["time_days"].tolist() == pytest.approx([2.0, 4.625, 3.625]), "watched until midnight starting 10 August"
        # With trust lasting past the cutoff, the cutoff is what limits the view.
        x2, y2 = legacy_training_rows(LegacyHistory(cases, features, pd.Series([T("2026-12-01")] * 4), {}), T("2026-08-15"))
        assert y2["state"].tolist() == [CLOSED, STILL_OPEN, STILL_OPEN] and y2["time_days"].tolist() == pytest.approx([2.0, 9.625, 8.625])


# ---------------------------------------------------------------------------
# Counting from a chosen starting point; carrying legacy curves over
# ---------------------------------------------------------------------------

def exponential_cases(n, mean_days, service, seed, watched=(5.0, 60.0)):
    rng = np.random.default_rng(seed)
    true_time = rng.exponential(mean_days, n); seen = rng.uniform(*watched, n)
    outcomes = pd.DataFrame({"time_days": np.minimum(true_time, seen), "state": np.where(true_time <= seen, CLOSED, STILL_OPEN).astype("int8"),
                             "follow_up_days": seen})
    return pd.DataFrame({"service": [service] * n, "neighborhood": ["A"] * n}), outcomes


def stack(*parts):
    return pd.concat([p[0] for p in parts], ignore_index=True), pd.concat([p[1] for p in parts], ignore_index=True)


def day1(model, service):
    return horizon_columns(model.predict_cif(pd.DataFrame({"service": [service], "neighborhood": ["A"]})))["closed_within_1d"].iloc[0]


class TestPriorCurve:
    def test_without_priors_it_is_the_plain_service_curve(self):
        features, outcomes = stack(exponential_cases(3000, 0.6, "fast", 0), exponential_cases(40, 9.0, "slow", 1))
        plain = EmpiricalCurve(prior_cases=20.0).fit(features, outcomes)
        mine = PriorCurve(prior_cases=20.0).fit(features, outcomes)
        probe = pd.DataFrame({"service": ["fast", "slow", "never seen"], "neighborhood": ["A"] * 3})
        np.testing.assert_allclose(mine.predict_cif(probe), plain.predict_cif(probe))

    def test_small_service_starts_from_its_own_prior(self):
        legacy_f, legacy_o = stack(exponential_cases(4000, 9.0, "slow", 2), exponential_cases(4000, 0.6, "fast", 3))
        legacy = EmpiricalCurve().fit(legacy_f, legacy_o)
        # New system: plenty of the fast service, ten cases of the slow one.
        features, outcomes = stack(exponential_cases(3000, 0.6, "fast", 4), exponential_cases(10, 9.0, "slow", 5))
        plain = EmpiricalCurve(prior_cases=20.0).fit(features, outcomes)
        informed = PriorCurve(legacy.hazards_closed, legacy.hazards_competing, prior_cases=20.0).fit(features, outcomes)
        truth = 1 - np.exp(-1 / 9.0)
        assert abs(day1(informed, "slow") - truth) < 0.05 < abs(day1(plain, "slow") - truth), "ten cases pulled toward the fast overall curve are far off"
        assert day1(informed, "fast") == pytest.approx(day1(plain, "fast"), abs=0.01), "a service with 3,000 cases hardly notices its prior"

    def test_service_with_no_case_yet_is_forecast_from_its_prior(self):
        legacy_f, legacy_o = exponential_cases(4000, 9.0, "arriving soon", 6)
        legacy = EmpiricalCurve().fit(legacy_f, legacy_o)
        features, outcomes = exponential_cases(3000, 0.6, "fast", 7)
        informed = PriorCurve(legacy.hazards_closed, legacy.hazards_competing).fit(features, outcomes)
        assert day1(informed, "arriving soon") == pytest.approx(1 - np.exp(-1 / 9.0), abs=0.03)
        assert day1(informed, "unknown to both") == pytest.approx(day1(informed, "fast"), abs=0.02)

    def test_translation_applies_the_average_change_between_systems(self):
        # Legacy closes every service more slowly; the new system is faster by the same factor in log-odds.
        legacy_parts = [exponential_cases(6000, m, name, i) for i, (name, m) in enumerate([("a", 2.0), ("b", 6.0), ("c", 12.0), ("d", 4.0)])]
        legacy = EmpiricalCurve().fit(*stack(*legacy_parts))
        new_parts = [exponential_cases(6000, m / 2.0, name, 10 + i) for i, (name, m) in enumerate([("a", 2.0), ("b", 6.0), ("c", 12.0)])]
        new_f, new_o = stack(*new_parts)
        closed, competing, report = translate_curves(bin_counts(new_o, new_f["service"].to_numpy()), legacy.hazards_closed, legacy.hazards_competing)
        assert set(closed) == {"a", "b", "c", "d"} and len(report) == N_BINS and report["services_used"].max() == 3
        assert (report.loc[report["services_used"] > 0, "shift_closing_log_odds"] > 0.3).all(), "the new system closes faster in every interval measured"
        raw = PriorCurve(legacy.hazards_closed, legacy.hazards_competing).fit(new_f, new_o)
        moved = PriorCurve(closed, competing).fit(new_f, new_o)
        truth = 1 - np.exp(-1 / 2.0)                                   # service d has never been seen in the new system: true mean 2 days
        assert abs(day1(moved, "d") - truth) < 0.04 < abs(day1(raw, "d") - truth)

    def test_translation_needs_enough_cases_in_both(self):
        legacy = EmpiricalCurve().fit(*exponential_cases(3000, 5.0, "a", 0))
        new_f, new_o = exponential_cases(20, 1.0, "a", 1)
        closed, _, report = translate_curves(bin_counts(new_o, new_f["service"].to_numpy()), legacy.hazards_closed, legacy.hazards_competing)
        assert report["services_used"].sum() == 0
        np.testing.assert_allclose(closed["a"], np.clip(legacy.hazards_closed["a"], 1e-4, 1 - 1e-4), rtol=1e-9)


class TestPretrainAdapt:
    def data(self):
        legacy = stack(exponential_cases(4000, 0.5, "fast", 0), exponential_cases(4000, 10.0, "slow", 1), exponential_cases(4000, 10.0, "only in legacy", 2))
        new = stack(exponential_cases(1500, 0.5, "fast", 3), exponential_cases(60, 10.0, "slow", 4))
        features = pd.concat([legacy[0].assign(from_legacy_system=1.0), new[0].assign(from_legacy_system=0.0)], ignore_index=True)
        return features, pd.concat([legacy[1], new[1]], ignore_index=True), new

    def test_two_stages_and_the_flag_is_not_an_input(self):
        features, outcomes, _ = self.data()
        model = PretrainAdaptGBM(pretrain_rounds=60, adapt_rounds=40).fit(features, outcomes)
        assert model.booster.num_trees() == (60 + 40) * 3, "the second stage continues the first: both sets of trees are in the model"
        assert "from_legacy_system" not in model.feature_columns
        assert model.rows_by_stage == {"legacy": 12000, "new_system": 1560}

    def test_legacy_knowledge_reaches_a_service_the_new_system_has_barely_seen(self):
        features, outcomes, new = self.data()
        adapted = PretrainAdaptGBM(pretrain_rounds=80, adapt_rounds=20).fit(features, outcomes)
        new_only = HazardGBM(n_rounds=100).fit(*new)
        truth = 1 - np.exp(-1 / 10.0)
        assert abs(day1(adapted, "slow") - truth) < 0.06
        assert abs(day1(adapted, "slow") - truth) < abs(day1(new_only, "slow") - truth)
        assert day1(adapted, "fast") == pytest.approx(1 - np.exp(-1 / 0.5), abs=0.06)

    def test_without_legacy_rows_it_is_an_ordinary_model(self):
        _, _, new = self.data()
        model = PretrainAdaptGBM(pretrain_rounds=30, adapt_rounds=20).fit(new[0].assign(from_legacy_system=0.0), new[1])
        assert model.booster.num_trees() == 50 * 3 and 0.7 < day1(model, "fast") < 1.0


class TestQuantiles:
    def test_capped_time_uses_the_calendar_not_the_outcome(self):
        outcomes = pd.DataFrame({"time_days": [2.0, 40.0, 35.0, 1.0, 3.0, 12.0], "state": [CLOSED, CLOSED, STILL_OPEN, COMPETING, CLOSED, STILL_OPEN],
                                 "follow_up_days": [50.0, 50.0, 35.0, 50.0, 10.0, 12.0]})
        capped = capped_days(outcomes, 30.0)
        assert capped[:4].tolist() == [2.0, 30.0, 30.0, 30.0], "closed late, still open and handed off all count as the full 30 days"
        assert np.isnan(capped[4]) and np.isnan(capped[5]), "opened too recently: unknown even though one of them has already closed"

    def test_range_covers_what_it_promises_on_new_cases(self):
        rng = np.random.default_rng(0)
        def make(n):
            slow = rng.random(n) < 0.4
            features = pd.DataFrame({"service": np.where(slow, "slow", "fast"), "neighborhood": "A", "hour": rng.integers(0, 24, n).astype(float)})
            true_time = np.where(slow, rng.exponential(15.0, n), rng.exponential(1.0, n)); seen = rng.uniform(5.0, 120.0, n)
            return features, pd.DataFrame({"time_days": np.minimum(true_time, seen), "state": np.where(true_time <= seen, CLOSED, STILL_OPEN).astype("int8"),
                                           "follow_up_days": seen})
        features, outcomes = make(12000)
        model = QuantileGBM(cap_days=30.0, n_rounds=120).fit(features, outcomes)
        matured = int((outcomes["follow_up_days"] >= 30.0).sum())
        assert model.trained_rows + model.calibration_rows == matured < len(outcomes), "cases opened in the last 30 days teach it nothing"
        test_f, test_o = make(8000)
        y = capped_days(test_o, 30.0); known = ~np.isnan(y)
        q = model.predict_quantiles(test_f)
        assert (q["low_days"] <= q["median_days"]).all() and (q["median_days"] <= q["high_days"]).all() and (q["high_days"] <= 30.0).all() and (q["low_days"] >= 0).all()
        covered = ((q["low_days"].to_numpy() - 1e-9 <= y) & (y <= q["high_days"].to_numpy() + 1e-9))[known].mean()
        assert 0.76 <= covered <= 0.90, f"an 80% range covered {covered:.1%}"
        slow = (test_f["service"] == "slow").to_numpy()
        assert q.loc[slow, "median_days"].mean() > 3 * q.loc[~slow, "median_days"].mean()

    def test_high_estimate_moves_when_many_cases_sit_at_the_cap(self):
        # More than a tenth of all cases never close within the cap, so the overall 90% point is the cap itself.
        # A model that starts there gets the same push from every case and cannot split them apart.
        rng = np.random.default_rng(2)
        n = 12000
        stuck = rng.random(n) < 0.5
        features = pd.DataFrame({"service": np.where(stuck, "often never closes", "quick"), "neighborhood": "A", "hour": rng.integers(0, 24, n).astype(float)})
        true_time = np.where(stuck, np.where(rng.random(n) < 0.4, 1e6, rng.exponential(5.0, n)), rng.exponential(0.5, n))
        outcomes = pd.DataFrame({"time_days": np.minimum(true_time, 200.0), "state": np.where(true_time <= 200.0, CLOSED, STILL_OPEN).astype("int8"), "follow_up_days": 200.0})
        assert (capped_days(outcomes, 30.0) >= 30.0).mean() > 0.15
        model = QuantileGBM(cap_days=30.0, n_rounds=150).fit(features, outcomes)
        probe = pd.DataFrame({"service": ["quick", "often never closes"], "neighborhood": ["A", "A"], "hour": [10.0, 10.0]})
        q = model.predict_quantiles(probe)
        assert q.loc[0, "high_days"] < 3.0, "nine in ten quick cases close within about a day"
        assert q.loc[1, "high_days"] == pytest.approx(30.0, abs=0.5), "for the other service the cap really is the 90% point"
        assert q.loc[0, "median_days"] < q.loc[1, "median_days"]
