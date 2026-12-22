"""Tests for the leak-free versions of the original study's outcome-derived features."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks" / "original_study"))

from corrected import (
    arrivals_before, asof_category_stats, corrected_columns, month_grid, month_index, oof_columns, open_cases_before, prefix_stats,
    recompute_derived, smoothed_mean, study_statistics, window_mean_before_day,
)
from src.features import TargetEncoder, add_rolling_features_simple, add_sla_baseline_features

T = pd.Timestamp


def ns(text):
    return T(text).value


def cases(rows):
    """rows: (id, opened, closed or None, TYPE, days)."""
    frame = pd.DataFrame(rows, columns=["CASE_ENQUIRY_ID", "OPEN_DT", "CLOSED_DT", "TYPE", "resolution_days"])
    frame["OPEN_DT"] = pd.to_datetime(frame["OPEN_DT"]); frame["CLOSED_DT"] = pd.to_datetime(frame["CLOSED_DT"])
    frame["resolution_days_log"] = np.log1p(frame["resolution_days"])
    for column in ("REASON", "SUBJECT", "Department", "Source", "QUEUE", "neighborhood", "fire_district", "pwd_district",
                   "city_council_district", "police_district", "ward", "LOCATION_ZIPCODE"):
        frame[column] = "x"
    return frame


class TestPrefixStats:
    def test_counts_only_cases_closed_strictly_before_each_month(self):
        close = np.array([ns("2020-01-10"), ns("2020-02-01"), ns("2020-02-15"), ns("2020-03-20")])
        values = np.array([1.0, 3.0, 5.0, 7.0])
        grid = month_grid(T("2020-01-01"), T("2020-04-01"))
        stats = prefix_stats(close, values, grid, quantiles=(0.5,))
        # Before 1 Jan: nothing. Before 1 Feb: the first case. A case closed exactly on 1 Feb 00:00 is not yet known on 1 Feb.
        assert stats["count"].tolist() == [0, 1, 3, 4]
        assert np.isnan(stats["mean"][0]) and stats["mean"][1] == 1.0 and stats["mean"][2] == pytest.approx(3.0)
        assert stats["q50"][2] == 3.0 and stats["std"][2] == pytest.approx(2.0)
        assert stats["mean"][3] == pytest.approx(4.0) and stats["q50"][3] == pytest.approx(4.0)

    def test_order_of_input_does_not_matter(self):
        rng = np.random.default_rng(0)
        close = rng.integers(ns("2020-01-01"), ns("2020-12-31"), 500); values = rng.exponential(3.0, 500)
        grid = month_grid(T("2020-01-01"), T("2021-01-01"))
        a = prefix_stats(close, values, grid, quantiles=(0.25, 0.75))
        order = rng.permutation(500)
        b = prefix_stats(close[order], values[order], grid, quantiles=(0.25, 0.75))
        for key in a:
            np.testing.assert_allclose(a[key], b[key], equal_nan=True)

    def test_month_index_and_freeze(self):
        grid = month_grid(T("2020-01-01"), T("2020-06-01"))
        opened = np.array([ns("2020-01-01"), ns("2020-01-31 23:59"), ns("2020-02-01"), ns("2020-05-20")])
        assert month_index(opened, grid).tolist() == [0, 0, 1, 4]
        frozen = month_index(opened, grid, np.full(4, ns("2020-03-01"))).tolist()
        assert frozen == [0, 0, 1, 2], "rows after the freeze use the statistics as they stood at the freeze"


class TestAsOfStatistics:
    def base(self):
        return cases([
            (1, "2020-01-05", "2020-01-06", "a", 1.0),
            (2, "2020-01-07", "2020-01-17", "a", 10.0),
            (3, "2020-01-20", "2020-02-10", "a", 21.0),     # closes in February
            (4, "2020-02-03", "2020-02-04", "a", 1.0),      # opened in February: sees only cases closed before 1 Feb
            (5, "2020-03-10", "2020-03-12", "a", 2.0),      # opened in March: sees cases closed before 1 Mar
            (6, "2020-03-11", "2020-03-12", "b", 2.0),      # a category with no closed case yet
        ])

    def test_a_row_sees_only_cases_closed_before_its_opening_month(self):
        frame = self.base()
        grid = month_grid(frame["OPEN_DT"].min(), frame["OPEN_DT"].max())
        stats = asof_category_stats(frame, frame, "TYPE", "resolution_days", grid, quantiles=(0.5,))
        assert stats["count"].tolist() == [0, 0, 0, 2, 4, 0]
        assert stats["mean"][3] == pytest.approx(5.5)                  # cases 1 and 2
        assert stats["mean"][4] == pytest.approx((1 + 10 + 21 + 1) / 4)
        assert stats["q50"][4] == pytest.approx(5.5)

    def test_own_outcome_and_later_outcomes_cannot_reach_a_row(self):
        frame = self.base()
        grid = month_grid(frame["OPEN_DT"].min(), frame["OPEN_DT"].max())
        before = corrected_columns(frame, frame, frame, ["target_enc", "history"], grid)
        changed = frame.copy()
        # Change the outcome of row 4 (opened 3 Feb) and of everything that closes in February or later.
        late = changed["CLOSED_DT"] >= T("2020-02-01")
        changed.loc[late, "resolution_days"] = changed.loc[late, "resolution_days"] * 50 + 3
        changed["resolution_days_log"] = np.log1p(changed["resolution_days"])
        after = corrected_columns(changed, changed, changed, ["target_enc", "history"], grid)
        february = (frame["OPEN_DT"] >= T("2020-02-01")) & (frame["OPEN_DT"] < T("2020-03-01"))
        pd.testing.assert_frame_equal(before[february.to_numpy()], after[february.to_numpy()])
        january = frame["OPEN_DT"] < T("2020-02-01")
        pd.testing.assert_frame_equal(before[january.to_numpy()], after[january.to_numpy()])
        # March rows legitimately change: the February closures were known by 1 March.
        assert not before.loc[4].equals(after.loc[4])

    def test_category_without_history_falls_back_to_the_overall_value(self):
        frame = self.base()
        grid = month_grid(frame["OPEN_DT"].min(), frame["OPEN_DT"].max())
        stats = asof_category_stats(frame, frame, "TYPE", "resolution_days", grid, quantiles=(0.5,))
        assert stats["count"][5] == 0 and stats["overall_mean"][5] == pytest.approx((1 + 10 + 21 + 1) / 4)
        assert smoothed_mean(stats)[5] == pytest.approx(stats["overall_mean"][5])
        out = corrected_columns(frame, frame, frame, ["history"], grid)
        assert out.loc[5, "hist_median_TYPE"] == pytest.approx(5.5) and out.loc[5, "hist_mean_TYPE"] == pytest.approx(8.25)

    def test_smoothing_matches_the_original_formula(self):
        stats = {"count": np.array([0.0, 5.0, 1000.0]), "mean": np.array([np.nan, 2.0, 2.0]), "overall_mean": np.array([4.0, 4.0, 4.0])}
        assert smoothed_mean(stats).tolist() == pytest.approx([4.0, (5 * 2 + 10 * 4) / 15, (1000 * 2 + 10 * 4) / 1010])

    def test_frozen_statistics_stop_updating_after_training_ends(self):
        frame = self.base()
        grid = month_grid(frame["OPEN_DT"].min(), frame["OPEN_DT"].max())
        freeze = np.full(len(frame), np.iinfo("int64").max); freeze[4:] = ns("2020-02-01")     # rows 5 and 6 are "test"
        live = asof_category_stats(frame, frame, "TYPE", "resolution_days", grid)
        frozen = asof_category_stats(frame, frame, "TYPE", "resolution_days", grid, freeze)
        assert live["count"][4] == 4 and frozen["count"][4] == 2
        assert frozen["count"][:4].tolist() == live["count"][:4].tolist()


class TestVelocityBacklogWorkload:
    def test_velocity_uses_closures_before_the_opening_day(self):
        frame = cases([
            (1, "2020-03-01 09:00", "2020-03-02 09:00", "a", 1.0),
            (2, "2020-03-01 09:00", "2020-03-09 09:00", "a", 8.0),
            (3, "2020-03-10 08:00", "2020-03-10 20:00", "a", 0.5),    # closes later the same day as row 4 opens
            (4, "2020-03-10 15:00", "2020-03-20 15:00", "a", 10.0),
            (5, "2020-04-18 10:00", "2020-04-19 10:00", "a", 1.0),
            (6, "2020-04-20 10:00", "2020-04-21 10:00", "a", 1.0),
        ])
        out = window_mean_before_day(frame, frame, "TYPE", "resolution_days", (7, 30))
        # Row 4 opens on 10 March. Closures in the 7 days before that day: case 2 (9 March). Case 1 closed 8 days before.
        assert out[7][3] == pytest.approx(8.0)
        assert out[30][3] == pytest.approx(4.5)           # cases 1 and 2. Same-day closure of case 3 is not included.
        assert np.isnan(out[7][0]) and np.isnan(out[30][0])
        assert np.isnan(out[7][4]) and out[30][4] == pytest.approx(10.0)   # 19 March..17 April: only case 4 (closed 20 March)
        assert out[7][5] == pytest.approx(1.0)                              # 13..19 April: case 5
        assert out[30][5] == pytest.approx(1.0), "case 4 closed 31 days before 20 April, outside the 30-day window"

    def test_backlog_counts_all_open_cases_at_the_moment_of_opening(self):
        everything = cases([
            (1, "2020-03-10 08:00", None, "a", np.nan),                  # never closes: still counts as open
            (2, "2020-03-10 09:00", "2020-03-10 10:00", "a", 0.04),      # opened and closed before 11:00
            (3, "2020-03-10 09:30", "2020-03-12 09:00", "a", 2.0),
            (4, "2020-03-10 11:00", "2020-03-10 12:00", "a", 0.04),      # the row of interest, opened 11:00
            (5, "2020-03-10 16:00", "2020-03-11 09:00", "a", 0.7),       # arrives later the same day
        ])
        everything["neighborhood"] = "n1"
        row = everything[everything["CASE_ENQUIRY_ID"] == 4]
        assert open_cases_before(everything, row, "neighborhood").tolist() == [2.0]      # cases 1 and 3
        without_late = everything[everything["CASE_ENQUIRY_ID"] != 5]
        assert open_cases_before(without_late, row, "neighborhood").tolist() == [2.0], "a 4 pm arrival cannot change an 11 am backlog"
        nine = everything[everything["CASE_ENQUIRY_ID"] == 2]
        assert open_cases_before(everything, nine, "neighborhood").tolist() == [1.0]

    def test_workload_counts_every_arrival(self):
        everything = cases([
            (1, "2020-03-02 08:00", None, "a", np.nan),                  # Monday, never closed
            (2, "2020-03-02 09:00", "2020-06-30 10:00", "a", 120.0),     # Monday, took 120 days (the original drops it)
            (3, "2020-03-03 09:00", "2020-03-03 10:00", "a", 0.04),      # Tuesday
            (4, "2020-03-09 10:00", "2020-03-09 11:00", "a", 0.04),      # the following Monday
        ])
        prev_day, prev_week = arrivals_before(everything, everything)
        assert prev_day.tolist() == [0, 0, 2, 0]
        assert prev_week.tolist() == [0, 0, 0, 3]

    def test_derived_columns(self):
        frame = pd.DataFrame({"TYPE_target_enc": [2.0], "Department_target_enc": [3.0], "neighborhood_target_enc": [0.5], "hist_mean_TYPE": [4.0],
                              "hist_mean_REASON": [1.0], "is_weekend": [1], "is_monday": [0], "velocity_TYPE_7d": [6.0], "velocity_TYPE_30d": [5.0],
                              "open_cases_in_district": [9.0], "open_cases_in_dept": [2.0]})
        out = recompute_derived(frame)
        assert out["type_dept_interaction"][0] == 6.0 and out["hist_mean_x_weekend"][0] == 4.0
        assert out["backlog_ratio"][0] == 3.0 and out["velocity_deviation"][0] == 2.0
        assert out["velocity_x_backlog"][0] == pytest.approx(6.0 * np.log1p(9.0))


def random_cases(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    opened = pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 700 * 86400, n), unit="s")
    days = rng.exponential(6.0, n)
    frame = cases([(i, o, o + pd.Timedelta(days=float(d)), t, float(d)) for i, (o, d, t) in enumerate(zip(opened, days, rng.choice(list("abcdefg"), n)))])
    for column in ("REASON", "Department", "neighborhood", "Source"):
        frame[column] = rng.choice(["p", "q", "r"], n)
    return frame.sort_values("OPEN_DT").reset_index(drop=True)


class TestOutOfFold:
    def test_without_folds_it_is_the_study_formula(self):
        frame = random_cases()
        is_train = np.arange(len(frame)) < 3000
        mine_te = oof_columns(frame, is_train, is_train, "target_enc", n_folds=1)
        mine_hist = oof_columns(frame, is_train, is_train, "history", n_folds=1)
        train, rest = frame[is_train].copy(), frame[~is_train].copy()
        columns = ["REASON", "TYPE", "SUBJECT", "Department", "Source", "QUEUE", "neighborhood", "fire_district", "pwd_district",
                   "city_council_district", "police_district", "ward", "LOCATION_ZIPCODE"]
        encoder = TargetEncoder(smoothing=10.0)
        train = encoder.fit_transform(train, columns, "resolution_days_log"); rest = encoder.transform(rest, columns)
        empty = rest.iloc[:0].copy()
        train, rest, _ = add_rolling_features_simple(train, rest, empty)
        train, rest, _ = add_sla_baseline_features(train, rest, empty)
        theirs = pd.concat([train, rest])
        for name in list(mine_te.columns) + list(mine_hist.columns):
            mine = (mine_te if name in mine_te else mine_hist)[name].to_numpy()
            np.testing.assert_allclose(mine, theirs[name].to_numpy(dtype="float64"), rtol=0, atol=1e-12, err_msg=name)

    def test_a_training_row_never_sees_its_own_outcome(self):
        frame = random_cases()
        is_train = np.arange(len(frame)) < 3000
        before = oof_columns(frame, is_train, is_train, "target_enc", seed=3)
        fold = np.full(len(frame), -1); fold[is_train] = np.random.default_rng(3).integers(0, 5, 3000)
        changed = frame.copy()
        target = fold == 2                                           # rewrite every outcome in one fold
        changed.loc[target, "resolution_days"] = changed.loc[target, "resolution_days"] * 40 + 9
        changed["resolution_days_log"] = np.log1p(changed["resolution_days"])
        after = oof_columns(changed, is_train, is_train, "target_enc", seed=3)
        pd.testing.assert_frame_equal(before[target], after[target])          # the rows whose outcomes changed: features unchanged
        assert not before[is_train & ~target].equals(after[is_train & ~target])   # other training rows do learn from them
        in_sample = oof_columns(changed, is_train, is_train, "target_enc", n_folds=1)
        assert not in_sample[target].equals(oof_columns(frame, is_train, is_train, "target_enc", n_folds=1)[target]), "the study's version does leak"

    def test_rows_outside_training_get_the_training_statistic(self):
        frame = random_cases()
        is_train = np.arange(len(frame)) < 3000
        out = oof_columns(frame, is_train, is_train, "history")
        expected = study_statistics(frame[is_train], "history")["hist_median_TYPE"][0]
        assert (out.loc[~is_train, "hist_median_TYPE"].to_numpy() == frame.loc[~is_train, "TYPE"].map(expected).to_numpy()).all()

    def test_labels_after_the_cutoff_are_not_used(self):
        frame = random_cases()
        is_train = np.arange(len(frame)) < 3000
        known = is_train & (frame["CLOSED_DT"] < frame.loc[2999, "OPEN_DT"]).to_numpy()
        assert 0 < (is_train & ~known).sum() < 3000
        before = oof_columns(frame, is_train, known, "target_enc")
        changed = frame.copy()
        late = is_train & ~known
        changed.loc[late, "resolution_days_log"] = 9.0
        pd.testing.assert_frame_equal(before, oof_columns(changed, is_train, known, "target_enc"))

    def test_statistics_do_not_reveal_which_training_rows_had_a_usable_label(self):
        # In the all-case table some training rows have no usable label (never closed, closed late). If they got the
        # plain training-set value while the others got out-of-fold values, a model could tell the two groups apart,
        # and the group is the outcome. Rows of the same category and fold must share one value.
        frame = random_cases()
        is_train = np.arange(len(frame)) < 3000
        rng = np.random.default_rng(5)
        known = is_train & (rng.random(len(frame)) < 0.7)
        out = oof_columns(frame, is_train, known, "target_enc", seed=3)
        fold = np.full(len(frame), -1); fold[is_train] = np.random.default_rng(3).integers(0, 5, 3000)
        check = pd.DataFrame({"TYPE": frame["TYPE"], "fold": fold, "value": out["TYPE_target_enc"], "known": known})[is_train]
        assert (check.groupby(["TYPE", "fold"])["value"].nunique() == 1).all()
        assert check.groupby("TYPE")["value"].nunique().min() == 5, "five folds, five slightly different values per category"
        with_label = set(check.loc[check["known"], "value"].round(12)); without = set(check.loc[~check["known"], "value"].round(12))
        assert without <= with_label, "a row without a label never carries a value that rows with a label do not also carry"

    def test_missing_category_falls_back_like_the_study(self):
        frame = random_cases(500)
        missing = np.zeros(len(frame), dtype=bool); missing[::12] = True
        frame.loc[missing, "TYPE"] = np.nan
        is_train = np.arange(len(frame)) < 400
        out = oof_columns(frame, is_train, is_train, "target_enc", n_folds=1)
        assert out.loc[missing, "TYPE_target_enc"].to_numpy() == pytest.approx(frame.loc[is_train, "resolution_days_log"].mean())
        grid = month_grid(frame["OPEN_DT"].min(), frame["OPEN_DT"].max())
        asof = corrected_columns(frame, frame, frame, ["target_enc", "history", "velocity"], grid)
        # In the very first month nothing has closed yet, so there is no history of any kind and the value is missing.
        later = (frame["OPEN_DT"] >= pd.Timestamp(grid[1])).to_numpy()
        monthly = [c for c in asof.columns if not c.startswith("velocity_")]
        assert asof.loc[~later, monthly].isna().all().all() and not asof[later].isna().any().any()
        reference = asof_category_stats(frame, frame, "TYPE", "resolution_days_log", grid)
        np.testing.assert_allclose(asof.loc[missing & later, "TYPE_target_enc"], reference["overall_mean"][missing & later])


class TestWindowedBacklog:
    def test_matches_a_direct_count(self):
        rng = np.random.default_rng(1)
        n = 3000
        opened = pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 500 * 86400, n), unit="s")
        days = rng.exponential(40.0, n)
        closed = pd.Series(opened + pd.to_timedelta(days, unit="D"))
        closed[rng.random(n) < 0.15] = pd.NaT                         # some never close
        everything = cases([(i, o, c, "a", 1.0) for i, (o, c) in enumerate(zip(opened, closed))])
        everything["neighborhood"] = rng.choice(["n1", "n2"], n)
        rows = everything.sample(400, random_state=0)
        for window in (None, 30, 90):
            fast = open_cases_before(everything, rows, "neighborhood", window)
            slow = []
            for _, row in rows.iterrows():
                same = everything[everything["neighborhood"] == row["neighborhood"]]
                is_open = (same["OPEN_DT"] < row["OPEN_DT"]) & ~(same["CLOSED_DT"] < row["OPEN_DT"])
                if window is not None:
                    is_open &= same["OPEN_DT"] >= row["OPEN_DT"] - pd.Timedelta(days=window)
                slow.append(int(is_open.sum()))
            assert fast.tolist() == slow, f"window {window}"

    def test_stale_cases_leave_the_windowed_count(self):
        everything = cases([
            (1, "2020-01-01 08:00", None, "a", np.nan),                  # never closes
            (2, "2020-05-01 08:00", "2020-05-20 08:00", "a", 19.0),
            (3, "2020-05-10 08:00", None, "a", np.nan),
            (4, "2020-05-15 12:00", "2020-05-15 13:00", "a", 0.04),
        ])
        everything["neighborhood"] = "n1"
        row = everything[everything["CASE_ENQUIRY_ID"] == 4]
        assert open_cases_before(everything, row, "neighborhood").tolist() == [3.0]
        assert open_cases_before(everything, row, "neighborhood", 90).tolist() == [2.0], "the January case is older than 90 days"
