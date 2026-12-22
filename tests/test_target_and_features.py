"""Tests for the target definition and for features that exist at prediction time.

The feature tests are the regression tests for leakage: whatever happens
after a request's information cutoff must not be able to change its features.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from b311.adapters import adapt_new_system
from b311.asof import as_of
from b311.features import (
    SHRINKAGE_CASES, build_features, build_state, daily_cutoffs, effective_cutoff, feature_names, information_cutoff,
)
from b311.raw_schema import NEW_SYSTEM_COLUMNS
from b311.target import (
    BIN_EDGES_DAYS, CLOSED, COMPETING, STILL_OPEN, cumulative_incidence, horizon_columns, horizon_labels,
    median_days, outcome_frame, person_periods,
)
from tests.test_adapters import new_row, write_csv

T = pd.Timestamp


def cases_from(tmp_path, rows, name="n.csv"):
    cases, _ = adapt_new_system(write_csv(tmp_path / name, NEW_SYSTEM_COLUMNS, rows))
    return cases


def stamp(moment) -> str:
    return f"{pd.Timestamp(moment)}+00"


def history_rows(start="2026-08-01 10:00:00", days=80, per_day=6, service="Pothole", neighborhood="Dorchester", id_base=0):
    """A steady stream of cases: most close after 2 days, some after 10, some never, some are transferred."""
    rows = []
    start = pd.Timestamp(start)
    k = 0
    for d in range(days):
        for i in range(per_day):
            opened = start + pd.Timedelta(days=d, hours=i)
            kind = k % 6
            if kind in (0, 1, 2):
                closed, reason = opened + pd.Timedelta(days=2), "Resolved"
            elif kind == 3:
                closed, reason = opened + pd.Timedelta(days=10), "Noted"
            elif kind == 4:
                closed, reason = opened + pd.Timedelta(hours=5), "Transitioned"
            else:
                closed, reason = None, ""
            rows.append(new_row(f"BCS-{id_base + k:08d}", stamp(opened), stamp(closed) if closed is not None else "",
                                closure_reason=reason, service_name=service, case_topic=service, neighborhood=neighborhood))
            k += 1
    return rows


# ---------------------------------------------------------------------------
# Target
# ---------------------------------------------------------------------------

class TestTarget:
    @pytest.fixture
    def outcomes(self, tmp_path):
        cases = cases_from(tmp_path, [
            new_row("BCS-00000001", "2026-10-01 09:00:00+00", "2026-10-03 09:00:00+00"),                                # closed after 2 days
            new_row("BCS-00000002", "2026-10-01 09:00:00+00", "2026-10-11 09:00:00+00", closure_reason="Noted"),        # closed after 10 days
            new_row("BCS-00000003", "2026-10-01 09:00:00+00", "2026-10-01 14:00:00+00", closure_reason="Transitioned"), # transferred after 5 h
            new_row("BCS-00000004", "2026-10-01 09:00:00+00"),                                                           # open, watched 20 days
            new_row("BCS-00000005", "2026-10-18 09:00:00+00"),                                                           # open, watched 3 days
            new_row("BCS-00000006", "2026-10-01 09:00:00+00", "2026-10-02 09:00:00+00", closure_reason=""),             # closed, kind not stated
        ])
        return cases, outcome_frame(cases, T("2026-10-21 09:00:00"))

    def test_states(self, outcomes):
        _, out = outcomes
        assert out["state"].tolist() == [CLOSED, CLOSED, COMPETING, STILL_OPEN, STILL_OPEN, CLOSED]
        assert out["time_days"].tolist() == pytest.approx([2.0, 10.0, 5 / 24, 20.0, 3.0, 1.0])

    def test_horizon_labels(self, outcomes):
        _, out = outcomes
        assert out["follow_up_days"].tolist() == pytest.approx([20.0, 20.0, 20.0, 20.0, 3.0, 20.0])
        labels = horizon_labels(out, horizons=(1, 3, 7, 14, 30))
        assert labels["closed_within_1d"].tolist() == [0, 0, 0, 0, 0, 1]
        assert labels["closed_within_3d"].tolist() == [1, 0, 0, 0, 0, 1]
        assert labels["closed_within_14d"].tolist()[:4] == [1, 1, 0, 0]
        # Opened 3 days before observation ended: the 7-day answer is not knowable yet. Missing, never 0.
        assert np.isnan(labels.loc[4, "closed_within_7d"]) and np.isnan(labels.loc[4, "closed_within_14d"])
        # Opened 20 days before the end: "no" up to 14 days, not yet knowable for 30.
        assert labels.loc[3, "closed_within_14d"] == 0 and np.isnan(labels.loc[3, "closed_within_30d"])

    def test_whether_a_case_counts_depends_on_the_calendar_not_the_outcome(self, outcomes):
        """Cases opened the same day are kept or left out together, whatever happened to them."""
        _, out = outcomes
        labels = horizon_labels(out, horizons=(1, 3, 7, 14, 30))
        same_day = [0, 1, 2, 3, 5]          # all opened 1 October, 20 days before observation ended
        assert labels.loc[same_day, "closed_within_14d"].notna().all()
        # None of them counts for the 30-day question yet, including the one that closed after
        # 2 days. Counting only the cases whose answer is already "yes" would flatter the City.
        assert labels.loc[same_day, "closed_within_30d"].isna().all()

    def test_a_transfer_is_never_a_closure(self, outcomes):
        _, out = outcomes
        labels = horizon_labels(out, horizons=(1, 3, 7, 14))
        assert labels.loc[2].tolist() == [0, 0, 0, 0]

    def test_person_periods(self, outcomes):
        _, out = outcomes
        pp = person_periods(out)
        edges = list(BIN_EDGES_DAYS)
        by_case = {row: g.set_index("bin")["outcome"] for row, g in pp.groupby("row")}
        # Closed after exactly 2 days: open through every interval up to 1.5 d, closes in the (1.5, 2] interval.
        j = edges.index(2.0)
        assert by_case[0].index.max() == j and by_case[0].loc[j] == CLOSED and (by_case[0].iloc[:-1] == STILL_OPEN).all()
        # Transferred after 5 hours: leaves in the (4h, 8h] interval.
        assert by_case[2].iloc[-1] == COMPETING and by_case[2].index.max() == edges.index(8 / 24)
        # Open, watched 3 days: contributes every interval that ends by day 3, and nothing after.
        assert by_case[4].index.max() == edges.index(3.0) and (by_case[4] == STILL_OPEN).all()
        # Open, watched 20 days: the (14, 21] interval is not fully watched, so it is left out.
        assert by_case[3].index.max() == edges.index(14.0)

    def test_cumulative_incidence(self):
        closed = np.array([[0.5, 0.5, 0.0], [0.2, 0.0, 0.0]])
        competing = np.array([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0]])
        cif = cumulative_incidence(closed, competing)
        assert cif[0].tolist() == pytest.approx([0.5, 0.75, 0.75])
        assert cif[1].tolist() == pytest.approx([0.2, 0.2, 0.2]), "cases that left by a competing event never count as closed"
        assert (np.diff(cif, axis=1) >= -1e-12).all() and cif.max() <= 1.0

    def test_estimator_recovers_a_known_curve(self):
        """With censoring, the interval estimator still recovers the true closing curve."""
        rng = np.random.default_rng(0)
        n = 60000
        true_time = rng.exponential(5.0, n)             # true days to closure
        watched = rng.uniform(0.5, 40.0, n)              # how long each case was watched
        out = pd.DataFrame({"time_days": np.minimum(true_time, watched),
                            "state": np.where(true_time <= watched, CLOSED, STILL_OPEN),
                            "follow_up_days": watched})
        pp = person_periods(out)
        hazard = pp.groupby("bin")["outcome"].apply(lambda s: (s == CLOSED).mean()).reindex(range(len(BIN_EDGES_DAYS))).fillna(0).to_numpy()
        cif = cumulative_incidence(hazard[None, :], np.zeros((1, len(hazard))))[0]
        for h in (1.0, 7.0, 14.0, 30.0):
            assert cif[list(BIN_EDGES_DAYS).index(h)] == pytest.approx(1 - np.exp(-h / 5.0), abs=0.012)
        # Throwing the censored cases away instead would overstate how fast cases close.
        closed_only_share_within_7 = (true_time[true_time <= watched] <= 7).mean()
        assert closed_only_share_within_7 > 1 - np.exp(-7 / 5.0) + 0.03

    def test_median(self):
        edges = (1.0, 2.0, 4.0)
        cif = np.array([[0.2, 0.6, 0.9], [0.1, 0.2, 0.3], [0.5, 0.7, 0.9]])
        m = median_days(cif, edges)
        assert m[0] == pytest.approx(1.75)      # crosses one half three quarters of the way through (1, 2]
        assert np.isnan(m[1]), "if fewer than half ever close, there is no typical duration to report"
        assert m[2] == pytest.approx(1.0)

    def test_horizon_columns(self):
        cif = np.tile(np.linspace(0.01, 0.9, len(BIN_EDGES_DAYS)), (2, 1))
        cols = horizon_columns(cif)
        assert list(cols.columns) == ["closed_within_1d", "closed_within_3d", "closed_within_7d", "closed_within_14d", "closed_within_30d"]
        assert cols["closed_within_7d"].iloc[0] == pytest.approx(cif[0, list(BIN_EDGES_DAYS).index(7.0)])


# ---------------------------------------------------------------------------
# Information cutoff
# ---------------------------------------------------------------------------

class TestInformationCutoff:
    def test_morning_uses_yesterday_afternoon_uses_today(self):
        moments = pd.Series(pd.to_datetime([
            "2026-11-10 09:00:00", "2026-11-10 11:59:59", "2026-11-10 12:00:00", "2026-11-10 16:00:00",
            "2026-11-10 00:00:00", "2026-11-10 23:59:59"]))
        cut = information_cutoff(moments)
        assert cut.tolist() == [T("2026-11-09 08:30"), T("2026-11-09 08:30"), T("2026-11-10 08:30"),
                                T("2026-11-10 08:30"), T("2026-11-09 08:30"), T("2026-11-10 08:30")]

    def test_cutoff_is_always_in_the_past(self):
        moments = pd.Series(pd.date_range("2026-03-01", "2026-11-15", freq="37min"))
        cut = information_cutoff(moments)
        lag = (moments - cut).dt.total_seconds() / 3600
        assert lag.min() >= 3.5 and lag.max() < 27.5

    def test_daily_cutoffs_cover_every_request(self):
        moments = pd.Series(pd.date_range("2026-10-01 00:00", "2026-10-20 23:59", freq="3h"))
        grid = daily_cutoffs(moments.min(), moments.max())
        assert set(information_cutoff(moments)) <= set(grid)


# ---------------------------------------------------------------------------
# State numbers, checked by hand
# ---------------------------------------------------------------------------

class TestStateByHand:
    @pytest.fixture
    def small(self, tmp_path):
        return cases_from(tmp_path, [
            new_row("BCS-00000001", "2026-10-01 10:00:00+00", "2026-10-01 20:00:00+00"),                                 # closes in 10 h
            new_row("BCS-00000002", "2026-10-05 10:00:00+00", "2026-10-09 10:00:00+00"),                                 # closes in 4 d
            new_row("BCS-00000003", "2026-10-06 10:00:00+00"),                                                           # stays open
            new_row("BCS-00000004", "2026-10-07 10:00:00+00", "2026-10-07 12:00:00+00", closure_reason="Transitioned"),  # transferred
            new_row("BCS-00000005", "2026-10-08 08:30:00+00", "2026-10-08 09:00:00+00"),                                 # opened exactly at a cutoff
            new_row("BCS-00000006", "2026-10-02 10:00:00+00", "2026-10-08 08:30:00+00"),                                 # closes exactly at a cutoff
        ])

    def test_counts_at_one_cutoff(self, small):
        c = T("2026-10-08 08:30:00")
        row = build_state(small, [c], valid_until=T("2026-10-20")).service.loc[(c, "Pothole")]
        # Opened before the cutoff: cases 1, 2, 3, 4, 6. Case 5 opened exactly at the cutoff is not yet known.
        # Closed before the cutoff: 1 and 4 (a transfer still empties the queue). Case 6 closes exactly at it.
        assert row["open_now"] == 3
        assert row["opened_7d"] == 5 and row["opened_28d"] == 5
        assert row["closed_7d"] == 1, "only a real closure counts as a closure; the transfer does not"
        assert row["mean_log_days_28d"] == pytest.approx(np.log1p(10 / 24))

    def test_share_uses_only_outcomes_already_known(self, small):
        c = T("2026-10-08 08:30:00")
        row = build_state(small, [c], valid_until=T("2026-10-20")).service.loc[(c, "Pothole")]
        # 1-day share: cases opened before Oct 7 08:30 are 1, 2, 3, 6. Only case 1 closed within a day.
        assert row["n_1d"] == 4 and row["k_1d"] == 1
        # 3-day share: opened before Oct 5 08:30: cases 1 and 6. Case 6 took almost 6 days.
        assert row["n_3d"] == 2 and row["k_3d"] == 1
        # 7-day share: opened before Oct 1 08:30: none.
        assert row["n_7d"] == 0 and row["k_7d"] == 0

    def test_shrinkage_toward_overall_share(self, small):
        c = T("2026-10-08 08:30:00")
        state = build_state(small, [c], valid_until=T("2026-10-20"))
        overall = state.overall.loc[c, "rate_1d"]
        assert overall == pytest.approx(1 / 4)
        row = state.service.loc[(c, "Pothole")]
        assert row["rate_1d"] == pytest.approx((1 + SHRINKAGE_CASES * overall) / (4 + SHRINKAGE_CASES))

    def test_later_cutoff_sees_the_boundary_events(self, small):
        c = T("2026-10-09 08:30:00")
        row = build_state(small, [c], valid_until=T("2026-10-20")).service.loc[(c, "Pothole")]
        assert row["opened_7d"] == 5, "case 5 has arrived; case 1 has left the 7-day window"
        assert row["open_now"] == 2, "cases 2 and 3; case 6 closed at the earlier cutoff"

    def test_arrivals_count_whatever_happens_to_them_later(self, small):
        c = T("2026-10-09 08:30:00")
        row = build_state(small, [c], valid_until=T("2026-10-20")).service.loc[(c, "Pothole")]
        assert row["opened_28d"] == 6, "the never-closed case and the transferred case are arrivals like any other"


# ---------------------------------------------------------------------------
# Leakage regression tests
# ---------------------------------------------------------------------------

DAY_D = "2026-10-20"


def scenario(tmp_path, name, later=None, outcome_of_a=("2026-10-22 15:00:00", "Resolved"), order=None):
    """History, then a 9 am request (A) and a 4 pm request (B) on the same day."""
    rows = history_rows() + history_rows(service="Street Light Outage", neighborhood="Roxbury", id_base=50000)
    a_closed, a_reason = outcome_of_a
    rows.append(new_row("BCS-00900001", stamp(f"{DAY_D} 09:00:00"), stamp(a_closed) if a_closed else "", closure_reason=a_reason))
    rows.extend(later if later is not None else [
        new_row("BCS-00900002", stamp(f"{DAY_D} 16:00:00"), stamp("2026-10-21 10:00:00")),
    ])
    if order is not None:
        rows = [rows[i] for i in np.random.default_rng(order).permutation(len(rows))]
    return cases_from(tmp_path, rows, name=f"{name}.csv")


def state_of(cases):
    return build_state(cases, daily_cutoffs(cases["opened_at"].min(), cases["opened_at"].max()), valid_until=T("2026-11-22"))


def request_of(cases, case_id):
    return cases.loc[cases["case_id"] == case_id, ["service_raw", "neighborhood", "opened_at"]].rename(columns={"service_raw": "service"})


def features_of(cases, case_id, state=None):
    return build_features(request_of(cases, case_id), state if state is not None else state_of(cases))


def cutoff_of(cases, case_id):
    return effective_cutoff(request_of(cases, case_id)["opened_at"], state_of(cases)).iloc[0]


class TestNoLookAhead:
    def test_nine_am_request_ignores_everything_that_comes_later(self, tmp_path):
        base = features_of(scenario(tmp_path, "base"), "BCS-00900001")
        changed = scenario(
            tmp_path, "changed",
            later=[
                new_row("BCS-00900002", stamp(f"{DAY_D} 16:30:00")),                                       # the 4 pm request moved and never closes
                *[new_row(f"BCS-0091{i:04d}", stamp(f"{DAY_D} 13:00:00"), stamp(f"{DAY_D} 13:30:00")) for i in range(300)],  # a burst that afternoon
                new_row("BCS-00920000", stamp("2026-10-25 09:00:00"), stamp("2026-10-25 10:00:00")),
            ],
            outcome_of_a=(None, ""),                                                                       # A itself now never closes
        )
        after = features_of(changed, "BCS-00900001")
        pd.testing.assert_frame_equal(base, after)

    def test_own_outcome_never_reaches_own_features(self, tmp_path):
        quick = features_of(scenario(tmp_path, "quick", outcome_of_a=(f"{DAY_D} 09:05:00", "Resolved")), "BCS-00900001")
        slow = features_of(scenario(tmp_path, "slow", outcome_of_a=("2026-11-20 09:00:00", "Noted")), "BCS-00900001")
        moved = features_of(scenario(tmp_path, "moved", outcome_of_a=(f"{DAY_D} 09:30:00", "Transitioned")), "BCS-00900001")
        pd.testing.assert_frame_equal(quick, slow)
        pd.testing.assert_frame_equal(quick, moved)

    def test_changing_closures_after_the_cutoff_changes_nothing(self, tmp_path):
        cases = scenario(tmp_path, "base")
        base = features_of(cases, "BCS-00900001")
        cutoff = cutoff_of(cases, "BCS-00900001")
        assert cutoff == T("2026-10-19 08:30:00")
        # Rewrite history after the cutoff: every case still open at the cutoff now closes right after it.
        altered = cases.copy()
        late = altered["closed_at"].isna() | (altered["closed_at"] >= cutoff)
        altered.loc[late, "is_closed"] = True
        altered.loc[late, "closed_at"] = cutoff + pd.Timedelta(minutes=1)
        altered.loc[late, "closed_at_utc"] = altered.loc[late, "closed_at"].dt.tz_localize("America/New_York").dt.tz_convert("UTC")
        altered.loc[late, "closure_class"] = "resolved"
        pd.testing.assert_frame_equal(base, features_of(altered, "BCS-00900001"))

    def test_four_pm_request_sees_the_morning_but_not_itself(self, tmp_path):
        cases = scenario(tmp_path, "base")
        a = features_of(cases, "BCS-00900001")
        b = features_of(cases, "BCS-00900002")
        assert cutoff_of(cases, "BCS-00900002") == T(f"{DAY_D} 08:30:00")
        assert b["state_age_hours"].iloc[0] == pytest.approx(7.5) and a["state_age_hours"].iloc[0] == pytest.approx(24.5)
        # Neither A (9 am) nor B (4 pm) is in the state B sees: both opened after 08:30.
        without_them = cases[~cases["case_id"].isin(["BCS-00900001", "BCS-00900002"])]
        pd.testing.assert_frame_equal(b, features_of(without_them.pipe(lambda d: pd.concat([d, cases[cases["case_id"] == "BCS-00900002"]])), "BCS-00900002"))

    def test_row_order_does_not_matter(self, tmp_path):
        base = features_of(scenario(tmp_path, "base"), "BCS-00900001")
        shuffled = features_of(scenario(tmp_path, "shuffled", order=7), "BCS-00900001")
        pd.testing.assert_frame_equal(base, shuffled)

    def test_replay_matches_live(self, tmp_path):
        """History replayed from a later snapshot gives the features the live service would have computed."""
        cases = scenario(tmp_path, "base")
        replay = features_of(cases, "BCS-00900001")
        cutoff = cutoff_of(cases, "BCS-00900001")
        # Live: the service only ever holds the snapshot as it stood at the cutoff, and one cutoff.
        snapshot_then = as_of(cases, cutoff)
        live_state = build_state(snapshot_then, [cutoff], valid_until=cutoff)
        request = pd.DataFrame({"service": ["Pothole"], "neighborhood": ["Dorchester"], "opened_at": [T(f"{DAY_D} 09:00:00")]})
        live = build_features(request, live_state)
        pd.testing.assert_frame_equal(replay.reset_index(drop=True), live.reset_index(drop=True))


class TestEdgeCases:
    def test_unseen_service(self, tmp_path):
        cases = scenario(tmp_path, "base")
        state = build_state(cases, daily_cutoffs(cases["opened_at"].min(), cases["opened_at"].max()), valid_until=T("2026-11-22"))
        request = pd.DataFrame({"service": ["Meteor Strike"], "neighborhood": ["Dorchester"], "opened_at": [T(f"{DAY_D} 14:00:00")]})
        f = build_features(request, state)
        assert f["svc_open_now"].iloc[0] == 0 and f["svc_n_7d"].iloc[0] == 0
        assert f["svc_rate_7d"].iloc[0] == pytest.approx(f["all_rate_7d"].iloc[0]), "falls back to the overall share"
        assert np.isnan(f["svc_history_days"].iloc[0]), "no history is reported as unknown, which is what triggers a declined answer"

    def test_missing_neighborhood(self, tmp_path):
        cases = scenario(tmp_path, "base")
        state = build_state(cases, daily_cutoffs(cases["opened_at"].min(), cases["opened_at"].max()), valid_until=T("2026-11-22"))
        request = pd.DataFrame({"service": ["Pothole"], "neighborhood": [None], "opened_at": [T(f"{DAY_D} 14:00:00")]})
        f = build_features(request, state)
        assert f["neighborhood"].iloc[0] == "unknown"
        assert np.isnan(f["nbhd_open_now"].iloc[0]) and f["svc_open_now"].iloc[0] > 0

    def test_zero_events_is_zero_but_missing_data_is_not(self, tmp_path):
        rows = history_rows(days=20) + [new_row("BCS-00800000", stamp("2026-09-20 10:00:00"), service_name="Pruning Request", case_topic="Pruning Request")]
        cases = cases_from(tmp_path, rows)
        data_end = T("2026-09-21 08:30:00")
        cutoffs = daily_cutoffs(T("2026-08-01"), T("2026-09-25"))
        state = build_state(cases, cutoffs, valid_until=data_end)
        # A service with one case, weeks after a quiet spell: true zeros.
        quiet = state.service.loc[(T("2026-09-20 08:30:00"), "Pothole")]
        assert quiet["opened_7d"] == 0 and quiet["closed_7d"] == 0, "no pothole was opened in those 7 days: a real zero"
        # Cutoffs after the data end are unknown, not zero.
        beyond = state.service.loc[(T("2026-09-24 08:30:00"), "Pothole")]
        assert beyond.isna().all()
        assert state.latest_valid_cutoff() == data_end
        # A request made days after the data stopped uses the last valid state and shows its age.
        request = pd.DataFrame({"service": ["Pothole"], "neighborhood": ["Dorchester"], "opened_at": [T("2026-09-25 15:00:00")]})
        f = build_features(request, state)
        assert f["state_age_hours"].iloc[0] == pytest.approx(4 * 24 + 6.5)
        assert f["svc_opened_7d"].iloc[0] == state.service.loc[(data_end, "Pothole"), "opened_7d"]

    def test_feature_list_is_stable(self, tmp_path):
        cases = scenario(tmp_path, "base")
        f = features_of(cases, "BCS-00900001")
        assert list(f.columns) == feature_names()
        banned = {"closed_at", "is_closed", "closure_class", "department_raw", "team_raw", "status_raw", "target_at", "channel"}
        assert not banned & set(f.columns)
