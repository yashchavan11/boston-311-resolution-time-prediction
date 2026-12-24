"""A check of the stored forecasts that the daily feed's selection cannot distort.

The City publishes once a day. A case is first seen about twenty hours
after it was opened, and more than half are already closed by then. Split
the forecasts by whether the case was still open at first sight, and both
halves look wrong: the open ones were the slow ones, the closed ones the
quick ones. Neither half's score is the model's accuracy.

There is a fair question to ask about the first half all the same. For a
request whose closing had not been recorded when it was first seen: given
that, what is the chance it is closed by each horizon? The stored curve
answers it, as (chance by the horizon minus chance by the age at first
sight) divided by (one minus chance by that age). This needs the whole
curve and the time of what was known, so both are stored with every
forecast from the first real run on: the log is never rewritten.
"""

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b311.ops import predictions as prediction_log, scoring
from b311.ops.pipeline import daily
from b311.target import BIN_EDGES_DAYS
from tests.test_ops_pipeline import SALT, noon_utc, snapshot_on, started, world  # noqa: F401 - fixtures

T = pd.Timestamp
EDGES = np.array([float(e) for e in BIN_EDGES_DAYS])
HORIZONS = (1, 3, 7, 14, 30)


class TestWhatIsStoredWithEveryForecast:
    def test_the_whole_curve_and_the_time_of_what_was_known(self, world, started):
        snapshot = snapshot_on(world, 1)
        daily(started, snapshot, salt=SALT, now_utc=noon_utc(1), trigger="simulation")
        forecasts = prediction_log.read_all(started, verify=True)
        assert len(forecasts) > 0 and "closing_curve" in forecasts and "first_seen_data_end" in forecasts
        assert (pd.to_datetime(forecasts["first_seen_data_end"]) == snapshot.data_end).all()
        for _, row in forecasts.iterrows():
            curve = np.asarray(row["closing_curve"], dtype="float64")
            assert curve.shape == (len(EDGES),) and (np.diff(curve) >= -1e-6).all() and 0 <= curve[0] and curve[-1] <= 1 + 1e-6
            for days in HORIZONS:
                assert curve[list(EDGES).index(float(days))] == pytest.approx(row[f"closed_within_{days}d"], abs=1e-6), "the curve and the stored chances are the same numbers"

    def test_a_request_without_a_forecast_keeps_no_curve(self, world, started):
        from b311.bundle import load_bundle
        from b311.ops.pipeline import active_pointer
        bundle = load_bundle(started.path("bundles", active_pointer(started)["current"]["folder"]))
        rows = pd.DataFrame({"match_key": ["k1"], "service_raw": ["A Service Nobody Has Seen"], "neighborhood": ["Roxbury"], "opened_at": [T("2026-10-10 13:00")], "is_closed": [False]})
        stored = prediction_log.forecast_cases(rows, bundle, kind_if_open=prediction_log.BEFORE_OUTCOME, snapshot_id="s", seen_at_utc=T("2026-10-11 16:00"),
                                               predicted_at_utc=T("2026-10-11 16:00"), data_end=T("2026-10-11 08:30"))
        assert stored["status"].iloc[0] != "supported" and stored["closing_curve"].iloc[0] is None

    def test_forecasts_stored_before_this_was_added_still_read_and_are_left_out_of_the_check(self, world, started):
        daily(started, snapshot_on(world, 1), salt=SALT, now_utc=noon_utc(1), trigger="simulation")
        new = prediction_log.read_all(started)
        old = new.drop(columns=["closing_curve", "first_seen_data_end"]).assign(match_key=lambda f: f["match_key"] + "-old")
        buffer = io.BytesIO(); old.to_parquet(buffer, index=False)
        started.write_once("predictions/an-older-run.parquet", buffer.getvalue())
        started.append_line(prediction_log.INDEX, {"file": "predictions/an-older-run.parquet", "sha256": prediction_log.sha256_bytes(buffer.getvalue()), "rows": len(old), "run_id": "older"})
        both = prediction_log.read_all(started, verify=True)
        assert len(both) == 2 * len(new) and both["closing_curve"].isna().sum() + sum(c is None for c in both["closing_curve"]) >= len(old)


def simulated(n=200_000, seed=11, done_rate=0.9, otherwise_rate=0.05):
    """Requests whose true closing curve the "model" knows exactly, seen for the first time 15 to 29 hours after they were opened.

    Two things can end a request: it is done, or it is closed otherwise
    (transferred). Whichever comes first is its first closure.
    """
    rng = np.random.default_rng(seed)
    done_at, otherwise_at = rng.exponential(1 / done_rate, n), rng.exponential(1 / otherwise_rate, n)
    is_done = done_at < otherwise_at
    event_days = np.where(is_done, done_at, np.inf)
    first_closure_days = np.minimum(done_at, otherwise_at)
    total = done_rate + otherwise_rate
    true_curve = done_rate / total * (1 - np.exp(-total * EDGES))               # chance of being done by each edge
    age = rng.uniform(15 / 24, 29 / 24, n)                                        # age at the data end of the snapshot that first showed it
    opened = T("2026-06-01 09:00") + pd.to_timedelta(rng.integers(0, 60 * 24 * 60, n), unit="min")
    frame = pd.DataFrame({
        "status": "supported", "opened_at": opened, "first_seen_data_end": opened + pd.to_timedelta(age, unit="D"),
        "open_at_first_seen": first_closure_days > age,
        "first_closure_class": np.where(is_done, "resolved", "transferred"),
        "kind": np.where(first_closure_days > age, prediction_log.BEFORE_OUTCOME, prediction_log.AFTER_OUTCOME),
        "closing_curve": [true_curve.astype("float32")] * n,
    })
    for days in HORIZONS:
        frame[f"closed_within_{days}d"] = float(true_curve[list(EDGES).index(float(days))])
        frame[f"label_{days}d"] = (event_days <= days).astype("float64")
    frame.attrs["done_by_first_sight"] = is_done & (done_at <= age)
    return frame


def row(check, days):
    return next(r for r in check["by_horizon"] if r["horizon_days"] == days)


class TestTheConditionalCheck:
    def test_it_is_fair_where_the_plain_split_is_not(self):
        frame = simulated()
        check = scoring.conditional_check(frame)
        not_done_yet = frame[~frame.attrs["done_by_first_sight"]]
        assert check["cases"] == len(not_done_yet)
        for days, selection_at_least in ((3, 0.10), (7, 0.05), (14, 0.05)):
            fair = row(check, days)
            assert abs(fair["gap"]) < 0.004, f"at {days} days the conditional forecast matches what happened"
            plain_gap = float(not_done_yet[f"closed_within_{days}d"].mean() - not_done_yet[f"label_{days}d"].mean())
            assert plain_gap > selection_at_least, "the plain forecast for the same requests looks far too hopeful: that is the selection, not the model"

    def test_requests_closed_otherwise_belong_in_it(self):
        """About one request in fifty is transferred before it is first seen. Leave those out and the check reads as too cautious."""
        frame = simulated(otherwise_rate=0.25)
        fair = row(scoring.conditional_check(frame), 7)
        assert abs(fair["gap"]) < 0.004
        only_open = row(scoring.conditional_check(frame[frame["open_at_first_seen"]]), 7)
        assert only_open["gap"] < -0.03, "among requests still open, more get done than the formula says: the transferred ones were holding the average down"
        check = scoring.conditional_check(frame)
        assert 0.5 < check["share_still_open_when_first_seen"] < 0.95

    def test_a_horizon_already_passed_at_first_sight_is_not_asked(self):
        frame = simulated(n=50_000)
        age = (frame["first_seen_data_end"] - frame["opened_at"]).dt.total_seconds() / 86400
        check = scoring.conditional_check(frame)
        not_done_yet = ~frame.attrs["done_by_first_sight"]
        assert row(check, 1)["asked"] == int((not_done_yet & (age < 1)).sum()) < row(check, 3)["asked"] == int(not_done_yet.sum())

    def test_answers_not_yet_known_are_pending_and_rows_without_a_curve_are_left_out(self):
        frame = simulated(n=20_000)
        frame.loc[frame.index[:5000], "label_30d"] = np.nan                        # too young for the 30-day answer
        frame.loc[frame.index[10_000:], "closing_curve"] = None                    # stored before curves were kept
        check = scoring.conditional_check(frame)
        kept = frame.iloc[:10_000]
        not_done_yet = ~frame.attrs["done_by_first_sight"][:10_000]
        assert check["cases"] == int(not_done_yet.sum())
        assert row(check, 30)["pending"] == int(not_done_yet[:5000].sum()) and row(check, 30)["scored"] == int(not_done_yet[5000:].sum())

    def test_replays_and_unanswered_requests_are_never_in_it(self):
        frame = simulated(n=20_000)
        frame.loc[frame.index[:4000], "kind"] = prediction_log.REPLAY
        frame.loc[frame.index[4000:8000], "status"] = "limited"
        check = scoring.conditional_check(frame)
        assert check["cases"] == int((~frame.attrs["done_by_first_sight"])[8000:].sum())

    def test_with_nothing_to_check_it_says_so(self):
        empty = scoring.conditional_check(simulated(n=100).iloc[:0])
        assert empty["cases"] == 0 and empty["by_horizon"] == []

    def test_it_is_part_of_the_daily_summary(self, world, started):
        for day in (1, 2, 3):
            summary = daily(started, snapshot_on(world, day), salt=SALT, now_utc=noon_utc(day), trigger="simulation")
        assert "conditional_check" in summary["quality_recent_window"]


    def test_absent_and_time_inconsistent_registry_evidence_does_not_enter_the_check(self):
        frame = simulated(n=400)
        frame["label_status"] = "missing"
        assert scoring.conditional_check(frame)["cases"] == 0
        frame["label_status"] = "observed"
        frame["first_seen_data_end"] = frame["opened_at"] - pd.Timedelta(minutes=1)
        assert scoring.conditional_check(frame)["cases"] == 0

    def test_a_zero_denominator_is_not_a_forecast_of_zero(self):
        frame = simulated(n=400)
        frame["closing_curve"] = [np.ones_like(EDGES)] * len(frame)
        result = scoring.conditional_check(frame)
        assert result["cases"] > 0
        assert all(item["asked"] == 0 and item["scored"] == 0 for item in result["by_horizon"])

    def test_a_broken_curve_does_not_produce_a_score_or_reveal_its_contents(self):
        frame = simulated(n=400)
        frame["closing_curve"] = [["invented-invalid-value"]] * len(frame)
        with pytest.raises(ValueError, match="Invalid stored curve shape") as error:
            scoring.conditional_check(frame)
        assert "invented-invalid-value" not in str(error.value)

    def test_a_later_backdate_cannot_define_the_first_sight_comparison(self):
        frame = simulated(n=400)
        frame["event_days"] = 0.0
        assert scoring.conditional_check(frame)["cases"] == 0
