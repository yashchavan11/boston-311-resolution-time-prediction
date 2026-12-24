"""Invented input only. Test case aging, migration, recording failures and tree inputs."""
import numpy as np
import pandas as pd
import pytest

from b311.asof import as_of
from b311.clock import local_to_utc
from b311.closure import NOT_CLOSED, RESOLVED, TRANSFERRED
from benchmarks.new_modeling import publication_fit as fit
from benchmarks.new_modeling.maturity_replay import StudyError

T = pd.Timestamp


def synthetic(times, service="Pothole"):
    opened = pd.Series(times).astype("datetime64[ns]")
    out = pd.DataFrame({"service_raw": service, "neighborhood": "area",
                        "opened_at": opened, "opened_at_utc": local_to_utc(opened)})
    out["closed_at"] = opened + pd.Timedelta(hours=4)
    out["closed_at_utc"] = local_to_utc(out.closed_at)
    out["closure_class"] = RESOLVED
    out["is_closed"] = True
    return out


def test_dst_cutoff_excludes_a_quick_but_unobservable_closure():
    frame = synthetic([T("2026-03-07 08:00"), T("2026-03-08 08:30")])
    frame.loc[0, "closed_at"] = T("2026-03-08 08:45")
    frame["closed_at_utc"] = local_to_utc(frame.closed_at)
    frame.loc[1, "service_raw"] = "first on morning"
    study = fit.state(frame, T("2026-03-10"))
    morning = T("2026-03-08 08:30")
    assert study.overall.loc[morning, "k_1d"] == study.overall.loc[morning, "n_1d"] == 0
    assert study.overall.loc[morning, "open_now"] == 1
    assert pd.isna(study.service.loc[(morning, "first on morning"), "history_days"])
    assert study.overall.loc[T("2026-03-09 08:30"), "k_1d"] == 1


def test_training_cutoff_is_last_published_morning():
    assert fit.training_cutoff(T("2026-08-03")) == T("2026-08-02 08:30")
    with pytest.raises(StudyError):
        fit.training_cutoff(T("2026-11-23"))


def test_lag_changes_state_but_never_the_calendar():
    frame = synthetic(pd.date_range("2026-10-26", periods=280, freq="h"))
    table = fit.state(frame, T("2026-11-10"))
    query = synthetic([T("2026-11-01 10:00"), T("2026-11-02 13:00")])
    regular, late = [fit.observed_features(query, table, lag) for lag in (0, 1)]
    assert regular.state_age_hours.tolist() == [26.5, 4.5]
    assert late.state_age_hours.tolist() == [50.5, 28.5]
    assert (regular.hour == late.hour).all() and (regular.day_of_week == late.day_of_week).all()
    assert (regular.svc_opened_7d >= late.svc_opened_7d).all()


def test_future_events_do_not_change_earlier_features_or_launch_dates():
    frame = synthetic(pd.date_range("2026-09-01", periods=2000, freq="45min"))
    morning = T("2026-09-25 08:30")
    before = as_of(frame, morning)
    q = frame[frame.opened_at.between(T("2026-09-24 12:00"), T("2026-09-25 16:00"))]
    q = q.copy()
    q.loc[q.index[-1], "neighborhood"] = "not yet seen"
    earlier = fit.observed_features(q, fit.state(before, morning))
    changed = frame.copy()
    changed.loc[changed.opened_at > morning, "neighborhood"] = "not yet seen"
    changed.loc[changed.closed_at >= morning, "closure_class"] = TRANSFERRED
    later = fit.observed_features(q, fit.state(changed, T("2026-11-09")))
    pd.testing.assert_frame_equal(earlier, later)
    assert fit.migrations(before) == {"Pothole": T("2026-09-01")}
    with pytest.raises(StudyError):
        fit.state(changed, morning)


def test_bad_months_must_be_consecutive_and_mature():
    dates = [m + pd.Timedelta(hours=k) for m in pd.date_range("2023-01-01", "2024-05-01", freq="MS")
             if m != T("2024-02-01") for k in range(32)]
    frame = synthetic(dates)
    after = frame.opened_at >= T("2024-01-01")
    frame.loc[after, "is_closed"] = False
    frame.loc[after, "closure_class"] = NOT_CLOSED
    frame.loc[after, ["closed_at", "closed_at_utc"]] = pd.NaT
    assert fit.unreliable(frame, T("2024-07-15")) == {}
    assert fit.unreliable(frame, T("2024-08-01")) == {"Pothole": T("2024-03-01")}
    frame["file_last_event_at"] = T("2024-07-15")
    assert fit.unreliable(frame, T("2024-08-01")) == {}


def test_both_systems_train_without_identifiers_and_future_rows_do_not_change_the_fit():
    cutoff = T("2026-08-02 08:30")
    old = synthetic(pd.date_range("2023-01-01", periods=800, freq="12h"), "Request for Pothole Repair")
    old["file_last_event_at"] = cutoff
    current = synthetic(pd.date_range("2026-07-01", periods=1200, freq="h"))
    current.loc[current.index % 5 == 0, "closure_class"] = TRANSFERRED
    current.loc[current.index % 3 == 0, "closed_at"] += pd.Timedelta(days=3)
    current["closed_at_utc"] = local_to_utc(current.closed_at)
    x = fit.observed_features(current, fit.state(current, T("2026-09-01")))
    a = fit.fit(current, old, x, cutoff, threads=1, rounds=3)
    current.loc[current.opened_at >= cutoff, "closure_class"] = TRANSFERRED
    b = fit.fit(current, old, x, cutoff, threads=1, rounds=3)
    p = fit.four_horizons(a, x.tail(20))
    np.testing.assert_array_equal(p, fit.four_horizons(b, x.tail(20)))
    assert p.shape == (20, 4) and (np.diff(p, axis=1) >= 0).all()
