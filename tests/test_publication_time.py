"""Counterexamples for later-event masking and clock changes. No external input."""
import numpy as np
import pandas as pd
import pytest

from b311.asof import as_of
from b311.features import build_features, build_state
from tests.synthetic import cases_from, new_row, stamp


def invented(k, a, b=None, service="Pothole", place="Dorchester"):
    key = f"BCS-{8 * 10**7 + k:08d}"
    return new_row(key, stamp(a), stamp(b) if b else "", service_name=service,
                   case_topic=service, neighborhood=place)


def values(cases, at, *, single=False):
    when = pd.Timestamp(at)
    frame = as_of(cases, when) if single else cases
    return build_state(frame, [when], valid_until=when if single else when + pd.Timedelta(days=60))


@pytest.mark.parametrize("exit_time,expected", [("08:29:59", 1), ("08:30:00", 0), ("09:00:00", 0)])
def test_spring_forward_never_imports_a_future_fast_closure(tmp_path, exit_time, expected):
    # At 08:30 Boston time only 23 h 15 min have elapsed. Even an event
    # within 24 elapsed hours can still lie strictly after this publication.
    cases = cases_from(tmp_path, [invented(0, "2026-03-07 08:15", f"2026-03-08 {exit_time}")])
    for single in (True, False):
        state = values(cases, "2026-03-08 08:30", single=single)
        for rows in (state.overall, state.service, state.neighborhood):
            assert rows.iloc[0]["n_1d"] == 1  # calendar eligibility is fixed
            assert rows.iloc[0]["k_1d"] == expected
        later = values(cases, "2026-03-09 08:30", single=single)
        assert later.overall.iloc[0]["k_1d"] == 1


def test_late_outcome_and_first_appearance_do_not_change_the_earlier_features(tmp_path):
    cases = cases_from(tmp_path, [
        invented(0, "2026-03-01 10:25", "2026-03-01 12:30"),
        invented(1, "2026-03-07 08:15", "2026-03-08 09:00"),
        invented(2, "2026-03-08 08:30", service="New issue", place="New place"),
        invented(3, "2026-03-08 18:30", service="Later issue", place="Later place"),
    ])
    now = pd.Timestamp("2026-03-08 08:30")
    asking = pd.DataFrame({"service": ["Pothole", "New issue", "Later issue"],
                           "neighborhood": ["Dorchester", "New place", "Later place"],
                           "opened_at": now + pd.Timedelta(hours=5)})
    past = build_features(asking, values(cases, now, single=True))
    retrospective = build_features(asking, values(cases, now))
    pd.testing.assert_frame_equal(retrospective, past)
    assert retrospective.svc_history_days.iloc[1:].isna().all()
    assert retrospective.nbhd_open_now.iloc[1:].isna().all()
    assert (retrospective.svc_n_1d.iloc[1:] == 0).all()


@pytest.mark.parametrize("before,expected", [("2026-03-07", 23.), ("2026-10-31", 25.)])
def test_publication_age_counts_elapsed_hours(tmp_path, before, expected):
    then = pd.Timestamp(before) + pd.Timedelta(hours=8, minutes=30)
    cases = cases_from(tmp_path, [invented(0, then - pd.Timedelta(days=4))])
    question = pd.DataFrame({"service": ["Pothole"], "neighborhood": [None],
                             "opened_at": [then + pd.Timedelta(days=1)]})
    out = build_features(question, values(cases, then, single=True))
    assert out.state_age_hours.item() == expected


@pytest.mark.parametrize("cutoff", ["2026-03-08 08:30", "2026-11-01 08:30", "2026-12-10 08:30"])
def test_rate_window_agrees_with_literal_visible_event_count(tmp_path, cutoff):
    end = pd.Timestamp(cutoff)
    rng = np.random.default_rng(117)
    rows = []
    for i in range(900):
        opened = end - pd.Timedelta(minutes=int(rng.integers(0, 110 * 1440)))
        closed = opened + pd.Timedelta(minutes=int(rng.integers(1, 35 * 1440)))
        if i % 7 == 0:
            closed = None
        rows.append(invented(i, opened, closed))
    for h in (1, 3, 7, 14, 30):
        for delta in (-1, 0, 1):
            opening = end - pd.Timedelta(days=h + 56) + pd.Timedelta(seconds=delta)
            rows.append(invented(len(rows), opening, opening + pd.Timedelta(hours=2)))
    cases = cases_from(tmp_path, rows)
    visible = as_of(cases, end)
    state = values(cases, end)
    for h in (1, 3, 7, 14, 30):
        hi = end - pd.Timedelta(days=h)
        valid = visible[visible.opened_at.between(hi - pd.Timedelta(days=56), hi, inclusive="left")]
        quick = (valid.closed_at_utc - valid.opened_at_utc) <= pd.Timedelta(days=h)
        assert state.overall.iloc[0][f"n_{h}d"] == len(valid)
        assert state.overall.iloc[0][f"k_{h}d"] == quick.sum()


def test_mathematically_equal_calendar_values_share_a_feature_bin(tmp_path):
    history = cases_from(tmp_path, [invented(7, "2026-06-01 12:00")])
    state = values(history, "2026-06-02 08:30", single=True)
    questions = pd.DataFrame({"service": "Pothole", "neighborhood": None,
                              "opened_at": pd.to_datetime(["2026-06-03 01:00", "2026-06-03 11:00",
                                                           "2026-06-03 06:00", "2026-06-03 18:00"])})
    x = build_features(questions, state, live=True)
    assert x.minute_of_day_sin.iloc[0] == x.minute_of_day_sin.iloc[1]
    assert x.minute_of_day_cos.iloc[2] == x.minute_of_day_cos.iloc[3] == 0
    assert (x.service == "Pothole").all()
