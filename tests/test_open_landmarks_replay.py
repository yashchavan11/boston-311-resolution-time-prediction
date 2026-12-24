"""O1 timing, selection and real-screen parity on invented inputs only."""
import copy
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from b311.clock import local_to_utc
from b311.closure import NOT_CLOSED, NOTED, RESOLVED, TRANSFERRED
from benchmarks.open_landmarks import maturity_data as data
from benchmarks.open_landmarks import replay as r
from benchmarks.request_signals import open_method, open_request_cases, open_screens


def invented(values):
    """Create a synthetic projection. Each tuple is (filing, service, hours to exit, cause)."""
    values = sorted(values, key=lambda x: pd.Timestamp(x[0]))
    opened = pd.Series([pd.Timestamp(t) for t, *_ in values], dtype="datetime64[ns]")
    opened_utc = local_to_utc(opened)
    closed_utc = opened_utc + pd.to_timedelta(np.array([h for _, _, h, _ in values], dtype=float), unit="h")
    return pd.DataFrame({
        "source_system": "new_system", "service_raw": [s for _, s, _, _ in values], "neighborhood": "Invented",
        "opened_at": opened, "opened_at_utc": opened_utc,
        "closed_at": closed_utc.dt.tz_convert("America/New_York").dt.tz_localize(None), "closed_at_utc": closed_utc,
        "is_closed": closed_utc.notna(), "closure_class": [cause for _, _, _, cause in values],
    })


def test_inputs_match_the_plan_and_every_invented_contract_case():
    r.verify_pins()
    stored = json.loads(open_request_cases.OUT.read_text(encoding="utf-8"))
    assert stored == json.loads(json.dumps(open_request_cases.everything()))
    assert {case["screen"]["rule"] for case in stored["cases"]} == set(range(1, 11))
    assert stored["contract"] == "0.4.2"


def test_ages_are_assigned_before_status_and_exactly_one_per_filing():
    dates = pd.date_range("2026-08-02 13:10", "2026-11-02 15:30", freq="2h")
    full = invented([(t, "Invented slow", None, NOT_CLOSED) for t in dates])
    other = invented([(t, "Invented fast", 0, RESOLVED) for t in dates])
    base, changed = r.questions(full), r.questions(other)
    assert len(base.ages) == int(((dates >= r.FIRST) & (dates < r.STOP)).sum())
    assert len(base.ages) == len(base.filed.unique())
    assert set(base.ages) == {12, 48, 168, 336}
    assert np.array_equal(base.ages, changed.ages) and np.array_equal(base.weeks, changed.weeks)
    assert base.still.all() and not changed.still.any()
    assert (base.known + pd.Timedelta(days=7) < data.END_UTC).all()


def test_exit_at_landmark_is_ineligible_and_only_subsequent_nonhandoff_closure_counts():
    dates = pd.date_range("2026-08-10", periods=7, freq="h")
    a = r.questions(invented([(t, "Example", None, NOT_CLOSED) for t in dates])).ages
    changes = [(0, RESOLVED), (0, TRANSFERRED), (1, TRANSFERRED), (1, NOTED), (168, RESOLVED), (169, RESOLVED), (-1, RESOLVED)]
    view = r.questions(invented([(t, "Example", h + delta, cause) for t, h, (delta, cause) in zip(dates, a, changes)]))
    assert view.still.tolist() == [False, False, True, True, True, True, False]
    assert view.outcome.tolist() == [False, False, False, True, True, False, False]


@pytest.mark.parametrize("kept,expected", [(51, r.LONGER), (52, r.USUAL), (21, r.UNUSUAL), (22, r.LONGER)])
def test_headline_peer_truth_omits_focal_and_never_borrows_from_another_week(kept, expected):
    first = pd.Timestamp("2026-08-03 12:00")
    actual = [(first, "Example", None, NOT_CLOSED)] * kept + [(first, "Example", 1, RESOLVED)] * (101 - kept)
    actual += [(first + pd.Timedelta(days=7), "Example", None, NOT_CLOSED)] * 99
    actual += [(first, "Other", None, NOT_CLOSED)] * 100
    view = r.questions(invented(actual))
    result = r.peers(view)
    eligible = (view.weeks == 0) & (view.services == "Example") & view.still
    assert (result[eligible] == expected).all() and (result[~eligible] == 0).all()


def test_second_fall_back_hour_is_measured_in_utc_and_previous_morning_is_used():
    first = r.questions(invented([("2026-10-31 14:30", "Example", None, NOT_CLOSED)] * 60))
    positions = np.flatnonzero(first.ages == 12)
    assert len(positions)
    i = positions[0]
    assert first.known.iloc[i].tz_convert("America/New_York").fold == 1
    assert first.morning.iloc[i] == pd.Timestamp("2026-10-31 08:30")
    method = open_method.OpenMethod(open_request_cases.invented_numbers())
    answer = r.checked_answer(method, "Invented slow", first.filed.iloc[i].to_pydatetime(), first.known.iloc[i].to_pydatetime(), 12)
    assert answer.rule in (6, 7, 8, 9)


def high_week_method():
    numbers = open_request_cases.invented_numbers()
    entry = numbers["types"]["Invented slow"]
    curve = {"closed": [1 - np.exp(-0.16 * d) for d in numbers["edges_days"]],
             "handed_off": [0.0] * len(numbers["edges_days"])}
    entry.update(curve=curve, weekday=[copy.deepcopy(curve) for _ in range(7)])
    numbers["ratio"]["a_day_or_more"] = 1.0
    return open_method.OpenMethod(numbers)


def test_the_rule_pauses_a_capped_weekly_phrase_but_keeps_the_headline_and_action():
    method = high_week_method()
    known = datetime(2027, 1, 20, 15, tzinfo=timezone.utc)
    late = r.checked_answer(method, "Invented slow", known - timedelta(days=7), known, 168)
    assert late.wording == 3 and late.nearest == 7 and late.pause
    assert late.primary == r.LONGER and late.rule == 9
    earlier = r.checked_answer(method, "Invented slow", known - timedelta(days=2), known, 48)
    assert earlier.wording == 6 and earlier.nearest == 7 and not earlier.pause
    unavailable = r.checked_answer(method, "Illegal Graffiti", known - timedelta(days=2), known, 48)
    assert unavailable.rule == 3 and np.isnan(unavailable.week)


@pytest.mark.parametrize("key", ["weekly", "status", "primary", "next_action", "details", "explanation"])
def test_literal_or_operational_changes_do_not_pass_silently(monkeypatch, key):
    method = high_week_method()
    original = method.screen
    monkeypatch.setattr(method, "screen", lambda *a, **kw: {**original(*a, **kw), key: "unexpected wording"})
    known = datetime(2027, 1, 20, 15, tzinfo=timezone.utc)
    with pytest.raises(r.CheckFailed):
        r.checked_answer(method, "Invented slow", known - timedelta(days=7), known, 168)


def test_service_is_selected_by_the_original_daily_build_with_no_future_rows_or_type_override(monkeypatch):
    rows = []
    for day in pd.date_range("2026-05-01", "2026-08-01"):
        for h in range(8):
            rows.append((day + pd.Timedelta(hours=h), "Invented common",
                         [1, 11, 20, 32, 48, 58, None, None][h], RESOLVED if h < 6 else NOT_CLOSED))
    for name in ("Invented common", "Invented rare", "Illegal Graffiti"):
        rows.extend([("2026-08-03 10:00", name, None, NOT_CLOSED)] * 20)
    cases = invented(rows)
    original = open_method.build
    called = []

    def guard(history, morning):
        # Signature also forbids a types override or altered holdback.
        assert (history.opened_at < morning).all() and (history.closed_at.dropna() < morning).all()
        assert tuple(history.columns) == data.COLUMNS
        called.append(morning)
        return original(history, morning)

    monkeypatch.setattr(open_method, "build", guard)
    evidence = r.replay(cases)
    assert called == sorted(set(called)) and len(called) == 4
    assert (evidence.rule[:20] != 3).all() and (evidence.rule[20:] == 3).all()
    assert np.isnan(evidence.raw[20:]).all() and (evidence.wording[20:] == -1).all()
    assert set(vars(evidence)) == {"ages", "weeks", "still", "outcome", "rule", "primary", "peer", "raw",
                                    "wording", "nearest", "paused"}
    assert all(not array.dtype.hasobject for array in vars(evidence).values())
    # Events after the last publication can alter the eventual labels,
    # but cannot change a single predicted probability or verbal answer.
    changed = cases.copy()
    future = changed.opened_at >= r.FIRST
    changed.loc[future, "closed_at"] = pd.Timestamp("2026-08-20 12:00")
    changed["closed_at_utc"] = local_to_utc(changed.closed_at)
    changed.loc[future, "is_closed"] = True
    changed.loc[future, "closure_class"] = RESOLVED
    again = r.replay(changed)
    assert not np.array_equal(evidence.outcome, again.outcome)
    np.testing.assert_allclose(evidence.raw, again.raw, equal_nan=True)
    np.testing.assert_array_equal(evidence.wording, again.wording)
    np.testing.assert_array_equal(evidence.rule, again.rule)
