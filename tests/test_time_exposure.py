"""Invented histories and analytic competing-risk checks for M4."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from b311.asof import cutoff_to_utc
from b311.clock import local_to_utc
from b311.closure import NOT_CLOSED, RESOLVED, TRANSFERRED
from b311.target import CLOSED, COMPETING
from benchmarks.new_modeling import time_exposure as m
from benchmarks.new_modeling.maturity_data import DevelopmentDataError
from benchmarks.new_modeling.maturity_replay import StudyError, prepare

H = m.HOUR
T = pd.Timestamp


def invented(rows):
    """Synthetic wall-clock filings with elapsed hours to closure or transfer."""
    rows = sorted(rows, key=lambda x: T(x[0]))
    times = pd.Series([T(row[0]) for row in rows], dtype="datetime64[ns]")
    utc = local_to_utc(times)
    ended = utc + pd.to_timedelta(np.asarray([row[1] for row in rows], dtype=float), unit="h")
    return pd.DataFrame({
        "source_system": "new_system", "service_raw": [row[3] for row in rows],
        "neighborhood": [row[4] for row in rows], "opened_at": times, "opened_at_utc": utc,
        "closed_at": ended.dt.tz_convert("America/New_York").dt.tz_localize(None), "closed_at_utc": ended,
        "is_closed": ended.notna(), "closure_class": [row[2] for row in rows],
    })


def example():
    return invented([
        ("2026-07-15 11:03", None, NOT_CLOSED, "B", "north"),
        ("2026-07-28 08:30", 168, RESOLVED, "A", "north"),
        ("2026-08-01 12:30", 180, RESOLVED, "A", "south"),
        ("2026-08-02 11:25", 21.25, TRANSFERRED, "B", "south"),
        ("2026-08-03 07:00", 1, RESOLVED, "B", "south"),
        ("2026-08-03 07:30", 1, TRANSFERRED, "A", "south"),
        ("2026-08-03 07:33", 0, TRANSFERRED, "A", "south"),
        ("2026-08-03 07:59", 0.2, RESOLVED, "A", None),
        ("2026-08-03 08:14", None, NOT_CLOSED, "B", None),
        ("2026-08-03 08:30", 0, RESOLVED, "A", "north"),
        ("2026-08-03 11:59", 0.3, RESOLVED, "C", "north"),
        ("2026-08-03 12:00", 31.5, TRANSFERRED, "A", "east"),
        ("2026-08-05 09:20", None, NOT_CLOSED, "C", None),
    ])


def ns(stamp):
    return cutoff_to_utc(T(stamp)).value


def setup(cases):
    view = prepare(cases)
    groups = m.Groups.from_cases(cases, view)
    calendar = m.Calendar.between(int(view.opened.min()), int(view.opened.max() + m.LIMIT))
    return view, m.RiskHistory(groups, calendar)


def test_hour_grid_handles_holidays_eves_and_both_dst_transitions():
    start = ns("2026-03-01")
    calendar = m.Calendar.between(start, ns("2026-11-10"))
    slot = lambda stamp: calendar.at(np.array([ns(stamp) // H]))[0]
    assert slot("2026-09-07 10:30") == 3 * 24 + 10      # Labor Day
    assert slot("2026-09-04 10:30") == 24 + 10          # Friday
    assert slot("2026-06-18 10:30") == 24 + 10          # Thursday before a holiday
    assert slot("2026-03-07 10:30") == 2 * 24 + 10
    assert slot("2026-03-04 10:30") == 10
    spring = calendar.at(ns("2026-03-08 00:00") // H + np.arange(5))
    autumn = calendar.at(ns("2026-11-01 00:00") // H + np.arange(5))
    assert (spring % 24).tolist() == [0, 1, 3, 4, 5]
    assert (autumn % 24).tolist() == [0, 1, 1, 2, 3]
    with pytest.raises(StudyError):
        calendar.at(np.array([start // H - 1]))


def direct_integration(view, hist, bound):
    """Literal interval splitting, independent of the batch deposit algorithm."""
    expected = np.zeros_like(hist.exposure)
    events = np.zeros_like(hist.exits)
    by_clock = np.zeros_like(hist.clock_exits)
    instant = np.zeros_like(hist.instant)
    for i, (opened, stopped, cause) in enumerate(zip(view.opened, view.stopped, view.state)):
        if opened >= bound:
            continue
        service, area = view.groups["service"][i], hist.groups.area[i]
        stop = min(stopped, bound, opened + 168 * H)
        start = opened
        while start < stop:
            j = np.searchsorted(m.RIGHT, start - opened, side="right")
            tick = start // H
            edge = min(stop, opened + m.RIGHT[j], (tick + 1) * H)
            clock = hist.calendar.at(np.array([tick]))[0]
            expected[area, j, clock] += (edge - start) / H
            start = edge
        if cause in (CLOSED, COMPETING) and stopped < bound and stopped <= opened + 168 * H:
            channel = int(cause == COMPETING)
            if opened == stopped:
                instant[service, channel] += 1
            else:
                j = np.searchsorted(m.RIGHT, stopped - opened, side="left")
                events[area, j, channel] += 1
                slot = hist.calendar.at(np.array([(stopped - 1) // H]))[0]
                by_clock[service, slot, channel] += 1
    return expected, events, by_clock, instant


def test_exposure_matches_brute_force_split_at_every_cutoff_and_both_exit_causes():
    view, hist = setup(example())
    for clock in ["2026-08-02 08:30", "2026-08-03 08:30", "2026-08-04 08:30", "2026-08-06 08:30", "2026-08-20 08:30"]:
        bound = ns(clock)
        hist.advance(view, bound)
        expected, events, by_clock, instant = direct_integration(view, hist, bound)
        assert hist.cases.sum() == (view.opened < bound).sum()
        np.testing.assert_allclose(hist.exposure, expected, atol=1e-11, rtol=0)
        np.testing.assert_array_equal(hist.exits, events)
        np.testing.assert_array_equal(hist.clock_exits, by_clock)
        np.testing.assert_array_equal(hist.instant, instant)
        if clock == "2026-08-03 08:30":
            assert hist.instant.sum() == 1             # the zero-time exit at this bound is still hidden
            assert hist.exits[:, 0, 1].sum() == 0     # hand-off exactly at 08:30 remains unobserved
        if clock == "2026-08-04 08:30":
            assert hist.exits[:, 0, 1].sum() == 1
    with pytest.raises(StudyError):
        hist.advance(view, bound)
    with pytest.raises(StudyError):
        hist.advance(view, bound - 24 * H)
    with pytest.raises(StudyError):
        hist.advance(view, m.END_UTC.value)


def test_batched_observation_matches_exact_one_pass_and_stops_at_exit_or_seven_days(monkeypatch):
    cases = example()
    view, daily = setup(cases)
    _, once = setup(cases)
    monkeypatch.setattr(m, "BATCH", 2)
    for day in pd.date_range("2026-08-01 08:30", "2026-08-20 08:30"):
        daily.advance(view, ns(day))
    once.advance(view, ns(day))
    np.testing.assert_allclose(once.exposure, daily.exposure)
    assert daily.exposure.sum() == pytest.approx(np.minimum(168, (view.stopped - view.opened) / H).sum())
    for a, b in zip(daily.fit(), once.fit()):
        for key in vars(a):
            np.testing.assert_allclose(getattr(a, key), getattr(b, key), atol=1e-11)


def test_dst_hours_are_counted_twice_or_skipped_in_exposure():
    cases = invented([("2026-03-08 00:00", 4, RESOLVED, "A", "a"),
                      ("2026-11-01 00:00", 4, RESOLVED, "A", "a")])
    view, hist = setup(cases)
    hist.advance(view, ns("2026-11-02 08:30"))
    hours = hist.exposure.sum(axis=(0, 1)).reshape(4, 24)
    # Spring contributes 00, 01, 03, 04. Autumn contributes 00, 01, 01, 02.
    assert hours[3, :5].tolist() == [2.0, 3.0, 1.0, 1.0, 1.0]
    assert hours.sum() == 8


def constant_rates(clock=None):
    instant = np.array([[0.1, 0.15]])
    hazard = np.broadcast_to([0.04, 0.01], (1, m.N_BINS, 2))
    factor = np.ones((1, m.CLOCKS, 2)) if clock is None else clock
    return m.Rates(instant, hazard, factor)


def test_constant_rates_match_closed_form_competing_incidence_including_zero_duration_mass():
    origins = np.array([ns("2026-03-07 16:11"), ns("2026-11-01 00:20")])
    calendar = m.Calendar.between(origins[0], origins[-1] + m.LIMIT)
    group = np.array([0, 0])
    p = m.integrate(constant_rates(), origins, group, group, calendar)
    exited = 1 - np.exp(-0.05 * np.array(m.HORIZONS))
    for row in p:
        np.testing.assert_allclose(row[:, 0], 0.1 + 0.75 * exited * 0.8)
        np.testing.assert_allclose(row[:, 1], 0.15 + 0.75 * exited * 0.2)
    assert (p.sum(axis=-1) <= 1).all() and (np.diff(p, axis=1) >= 0).all()


def test_late_day_filing_has_fractional_daytime_followed_by_the_next_days_clock():
    stamp = ns("2026-08-03 12:30")
    calendar = m.Calendar.between(stamp, stamp + m.LIMIT)
    clock = np.zeros((1, m.CLOCKS, 2))
    clock[0, 9:17, 0] = 1
    params = replace(constant_rates(clock), instant=np.zeros((1, 2)))
    ix = np.array([0])
    read = lambda rotated: m.integrate(params, np.array([stamp]), ix, ix, calendar, rotate=rotated)[0]
    assert read(False)[0, 0] == pytest.approx(1 - np.exp(-0.04 * 4.5))
    assert read(False)[1, 0] == pytest.approx(1 - np.exp(-0.04 * 8))
    assert read(True)[0, 0] == 0.0
    assert (read(False)[:, 1] == 0).all()


def test_identical_clock_rates_remain_identical_after_pooling():
    _, state = setup(example())
    state.until = ns("2026-08-14")
    state.cases[:] = 10000
    state.exposure[:] = 100
    state.exits[:] = [2 * m.CLOCKS, m.CLOCKS]
    count = np.bincount(state.groups.parent)
    state.clock_exits[:] = count[:, None, None] * np.array([2 * m.N_BINS, m.N_BINS])
    plain, adjusted = state.fit()
    np.testing.assert_allclose(adjusted.clock, 1.0)
    np.testing.assert_allclose(plain.intensity, adjusted.intensity)
    np.testing.assert_allclose(adjusted.intensity[:, :, 0], 0.02)
    np.testing.assert_allclose(adjusted.intensity[:, :, 1], 0.01)


def test_future_mutation_cannot_change_an_earlier_forecast_at_either_publication_lag():
    cases = example()
    view = prepare(cases)
    before = m.forecast(cases, view)
    change = cases.copy()
    future = change.opened_at >= T("2026-08-05")
    change.loc[future, "service_raw"] = "new"
    change.loc[future, "neighborhood"] = "new"
    affected = change.closed_at >= T("2026-08-03 08:30")
    change.loc[affected, ["closed_at", "closed_at_utc"]] = pd.NaT
    change.loc[affected, "is_closed"] = False
    change.loc[affected, "closure_class"] = NOT_CLOSED
    after = m.forecast(change, prepare(change))
    early = view.dates.lt("2026-08-04").to_numpy()
    for schedule in before:
        for method in before[schedule]:
            np.testing.assert_allclose(before[schedule][method][early], after[schedule][method][early], atol=1e-12)
    assert np.any(np.abs(before["scheduled"][m.CLOCK] - before["one_publication_late"][m.CLOCK]) > 1e-8)


def test_held_out_or_misaligned_rows_and_noncausal_clock_inputs_are_rejected():
    cases = example()
    view = prepare(cases)
    with pytest.raises(DevelopmentDataError):
        m.forecast(cases.assign(forbidden="unexpected"), view)
    with pytest.raises(StudyError, match="Unaligned"):
        m.forecast(cases, replace(view, opened=view.opened + H))
    with pytest.raises(StudyError):
        m.Calendar.between(ns("2026-03-05"), ns("2026-03-02"))


def test_earliest_window_is_checked_before_the_rest_of_the_replay():
    cases = example()
    view = prepare(cases)
    expected = (view.dates < "2026-08-04").to_numpy()
    checked = []

    def checkpoint(values):
        for models in values.values():
            for pair in models.values():
                assert pair.shape == (int(expected.sum()), 4) and np.isfinite(pair).all()
        checked.append(True)

    m.forecast(cases, view, first_window=(expected, checkpoint))
    assert checked == [True]

    def stop(values):
        raise StudyError("synthetic pilot failure")

    with pytest.raises(StudyError, match="pilot"):
        m.forecast(cases, view, first_window=(expected, stop))


def test_known_daytime_closing_process_favors_the_aligned_clock_invented_only():
    rows = []
    for i, filed in enumerate(pd.date_range("2026-05-01 00:12", "2026-08-15", freq="45min")):
        if i % 10 == 0:
            rows.append((filed, 3.5, TRANSFERRED, "Invented A", "n"))
            continue
        recorded = filed + pd.Timedelta(minutes=70)
        if recorded.hour >= 17:
            recorded = recorded.normalize() + pd.Timedelta(days=1)
        if recorded.hour < 8:
            recorded = recorded.normalize() + pd.Timedelta(hours=8, minutes=i % 60)
        wait = (recorded - filed).total_seconds() / 3600
        rows.append((filed, wait, RESOLVED, "Invented A", "n"))
    cases = invented(rows)
    view = prepare(cases)
    result = m.forecast(cases, view)["scheduled"]
    losses = {name: ((pred[:, 0] - view.labels[:, 0]) ** 2).mean() for name, pred in result.items()}
    assert losses[m.CLOCK] < losses[m.PLAIN] and losses[m.CLOCK] < losses[m.ROTATED]
