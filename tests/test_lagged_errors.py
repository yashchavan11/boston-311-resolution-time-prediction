"""M6 checks on invented requests only, including an independent scalar replay."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from b311.closure import NOT_CLOSED, RESOLVED, TRANSFERRED
from b311.target import CLOSED
from benchmarks.new_modeling import lagged_errors as m
from benchmarks.new_modeling.maturity_replay import StudyError, prepare
from tests.test_time_exposure import example, invented

H = 3_600_000_000_000
T = pd.Timestamp
OLD = [("2026-07-01 09:30", 3, RESOLVED, "A", "north"),
       ("2026-07-01 09:30", None, NOT_CLOSED, "A", "north")]


def history():
    return invented(OLD + [
        ("2026-07-22 08:31", 0, RESOLVED, "B", None),
        ("2026-07-23 08:35", 24, RESOLVED, "A", "west"),
        ("2026-07-24 08:30", 0, TRANSFERRED, "A", "north"),
        ("2026-07-25 12:40", None, NOT_CLOSED, "A", "south"),
        ("2026-07-26 08:30", 15, RESOLVED, "A", "north"),
        ("2026-07-29 07:31", 0, RESOLVED, "B", None),
        ("2026-07-30 08:30", 0, TRANSFERRED, "A", "west"),
        ("2026-07-31 08:29:59", 1, RESOLVED, "A", "north"),
        ("2026-07-31 08:30", 24, RESOLVED, "A", "north"),
        ("2026-07-31 11:59", 24.01, RESOLVED, "A", "north"),
        ("2026-07-31 12:00", 0, TRANSFERRED, "A", None),
        ("2026-08-01 05:10", None, NOT_CLOSED, "A", "north"),
        ("2026-08-01 06:10", 1, RESOLVED, "B", None),
        ("2026-08-02 08:29:59", 0, RESOLVED, "A", "north"),
        ("2026-08-02 08:30", 0, RESOLVED, "A", "north"),
        ("2026-08-02 12:00", 24, RESOLVED, "A", "south"),
        ("2026-08-03 11:59:59", 1, RESOLVED, "A", "north"),
        ("2026-08-03 12:00", None, NOT_CLOSED, "A", "north"),
        ("2026-08-03 12:03:34", None, NOT_CLOSED, "C", "west"),
        ("2026-08-03 19:08:05", None, NOT_CLOSED, "B", None),
        ("2026-08-04 12:00", None, NOT_CLOSED, "A", "north"),
        ("2026-08-05 12:00", None, NOT_CLOSED, "A", "north"),
        ("2026-08-19 12:00", None, NOT_CLOSED, "A", "north"),
    ])


def morning(opened, days_back):
    local = opened.normalize() + pd.Timedelta(hours=8, minutes=30)
    local -= pd.Timedelta(days=days_back + int(opened.hour < 12))
    return local.tz_localize("America/New_York").value


def direct(cases, view, index, late):
    """Literal weighted sums, independent of the M5 prefix-sum algorithm."""
    date = cases.opened_at.iloc[index]
    cutoff = morning(date, late)
    query = date.hour * 60 + 5 * (date.minute // 5)
    minutes = np.array([(x - x.normalize()).total_seconds() / 60 for x in cases.opened_at])
    area = cases.neighborhood.fillna("unknown").to_numpy()
    service = view.groups["service"]
    same = service == service[index]
    kind = view.groups["day_kind"]
    clock = np.maximum(0, 1 - abs(minutes - query) / 90) * (kind == kind[index])
    curve = []
    for hours in (8, 24, 72, 168):
        end = view.opened + hours * H
        old = end < cutoff
        answer = (view.state == CLOSED) & (view.stopped <= end)
        eligible = same & old
        local = eligible & (area == area[index])
        base = (answer[eligible].sum() + 20 * answer[old].mean()) / (eligible.sum() + 20)
        by_time = ((clock[old] @ answer[old]) + 20 * base) / (clock[old].sum() + 20)
        by_area = (answer[local].sum() + 50 * base) / (local.sum() + 50)
        a, b, c = np.clip([by_time, by_area, base], 1e-8, 1 - 1e-8)
        numerator = a * b * (1 - c)
        curve.append(numerator / (numerator + (1 - a) * (1 - b) * c))
    return m.cb.isotonic(np.array([curve]))[0]


def compare_literal(cases, late):
    view = prepare(cases)
    result = m.replay(cases, view, late)
    assert set(result) == {"baseline", "recent", "stale"}
    issued = {}
    for position, i in enumerate(view.rows):
        baseline = direct(cases, view, i, late)
        np.testing.assert_allclose(result["baseline"][position], baseline, atol=1e-12, rtol=0)
        for key, days in (("recent", 0), ("stale", 7)):
            upper = morning(cases.opened_at.iloc[i], late + days)
            errors = []
            for j, opened in enumerate(view.opened):
                endpoint = opened + 24 * H
                if not upper - 48 * H <= endpoint < upper:
                    continue
                if cases.service_raw.iloc[i] != cases.service_raw.iloc[j]:
                    continue
                if j not in issued:
                    issued[j] = direct(cases, view, j, late)[1]
                truth = view.state[j] == CLOSED and view.stopped[j] <= endpoint
                errors.append(int(truth) - issued[j])
            expected = np.clip(baseline + sum(errors) / (50 + len(errors)), 0, 1)
            np.testing.assert_allclose(result[key][position], expected, atol=1e-12, rtol=0)
    return result


@pytest.mark.parametrize("late", [0, 1])
def test_both_schedules_match_independent_sums_including_prior_filing_probabilities(late):
    result = compare_literal(history(), late)
    for name in ("recent", "stale"):
        assert np.any(abs(result[name] - result["baseline"]) > 1e-5)
        # The previously unseen service has no residuals to borrow.
        np.testing.assert_array_equal(result[name][2], result["baseline"][2])


def test_window_is_left_inclusive_right_exclusive_and_counts_all_mature_filings():
    cases = history()
    view = prepare(cases)
    upper = morning(T("2026-08-03 12:00"), 0)
    # Five A filings in the interval. Two successes, one late closure, one
    # transfer and one open case. The competing exit and the open case count.
    issued = m._morning(m.information_cutoff(cases.opened_at), 0)
    change = m._change(view, issued, view.opened + 24 * H, np.full(len(cases), .25),
                       upper, view.rows[1:4])
    np.testing.assert_allclose(change, [(2 - 5 * .25) / 55, 0, (1 - .25) / 51])
    bad = np.full(len(cases), .25)
    bad[cases.opened_at == T("2026-07-31 08:30")] = np.nan
    with pytest.raises(StudyError, match="reference"):
        m._change(view, issued, view.opened + 24 * H, bad, upper, view.rows[1:4])


def test_scheduled_baseline_is_the_published_m5_method_including_warmup():
    cases = example()
    view = prepare(cases)
    counts, _ = m.m5.count_models(cases, view, m.m5.five_minutes(cases))
    np.testing.assert_array_equal(m.replay(cases, view)["baseline"], counts[m.m5.WITH]["smooth_odds"])


@pytest.mark.parametrize("late", [0, 1])
def test_stale_publication_is_local_but_endpoints_and_lookback_are_elapsed(late):
    cases = invented(OLD + [
        ("2026-10-23 08:45", 3, RESOLVED, "A", "north"),
        ("2026-10-25 08:45", 3, TRANSFERRED, "A", "north"),
        ("2026-10-30 09:15", None, NOT_CLOSED, "A", "north"),
        ("2026-10-30 09:30", 24, RESOLVED, "A", "north"),
        ("2026-10-31 09:15", 24, RESOLVED, "A", "north"),
        ("2026-11-01 08:30", 0, TRANSFERRED, "A", "north"),
        ("2026-11-02 12:00", None, NOT_CLOSED, "A", "north"),
    ])
    upper = morning(T("2026-11-02 12:00"), late)
    assert upper - morning(T("2026-11-02 12:00"), late + 7) == 169 * H
    compare_literal(cases, late)


@pytest.mark.parametrize("late", [0, 1])
def test_future_replacements_and_pre_cutoff_but_immature_events_have_no_effect(late):
    cases = history()
    view = prepare(cases)
    expected = m.replay(cases, view, late)
    stamp = T("2026-08-03 08:30") - pd.Timedelta(days=late)
    extra = invented([
        (stamp - pd.Timedelta(minutes=1), 0, RESOLVED, "A", "north"),
        (stamp, 0, RESOLVED, "A", "north"),
        ("2026-08-06 09:31", 0, RESOLVED, "Future", "elsewhere"),
    ])
    changes = cases.closed_at >= stamp
    cases.loc[changes, ["closed_at", "closed_at_utc"]] = pd.NaT
    cases.loc[changes, "closure_class"] = NOT_CLOSED
    cases.loc[changes, "is_closed"] = False
    changed = pd.concat([cases, extra], ignore_index=True).sort_values("opened_at").reset_index(drop=True)
    changed.loc[changed.opened_at >= T("2026-08-04"), "neighborhood"] = "replacement"
    changed_view = prepare(changed)
    actual = m.replay(changed, changed_view, late)
    match = changed_view.dates.isin(view.dates.iloc[1:4]).to_numpy()
    for key in expected:
        np.testing.assert_allclose(actual[key][match], expected[key][1:4], atol=1e-12, rtol=0)


@pytest.mark.parametrize("seconds, expected_change", [(1, 0), (0, 0), (-1, 1 / 51)])
def test_early_exit_cannot_enter_the_correction_until_the_endpoint_passes(seconds, expected_change):
    opened = T("2026-08-02 08:30") + pd.Timedelta(seconds=seconds)
    def adjustment(duration, outcome):
        cases = invented(OLD + [(opened, duration, outcome, "A", "north"),
                                ("2026-08-03 12:00", None, NOT_CLOSED, "A", "north")])
        result = m.replay(cases, prepare(cases))
        return result["recent"] - result["baseline"]
    delta = adjustment(0, RESOLVED) - adjustment(None, NOT_CLOSED)
    np.testing.assert_allclose(delta, expected_change, rtol=0, atol=1e-12)


def test_pilot_order_and_history_are_independent_of_labels_and_support_masks():
    cases = history()
    view = prepare(cases, pilot=True)
    full = m.replay(cases, prepare(cases))
    changed = replace(view, rows=view.rows[::-1], cutoffs=view.cutoffs.iloc[::-1],
                      dates=view.dates.iloc[::-1], labels=np.full_like(view.labels, np.nan),
                      supported=~view.supported, allowed=~view.allowed)
    result = m.replay(cases, changed)
    for key, values in result.items():
        np.testing.assert_array_equal(values, full[key][:len(view.rows)][::-1])


def test_unknown_delay_and_displaced_publication_fail_closed():
    cases = history()
    view = prepare(cases)
    with pytest.raises(StudyError, match="delay"):
        m.replay(cases, view, late=2)
    with pytest.raises(StudyError, match="schedule"):
        m.replay(cases, replace(view, cutoffs=view.cutoffs - pd.Timedelta(days=1)))
