"""Synthetic clocks, selection, service support and direct decision scoring for O2."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from b311.closure import NOT_CLOSED, RESOLVED, TRANSFERRED
from b311.features import information_cutoff
from benchmarks.open_headline import prior, replay as r, synthetic
from benchmarks.request_signals import open_method, open_screens


@pytest.mark.parametrize("share,decision", [
    (0.0, r.UNUSUAL), (np.nextafter(0.2, 0), r.UNUSUAL), (0.2, r.UNUSUAL),
    (np.nextafter(0.2, 1), r.LONGER), (0.5, r.LONGER), (np.nextafter(0.5, 1), r.USUAL), (1.0, r.USUAL),
])
def test_exact_age_band_edges(share, decision):
    assert r.headline(share) == decision
    assert open_screens.primary_answer(share) == r.HEADLINES[decision]


@pytest.mark.parametrize("bad", [-1, np.nan, np.inf, 1.1])
def test_nonprobabilities_are_refused(bad):
    with pytest.raises(r.StudyGuard):
        r.headline(bad)


@pytest.mark.parametrize("left", [1, 2, 3])
@pytest.mark.parametrize("right", [1, 2, 3])
@pytest.mark.parametrize("still", [False, True])
def test_each_signed_pair_is_scored_as_two_threshold_decisions(left, right, still):
    def direct(code):
        return sum(t * (not still) if above else (1 - t) * still
                   for t, above in ((0.2, code >= r.LONGER), (0.5, code == r.USUAL)))
    a, b = r.loss([left, right], [still, still])
    assert a - b == pytest.approx(direct(left) - direct(right))


@pytest.mark.parametrize("prob", [0.0, 0.05, 0.2, 0.3, 0.5, 0.8, 1.0])
def test_true_band_is_a_minimizer_and_crossing_a_threshold_costs_its_distance(prob):
    expected = r.COST[1:] @ np.array([1 - prob, prob]) / 10
    assert expected[r.headline(prob) - 1] == pytest.approx(min(expected))
    assert expected[1] - expected[0] == pytest.approx(0.2 - prob)
    assert expected[2] - expected[1] == pytest.approx(0.5 - prob)


def test_refusal_never_becomes_a_zero_loss():
    with pytest.raises(r.StudyGuard):
        r.loss([r.ABSTAIN], [True])


def test_dst_uses_a_day_on_the_calendar_and_elapsed_time_for_age():
    t = pd.Timestamp("2026-11-01 12:00")
    filing, known = r.instants(t)
    assert filing.hour == 13 and known.hour == 12
    assert known.timestamp() - filing.timestamp() == 72 * 3600
    assert known.replace(tzinfo=None) - filing.replace(tzinfo=None) != r.AGE
    assert t.tz_localize(r.BOSTON) - (t - pd.DateOffset(days=1)).tz_localize(r.BOSTON) == pd.Timedelta(hours=25)
    assert len(r.calendar()) == 14 * 7 + 4


def test_calendar_detects_an_incorrect_publication_schedule(monkeypatch):
    monkeypatch.setattr(r, "information_cutoff", lambda x: information_cutoff(x) - pd.Timedelta(minutes=1))
    with pytest.raises(r.StudyGuard):
        r.calendar()


def test_latest_available_file_changes_at_local_noon():
    noon = pd.Timestamp("2026-11-01 12:00")
    previous, current = information_cutoff(pd.Series([noon - pd.Timedelta(seconds=1), noon]))
    assert previous == pd.Timestamp("2026-10-31 08:30") and current == pd.Timestamp("2026-11-01 08:30")


def test_local_noon_window_is_half_open_even_on_the_long_day():
    points = [r.START - pd.Timedelta(seconds=1), r.START, pd.Timestamp("2026-10-31 12:00"),
              pd.Timestamp("2026-11-01 11:59"), pd.Timestamp("2026-11-01 12:00"), r.STOP - pd.Timedelta(seconds=1), r.STOP]
    data = synthetic.projection([("Test", t, pd.NaT, NOT_CLOSED) for t in points])
    days = r.enrollment(data)
    assert list(days[:2]) == [-1, 0] and list(days[-2:]) == [97, -1]
    assert days[2] == days[3] == days[4] - 1
    data.loc[1, "opened_at_utc"] -= pd.Timedelta(seconds=1)
    with pytest.raises(r.StudyGuard):
        r.enrollment(data)


def test_closures_and_transfers_end_the_wait_on_the_boundary():
    at = pd.Timestamp("2026-10-31 14:00")
    end = (at.tz_localize(r.BOSTON).tz_convert("UTC") + r.AGE).tz_convert(r.BOSTON).tz_localize(None)
    rows = [("Test", at, end + pd.Timedelta(seconds=s), kind) for kind in (RESOLVED, TRANSFERRED) for s in (-1, 0, 1)]
    data = synthetic.projection(rows + [("Test", at, pd.NaT, NOT_CLOSED)])
    assert r.still_open(data).tolist() == [False, False, True, False, False, True, True]


def test_only_strictly_mature_services_enter_the_unweighted_count():
    cutoff = pd.Timestamp("2026-11-02 08:30")
    edge = cutoff.tz_localize(r.BOSTON).tz_convert("UTC") - r.AGE
    def local(d):
        return d.tz_convert(r.BOSTON).tz_localize(None)
    rows = []
    for d in (edge - pd.Timedelta(days=56, seconds=1), edge - pd.Timedelta(days=56),
              edge - pd.Timedelta(seconds=1), edge):
        rows.append(("Test", local(d), pd.NaT, NOT_CLOSED))
    history = synthetic.projection(rows)
    counts = r.recent_counts(history, cutoff)
    assert counts.loc["Test", "size"] == 2 and counts.loc["Test", "sum"] == 2


def make_catalog(data, noon):
    morning = noon.normalize() + pd.Timedelta(hours=8, minutes=30)
    earlier = r.known_history(data, morning)
    method = open_method.OpenMethod(open_method.build(earlier, morning))
    return r.service_catalog(earlier, morning, noon, method), earlier


def test_new_service_admission_and_active_restrictions_are_status_time_decisions():
    data = synthetic.history()
    current, _ = make_catalog(data, r.START)
    early, _ = make_catalog(data, r.START - pd.DateOffset(days=4))
    assert set(current) == {"Steady", "Newly eligible"} and set(early) == {"Steady"}
    assert current["Steady"][1] == r.LONGER
    for unavailable in ("Sparse", r.WITHHELD, "Unseen"):
        assert unavailable not in current


def test_future_perturbation_cannot_change_catalog_or_simple_denominator():
    data = synthetic.history()
    original, history = make_catalog(data, r.START)
    cutoff = r.START.normalize() + pd.Timedelta(hours=8, minutes=30)
    changed = data.copy()
    hidden = changed.closed_at.ge(cutoff)
    assert hidden.any()
    changed.loc[hidden, "closed_at"] = r.START + pd.Timedelta(days=10)
    changed.loc[hidden, "closed_at_utc"] = r.cutoff_to_utc(r.START + pd.Timedelta(days=10))
    changed.loc[hidden, "closure_class"] = TRANSFERRED
    additions = synthetic.projection([
        ("Future only", cutoff, pd.NaT, NOT_CLOSED),
        ("Steady", r.START, r.START + pd.Timedelta(minutes=3), RESOLVED),
    ])
    new, revised_history = make_catalog(pd.concat([changed, additions], ignore_index=True), r.START)
    pd.testing.assert_frame_equal(history, revised_history)
    assert original == new


def test_both_openings_and_exits_at_the_cutoff_are_hidden():
    cut = pd.Timestamp("2026-08-03 08:30")
    frame = synthetic.projection([
        ("Test", cut - pd.Timedelta(hours=2), cut, TRANSFERRED),
        ("Test", cut, pd.NaT, NOT_CLOSED),
    ])
    history = r.known_history(frame, cut)
    assert len(history) == 1 and history.closed_at.isna().all() and not history.is_closed.any()


def test_selection_on_survival_duplicate_positions_and_mismatched_abstention_fail():
    data = synthetic.projection([
        ("Test", r.START, pd.NaT, NOT_CLOSED),
        ("Test", r.START, r.START + pd.Timedelta(minutes=1), RESOLVED),
        ("Not seen", r.START, pd.NaT, NOT_CLOSED),
    ])
    catalog = {r.START: {"Test": (r.LONGER, r.USUAL)}, r.START - pd.DateOffset(days=4): {}}
    observed = r.assign(data, catalog)
    assert observed.y.tolist() == [True, False, True]
    assert observed.reviewed.tolist() == [r.LONGER, r.LONGER, 0]
    assert not observed.early_reviewed.any() and not observed.early_baseline.any()
    for positions in ([0, 2], [0, 0, 2], [1, 0, 2]):
        with pytest.raises(r.StudyGuard):
            r.assign(data, catalog, positions=positions)
    with pytest.raises(r.StudyGuard):
        replace(observed, baseline=np.zeros(3, dtype=int)).validate()


def test_the_prior_guard_reads_only_the_released_rule_and_phrases():
    # No previous score, selected threshold, headline, pause or peer assignment.
    guard = object.__new__(prior.EarlierMasks)
    guard.n = 3
    guard.positions = np.arange(3)
    guard.age = np.array([12, 48, 168])
    guard.service = np.array(["Test"] * 3)
    guard.still = np.ones(3, bool)
    guard.filed = pd.Series([r.START.tz_localize(r.BOSTON)] * 3)
    guard.known = guard.filed + pd.to_timedelta(guard.age, unit="h")
    guard.morning = pd.Series([r.START] * 3)
    guard.rule = np.zeros(3, int)
    guard.published = {key: np.zeros(3, bool) for key in prior.RELEASED}
    class Stub:
        def screen(self, service, filed, known):
            if known - filed == pd.Timedelta(hours=48):
                return {"rule": 8}
            return {"rule": 9, "weekly": "About 9 in 10" + prior.ENDING}
    guard.observe(r.START, Stub())
    assert guard.rule.tolist() == [9, 7, 9]
    assert guard.published[12, "About 9 in 10"].tolist() == [True, False, False]
    with pytest.raises(r.StudyGuard):
        guard.observe(r.START, Stub())
