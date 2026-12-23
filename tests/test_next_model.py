"""Tests for the next-model research code: the fast replay of counting curves, and the score decomposition.

The replay exists so that years of mornings can be compared in seconds. It
is only worth having if it gives exactly what the release code gives when
that code is run morning by morning on the as-of view. That is what the
first tests check, on made-up cases.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b311.adapters import adapt_new_system
from b311.asof import as_of, cutoff_to_utc
from b311.experiments import decay_weights, prepare
from b311.models import EmpiricalCurve, PriorCurve, bin_counts
from b311.raw_schema import NEW_SYSTEM_COLUMNS
from b311.target import CLOSED, COMPETING, STILL_OPEN, outcome_frame
from benchmarks.next_model.common import ReservedDataFound, assert_development_only, murphy
from benchmarks.next_model.tracking import (
    DAY_NS, N_BINS, CountingReplay, Counts, counts_at, curves, cutoffs_ns, group_chances, overall_chances, scaled_start, utc_ns, wall_days,
)
from benchmarks.next_model.little_history import BLOCKS, METHODS, made_new, one_group, pooled_by_group, starting_points, usual_group, window_counts
from benchmarks.next_model.little_history_legacy import STRETCHES, carry_over, log_speeds
from tests.test_adapters import new_row, write_csv
from tests.test_target_and_features import history_rows, stamp

T = pd.Timestamp
END = T("2026-10-19 00:00")
ORIGIN = T("2026-01-01")
MORNINGS = [T("2026-06-20 08:30"), T("2026-07-15 08:30"), T("2026-08-30 08:30"), T("2026-10-18 08:30")]


@pytest.fixture(scope="module")
def prep(tmp_path_factory):
    """Two made-up services over four and a half months: one with slow, handed-off and never-closed cases, one that closes within hours."""
    rows = history_rows(start="2026-06-01 10:00:00", days=139)
    start = T("2026-06-01")
    for d in range(139):
        for i in range(5):
            opened = start + pd.Timedelta(days=d, hours=9, minutes=30 + 70 * i)
            closed = opened + pd.Timedelta(hours=3 + i) if (d + i) % 7 else None
            rows.append(new_row(f"BCS-{80000 + d * 5 + i:08d}", stamp(opened), stamp(closed) if closed is not None else "",
                                service_name="Needle Pickup", case_topic="Needle Pickup", neighborhood="Roxbury"))
    cases, _ = adapt_new_system(write_csv(tmp_path_factory.mktemp("replay") / "new.csv", NEW_SYSTEM_COLUMNS, rows))
    return prepare(as_of(cases, END).reset_index(drop=True), development_end=END)


@pytest.fixture(scope="module")
def replay(prep):
    service = prep.cases["service_raw"].astype("object")
    names = sorted(service.unique())
    codes = service.map({name: i for i, name in enumerate(names)}).to_numpy()
    engine = CountingReplay(utc_ns(prep.cases["opened_at_utc"]), prep.outcomes["time_days"].to_numpy(), prep.outcomes["state"].to_numpy(), codes,
                            n_groups=len(names), ended_ns=utc_ns(prep.cases["closed_at_utc"]), weight_days=wall_days(prep.cases["opened_at"], ORIGIN))
    return engine, names


def release_counts(prep, morning, half_life=None):
    """What the release code counts on the as-of view at one morning."""
    before = prep.cases["opened_at"] < morning
    then = as_of(prep.cases[before], morning)
    outcomes = outcome_frame(then, morning).reset_index(drop=True)
    weights = decay_weights(then["opened_at"], morning, half_life) if half_life else None
    features = pd.DataFrame({"service": then["service_raw"].astype("object").to_numpy()})
    return features, outcomes, weights


def mornings_as_days(mornings):
    """The mornings as exact moments on the UTC timeline, and as wall-clock days for the age of a case."""
    return cutoffs_ns(mornings), wall_days(mornings, ORIGIN)


class TestReplayEqualsTheReleaseCode:
    @pytest.mark.parametrize("half_life", [None, 14.0, 60.0])
    def test_counts_at_each_morning(self, prep, replay, half_life):
        engine, names = replay
        utc, wall = mornings_as_days(MORNINGS)
        counts = engine.counts(utc, half_life, weight_mornings=wall)
        for k, morning in enumerate(MORNINGS):
            features, outcomes, weights = release_counts(prep, morning, half_life)
            theirs = bin_counts(outcomes, features["service"].to_numpy(), weights)
            for g, name in enumerate(names):
                table = theirs.loc[name].reindex(range(N_BINS)).fillna(0.0)
                assert np.allclose(counts.at_risk[k, g], table["at_risk"].to_numpy(), rtol=1e-9, atol=1e-9), (morning, name)
                assert np.allclose(counts.closed[k, g], table["closed"].to_numpy(), rtol=1e-9, atol=1e-9)
                assert np.allclose(counts.competing[k, g], table["competing"].to_numpy(), rtol=1e-9, atol=1e-9)
            assert counts.competing[k].sum() > 0 and counts.closed[k].sum() > 0

    @pytest.mark.parametrize("half_life", [None, 28.0])
    def test_curves_equal_the_reference_model(self, prep, replay, half_life):
        engine, names = replay
        utc, wall = mornings_as_days(MORNINGS)
        closed, competing = group_chances(engine.counts(utc, half_life, weight_mornings=wall), prior_cases=20.0)
        mine = curves(closed, competing)
        for k, morning in enumerate(MORNINGS):
            features, outcomes, weights = release_counts(prep, morning, half_life)
            model = EmpiricalCurve(group_column="service").fit(features, outcomes, weights)
            theirs = model.predict_cif(pd.DataFrame({"service": names}))
            assert np.allclose(mine[k], theirs, atol=1e-10), morning

    def test_recent_counts_pulled_toward_the_long_run_curve_equal_the_release_building_blocks(self, prep, replay):
        engine, names = replay
        utc, wall = mornings_as_days(MORNINGS)
        long_run = group_chances(engine.counts(utc, None), prior_cases=20.0)
        recent = engine.counts(utc, 14.0, weight_mornings=wall)
        mine = curves(*group_chances(recent, prior_cases=200.0, toward=long_run))
        for k, morning in enumerate(MORNINGS):
            features, outcomes, _ = release_counts(prep, morning)
            base = EmpiricalCurve(group_column="service").fit(features, outcomes)
            weights = decay_weights(as_of(prep.cases[prep.cases["opened_at"] < morning], morning)["opened_at"], morning, 14.0)
            model = PriorCurve(base.hazards_closed, base.hazards_competing, prior_cases=200.0).fit(features, outcomes, weights)
            assert np.allclose(mine[k], model.predict_cif(pd.DataFrame({"service": names})), atol=1e-10), morning

    def test_nothing_recorded_after_a_morning_changes_the_counts_at_that_morning(self, prep, replay):
        engine, names = replay
        utc, wall = mornings_as_days(MORNINGS[:2])
        before = engine.counts(utc, 14.0, weight_mornings=wall)
        # Rewrite every case that was open at the second morning: it now closes a minute later. And drop every later case.
        cut = int(cutoffs_ns([MORNINGS[1]])[0])
        opened = utc_ns(prep.cases["opened_at_utc"])
        time = prep.outcomes["time_days"].to_numpy().copy(); state = prep.outcomes["state"].to_numpy().copy()
        ended = utc_ns(prep.cases["closed_at_utc"])
        open_then = (opened < cut) & ((state == STILL_OPEN) | (ended >= cut))
        ended[open_then] = cut + 60_000_000_000; time[open_then] = (ended[open_then] - opened[open_then]) / DAY_NS; state[open_then] = CLOSED
        keep = opened < cut
        service = prep.cases["service_raw"].astype("object")
        codes = service.map({name: i for i, name in enumerate(names)}).to_numpy()
        altered = CountingReplay(opened[keep], time[keep], state[keep], codes[keep], n_groups=len(names), ended_ns=ended[keep],
                                 weight_days=wall_days(prep.cases["opened_at"], ORIGIN)[keep])
        after = altered.counts(utc, 14.0, weight_mornings=wall)
        for a, b in ((before.at_risk, after.at_risk), (before.closed, after.closed), (before.competing, after.competing)):
            assert np.allclose(a, b, rtol=1e-12, atol=1e-12)

    def test_a_closure_exactly_at_the_morning_is_not_yet_known(self):
        # One case opened at day 0 and closed after exactly half a day. At the morning of day 0.5 it is still open; a nanosecond later it is closed.
        # The City records closures to the second and the cutoff is 08:30:00, so this happens in real data.
        half_day = DAY_NS // 2
        engine = CountingReplay(np.array([0]), np.array([0.5]), np.array([CLOSED]), np.array([0]), ended_ns=np.array([half_day]))
        at, later = engine.counts(np.array([half_day, half_day + 1])).closed.sum(axis=(1, 2))
        assert at == 0.0 and later == 1.0

    def test_a_case_that_reaches_the_end_of_an_interval_exactly_at_the_morning_has_got_through_it(self):
        engine = CountingReplay(np.array([0]), np.array([10.0]), np.array([STILL_OPEN]), np.array([0]))
        one_day = engine.counts(np.array([DAY_NS - 1, DAY_NS])).at_risk[:, 0, 5]          # interval 5 ends at one day
        assert one_day.tolist() == [0.0, 1.0]

    def test_a_closure_recorded_before_the_opening_counts_once_the_case_exists(self):
        engine = CountingReplay(np.array([DAY_NS]), np.array([0.0]), np.array([CLOSED]), np.array([0]), ended_ns=np.array([DAY_NS // 2]))
        before, after = engine.counts(np.array([DAY_NS, DAY_NS + 1])).closed.sum(axis=(1, 2))
        assert before == 0.0 and after == 1.0

    def test_weights_halve_with_each_half_life(self):
        engine = CountingReplay(np.array([0, 14 * DAY_NS]), np.array([100.0, 100.0]), np.array([STILL_OPEN, STILL_OPEN]), np.array([0, 0]))
        first_hour = engine.counts(np.array([28 * DAY_NS]), half_life=14.0).at_risk[0, 0, 0]
        assert first_hour == pytest.approx(0.25 + 0.5)


class TestOverallChances:
    def test_groups_with_no_cases_fall_back_to_the_overall_curve(self):
        engine = CountingReplay(np.array([0, 0, 0, 0]), np.array([0.01, 0.01, 50.0, 50.0]), np.array([CLOSED, CLOSED, STILL_OPEN, STILL_OPEN]),
                                np.array([0, 0, 0, 0]), n_groups=2)
        counts = engine.counts(np.array([60 * DAY_NS]))
        closed, competing = group_chances(counts, prior_cases=20.0)
        overall_closed, _ = overall_chances(counts)
        assert np.allclose(closed[0, 1], overall_closed[0]) and overall_closed[0, 0] == pytest.approx(0.5)
        assert curves(closed, competing)[0, 1, -1] == pytest.approx(0.5)


class TestScaledStart:
    """A young service is pulled toward the overall curve scaled to its own speed, not toward the overall curve as it is."""

    @staticmethod
    def counts(young_cases=400):
        # Two groups. The old one has cases in every interval and closes 10% of those at risk in each. The young one closes half as
        # often and has only been watched through the first six intervals (one day).
        at_risk = np.zeros((1, 2, N_BINS)); closed = np.zeros((1, 2, N_BINS))
        at_risk[0, 0, :] = 100000.0; closed[0, 0, :] = 10000.0
        at_risk[0, 1, :6] = float(young_cases); closed[0, 1, :6] = 0.05 * young_cases
        return Counts(at_risk, closed, np.zeros((1, 2, N_BINS)))

    def test_a_service_half_as_fast_is_assumed_half_as_fast_where_it_has_no_cases(self):
        counts = self.counts()
        start_closed, start_competing = scaled_start(counts, prior_events=5.0)
        assert np.allclose(start_closed[0, 0], 0.10, atol=0.002)                       # the old service is the overall curve, so it is not scaled
        assert np.allclose(start_closed[0, 1], 0.05, atol=0.003)                       # the young one starts from half the overall chances
        assert (start_competing == 0).all()
        plain, _ = group_chances(counts, 20.0)
        scaled, _ = group_chances(counts, 20.0, toward=(start_closed, start_competing))
        # Intervals the young service has not reached: the release rule says 10%, the scaled rule about 5%.
        assert np.allclose(plain[0, 1, 6:], 0.10, atol=0.002) and np.allclose(scaled[0, 1, 6:], 0.05, atol=0.003)
        # Intervals it has reached: both rules follow its own cases.
        assert np.allclose(plain[0, 1, :6], 0.05, atol=0.004) and np.allclose(scaled[0, 1, :6], 0.05, atol=0.002)

    def test_a_handful_of_cases_barely_moves_the_scale(self):
        # One case watched through six intervals: 0.6 closures expected at the overall chances, 0.3 seen.
        # With 5 closures of evidence for "average", the scale is (0.3 + 5) / (0.6 + 5) = 0.95.
        counts = self.counts(young_cases=1)
        start_closed, _ = scaled_start(counts, prior_events=5.0)
        assert start_closed[0, 1, 10] == pytest.approx(0.10 * 5.3 / 5.6, abs=0.001)

    def test_chances_never_add_up_to_more_than_one(self):
        at_risk = np.zeros((1, 2, N_BINS)); closed = np.zeros((1, 2, N_BINS)); competing = np.zeros((1, 2, N_BINS))
        at_risk[0, 0, :] = 1000.0; closed[0, 0, :] = 300.0; competing[0, 0, :] = 300.0
        at_risk[0, 1, :2] = 1000.0; closed[0, 1, :2] = 600.0; competing[0, 1, :2] = 390.0        # twice as fast as the other group in both ways
        start_closed, start_competing = scaled_start(Counts(at_risk, closed, competing), prior_events=1.0)
        assert (start_closed + start_competing <= 0.98 + 1e-9).all() and (start_closed >= 0).all()


    def test_any_curve_can_be_the_one_that_is_scaled(self):
        # The young group starts from a curve of its own choosing (a team's curve at 20% per interval), scaled to its speed.
        # It closed 5% per interval where it has cases, a quarter of that curve, so it starts from 5% everywhere.
        counts = self.counts()
        team = np.full((1, 2, N_BINS), 0.20)
        start_closed, start_competing = scaled_start(counts, prior_events=5.0, base=(team, np.zeros((1, 2, N_BINS))))
        assert np.allclose(start_closed[0, 1], 0.05, atol=0.003) and (start_competing == 0).all()
        # The same curve given once for all groups (mornings, intervals) is the same thing.
        again, _ = scaled_start(counts, prior_events=5.0, base=(team[:, 0, :], np.zeros((1, N_BINS))))
        assert np.allclose(again, start_closed)
        # With no curve given, the all-groups chances are scaled, as before.
        default, _ = scaled_start(counts, prior_events=5.0)
        explicit, _ = scaled_start(counts, prior_events=5.0, base=overall_chances(counts))
        assert np.allclose(default, explicit)


    def test_a_speed_of_its_own_for_each_stretch_of_intervals(self):
        # The young group has been watched for one day only: fast there (20% per interval against 10%), no cases later.
        counts = self.counts()
        counts.closed[0, 1, :6] = 0.20 * 400
        early = np.arange(N_BINS) < 8
        one_speed, _ = scaled_start(counts, prior_events=5.0)
        two_speeds, _ = scaled_start(counts, prior_events=5.0, blocks=[early, ~early])
        assert np.allclose(one_speed[0, 1, 8:], 0.20, atol=0.01)                        # one speed: twice as fast for ever
        assert np.allclose(two_speeds[0, 1, :8], 0.20, atol=0.01)                       # two speeds: twice as fast where it was seen to be,
        assert np.allclose(two_speeds[0, 1, 8:], 0.10, atol=0.001)                      # and the curve as it is where it was never seen
        # Once it has cases in the later stretch, that stretch follows them: half as fast there.
        counts.at_risk[0, 1, 8:] = 400.0; counts.closed[0, 1, 8:] = 0.05 * 400
        later, _ = scaled_start(counts, prior_events=5.0, blocks=[early, ~early])
        assert np.allclose(later[0, 1, 8:], 0.05, atol=0.01) and np.allclose(later[0, 1, :8], 0.20, atol=0.02)
        with pytest.raises(ValueError):
            scaled_start(counts, blocks=[early, early])


class TestCountingDirectly:
    """The slow counter and the replay are two independent ways to the same numbers."""

    def test_it_counts_what_the_replay_counts_at_every_morning(self, prep, replay):
        engine, names = replay
        service = prep.cases["service_raw"].astype("object").to_numpy()
        opened = utc_ns(prep.cases["opened_at_utc"]); ended = utc_ns(prep.cases["closed_at_utc"])
        time_days = prep.outcomes["time_days"].to_numpy(); state = prep.outcomes["state"].to_numpy()
        mornings = cutoffs_ns(MORNINGS)
        fast = engine.counts(mornings)
        assert fast.closed.sum() > 100 and fast.competing.sum() > 0                    # the made-up world has closures and hand-offs to count
        for m, morning in enumerate(mornings):
            for g, name in enumerate(names):
                of = service == name
                slow = counts_at(opened[of], time_days[of], state[of], int(morning), ended_ns=ended[of])
                for part in ("at_risk", "closed", "competing"):
                    assert np.array_equal(getattr(slow, part)[0, 0], getattr(fast, part)[m, g]), (name, MORNINGS[m], part)

    def test_a_closure_recorded_exactly_at_the_morning_is_not_known_yet(self):
        morning = 10 * DAY_NS
        opened = np.array([morning - 3 * 3_600_000_000_000]); closed_at = np.array([morning])
        then = counts_at(opened, np.array([0.125]), np.array([CLOSED]), morning, ended_ns=closed_at)
        assert then.closed.sum() == 0 and then.at_risk[0, 0, :2].tolist() == [1.0, 1.0]            # still open, and through the first two hours
        later = counts_at(opened, np.array([0.125]), np.array([CLOSED]), morning + 1, ended_ns=closed_at)
        assert later.closed[0, 0, 2] == 1.0 and later.at_risk[0, 0, :3].tolist() == [1.0, 1.0, 1.0]

    def test_a_case_opened_after_the_morning_does_not_exist(self):
        counts = counts_at(np.array([5 * DAY_NS, 20 * DAY_NS]), np.array([40.0, 40.0]), np.array([STILL_OPEN, STILL_OPEN]), 10 * DAY_NS)
        assert counts.at_risk[0, 0, 0] == 1.0 and counts.at_risk[0, 0].max() == 1.0


class TestLittleHistory:
    """A large service made to look new: what is visible, what is hidden, and what each starting point does with it."""

    def test_the_usual_team_is_the_most_common_one_among_cases_opened_before_the_morning(self):
        day = DAY_NS
        #            service 0: two cases with team a, then three with team b      service 1: unlabelled only     service 2: nothing before day 9
        labels = np.array(["a", "a", "b", "b", "b", "unknown", "unknown", "b"], dtype=object)
        service = np.array([0, 0, 0, 0, 0, 1, 1, 2])
        opened = np.array([1, 2, 4, 5, 6, 1, 2, 9]) * day
        usual, names = usual_group(labels, service, opened, np.array([0, 3, 5, 8, 10]) * day, n_services=3)
        assert names == ["a", "b"]
        assert usual[:, 0].tolist() == [-1, 0, 0, 1, 1]          # nothing yet, then a, a (2 against 1), then b (3 against 2)
        assert usual[:, 1].tolist() == [-1, -1, -1, -1, -1]      # cases without a label do not vote
        assert usual[:, 2].tolist() == [-1, -1, -1, -1, 1]

    def test_a_team_is_the_sum_of_the_services_it_usually_handles(self):
        counts = Counts(np.arange(2 * 3 * N_BINS, dtype="float64").reshape(2, 3, N_BINS), np.ones((2, 3, N_BINS)), np.zeros((2, 3, N_BINS)))
        usual = np.array([[0, 0, -1], [1, 0, 1]])
        pooled = pooled_by_group(counts, usual, n_groups=2)
        assert np.array_equal(pooled.at_risk[0, 0], counts.at_risk[0, 0] + counts.at_risk[0, 1]) and pooled.at_risk[0, 1].sum() == 0
        assert np.array_equal(pooled.at_risk[1, 1], counts.at_risk[1, 0] + counts.at_risk[1, 2]) and np.array_equal(pooled.closed[1, 0], counts.closed[1, 1])

    def test_only_the_cases_of_the_last_days_are_visible(self, prep, replay):
        engine, names = replay
        s = names.index("Needle Pickup")
        of = (prep.cases["service_raw"].astype("object") == "Needle Pickup").to_numpy()
        opened = utc_ns(prep.cases["opened_at_utc"])[of]; order = np.argsort(opened, kind="stable")
        arrays = (opened[order], prep.outcomes["time_days"].to_numpy()[of][order], prep.outcomes["state"].to_numpy()[of][order], utc_ns(prep.cases["closed_at_utc"])[of][order])
        mornings = cutoffs_ns(MORNINGS)
        everything = window_counts(*arrays, mornings, days=10_000)
        full = engine.counts(mornings)
        assert np.array_equal(everything[0], full.at_risk[:, s]) and np.array_equal(everything[1], full.closed[:, s]) and np.array_equal(everything[2], full.competing[:, s])
        week = window_counts(*arrays, mornings, days=7)
        assert (week[0][:, 0] <= 7 * 5).all() and (week[0][:, 0] > 0).all()                     # five cases a day: at most 35 in a week
        assert (week[0][:, -1] == 0).all()                                                       # nobody opened in the last week has been watched for 90 days
        assert (week[0] <= everything[0]).all()

    def test_with_nothing_hidden_the_released_rule_comes_back_and_hidden_cases_leave_every_pool(self, prep, replay):
        engine, names = replay
        s = names.index("Needle Pickup")
        full = engine.counts(cutoffs_ns(MORNINGS))
        everyone = Counts(*(part.sum(axis=1, keepdims=True) for part in (full.at_risk, full.closed, full.competing)))
        mine = (full.at_risk[:, s], full.closed[:, s], full.competing[:, s])
        whole = (everyone.at_risk[:, 0], everyone.closed[:, 0], everyone.competing[:, 0])
        shown = made_new(mine, mine, everyone, whole)
        assert set(shown) == set(METHODS)
        assert np.allclose(shown["release_start"], curves(*group_chances(full, 20.0))[:, s])
        # Hide every case of the service: it is then forecast from the others alone, whatever the starting point, and the others are the other service.
        nothing = tuple(np.zeros_like(part) for part in mine)
        hidden = made_new(nothing, mine, everyone, whole)
        other = 1 - s
        alone = curves(*overall_chances(Counts(full.at_risk[:, [other]], full.closed[:, [other]], full.competing[:, [other]])))
        for method in METHODS:
            assert np.allclose(hidden[method], alone), method

    def test_two_speeds_leave_the_later_intervals_alone_for_a_service_seen_for_a_day(self):
        # Everyone else closes 10% of those at risk in every interval. The new service closed 30% in each interval of its first day.
        at_risk = np.full((1, N_BINS), 50_000.0); closed = 0.10 * at_risk
        own_at_risk = np.zeros((1, N_BINS)); own_closed = np.zeros((1, N_BINS))
        own_at_risk[0, :6] = 300.0; own_closed[0, :6] = 90.0
        zero = np.zeros((1, N_BINS))
        everyone = one_group(at_risk + own_at_risk, closed + own_closed, zero)
        made = starting_points(one_group(own_at_risk, own_closed, zero), everyone, everyone)
        late = int(np.flatnonzero(BLOCKS[1])[0])
        step = lambda curve, j: (curve[0, j] - curve[0, j - 1]) / (1.0 - curve[0, j - 1])          # the chance of closing in interval j for a case still open
        assert step(made["scaled_start"], late + 2) == pytest.approx(0.30, abs=0.02)             # one speed: three times as fast for ever
        assert step(made["split_scaled"], late + 2) == pytest.approx(0.10, abs=0.005)            # two speeds: nothing is assumed about the later stretch
        assert step(made["release_start"], late + 2) == pytest.approx(0.10, abs=0.005)
        assert step(made["split_scaled"], 6) == pytest.approx(0.30, abs=0.02)                    # still within the first three days: the first-day speed applies


class TestSpeedCarryOver:
    @staticmethod
    def counts(speed_early, speed_late):
        groups = len(speed_early)
        at_risk = np.full((1, groups + 1, N_BINS), 10_000.0); closed = np.zeros((1, groups + 1, N_BINS))
        at_risk[0, groups] = 1e9; closed[0, groups] = 0.05 * 1e9                                   # one huge group fixes the all-groups chances at 5%
        early = STRETCHES["first day"]; late = ~early
        for g in range(groups):
            closed[0, g, early] = 0.05 * speed_early[g] * 10_000.0
            closed[0, g, late] = 0.05 * speed_late[g] * 10_000.0
        return Counts(at_risk, closed, np.zeros_like(closed))

    def test_a_speed_kept_for_ever_carries_over_in_full_and_an_unrelated_one_not_at_all(self):
        rng = np.random.default_rng(3)
        early = np.exp(rng.normal(0.0, 0.5, 40))
        names = [f"s{i}" for i in range(40)]
        kept = carry_over(log_speeds(self.counts(early, early), names + ["rest"], min_expected=30.0).loc[names], "made up")
        first = kept[kept["speed_measured_in"] == "first day"]
        assert len(first) == len(STRETCHES) - 1 and np.allclose(first["carried_over_slope"], 1.0, atol=0.02)
        unrelated = carry_over(log_speeds(self.counts(early, np.exp(rng.normal(0.0, 0.5, 40))), names + ["rest"], min_expected=30.0).loc[names], "made up")
        assert (unrelated[unrelated["speed_measured_in"] == "first day"]["carried_over_slope"].abs() < 0.4).all()
        opposite = carry_over(log_speeds(self.counts(early, 1.0 / early), names + ["rest"], min_expected=30.0).loc[names], "made up")
        assert np.allclose(opposite[opposite["speed_measured_in"] == "first day"]["carried_over_slope"], -1.0, atol=0.02)

    def test_a_speed_is_not_measured_where_too_few_closures_were_expected(self):
        counts = self.counts(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
        counts.at_risk[0, 0, :] = 10.0; counts.closed[0, 0, :] = 1.0                               # ten cases at 5%: half a closure expected per interval
        speeds = log_speeds(counts, ["tiny", "large", "rest"], min_expected=30.0)
        assert speeds.loc["tiny"].isna().all() and speeds.loc["large"].notna().all()


class TestScoreDecomposition:
    def test_the_three_parts_add_up_to_the_brier_score(self):
        rng = np.random.default_rng(0)
        p = rng.uniform(0, 1, 20000); y = (rng.uniform(0, 1, 20000) < p ** 1.3).astype(float)
        parts = murphy(p, y)
        assert parts["brier"] == pytest.approx(parts["uncertainty"] - parts["resolution"] + parts["reliability"] + parts["within_band"])
        assert abs(parts["within_band"]) < 0.002

    def test_a_calibrated_forecast_wastes_nothing_and_a_constant_one_earns_nothing(self):
        rng = np.random.default_rng(1)
        p = rng.choice([0.1, 0.5, 0.9], 60000); y = (rng.uniform(0, 1, 60000) < p).astype(float)
        assert murphy(p, y)["reliability"] < 1e-4 and murphy(p, y)["resolution"] > 0.05
        constant = murphy(np.full(60000, y.mean()), y)
        assert constant["resolution"] == pytest.approx(0.0, abs=1e-12) and constant["reliability"] == pytest.approx(0.0, abs=1e-12)

    def test_overconfidence_shows_as_wasted_score(self):
        rng = np.random.default_rng(2)
        truth = rng.uniform(0.2, 0.8, 60000); y = (rng.uniform(0, 1, 60000) < truth).astype(float)
        pushed = np.clip(0.5 + 2.0 * (truth - 0.5), 0.0, 1.0)             # the right order, stated too extremely
        assert murphy(pushed, y)["reliability"] > 10 * murphy(truth, y)["reliability"]


class TestDataRule:
    def test_a_table_with_anything_from_the_reserved_period_stops_the_run(self):
        assert_development_only(pd.DataFrame({"opened_at": [T("2026-11-22 23:59")], "closed_at": [T("2026-11-22 23:59:30")]}), "a table")
        for late in (pd.DataFrame({"opened_at": [T("2026-11-23 00:00")], "closed_at": [pd.NaT]}),
                     pd.DataFrame({"opened_at": [T("2026-11-20 09:00")], "closed_at": [T("2026-11-23 00:00")]})):
            with pytest.raises(ReservedDataFound):
                assert_development_only(late, "a table")
