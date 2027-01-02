"""Boundary and counterexample checks for a generated historical comparison."""

from dataclasses import replace
from datetime import datetime, timedelta
import unittest

from b311.resident_lab.deadlines import select
from benchmarks.service.wait_comparison import (
    BOSTON, CUTOFF, DAY, UTC, Report, compare, current_day, invented, wilson,
)


EPS = timedelta(microseconds=1)
PERSIST = [(0, 4, 3, 18)] * 2 + [(0, 5, 3, 17)] * 2
UNUSUAL = [(15, 0, 0, 2)] * 4 + [(14, 0, 0, 2)] * 2


def score(rows, day=7, *, cutoff=CUTOFF):
    return compare(rows, cutoff, day, full_history=True)


class WaitComparison(unittest.TestCase):
    def test_weekly_number_is_never_clipped_to_the_cap(self):
        def choose(p):
            return select((0., 0., p), (False, False, True), 7 * 86400)

        self.assertIsNone(choose(.04999))
        self.assertEqual(choose(.05).tenth, 1)
        self.assertEqual(choose(.34999).tenth, 3)
        self.assertIsNone(choose(.35))

    def test_two_sided_wilson_limits_change_both_decisions_on_one_case(self):
        self.assertAlmostEqual(wilson(70, 100)[0], .604151453666536, places=12)
        self.assertAlmostEqual(wilson(69, 100)[0], .5937394428051085, places=12)
        self.assertAlmostEqual(wilson(12, 100)[1], .1981209942671117, places=12)
        self.assertAlmostEqual(wilson(13, 100)[1], .20980351440076175, places=12)
        self.assertTrue(score(invented(PERSIST)).similar.passes)
        self.assertFalse(score(invented([(0, 5, 3, 17), *PERSIST[1:]])).similar.passes)
        self.assertTrue(score(invented(UNUSUAL)).longer.passes)
        self.assertFalse(score(invented([(14, 0, 0, 3), *UNUSUAL[1:]])).longer.passes)

    def test_competing_exits_leave_the_queue_without_becoming_qualifying_closures(self):
        rows = invented(PERSIST)
        seen = score(rows).similar
        self.assertEqual((seen.still_open, seen.known_exits, seen.competing_exits), (70, 30, 12))
        self.assertEqual(seen.known_exits - seen.competing_exits, 18)
        self.assertEqual(score([replace(r, competing=False) for r in rows]).similar,
                         replace(seen, competing_exits=0))
        self.assertTrue(score(invented([(0, 0, 3, 22)] * 4)).similar.passes)

    def test_upper_and_lower_edges_are_strict_and_a_late_exit_is_ambiguous(self):
        opened = CUTOFF - 42 * DAY
        ages = [7 * DAY, 8 * DAY, 8 * DAY + EPS, 14 * DAY, 14 * DAY + EPS, 15 * DAY, 15 * DAY + EPS]
        rows = [Report(opened, opened + t) for t in ages] + [Report(opened)]
        r = score(rows)
        self.assertEqual((r.similar.at_start, r.similar.through_band), (7, 6))
        self.assertEqual((r.similar.known_exits, r.similar.still_open), (2, 2))
        self.assertEqual((r.longer.total, r.longer.at_start, r.longer.through_band), (8, 7, 6))

    def test_every_instant_in_the_band_is_bounded_even_as_the_risk_set_changes(self):
        opened = CUTOFF - 42 * DAY
        ages = [6 * DAY, 7 * DAY + EPS, 8 * DAY, 11 * DAY, 14 * DAY + EPS, 15 * DAY, 20 * DAY]
        rows = [Report(opened, opened + t) for t in ages]
        r = score(rows).similar
        for age in (7 * DAY, 7 * DAY + EPS, 7.5 * DAY, 8 * DAY - EPS):
            risk = sum(t > age for t in ages)
            still = sum(t > age + 7 * DAY for t in ages)
            self.assertGreaterEqual(still * r.at_start, r.still_open * risk)
            self.assertGreaterEqual(risk - still, r.known_exits)

    def test_different_maturity_clocks_do_not_include_cutoff_ties(self):
        rows = [Report(CUTOFF - days * DAY - extra) for days in (8, 15) for extra in (timedelta(0), EPS)]
        r = score(rows)
        self.assertEqual((r.longer.total, r.similar.at_start), (3, 1))
        more = rows + [Report(CUTOFF), Report(CUTOFF + DAY)]
        self.assertEqual(r, score(more[::-1]))
        self.assertEqual(r, score([replace(x, exited=CUTOFF + DAY) for x in rows]))

    def test_absolute_support_and_coverage_in_opening_weeks(self):
        self.assertFalse(score(invented(PERSIST)[:-1]).similar.passes)
        self.assertFalse(score(invented(UNUSUAL)[:-1]).longer.passes)
        self.assertFalse(score(invented([(0, 2, 0, 23)] * 4)).similar.passes)
        four = [(0, 9, 0, 21)] * 3 + [(0, 3, 0, 7)]
        weak = score(invented(four)).similar
        self.assertEqual((weak.through_band, weak.still_open, weak.weeks), (100, 70, 3))
        self.assertFalse(weak.passes)
        self.assertTrue(score(invented(four) + [invented(four)[-1]]).similar.passes)
        tail = score(invented([(18, 0, 0, 2)] * 5)).longer
        self.assertEqual((tail.total, tail.through_band, tail.weeks), (100, 10, 5))
        self.assertFalse(tail.passes)

    def test_longer_wait_counts_weeks_and_survivors_independently(self):
        five = score(invented([(18, 0, 0, 2)] * 4 + [(16, 0, 0, 4)])).longer
        self.assertEqual((five.total, five.through_band, five.weeks), (100, 12, 5))
        self.assertLess(five.upper, .20)
        self.assertFalse(five.passes)
        rows = invented(UNUSUAL)
        for i in (-1, -2):
            rows[i] = replace(rows[i], exited=rows[i].opened + 8 * DAY, competing=True)
        band = score(rows).longer
        self.assertEqual((band.at_start, band.through_band, band.weeks), (12, 10, 6))
        self.assertFalse(band.passes)
        extra = invented([(88, 0, 0, 12)], oldest=91)
        scarce_recent = score(rows + extra).longer
        self.assertEqual((scarce_recent.through_band, scarce_recent.recent_through_band), (22, 10))
        self.assertFalse(scarce_recent.passes)

    def test_an_early_transfer_is_an_exit_in_the_original_filing_population(self):
        rows = invented(UNUSUAL)
        converted = [replace(row, competing=True) if row.exited is not None else row for row in rows]
        self.assertEqual(score(converted).longer, score(rows).longer)
        self.assertTrue(score(converted).longer.passes)

    def test_a_strong_opening_week_cannot_hide_a_weak_remainder(self):
        a = score(invented([(0, 0, 0, 60)] + [(0, 9, 0, 11)] * 3)).similar
        self.assertGreater(a.lower, .60)
        self.assertEqual(a.weakest_week_removed, .55)
        self.assertFalse(a.passes)
        b = score(invented([(200, 0, 0, 0)] + [(30, 0, 0, 10)] * 5)).longer
        self.assertLess(b.upper, .20)
        self.assertEqual(b.highest_week_removed, .25)
        self.assertFalse(b.passes)

    def test_recent_window_is_based_on_the_day_band_end_and_includes_its_start(self):
        rows = invented(UNUSUAL)
        edge = CUTOFF - (56 + 8) * DAY
        for delta, count, expected in [(timedelta(0), 100, True), (EPS, 99, False)]:
            rows[0] = Report(edge - delta, edge - delta + DAY)
            summary = score(rows).longer
            self.assertEqual((summary.total, summary.recent, summary.passes), (100, count, expected))

    def test_recent_fraction_of_exactly_one_quarter_fails(self):
        earlier = invented([(100, 0, 0, 0)] * 2, oldest=84)
        rows = earlier + invented([(15, 0, 0, 5)] * 5)
        b = score(rows).longer
        self.assertEqual((b.recent, b.recent_at_start), (100, 25))
        self.assertLess(b.highest_week_removed, .25)
        self.assertFalse(b.passes)
        rows[-1] = replace(rows[-1], exited=rows[-1].opened + DAY)
        self.assertTrue(score(rows).longer.passes)

    def test_readiness_uses_local_midnight_then_42_elapsed_days(self):
        filed = datetime(2027, 2, 13, 15, tzinfo=BOSTON)
        rows = [Report(filed)] * 20
        limit = datetime(2027, 2, 14, tzinfo=BOSTON).astimezone(UTC) + 42 * DAY
        self.assertEqual(limit.astimezone(BOSTON).hour, 1)
        self.assertFalse(score(rows, cutoff=limit - EPS).available)
        self.assertTrue(score(rows, cutoff=limit).available)
        self.assertFalse(compare(rows, limit, 7, full_history=False).available)
        self.assertFalse(score(rows[:-1], cutoff=limit).available)

    def test_calendar_week_grouping_uses_boston_midnight(self):
        sunday = datetime(2027, 7, 18, 23, 30, tzinfo=BOSTON).astimezone(UTC)
        monday = sunday + timedelta(hours=1)
        self.assertEqual(sunday.weekday(), monday.weekday())
        rows = [Report(sunday)] * 11 + [Report(monday)] * 11
        self.assertEqual((score(rows).similar.weeks, score(rows).longer.weeks), (2, 2))

    def test_rollover_at_observation_expiry_at_band_boundary_and_at_day_thirty(self):
        filed = datetime(2027, 3, 9, 13, 41, 55, 340000, tzinfo=UTC)
        check = filed + 7 * DAY
        self.assertIsNone(current_day(filed, check - EPS, check))
        self.assertEqual(current_day(filed, check, check + timedelta(seconds=89)), 7)
        self.assertIsNone(current_day(filed, check, check + timedelta(seconds=90)))
        end = filed + 8 * DAY
        self.assertIsNone(current_day(filed, end - EPS, end))
        self.assertEqual(current_day(filed, end, end), 8)
        month = filed + 30 * DAY
        self.assertEqual(current_day(filed, month - EPS, month - EPS), 29)
        self.assertIsNone(current_day(filed, month, month))

    def test_numerical_priority_then_similar_wait_then_longer_wait_then_guidance(self):
        # Most reports exited early. Most of the small remaining group are still open later.
        groups = [*PERSIST, (400, 0, 0, 0), (400, 0, 0, 0)]
        evidence = score(invented(groups))
        self.assertTrue(evidence.similar.passes and evidence.longer.passes)
        self.assertEqual(evidence.answer("ready", 7), "numerical forecast")
        self.assertEqual(evidence.answer("limited", 7), "still open a week later")
        self.assertEqual(evidence.answer("unavailable", 7), "guidance only")
        self.assertEqual(evidence.answer("limited", 8), "outside this band")
        self.assertEqual(replace(evidence, available=False).answer("limited", 7), "guidance only")
        self.assertEqual(score(invented(UNUSUAL)).answer("limited", 7), "longer than usual")
        self.assertEqual(score([]).answer("limited", 7), "guidance only")

    def test_bad_inputs_refuse(self):
        with self.assertRaises(ValueError):
            Report(CUTOFF, CUTOFF - EPS)
        with self.assertRaises(ValueError):
            Report(CUTOFF, competing=True)
        with self.assertRaises(ValueError):
            Report(CUTOFF.replace(tzinfo=None))
        for day in (6, 30, 7.0, True):
            with self.assertRaises(ValueError):
                score([], day)
        with self.assertRaises(ValueError):
            wilson(11, 10)
