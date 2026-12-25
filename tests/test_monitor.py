"""Offline monitoring checks with a small independent Brier calculation."""
from contextlib import redirect_stdout
from io import StringIO
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "benchmarks"), *sys.path]):
    import monitor as m


class TestMonitoring(unittest.TestCase):
    def setUp(self):
        self.old = m.generated(False)
        self.new = m.generated(True)

    def test_aggregate_improves_while_fixed_mix_worsens_and_gaps_cancel(self):
        report = m.compare(self.old, self.new, 1)
        self.assertEqual(report["current_gaps"], {"pooled": [0.] * 3, "A": [.15] * 3, "B": [-.05] * 3})
        self.assertIn("check_service_A", report["flags"])
        self.assertNotIn("check_service_B", report["flags"])
        loss = report["mean_brier"]
        self.assertLess(loss["current"], loss["reference"])
        self.assertGreater(loss["current_at_reference_mix"], loss["reference"])
        shift = report["brier_change"]
        self.assertAlmostEqual(shift["observed"], shift["within_service"] + shift["mix"], places=6)
        self.assertAlmostEqual(shift["within_service"], (.15**2 + .05**2) / 2)
        self.assertEqual(report["coverage"], {"reference": .8, "current": .666667})

    def test_grouped_formula_matches_individual_binary_scores_at_every_horizon(self):
        errors = []
        for group in self.new:
            if group.observed_hours <= 168 or group.prediction is None:
                continue
            for event, n in enumerate(group.exits):
                # The last two groups never have a qualifying closure.
                for deadline, p in enumerate(group.prediction):
                    errors.extend([(p/100 - int(event <= deadline))**2] * n)
        reported = m.compare(self.old, self.new, 0)["mean_brier"]["current"]
        self.assertEqual(reported, round(math.fsum(errors) / len(errors), 6))

    def test_early_outcomes_cannot_bypass_exclusive_seven_day_maturity(self):
        report = m.compare(self.old, self.new, 1)
        for hours in (12, 24, 72, 167, 168):
            changed = [r._replace(observed_hours=hours, exits=None) if r.observed_hours == 168 else r
                       for r in self.new]
            self.assertEqual(m.compare(self.old, changed, 1), report)
        a, b = self.old[0], self.old[4]
        self.assertEqual(m.compare(self.old, [a._replace(observed_hours=168), b], 1),
                         {"decision": "withhold_metrics"})
        self.assertEqual(m.compare(self.old, [a._replace(observed_hours=169), b], 1)["decision"], "no_flag")

    def test_source_gates_precede_measurement(self):
        for age in (None, -1, True, "12", float("inf"), float("nan"), 36, 60):
            self.assertEqual(m.compare(None, None, age), {"decision": "withhold_numbers"})
        self.assertEqual(m.compare(self.old, self.old, math.nextafter(36., 0))["decision"], "no_flag")

    def test_a_changed_mix_on_its_own_is_not_a_service_error(self):
        rows = [self.old[0], self.old[4]]
        self.assertEqual(m.compare(rows, rows[::-1], 0)["flags"], [])
        larger = rows[1]._replace(n=3000, exits=tuple(3*k for k in rows[1].exits))
        shifted = m.compare(rows, [rows[0], larger], 0)
        self.assertEqual(shifted["flags"], ["mix_change"])
        self.assertEqual(shifted["brier_change"]["within_service"], 0.)
        self.assertEqual(shifted["mix_total_variation"], .25)

    def test_service_flag_is_inclusive_and_uses_any_one_horizon(self):
        a, b = self.old[0], self.old[4]
        for day_three, expected in ((49, []), (50, ["check_service_A"]), (30, ["check_service_A"])):
            revised = a._replace(prediction=(20, day_three, 60))
            self.assertEqual(m.compare([a, b], [revised, b], 0)["flags"], expected)

    def test_unsafe_intervals_small_complements_and_unmatched_services_withhold_the_whole_panel(self):
        a, b = self.old[0], self.old[4]
        for current in ([a], [a, b, b], [a, b, m.Batch("A", 10, 300, None)],
                        [a._replace(exits=(200, 10, 190, 200, 400)), b],
                        [a._replace(exits=(300, 300, 390, 0, 10)), b],
                        [a._replace(exits=None), b], [a._replace(exits=(300,) * 5), b],
                        [a._replace(prediction=(40, 35, 50)), b], [a._replace(service="untrusted"), b]):
            self.assertEqual(m.compare(self.old, current, 0), {"decision": "withhold_metrics"})

    def test_cli_is_repeatable_and_does_not_accept_or_echo_inputs(self):
        self.assertEqual(m.run(), m.run())
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(m.main(["--verify"]), 0)
            self.assertEqual(m.main(["--input", "private"]), 2)
            changed = m.run()
            changed["fresh"]["unexpected"] = "private"
            with patch.object(m, "run", return_value=changed):
                self.assertEqual(m.main(["--verify"]), 1)
        self.assertNotIn("private", output.getvalue())


if __name__ == "__main__":
    unittest.main()
