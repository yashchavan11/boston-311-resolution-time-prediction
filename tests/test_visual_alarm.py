"""Independent verification of the input-only monitoring counterexample."""
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "benchmarks"), *sys.path]):
    import visual_alarm as v


class CheckIllustration(unittest.TestCase):
    def test_observed_law_and_opposite_consequences(self):
        a = v.worlds()
        self.assertEqual(a["stable"][0], a["hidden reversal"][0])
        self.assertEqual(a["visible reversal"][0], a["benign shift"][0])
        self.assertEqual(a["stable"][1], a["benign shift"][1])
        self.assertLess(v.excess("stable"), 0)
        self.assertGreater(v.excess("visible reversal"), 0)
        self.assertLess(v.excess("benign shift"), 0)
        self.assertEqual(v.excess("hidden reversal"), -F(89, 41) * v.excess("stable"))
        for world in a:
            self.assertEqual(v.excess(world, F(0)), 0)

    def test_direct_outcome_enumeration(self):
        # Integrate the two Brier losses over the Bernoulli labels without
        # using the expanded paired-loss formula from the calculation.
        def risk(pred, chance):
            return chance * (1 - pred)**2 + (1 - chance) * pred**2

        stable = v.worlds()["stable"][1]
        for name, (rate, current) in v.worlds().items():
            for intercept in (F(52, 100), F(65, 100), F(78, 100)):
                for w in (F(1, 3), F(1)):
                    base = intercept - F(34, 100) * F(41, 65)
                    total = F(0)
                    for p, past, now in zip((1-rate, rate), stable, current):
                        pred = (1-w) * base + w * (intercept - F(34, 100) * past)
                        true = intercept - F(34, 100) * now
                        total += p * (risk(pred, true) - risk(base, true))
                    self.assertEqual(total * F(5148, 10000), v.excess(name, w))

    def test_alarm_applies_to_subsequent_weeks(self):
        self.assertEqual(v.score("stable")[:3], v.score("hidden reversal")[:3])
        self.assertEqual(v.score("visible reversal")[:3], v.score("benign shift")[:3])
        self.assertAlmostEqual(v.score("stable")[0], .001842, places=6)
        self.assertAlmostEqual(v.score("visible reversal")[0], .999206, places=6)
        for chance, weeks in ((1., 1.), (0., 8.)):
            with patch.object(v, "weekly_alarm", return_value=chance):
                _, _, exposed, before, after = v.score("stable")
                self.assertEqual(exposed, weeks)
                self.assertEqual(after, before * weeks / 8)
