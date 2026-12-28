"""Offline checks for the optional picture experiment. No measurement seeds."""
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "benchmarks"), *sys.path]):
    import visual_increment as v


TEST_SEED = 42997


class CheckWeights(unittest.TestCase):
    def test_closed_form_matches_direct_minimax_on_feasible_trajectories(self):
        # The last request has crossing corrections. Choosing its least
        # favorable label separately at every horizon would be inadmissible.
        p = np.tile([.21, .43, .73], (101, 1))
        q = np.tile([.15, .54, .78], (101, 1))
        q[-1] = [.31, .39, .83]
        y = np.tile([0., 1., 1.], (101, 1))
        y[:44] = [0., 0., 1.]
        y[-1] = np.nan
        ordinary, robust = v.weights(p, q, y, np.ones(len(y), dtype=bool))
        self.assertTrue(0 < robust < ordinary < 1)

        def loss(w, target):
            fitted = (1 - w) * p + w * q
            return (((fitted - target)**2 - (p - target)**2).mean(1)).sum() + w**2

        alternatives = [np.vstack([y[:-1], row]) for row in ((0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1))]
        def worst(w):
            return max(loss(w, target) for target in alternatives)

        self.assertLess(worst(robust), worst(ordinary))
        self.assertLess(worst(robust), worst(0.))
        step = 1.e-5
        self.assertAlmostEqual((worst(robust + step) - worst(robust - step)) / (2 * step), 0., places=7)
        fully_known = alternatives[1]
        pair = v.weights(p, q, fully_known, np.ones(len(y), bool))
        self.assertEqual(pair[0], pair[1])

    def test_no_benefit_no_data_and_exact_cutoff(self):
        p = np.tile([.2, .4, .6], (100, 1))
        q = p + .1
        has = np.ones(100, dtype=bool)
        y = np.ones_like(q)
        self.assertGreater(v.weights(p, q, y, has)[1], 0.)
        np.testing.assert_array_equal(v.weights(p, p, y, has), [0., 0.])
        np.testing.assert_array_equal(v.weights(p, q, 1-y, has), [0., 0.])
        y[0] = np.nan
        np.testing.assert_array_equal(v.weights(p, q, y, has), [0., 0.])
        y[0, 1] = 1.
        with self.assertRaises(ValueError):
            v.weights(p, q, y, has)
        with self.assertRaises(ValueError):
            v.weights(p, q, np.ones_like(p), ~has)

    def test_cumulative_rate_shrinkage_by_hand(self):
        context = np.array([0, 0, 1, 0, 0])
        code = np.array([0, 1, -1, 1, -1])
        y = np.array([[1., 1., 1.], [0., 0., 1.], [0., 0., 0.], [np.nan]*3, [np.nan]*3])
        train = np.arange(len(code)) < 3
        p, q = v.estimate(context, code, y, train, ~train)
        pooled = np.array([1., 1., 2.]) / 3
        prior = (np.array([1., 1., 2.]) + 12 * pooled) / 14
        np.testing.assert_allclose(p, [prior, pooled])
        np.testing.assert_allclose(q[0], (np.array([0., 0., 1.]) + 12 * prior) / 13)
        np.testing.assert_array_equal(q[1], p[1])


class CheckPopulation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pop = v.generate(TEST_SEED)

    def test_timing_unusable_and_repeated_incident(self):
        ids = np.array([0, 1, 2, 3, 4, 0])
        opened = np.array([10, 10, 10, 10, 10, 10 + 9 * 1440])
        arrived = opened + [-1, 5, 6, 4, 5, 5]
        ok = np.array([True, True, True, False, True, True])
        tiles = np.zeros((len(ids), 8, 8), dtype=np.uint8)
        tiles[:, :2, :2] = 220
        tiles[4:, :4, :4] = 220
        expected = [-1, 0, -1, -1, 1]
        np.testing.assert_array_equal(v.first_image(ids, opened, arrived, ok, tiles), expected)
        # Corrupting hidden material cannot change any first filing.
        tiles[[0, 2, 3, 5]] = 255
        np.testing.assert_array_equal(v.first_image(ids, opened, arrived, ok, tiles), expected)
        opened[-1] = opened[0]
        with self.assertRaises(ValueError):
            v.first_image(ids, opened, arrived, ok, tiles)

    def test_world_pairing_and_outage(self):
        self.assertNotIn(TEST_SEED, v.SEEDS)
        h = v.observe(self.pop, "stable")
        for world in v.WORLDS:
            other = v.observe(self.pop, world)
            np.testing.assert_array_equal(h.opened, other.opened)
            np.testing.assert_array_equal(h.context, other.context)
            if world != "selective loss":
                np.testing.assert_array_equal(h.outcome, other.outcome)
            if world != "outage":
                np.testing.assert_array_equal(h.image < 0, other.image < 0)
        scores = v.replicate(TEST_SEED)
        np.testing.assert_array_equal(scores[0], scores[-1])
        outage = scores[v.WORLDS.index("outage")]
        self.assertEqual(outage[4], 0.)
        np.testing.assert_allclose(outage[:4], outage[0], rtol=0., atol=1.e-14)

    def test_early_exit_and_hidden_label_invariance(self):
        h = v.observe(self.pop, "stable")
        base, weights = v.walk(h)
        y = h.outcome.copy()
        y[h.opened >= v.TEST * v.WEEK] = [1., 1., 1.]
        changed, reweighted = v.walk(replace(h, outcome=y))
        # Test week 16 is still immature at the start of week 17.
        np.testing.assert_array_equal(base[:2 * 7 * 64], changed[:2 * 7 * 64])
        np.testing.assert_array_equal(weights[:2], reweighted[:2])
        self.assertTrue(np.any(base[2 * 7 * 64:] != changed[2 * 7 * 64:]))
        hidden = np.isnan(h.outcome[:, 0])
        truth = self.pop.truth.copy()
        truth[hidden] = 1 - truth[hidden, ::-1]
        new = v.observe(replace(self.pop, truth=truth), "stable")
        np.testing.assert_array_equal(new.outcome, h.outcome)
        np.testing.assert_array_equal(v.walk(new)[0], base)

    def test_missing_order_and_invalid_cli_are_refused(self):
        h = v.observe(self.pop, "stable")
        with self.assertRaises(ValueError):
            v.walk(replace(h, opened=h.opened[::-1]))
        with self.assertRaises(ValueError):
            v.summary(np.full((32, 6, 7), np.nan))
        with patch.object(v, "evaluate", side_effect=AssertionError), redirect_stdout(StringIO()) as output:
            self.assertEqual(v.main(["--input", "private"]), 2)
        self.assertNotIn("private", output.getvalue())


if __name__ == "__main__":
    unittest.main()
