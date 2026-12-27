"""Synthetic invariants and independent enumeration. Run with python -I -B test_lab.py."""
from dataclasses import replace
from itertools import product
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_lab  # establishes one-thread settings before numpy is imported
import numpy as np

import generator as gen
import hazards as hz
import settings as cfg
import study


def assert_equal(left, right):
    if not np.array_equal(left, right, equal_nan=True):
        raise AssertionError("Unexpected change in an in-memory panel")


def close(left, right, tol=1e-10):
    if not np.allclose(left, right, atol=tol, rtol=0):
        raise AssertionError("Numerical invariant failed")


class BoundaryChecks(unittest.TestCase):
    def test_preregistered_settings_and_disjoint_seeds(self):
        self.assertEqual(len(run_lab.commitment()), 64)
        self.assertEqual(len(set(cfg.CONFIRM)), 24)
        self.assertFalse(set(cfg.PILOT) & set(cfg.CONFIRM))
        self.assertNotIn(cfg.TEST_SEED, cfg.PILOT + cfg.CONFIRM)
        self.assertTrue(set(cfg.PRIMARY).issubset(cfg.CONTRASTS))

    def test_no_cli_for_inputs_or_arbitrary_seeds(self):
        for args in ([], ["unknown"], ["pilot", "input"], ["confirm", "extra"], ["--seed"]):
            with self.assertRaises(SystemExit):
                run_lab.main(args)

    def test_arrival_at_filing_counts_and_later_arrival_cannot_enter(self):
        step = np.array([6, 6, 6, 6])
        x = gen.Context(np.zeros_like(step), step, np.zeros_like(step))
        arrival = np.array([5, 6, 7, -1])
        material = gen.Material(np.ones((4, 4)), np.ones((4, 8, 8)), arrival, arrival)
        seen = gen.visible(x, material)
        assert_equal(seen.text, [True, True, False, False])
        assert_equal(seen.text, seen.image)
        self.assertTrue(np.all(seen.tiles[2:] == 0) and np.all(seen.glyphs[2:] == 0))

    def test_eligibility_is_common_even_for_early_exits(self):
        days = np.arange(16)
        assert_equal(study.training_rows(days, 12), np.arange(5))
        self.assertEqual(len(study.training_rows(days, cfg.MATURITY)), 0)

    def test_competing_exit_removes_risk_and_never_counts_as_closure(self):
        outcomes = np.array([[1, -1, -1], [2, -1, -1], [0, 1, -1], [0, 0, 1], [0, 0, 0]])
        assert_equal(gen.labels(outcomes), [[1, 1, 1], [0, 0, 0], [0, 1, 1], [0, 0, 1], [0, 0, 0]])
        for bad in ([[1, 2, -1]], [[2, -1, 1]], [[0, -1, -1]], [[3, -1, -1]]):
            with self.assertRaises(ValueError):
                gen.labels(np.array(bad))

    def test_cumulative_incidence_uses_survivor_mass(self):
        h = np.array([[[.6, .3, .1], [.7, .2, .1], [.3, .4, .3]]])
        close(gen.incidence(h), [[.3, .3 + .6 * .2, .3 + .6 * .2 + .6 * .7 * .4]])
        h[0, 1, 1] = 1.
        with self.assertRaises(ValueError):
            gen.incidence(h)

    def test_class_mass_and_soft_weights(self):
        events = np.array([[1, -1, -1], [0, 2, -1], [0, 0, 0]])
        q = np.tile([.5, .3, .2], (3, 3, 1))
        q[0] = np.nan
        eligible = np.array([False, True, True])
        target = hz.class_targets(events, q, eligible)
        close(target.sum(axis=2), events >= 0)
        close(target[0, 0], [0., 1., 0.])
        close(target[1, 1], [.25, .15, .6])
        close(target[1, 2], [0., 0., 0.])
        with self.assertRaises(ValueError):
            hz.class_targets(events, q, np.ones(3, dtype=bool))

    def test_grouped_likelihood_and_derivative_match_raw_design(self):
        x = np.array([[1., 0.], [1., 1.], [1., 0.], [0., 1.]])
        weights = np.array([[.1, .6, .3], [.3, .2, .5], [.8, .1, .1], [.4, .5, .1]])
        beta = np.array([.1, .6, .05, -.3])
        loss, gradient = hz.loss_and_gradient(beta, x, weights)
        design, y = hz.grouped(x, np.repeat(weights[:, None], 3, axis=1))
        other, grouped_gradient = hz.loss_and_gradient(beta, design, y[:, 0])
        close(loss, other)
        close(gradient, grouped_gradient)
        for j, bump in enumerate(np.eye(len(beta)) * 1e-5):
            plus = hz.loss_and_gradient(beta + bump, x, weights)[0]
            minus = hz.loss_and_gradient(beta - bump, x, weights)[0]
            close((plus - minus) / 2e-5, gradient[j], 1e-7)

    def test_crossfit_rejects_immature_missing_and_duplicate_teachers(self):
        h = cfg.FIRST_TEACHER
        days = np.arange(h + 2 * cfg.BLOCK)
        ledger = study.PastTeachers(days)
        prior, later = study.training_rows(days, h), study.test_rows(days, h)
        q = np.full((len(later), len(cfg.HORIZONS), 3), 1 / 3)
        with self.assertRaises(ValueError):
            ledger.add(h, np.append(prior, h - cfg.MATURITY), later, q, q)
        outer = h + cfg.BLOCK
        use = study.training_rows(days, outer)
        with self.assertRaises(ValueError):
            ledger.read(use, outer)
        ledger.add(h, prior, later, q, q)
        with self.assertRaises(ValueError):
            ledger.add(h, prior, later, q, q)
        first, second, eligible = ledger.read(use, outer)
        close(first[eligible], second[eligible])
        self.assertTrue(np.isnan(first[~eligible]).all())

    def test_aggregate_panels_require_every_filing_and_arm(self):
        n = (cfg.DAYS - cfg.FIRST_TEST) * cfg.PER_DAY
        truth = np.zeros((n, 3))
        p = np.tile([.2, .4, .6], (n, 1))
        panel = dict.fromkeys(cfg.ARMS, p)
        scores = study.score_panel(truth, p, panel)
        close(scores["both"]["brier"], (.04 + .16 + .36) / 3)
        close(scores["both"]["expected_brier"], (.16 + .24 + .24) / 3)
        for bad in (p[:-1], p[:, ::-1], np.full_like(p, np.nan)):
            with self.assertRaises(ValueError):
                study.score_panel(truth, p, {**panel, "structure": bad})
        with self.assertRaises(ValueError):
            study.score_panel(truth, p, {"structure": p})

    def test_replicate_summary_uses_pairs_and_prespecified_multiplicity(self):
        # Fabricated scalar losses exercise summary arithmetic only. No confirmation simulation.
        def record(seed, value):
            differences = {study.name(a, b): {"brier": value} for a, b in cfg.CONTRASTS}
            return {"seed": seed, "worlds": dict.fromkeys(cfg.WORLDS, {"paired": differences})}
        samples = [record(s, -.01 if i % 2 else .01) for i, s in enumerate(cfg.CONFIRM)]
        summary = study.summarize(samples, "confirm")
        primary = summary["selected"]["both_minus_flags"]
        secondary = summary["null"]["both_minus_flags"]
        close(primary["mean"], 0.)
        close(primary["mcse"], .01 / np.sqrt(len(samples) - 1))
        close(primary["confidence"], 1 - .05 / 3)
        self.assertGreater(primary["interval"][1], secondary["interval"][1])
        with self.assertRaises(ValueError):
            study.summarize(samples[:-1], "confirm")


class OracleChecks(unittest.TestCase):
    def test_enumerate_every_observation_for_one_context(self):
        # Independent scalar calculation for service 1, late weekend, low load.
        # Include unavailable channels exactly once instead of repeating hidden cue values.
        channels = [None, *product((0, 1), repeat=2)]
        possible = list(product(channels, repeat=2))
        n = len(possible)
        x = gen.Context(np.full(n, 6), np.full(n, 6 * cfg.SLOTS + 210), np.full(n, 14))
        mechanism = gen.law(x, "selected")
        mt, mi = [np.array([item[c] is not None for item in possible]) for c in (0, 1)]
        cues = tuple(np.array([item[c][k] if item[c] else 0 for item in possible]) for c in (0, 1) for k in (0, 1))
        posterior = gen.oracle(mechanism, mt, mi, cues)

        def evidence(obs, bit, p, reliability):
            if obs is None:
                return 1 - p
            return p * (.5 * reliability if obs[0] == bit else .5 * (1 - reliability))

        mass, success = np.zeros(n), np.zeros((n, 3))
        for a, b in product((0, 1), repeat=2):
            access, extent = 2 * a - 1, 2 * b - 1
            prior = (.38 if a else .62) * (.43 if b else .57)
            remaining, total, curve = 1., 0., []
            for intercept, exit_offset in zip((.1, -.15, -.4), (-1.9, -2.2, -2.5)):
                closure = math.exp(intercept - .4 - .5 - .55 * access - .65 * extent - .18 * access * extent)
                exit_weight = math.exp(exit_offset + .1 + .08 + .38 * access - .18 * extent)
                normal = 1 + closure + exit_weight
                total += remaining * closure / normal
                remaining /= normal
                curve.append(total)
            for i, (text, image) in enumerate(possible):
                w = prior * evidence(text, a, (.3, .85)[a], .84) * evidence(image, b, (.2, .8)[b], .82)
                mass[i] += w
                success[i] += w * np.array(curve)
        close(mass.sum(), 1.)
        for kind, p in posterior.items():
            for i in range(n):
                use = np.ones(n, dtype=bool)
                if kind != "structure":
                    use &= (mt == mt[i]) & (mi == mi[i])
                for k, name in enumerate(("tokens", "pixels")):
                    if kind in (name, "both"):
                        use &= np.array([item[k] == possible[i][k] for item in possible])
                close(p[i], success[use].sum(axis=0) / mass[use].sum())

        def risk(p):
            return np.sum(success * (1 - p) ** 2 + (mass[:, None] - success) * p ** 2, axis=0)
        full, base = posterior["both"], posterior["tokens"]
        close(risk(base) - risk(full), np.sum(mass[:, None] * (full - base) ** 2, axis=0))

    def test_world_pairing_null_missingness_and_complementarity(self):
        expected_events = None
        for world in cfg.WORLDS:
            data, truth = gen.generate(cfg.TEST_SEED, world)
            if world != "null":
                if expected_events is None:
                    expected_events = data.events
                assert_equal(data.events, expected_events)
            later = data.context.day >= cfg.FIRST_TEST
            gains = study.oracle_gains({arm: p[later] for arm, p in truth.ideal.items()})
            if world in ("null", "outage"):
                self.assertLess(max(v["gain"] for v in gains.values()), 1e-24)
            elif world == "presence":
                self.assertGreater(gains["flags_over_structure"]["gain"], 0.)
                self.assertLess(gains["both_over_flags"]["gain"], 1e-24)
            else:
                self.assertGreater(gains["both_over_tokens"]["gain"], 0.)
                self.assertGreater(gains["both_over_pixels"]["gain"], 0.)

    def test_availability_precedes_encoding_and_lexicon_is_historical(self):
        data, _ = gen.generate(cfg.TEST_SEED, "shift")
        x, raw = data.context, data.material
        seen = gen.visible(x, raw)
        prior = study.training_rows(x.day, cfg.FIRST_TEST)
        later = study.test_rows(x.day, cfg.FIRST_TEST)
        known = hz.vocabulary(seen.take(prior))
        self.assertFalse(set(known) & {3, 4})
        self.assertTrue({3, 4}.issubset(hz.vocabulary(seen.take(later))))
        a, b = raw.glyphs.copy(), raw.tiles.copy()
        a[~seen.text] = 255
        b[~seen.image] = 255
        changed = gen.visible(x, replace(raw, glyphs=a, tiles=b))
        assert_equal(known, hz.vocabulary(changed.take(prior)))
        assert_equal(hz.internal_design("both", x.cell, seen, known),
                     hz.internal_design("both", x.cell, changed, known))

    def test_shuffle_preserves_availability_and_within_context_values(self):
        data, _ = gen.generate(cfg.TEST_SEED, "selected")
        seen = gen.visible(data.context, data.material)
        cells = data.context.cell
        permuted = hz.shuffled(cells, seen, gen.stream(cfg.TEST_SEED, 10))
        assert_equal(seen.text, permuted.text)
        assert_equal(seen.image, permuted.image)
        self.assertTrue((seen.tiles != permuted.tiles).any() and (seen.glyphs != permuted.glyphs).any())
        bins = 4 * cells + 2 * seen.text + seen.image
        for value in np.unique(bins):
            ix = bins == value
            for a, b in ((seen.tiles, permuted.tiles), (seen.glyphs, permuted.glyphs)):
                self.assertEqual(sorted(v.tobytes() for v in a[ix]), sorted(v.tobytes() for v in b[ix]))


class TemporalChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, _ = gen.generate(cfg.TEST_SEED, "selected")
        cls.first = cls.predict(cls.data)

    @staticmethod
    def predict(data):
        return study.forecast(data, cfg.TEST_SEED, through=cfg.FIRST_TEST + cfg.BLOCK)

    def test_heldout_channels_individually_cannot_change_public_students(self):
        rows = self.first.rows
        raw = self.data.material
        for channel, unchanged, affected in (("glyphs", "pixels", "tokens"), ("tiles", "tokens", "pixels")):
            replacement = getattr(raw, channel).copy()
            replacement[rows] = 0
            material = replace(raw, **{channel: replacement})
            other = self.predict(replace(self.data, material=material))
            for arm in ("count", "structure", "student_structure", "student_both", "flags", unchanged):
                assert_equal(self.first.curves[arm], other.curves[arm])
            self.assertTrue((self.first.curves[affected] != other.curves[affected]).any())

    def test_removing_all_current_channels_does_not_change_public_prediction(self):
        raw = self.data.material
        missing = np.full_like(raw.text_arrived, -1)
        use = self.data.context.day < cfg.FIRST_TEST
        material = replace(raw, text_arrived=np.where(use, raw.text_arrived, missing),
                           image_arrived=np.where(use, raw.image_arrived, missing))
        unavailable = self.predict(replace(self.data, material=material))
        for arm in ("flags", "tokens", "pixels", "both", "shuffled"):
            assert_equal(unavailable.curves["structure"], unavailable.curves[arm])
        for arm in ("count", "structure", "student_structure", "student_both"):
            assert_equal(self.first.curves[arm], unavailable.curves[arm])

    def test_future_outcomes_do_not_affect_the_first_eight_days(self):
        outcomes = self.data.events.copy()
        outcomes[self.data.context.day >= cfg.FIRST_TEST] = 0
        other = self.predict(replace(self.data, events=outcomes))
        early = self.data.context.day[self.first.rows] <= cfg.FIRST_TEST + cfg.MATURITY
        for arm in cfg.ARMS:
            assert_equal(self.first.curves[arm][early], other.curves[arm][early])

    def test_same_public_context_in_one_day_has_one_public_response(self):
        rows = self.first.rows
        group = self.data.context.day[rows] * cfg.N_CELLS + self.data.context.cell[rows]
        repeated = False
        for value in np.unique(group):
            ix = np.flatnonzero(group == value)
            if len(ix) > 1:
                repeated = True
                for arm in ("count", "structure", "student_structure", "student_both"):
                    close(self.first.curves[arm][ix], self.first.curves[arm][ix[0]], 1e-12)
        self.assertTrue(repeated)


if __name__ == "__main__":
    unittest.main()
