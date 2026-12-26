"""No seed used here belongs to either measurement stage."""
from dataclasses import replace
import inspect
import unittest

import generator as g
import hazards
import numpy as np
import settings as cfg
import settings_followup as spec
import study
import transfer


class Targets(unittest.TestCase):
    def test_disjoint_and_fixed(self):
        parents = set(cfg.PILOT) | set(cfg.CONFIRM) | {cfg.TEST_SEED}
        new = [spec.TEST, *spec.PILOT, *spec.CONFIRM]
        self.assertEqual(len(set(new)), 51)
        self.assertTrue(parents.isdisjoint(new))
        self.assertEqual(spec.CONFIRM, tuple(range(1201, 1249)))
        self.assertEqual(spec.WORLDS, cfg.WORLDS)
        self.assertEqual(cfg.BLEND_WEIGHT, .5)
        self.assertEqual(cfg.SOFT_WEIGHT, .5)
        self.assertEqual(tuple(inspect.signature(transfer.public_predict).parameters), ("fitted", "cells", "count"))

    def test_conditional_mixture_identity(self):
        for world in spec.WORLDS:
            proof = transfer.oracle_shift(world)
            self.assertLess(proof["max_identity_error"], 1e-14)
            largest = max(proof["max_abs_closure_target_bias_by_interval"])
            if world in ("null", "random", "outage"):
                self.assertLess(largest, 1e-14)
            else:
                self.assertGreater(largest, 1e-6)

    def test_targets_never_continue_after_transfer_or_closure(self):
        events = np.array([[2,-1,-1], [1,-1,-1], [0,0,1], [0,2,-1]])
        hard = hazards.class_targets(events)
        soft = np.full((4,3,3), 1/3)
        result = hazards.class_targets(events, soft, np.array([False,True,True,True]))
        self.assertTrue(np.array_equal(result[0], hard[0]))
        self.assertTrue(np.allclose(result.sum(2), events >= 0))
        self.assertTrue((result[events < 0] == 0).all())
        np.testing.assert_allclose(result[2, 2], [1/6, 2/3, 1/6])

    def test_no_future_or_missing_teaching_block(self):
        days = np.repeat(np.arange(cfg.DAYS), cfg.PER_DAY)
        anchor = cfg.FIRST_TEACHER
        previous, block = study.training_rows(days, anchor), study.test_rows(days, anchor)
        ledger = transfer.Records(days)
        pred = {n: np.full((len(block), 3, 3), 1/3) for n in spec.ARMS[1:]}
        self.assertEqual(days[previous].max(), anchor - 8)
        with self.assertRaises(ValueError):
            ledger.put(anchor, np.append(previous, previous[-1]+1), block, pred)
        with self.assertRaises(ValueError):
            ledger.put(anchor, previous, block[::-1], pred)
        ledger.put(anchor, previous, block, pred)
        with self.assertRaises(ValueError):
            ledger.put(anchor, previous, block, pred)
        later = anchor + cfg.BLOCK
        train = study.training_rows(days, later)
        mask, values = ledger.targets(later, train)
        self.assertTrue(np.array_equal(mask, days[train] >= anchor))
        self.assertTrue(all(np.isnan(v[~mask]).all() for v in values.values()))
        ledger.issued[train[-1]] += 1
        with self.assertRaises(ValueError):
            ledger.targets(later, train)

    def test_incomplete_summary_is_refused(self):
        for stage in ("confirm", "pilot", "other"):
            with self.assertRaises(ValueError):
                transfer.summary([], stage)


class Walk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, _ = g.generate(spec.TEST, "selected")
        cls.stop = cfg.FIRST_TEST + cfg.BLOCK
        cls.panel = transfer.walk(cls.data, cls.stop)

    def test_common_controls_reproduce_parent(self):
        earlier = study.forecast(self.data, spec.TEST, through=self.stop)
        self.assertTrue(np.array_equal(earlier.rows, self.panel.rows))
        for now, before in (("hard", "structure"), ("self", "student_structure"), ("fallback", "student_both")):
            np.testing.assert_allclose(self.panel.curves[now], earlier.curves[before], rtol=0, atol=2e-14)

    def test_correction_applies_only_when_both_inputs_are_absent(self):
        x, channels, y = self.data.context, self.data.material, self.data.events
        v = g.visible(x, channels)
        trained = study.training_rows(x.day, cfg.FIRST_TEACHER)
        query = study.test_rows(x.day, cfg.FIRST_TEACHER)
        a,b,c = x.cell[trained], v.take(trained), y[trained]
        group = transfer.Teachers(hazards.fit_public(a,c), hazards.fit_internal("flags",a,b,c),
                                   hazards.fit_internal("both",a,b,c))
        result = group.teach(x.cell[query], v.take(query))
        empty = ~(v.text[query] | v.image[query])
        self.assertTrue(empty.any() and (~empty).any())
        self.assertTrue(np.all((result["fallback"][empty] == result["self"][empty])))
        self.assertTrue(np.all((result["content"][~empty] == result["fallback"][~empty])))
        self.assertGreater(np.max(np.abs(result["content"][empty] - result["fallback"][empty])), 1e-6)
        altered = replace(v, glyphs=np.zeros_like(v.glyphs), tiles=np.zeros_like(v.tiles))
        flags = group.teach(x.cell[query], altered.take(query))["availability"]
        self.assertTrue(np.array_equal(result["availability"], flags))

    def test_inference_is_unchanged_when_each_or_both_channels_disappear(self):
        m = self.data.material
        for missing in (("text_arrived",), ("image_arrived",), ("text_arrived", "image_arrived")):
            edits = {}
            for name in missing:
                values = getattr(m, name).copy()
                values[self.panel.rows] = -1
                edits[name] = values
            sample = replace(self.data, material=replace(m, **edits))
            after = transfer.walk(sample, self.stop)
            for arm in spec.ARMS:
                self.assertTrue(np.array_equal(self.panel.curves[arm], after.curves[arm]))

    def test_mature_future_query_does_not_affect_same_day(self):
        events = self.data.events.copy()
        events[self.panel.rows] = (2, -1, -1)
        changed = transfer.walk(replace(self.data, events=events), self.stop)
        starter = self.panel.rows < (cfg.FIRST_TEST + cfg.MATURITY + 1) * cfg.PER_DAY
        for key in spec.ARMS:
            self.assertTrue(np.array_equal(changed.curves[key][starter], self.panel.curves[key][starter]))

    def test_late_private_input_never_enters_fit(self):
        x = self.data.context
        material = self.data.material
        replacement = {}
        for field, arrivals in (("glyphs", material.text_arrived), ("tiles", material.image_arrived)):
            late = arrivals > x.step
            self.assertTrue(late.any())
            changed = getattr(material, field).copy()
            changed[late] = 245
            replacement[field] = changed
        altered = transfer.walk(replace(self.data, material=replace(material, **replacement)), self.stop)
        for key in spec.ARMS:
            self.assertTrue(np.array_equal(self.panel.curves[key], altered.curves[key]))

    def test_every_query_once(self):
        expected = np.arange(cfg.FIRST_TEST*cfg.PER_DAY, self.stop*cfg.PER_DAY)
        self.assertTrue(np.array_equal(expected, self.panel.rows))
        self.assertEqual(tuple(self.panel.curves), spec.ARMS)
        for pred in self.panel.curves.values():
            self.assertEqual(pred.shape, (len(expected),3))
            self.assertTrue(np.all(np.diff(pred, axis=1) >= 0))

    def test_identical_public_context_remains_identical(self):
        x, i = self.data.context, self.panel.rows
        key = cfg.N_CELLS * x.day[i] + x.cell[i]
        for k in np.unique(key):
            rows = key == k
            if rows.sum() < 2:
                continue
            for pred in self.panel.curves.values():
                self.assertTrue(np.allclose(pred[rows], pred[rows][0], rtol=0, atol=1e-13))
