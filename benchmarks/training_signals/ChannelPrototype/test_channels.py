"""Generated incident, content and forecast invariants."""
from dataclasses import replace, fields
import inspect
import unittest

import numpy as np
from scipy import sparse

import settings as base
import settings_channels as spec
import generator as g
import invented as sim
import encoding as enc
import channel_study as trial
import study


class Ledger(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example, _ = g.generate(spec.TEST,"selected")
        cls.original = sim.render(cls.example.context, cls.example.material, spec.TEST)
        cls.observed = sim.observe(cls.original)

    def test_new_seeds_and_complete_design(self):
        used = set(base.PILOT) | set(base.CONFIRM) | {base.TEST_SEED,563,1133,1139} | set(range(1201,1249))
        current = {spec.TEST,*spec.PILOT,*spec.CONFIRM}
        self.assertEqual(len(current),27)
        self.assertFalse(used & current)
        self.assertEqual(spec.WORLDS,base.WORLDS)
        self.assertEqual(len(spec.PRIMARY),4)
        self.assertEqual(len(spec.ARMS),6)

    def test_encoders_have_no_event_identifier_or_dates(self):
        self.assertEqual(tuple(f.name for f in fields(sim.AtFiling)),("text","image","words","sensor"))
        self.assertEqual(tuple(inspect.signature(enc.describe).parameters), ("array","available"))
        self.assertEqual(tuple(inspect.signature(sim.render).parameters),("context","material","seed"))

    def test_cross_boundary_repeat_returns_one_original(self):
        source = self.original.reports
        chosen = sim.first_reports(source)
        orig = self.example.context.step
        self.assertGreater(len(source.opened),len(orig))
        self.assertTrue(np.array_equal(source.opened[chosen],orig))
        self.assertTrue(np.any((source.opened>=base.FIRST_TEST*base.SLOTS) &
                              (orig[source.incident]<base.FIRST_TEST*base.SLOTS)))
        shuffled = sim.Reports(source.incident[::-1],source.opened[::-1])
        self.assertTrue(np.array_equal(shuffled.opened[sim.first_reports(shuffled)],orig))

    def test_repeated_or_ambiguous_events_do_not_override(self):
        with self.assertRaises(ValueError):
            sim.first_reports(sim.Reports(np.array([0,0,1]),np.array([2,2,7])))
        with self.assertRaises(ValueError):
            sim.first_reports(sim.Reports(np.array([0,2]),np.array([2,3])))
        source = sim.Reports(np.array([0,1,1]),np.array([12,14,20]))
        first = sim.first_reports(source)
        versions = sim.Versions(np.array([0,0,2,1]),np.array([0,0,0,2]),
                                np.array([12,12,20,14]),np.array([12,13,20,14]),np.arange(4))
        self.assertTrue(np.array_equal(sim.on_time(source,first,versions,4), [0,-1]))
        with self.assertRaises(ValueError):
            sim.on_time(source,first,replace(versions,received=np.array([12,12,20,14])),4)
        with self.assertRaises(ValueError):
            sim.on_time(source,first,replace(versions,created=np.array([13,12,20,14])),4)

    def test_no_backdated_later_or_missing_material(self):
        at = self.observed
        expected = g.visible(self.example.context, self.example.material)
        self.assertTrue(np.array_equal(at.text,expected.text))
        self.assertTrue(np.array_equal(at.image,expected.image))
        self.assertTrue(all("LATER MATERIAL" not in m for m in at.words))
        self.assertTrue(all(bool(m)==flag for m,flag in zip(at.words,at.text)))
        self.assertFalse((at.sensor==255).all(axis=(1,2)).any())
        self.assertFalse(at.sensor[~at.image].any())
        other = self.original.sensor.copy()
        other[-1] = 13
        edited = replace(self.original,sensor=other,words=(*self.original.words[:-1],"SENTINEL"))
        after = sim.observe(edited)
        self.assertEqual(after.words,at.words)
        self.assertTrue(np.array_equal(after.sensor,at.sensor))

    def test_unknown_future_vocabulary_and_hidden_messages(self):
        split = study.training_rows(self.example.context.day,base.FIRST_TEST)
        earlier = enc.train_words(split,self.observed)
        mask = np.zeros(len(self.observed.words),dtype=bool)
        mask[split] = True
        strings = tuple(x if eligible and present else "outofscope"
                        for x,eligible,present in zip(self.observed.words,mask,self.observed.text))
        later = enc.train_words(split,replace(self.observed,words=strings))
        self.assertNotIn("outofscope",later.vocabulary_)
        self.assertEqual(earlier.vocabulary_,later.vocabulary_)
        self.assertTrue(np.array_equal(earlier.idf_,later.idf_))
        self.assertIsNone(enc.train_words(split,replace(self.observed,text=np.zeros(len(mask),dtype=bool))))

    def test_normalized_sensor_is_stable_to_brightness_and_scale(self):
        raw = np.arange(16*16).reshape(16,16).astype(np.uint8) % 70
        array = np.stack([raw,2*raw+35,raw,raw*0])
        stats, style = enc.describe(array,np.array([True,True,False,True]))
        np.testing.assert_allclose(stats[0],stats[1],rtol=0,atol=1e-6)
        self.assertFalse(np.allclose(style[0],style[1]))
        self.assertFalse(stats[2].any() or style[2].any())
        self.assertTrue(np.isfinite(stats[3]).all())

    def test_single_channel_does_not_use_the_other_payload(self):
        current = self.observed
        previous = study.training_rows(self.example.context.day,base.FIRST_TEST)
        take = np.arange(90)
        words = enc.train_words(previous,current)
        a = enc.describe(current.sensor[:90],current.image[:90])
        blank = (np.zeros_like(a[0]),np.zeros_like(a[1]))
        unobserved = replace(current,words=("",)*len(current.words))
        first = enc.row_blocks(take,self.example.context,current,a,words)
        no_pixels = enc.row_blocks(take,self.example.context,current,blank,words)
        no_text = enc.row_blocks(take,self.example.context,unobserved,a,words)
        self.assertEqual((first.design("text")!=no_pixels.design("text")).nnz,0)
        self.assertEqual((first.design("pixels")!=no_text.design("pixels")).nnz,0)
        self.assertGreater((first.design("combined")!=no_pixels.design("combined")).nnz,0)
        self.assertGreater((first.design("combined")!=no_text.design("combined")).nnz,0)
        with self.assertRaises(ValueError):
            first.design("with-outcome")

    def test_preserve_hazard_risk_membership(self):
        x = sparse.csr_matrix(np.eye(3))
        y = np.array([[1,-1,-1],[0,2,-1],[0,0,0]])
        train, labels = trial.risk_design(x,y)
        self.assertEqual(train.shape,(6,6))
        self.assertEqual(labels.tolist(),[1,0,2,0,0,0])
        offered, _ = trial.risk_design(x)
        self.assertEqual(offered.shape,(9,6))
        with self.assertRaises(ValueError):
            trial.risk_design(x,np.array([[2,1,1],[0,2,-1],[0,0,0]]))

    def test_no_channel_fallback_and_declared_outage(self):
        raw = {a:np.full((4,3),n/12) for n,a in enumerate(spec.ARMS)}
        absent = np.zeros(4,dtype=bool)
        after = trial.curves(raw,absent,absent,True)
        self.assertTrue(all(np.array_equal(v,raw["structured"]) for v in after.values()))
        t,i = np.array([False,True,False,True]),np.array([False,False,True,True])
        normal = trial.curves(raw,t,i,False)
        self.assertTrue(np.array_equal(normal["text"][~t],raw["availability"][~t]))
        self.assertTrue(np.array_equal(normal["pixels"][~i],raw["availability"][~i]))
        self.assertTrue(np.array_equal(normal["combined"][0],raw["availability"][0]))
        with self.assertRaises(ValueError):
            trial.curves(raw,t,i,True)

    def test_no_partial_seed_set(self):
        with self.assertRaises(ValueError):
            trial.summarize([], "confirm")
        with self.assertRaises(ValueError):
            trial.summarize([{"seed":s,"worlds":{}} for s in spec.PILOT],"pilot")

    def test_lightgbm_walk_embargo_and_historical_vocabulary(self):
        sample = self.example
        stop = base.FIRST_TEST + base.BLOCK
        end = base.FIRST_TEST*base.PER_DAY
        offered = trial.forecast(sample,self.observed,False,stop)
        self.assertEqual(len(offered.rows),base.BLOCK*base.PER_DAY)
        y = sample.events.copy()
        y[offered.rows] = (2,-1,-1)
        extra = list(self.observed.words)
        extra[stop*base.PER_DAY:] = ["futureword"]*(len(extra)-stop*base.PER_DAY)
        after = trial.forecast(replace(sample,events=y), replace(self.observed,words=tuple(extra)),False,stop)
        safe = offered.rows < end+(base.MATURITY+1)*base.PER_DAY
        for arm in spec.ARMS:
            np.testing.assert_array_equal(offered.curves[arm][safe],after.curves[arm][safe])
            self.assertTrue(np.isfinite(offered.curves[arm]).all())
            self.assertTrue((np.diff(offered.curves[arm],axis=1) >= -1e-12).all())
