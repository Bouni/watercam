"""Tracking of whole m³ across gaps: python -m unittest discover tests"""
import logging
import os
import tempfile
import unittest

import numpy as np

from watercam.reader import Meter

CONFIG = os.path.join(os.path.dirname(__file__), "..", "config")
BASE = np.random.default_rng(1).normal(size=(10, 200))
BASE /= np.linalg.norm(BASE, axis=1, keepdims=True)
logging.disable(logging.WARNING)


def frame(value, bad=False):
    """Analysed frame of a meter that shows `value`."""
    dials = [value * 10 ** (i + 1) % 10 for i in range(4)]
    if bad:
        dials = [(v + d) % 10 for v, d in zip(dials, (0, 5, 5, 5))]
    return {"dials": dials, "drum_feats": [BASE[int(c)] for c in f"{int(value):05d}"]}


class Tracking(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.m = self.meter()
        self.now, self.true = 1e9, 46370.3

    def meter(self):
        cfg = {"url": "", "reference": "refs/main.png", "initial_value": 46370, "max_flow": 12.0, "usual_flow": 4.0,
               "drums": {"x": [1, 2, 3, 4, 5]}, "dials": [{"tolerance": 0.3}, {}, {}, {}]}
        return Meter("t", cfg, CONFIG, self.tmp.name)

    def run_for(self, seconds, flow=2.8, bad=False, blind=False, step=4.4):
        end, r = self.now + seconds, None
        while self.now < end:
            self.now += step
            self.true += flow * step / 3600
            if not blind:
                r = self.m.update(frame(self.true, bad), self.now)
        return r

    def assert_right(self):
        self.assertAlmostEqual(self.m.state["integer"] + self.m.state["fraction"], self.true, delta=0.01)

    def test_steady_flow(self):
        self.run_for(4 * 3600)
        self.assert_right()

    def test_long_rejected_run_counts_forward(self):  # the -193 L of 2026-12-21
        self.run_for(60)
        self.run_for(1030, bad=True)
        self.run_for(300)
        self.assert_right()

    def test_several_m3_missed_are_read_from_the_drums(self):
        self.run_for(4 * 3600)  # all digits seen
        for kind in ({"bad": True}, {"blind": True}):
            for minutes in (25, 45, 76, 120):
                self.run_for(minutes * 60, **kind)
                self.run_for(1800)
                with self.subTest(kind=kind, minutes=minutes):
                    self.assert_right()

    def test_misread_is_corrected_back(self):
        self.run_for(60)
        self.m.state["fraction"] += 0.14
        self.run_for(300, flow=0)
        self.assert_right()

    def test_wrong_count_is_not_learnt(self):
        self.run_for(4 * 3600)
        n = {k: len(v) for k, v in self.m.templates.t.items()}
        self.m.cfg["drum_frames"] = 0  # drums only check, do not correct
        self.m.state["integer"] -= 3
        r = None
        while not 0.4 < self.true % 1 < 0.6:
            self.run_for(10)
        r = self.run_for(400, flow=0)
        self.assertTrue(r["drum_alarm"])
        self.assertEqual(n.keys(), self.m.templates.t.keys())
        for k, v in self.m.templates.t.items():
            for f in v:
                self.assertGreater(float(f @ BASE[k]), 0.99)

    def test_wrong_count_is_corrected_by_the_drums(self):
        self.run_for(4 * 3600)  # all digits seen
        n = {k: len(v) for k, v in self.m.templates.t.items()}
        for off in (-40, 3):
            self.m.state["integer"] += off
            while not 0.3 < self.true % 1 < 0.6:
                self.run_for(10)
            r = self.run_for(120, flow=0)
            with self.subTest(off=off):
                self.assert_right()
                self.assertFalse(r["drum_alarm"])
        for k, v in self.m.templates.t.items():
            for f in v:
                self.assertGreater(float(f @ BASE[k]), 0.99)

    def test_unclear_drums_do_not_correct(self):
        self.run_for(4 * 3600)
        self.m.templates.t = {k: v for k, v in self.m.templates.t.items() if k != int(str(int(self.true))[-1])}
        self.m.state["integer"] -= 2
        while not 0.3 < self.true % 1 < 0.6:
            self.run_for(10)
        self.run_for(120, flow=0)
        self.assertAlmostEqual(self.m.state["integer"] + self.m.state["fraction"], self.true - 2, delta=0.01)


if __name__ == "__main__":
    unittest.main()
