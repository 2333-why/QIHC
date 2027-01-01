"""Check each scalar transition and replay the frozen implementations."""

import math
import unittest
import numpy as np
from experiments.cut_orientation_v1.test_engine import random_graph
from experiments.scale_cut_v1 import study as base
from . import engine


class TestNeutral(unittest.TestCase):
    def test_eight_sweeps(self):
        h = engine.library()
        r = np.random.default_rng(151)
        for n in (2, 4, 11, 29, 52):
            for seed in range(12):
                e = random_graph(n, r, 0.32)
                args = [n, len(e), e.ctypes.data, seed + 15]
                for code, group, law in engine.build.MODES.values():
                    self.assertEqual(
                        h.verify_transition(*args, code), 0, (n, seed, code)
                    )
                for k in (0, 1):
                    self.assertEqual(h.test_compact(*args, k), 0, (n, seed, k))

    def test_law(self):
        for temp in (0.125, 0.5, 1.0, 3.0, 10.0):
            for g in range(0, 30):
                for k in range(3):

                    def flip(v):
                        if k == 2:
                            return min(1.0, math.exp(v / temp))
                        if k == 1 and v == 0:
                            return 1.0
                        return 1.0 / (1.0 + math.exp(-v / temp))

                    self.assertAlmostEqual(flip(g) * math.exp(-g / temp), flip(-g))

    def test_arms(self):
        base.pin(8)
        a = random_graph(40, np.random.default_rng(955), 0.47)
        init = set()
        for name in engine.METHODS:
            rec = engine.run(40, a, 44, name, 30)
            s = rec["stats"]
            self.assertGreater(s["visits"], 0)
            init.add(
                tuple(s[k] for k in ("decoded_warm", "warm", "core_vertices", "offset"))
            )
            with self.assertRaises(ValueError):
                engine.check(dict(rec, stats=dict(s, last_ms=31)), 40, a, name, 30)
        self.assertEqual(len(init), 1)
