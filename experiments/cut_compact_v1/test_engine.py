"""The compact loop must match the same eight sweeps of the frozen kernels bit for bit."""

import unittest
import numpy as np
from experiments.cut_orientation_v1.test_engine import random_graph
from experiments.scale_cut_v1 import study as base
from . import engine


class TestCompact(unittest.TestCase):
    def test_all(self):
        rng = np.random.default_rng(150)
        for n in (2, 3, 4, 10, 15, 37, 65):
            for j in range(15):
                edges = random_graph(n, rng, min(0.38, 12 / n))
                for h in (0, 1):
                    code = engine.library().test_compact(
                        n, len(edges), edges.ctypes.data, 538 + j, h
                    )
                    self.assertEqual(code, 0, (n, j, h))

    def test_threshold(self):
        for total in (126, 127, 128):
            edges = np.array([[0, 1, 61], [0, 2, -(total - 61)]], np.int32)
            for h in (0, 1):
                code = engine.library().test_compact(
                    4, len(edges), edges.ctypes.data, 73, h
                )
                self.assertEqual(code, int(total > 127))

    def test_full(self):
        base.pin(8)
        edges = random_graph(40, np.random.default_rng(993), 0.33)
        initial = set()
        for k in engine.CODES:
            v = engine.run(40, edges, 15, k, 60)
            p = v["stats"]
            initial.add(
                tuple(
                    p[z]
                    for z in (
                        "warm",
                        "core_vertices",
                        "offset",
                        "decoded_warm",
                        "scale",
                    )
                )
            )
            self.assertGreater(p["visits"], 0)
            with self.assertRaises(ValueError):
                engine.check(dict(v, stats=dict(p, visits=1)), 40, edges, k, 60)
        self.assertEqual(1, len(initial))

    def test_zero_core(self):
        edges = np.array([[i, i + 1, 1] for i in range(24)], np.int32)
        for k in engine.CODES:
            v = engine.run(25, edges, 38, k, 30)
            self.assertEqual(v["stats"]["value"], 24)
            self.assertEqual(v["stats"]["visits"], 0)
