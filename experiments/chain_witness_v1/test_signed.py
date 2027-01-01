"""Negative input must retain a feasible nonnegative record on every path."""

import unittest
import numpy as np
from . import signed
from .study import engine


class Negative(unittest.TestCase):
    def test_start(self):
        edges = np.array([[i, i + 1, -1] for i in range(11)], np.int32)
        for method in engine.ARMS:
            r = signed.run(12, edges, 3203, method, 6)
            self.assertEqual(r["stats"]["value"], 0)
            self.assertFalse(engine.restore(r["answer"], 12).any())

    def test_mixture(self):
        rng = np.random.default_rng(65)
        for it in range(16):
            n = 8
            edges = np.array(
                [
                    [i, j, int(rng.choice([-1, 1, -2, 2]))]
                    for i in range(n)
                    for j in range(i + 1, n)
                    if rng.random() < 0.34
                ],
                np.int32,
            )
            best = max(
                sum(w * ((a >> int(i) ^ a >> int(j)) & 1) for i, j, w in edges)
                for a in range(1 << n)
            )
            for method in ("heat3", "cyclic3"):
                r = signed.run(n, edges, 3313, method, 10)
                self.assertLessEqual(r["stats"]["value"], best)
                if not r["stats"]["core_vertices"]:
                    self.assertEqual(r["stats"]["value"], best)

    def test_unsigned(self):
        edges = np.array([[i, i + 1, 1] for i in range(11)], np.int32)
        for method in ("heat3", "cyclic3"):
            r = signed.run(12, edges, 3203, method, 6)
            v = engine.run(12, edges, 3203, method, 6)
            self.assertEqual(r["answer"], v["answer"])
            self.assertEqual(v["stats"]["value"], 11)
