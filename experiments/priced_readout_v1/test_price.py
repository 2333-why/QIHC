"""Small checks of the predeclared capacity controls."""

import unittest
import numpy as np
from experiments.capacity_readout_v1.test_capacity import toy
from experiments.capacity_readout_v1.dataset import as_model, optimum
from .dataset import normalized
from .price import start, independent, solve, coeff
from .run import aggregate


class Checks(unittest.TestCase):
    def test_scale_invariance(self):
        c = dict(capacity=7, profit=[9, 12], weight=[3, 6])
        d = dict(capacity=2, profit=[4, 3], weight=[2, 1])
        self.assertEqual(normalized(c), normalized(d))

    def test_price_and_bound(self):
        w = np.array([4, 8, 1])
        p = np.array([12, 16, 1])
        g, f, r = start(w, p, 7)
        self.assertEqual(g.tolist(), [1, 0, 1])
        self.assertEqual(r, 2.0)
        self.assertEqual(f.tolist(), [4, 0, -1])
        self.assertEqual(r * 7 + np.maximum(f, 0).sum(), 18.0)
        for n in range(8, 28):
            c = toy(n)
            w, p, b = coeff(as_model(c))
            g, f, r = start(w, p, b)
            self.assertGreaterEqual(r * b + np.maximum(f, 0).sum() + 1e-6, optimum(c))
            self.assertLessEqual(g @ p, optimum(c))

    def test_tie(self):
        p = w = np.arange(1, 9)
        g, f, r = start(w, p, 16)
        self.assertEqual(r, 1.0)
        u = np.random.default_rng(42).random((112, 16, len(w)))
        a = independent(u, g, f, p, "priced")
        b = independent(u, g, f, p, "uniform")
        self.assertEqual(a.shape, (1792, 8))
        np.testing.assert_array_equal(a, b)

    def test_alignment(self):
        m = as_model(toy(50))
        w, p, b = coeff(m)
        r = solve(m, "toy", 17)
        self.assertTrue(r["selected"])
        a = r["solutions"]
        for x in a.values():
            self.assertLessEqual(x @ w, b)
            self.assertGreaterEqual(x @ p, a["greedy"] @ p)
        self.assertEqual(solve(m, "toy", 17)["solutions"], a)
        self.assertFalse(solve(None, "skip", 43)["selected"])

    def test_effect_shape(self):
        from .price import ALL

        rows = [
            dict(
                id=str(i),
                selected=False,
                clocks=[],
                out={k: [(int(k == "priced"), 1, 1)] * 3 for k in ALL},
            )
            for i in range(10)
        ]
        stats = aggregate(rows, True)
        self.assertEqual(len(stats["tests"]), 6)
        self.assertTrue(
            all(t["delta"] == 1 and t["wins"] == 30 for t in stats["tests"].values())
        )
