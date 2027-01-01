"""No scores from the rule interpreter are used in these tests."""

import unittest
from collections import Counter
import numpy as np

from experiments.meaning_factor_v1.test_design import panel
from . import design as d, reference as ref, study as s


def star():
    x = [("x%d" % i, 0, 1) for i in range(4)]
    return x, "max", [2, 1, 0, 1], [[0, 1, -2], [0, 2, -2], [0, 3, -2]], [], []


def residual(prog):
    b = np.asarray(prog[2]) * 2
    for i, j, w in prog[3]:
        b[i] += w
        b[j] += w
    return b


class Design(unittest.TestCase):
    def test_residual(self):
        raw = star()
        mask = {(0, 1), (0, 3)}
        changed = d.signed(raw, mask)
        self.assertTrue(np.array_equal(residual(changed), residual(raw)))
        self.assertEqual(d.signed(changed, mask), raw)
        correct = lambda v: d.prior.corrected("for side labels.", v)[1]
        self.assertEqual(correct(changed), d.signed(correct(raw), mask))
        self.assertFalse(residual(correct(changed)).any())
        self.assertEqual(changed[2], [-2, -1, 0, -1])

    def test_full_rule(self):
        x = star()
        terms = [[i, j, w // 2] for i, j, w in x[3]]
        raw = x[:3] + (terms, [], [])
        mask = {(0, 2)}
        f = lambda v: d.prior.corrected("for side labels.", v)[1]
        self.assertEqual(d.signed(f(raw), mask), f(d.signed(raw, mask)))
        self.assertEqual(d.signed(raw, set()), raw)
        a = x[:3] + ([], [], [])
        self.assertEqual(d.signed(a, mask), a)

    def test_obstruction(self):
        for name, g in panel().items():
            r = d.marked(name, g)
            mixed = set(r["mixed"])
            self.assertEqual(len(mixed), 2 * (len(g["edges"]) // 4) + 1)
            self.assertEqual(len(mixed.intersection(r["cycle"])) % 2, 1)
            nodes = Counter(v for e in r["cycle"] for v in g["edges"][e])
            self.assertEqual(set(nodes.values()), {2})

    def test_exact(self):
        for n in (3, 6, 9):
            edges = [[i, j] for j in range(n) for i in range(j) if i == 0 or j - i == 1]
            g = d.marked("small", dict(n=n, edges=sorted(edges)))
            best = max(ref.value(g, x, 1) for x in range(1 << n))
            self.assertEqual(ref.solve(g)[0], best)
            self.assertEqual(ref.subdivide(g), best)

    def test_identity(self):
        g = star()
        cache = {}
        v = s.record("unit", 3203, g, g, cache)
        self.assertEqual(v[0], v[1])
        self.assertEqual(v, s.record("unit", 3203, g, g, cache))
        h = d.signed(g, {(0, 1)})
        change = s.record("unit", 3203, g, h, cache)
        self.assertEqual(v[3], change[3])
        self.assertEqual(v[0], change[0])
        self.assertEqual(len(cache), 2)


if __name__ == "__main__":
    unittest.main()
