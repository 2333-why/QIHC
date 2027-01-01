"""Check upper bounds against every true tie on small random double covers."""

import itertools
import random
import unittest

from . import certificate as c


class Bound(unittest.TestCase):
    def test_strict(self):
        edges = [[0, 1], [1, 2], [2, 3]]
        data = ([11] * 4, [(i, j, -2) for i, j in edges])
        cert = c.propose(data, edges)
        self.assertEqual(c.independent(data, edges, cert), 0)
        self.assertEqual(c.witness(data), 15)
        with self.assertRaises(ValueError):
            c.independent(data, edges, dict(cert, upper=c.D))
        with self.assertRaises(ValueError):
            c.independent(data, edges, dict(cert, params=[-1, *cert["params"][1:]]))

    def test_zero_field(self):
        data = ([2, 1, 1, 1], [(0, 1, -2), (0, 2, -2), (0, 3, -2)])
        self.assertIsNone(c.normalized(data))
        self.assertEqual(c.cubic(data), {"0": -2})
        correct = ([3, 1, 1, 1], data[1])
        self.assertEqual(c.cubic(correct), {"0": 0})
        self.assertEqual(c.normalized(correct), [[0, 1, 1], [0, 2, 1], [0, 3, 1]])
        self.assertEqual(
            c.cubic(([1, 0, 0, 0], [(0, 1, -3), (0, 2, -1), (0, 3, 2)])), {"0": 0}
        )

    def test_general(self):
        p = (
            [("x0", 0, 1), ("x1", 0, 1)],
            "min",
            [0, -1],
            [[0, 0, -1], [0, 1, 2]],
            [],
            [],
        )
        self.assertEqual(c.normalized(c.reward(p)), [[0, 1, 1]])
        self.assertEqual(c.normalized(([0, 0], [])), [])
        self.assertEqual(c.propose(None, [[0, 1]])["upper"], c.D)

    def test_double_cover(self):
        rng = random.Random(143)
        seen = 0
        for it in range(40):
            n = 4 + it % 2
            pairs = list(itertools.combinations(range(n), 2))
            edges = rng.sample(pairs, rng.randint(2, len(pairs)))
            q = [
                (i, j, rng.choice([-3, -2, 1, 4]))
                for i, j in pairs
                if rng.random() < 0.7
            ]
            data = ([rng.randrange(-2, 5) for i in range(n)], q)
            cert = c.propose(data, edges)
            self.assertNotIn("reason", cert)
            self.assertEqual(
                cert["score"], max(c.value(data, a) for a in range(1 << n))
            )
            u = c.independent(data, edges, cert)
            seen += u < c.D * len(edges)
            for _ in range(3):
                parity = {p: rng.randrange(2) for p in pairs}

                def lift(i, j):
                    return [(2 * i + r, 2 * j + (r ^ parity[i, j])) for r in range(2)]

                program = (
                    [v for b in data[0] for v in [b, b]],
                    [(i, j, w) for a, b, w in q for i, j in lift(a, b)],
                )
                real = [p for a, b in edges for p in lift(a, b)]
                # Maximize true cut as the secondary objective among *all* draft optima.
                _, best = max(
                    (c.value(program, x), sum((x >> i ^ x >> j) & 1 for i, j in real))
                    for x in range(1 << (2 * n))
                )
                self.assertLessEqual(best, 2 * u // c.D)
        self.assertGreater(seen, 10)
