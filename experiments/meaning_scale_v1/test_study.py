"""Check full trajectory agreement, exact small cases and both comparators."""

import itertools
import unittest
import numpy as np

from . import study as s


class Audit(unittest.TestCase):
    def run_both(self, n, edges, seed, steps=10):
        e = np.array(sorted(edges), np.int32)
        fast = s.evaluate(n, e, seed, steps)
        check = s.evaluate(n, e, seed, steps, True)
        self.assertEqual(fast, check)
        s.validate(fast, n, e, seed, steps)
        return fast

    def test_empty(self):
        for n in (4, 7, 20):
            f = self.run_both(n, [(i, i + 1, 1) for i in range(n - 1)], 117)
            self.assertEqual(f["stats"]["vertices"], 0)
            self.assertEqual(f["history"], [[n - 1] * 3] * 10)

    def test_signed(self):
        r = np.random.default_rng(194)
        for n in (7, 13, 29, 41, 112):
            for j in range(4):
                e = [
                    (u, v, int(r.choice([-1, 1, 2, 3])))
                    for u, v in itertools.combinations(range(n), 2)
                    if r.random() < min(1, 8 / n)
                ]
                self.run_both(n, e, 100 + j)

    def test_lift(self):
        g = dict(n=7, edges=list(itertools.combinations(range(7), 2)))
        n, e = s.lift.make("dev", g, 256)
        self.run_both(n, e.tolist(), 481, s.SWEEPS)

    def test_tamper(self):
        edges = [(u, v, 1) for u, v in itertools.combinations(range(7), 2)]
        a = self.run_both(7, edges, 31)
        a["history"][5][2] = -1
        with self.assertRaises(ValueError):
            s.validate(a, 7, np.array(edges, np.int32), 31, 10)

    def test_blind_cap(self):
        for n in (4, 6):
            edges = [
                (i, j)
                for i, j in itertools.combinations(range(n), 2)
                if (i * 7 + j * 5) % 3
            ]

            def cut(x):
                return sum(((x >> i) ^ (x >> j)) & 1 for i, j in edges)

            for h in range(1, 2**n):
                bound = 2 * len(edges) - cut(h)
                optimal = max(cut(x) + cut(x ^ h) for x in range(2**n))
                self.assertLessEqual(optimal, bound)
                within = max(
                    2
                    * sum(
                        ((x >> i) ^ (x >> j)) & 1
                        for i, j in edges
                        if not (((h >> i) ^ (h >> j)) & 1)
                    )
                    for x in range(2**n)
                )
                self.assertEqual(optimal, cut(h) + within)

    def test_orders(self):
        gains = np.array([1, -3, 2, 0, -1, 4])
        for subset in range(64):
            u = [i for i in range(6) if subset >> i & 1]
            values = [
                sum(gains[i] for i in p[:j])
                for p in itertools.permutations(u)
                for j in range(len(u) + 1)
            ]
            self.assertEqual(max(values), sum(max(0, gains[i]) for i in u))
            self.assertLessEqual(max(values), sum(max(0, k) for k in gains))
