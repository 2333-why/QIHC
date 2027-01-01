"""Verify optimum values conditional on every assignment of the residual graph."""

import copy
import itertools
import unittest
import numpy as np
from . import engine as e


def rows(edges):
    return np.asarray(edges, np.int32).reshape((-1, 3))


def brute(n, edges, depth):
    x = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.uint8)
    i, j, w = edges.T
    score = (x[:, i] != x[:, j]) @ w.astype(np.int64)
    _, keep, links, meta = e.profile(n, edges, depth, x[0])
    key = x[:, keep] @ (1 << np.arange(len(keep)))
    opt = {}
    for v, s in zip(key, score):
        opt[v] = max(opt.get(v, -(10**10)), int(s))
    for k in sorted(opt):
        cand = x[int(np.flatnonzero(key == k)[0])]
        y, a, b, m = e.profile(n, edges, depth, cand)
        assert np.array_equal(a, keep) and np.array_equal(b, links)
        assert int(m[4]) == opt[k] and e.objective(y, edges) == opt[k]
    return meta


class Test(unittest.TestCase):
    def test_triangle_half_units(self):
        # Three leaves of a unit star embedded in a clique so they cannot be removed first.
        edges = rows(
            [(i, j, 1) for i, j in itertools.combinations(range(5), 2)]
            + [(i, 5, 1) for i in range(3)]
        )
        info = brute(6, edges, 3)
        self.assertEqual((info[0], info[3], info[5], info[9]), (5, 1, 3, 1))

    def test_all_signed_triangles(self):
        for w in itertools.product((-2, -1, 1, 2), repeat=3):
            ed = rows(
                [(i, j, a) for (i, j), a in zip(itertools.combinations(range(3), 2), w)]
            )
            m = brute(4, ed, 2)
            self.assertEqual(m[0], 0)

    def test_random_conditional(self):
        rng = np.random.default_rng(18271)
        for _ in range(100):
            n = int(rng.integers(4, 10))
            pairs = list(itertools.combinations(range(n), 2))
            w = rng.choice([-3, -2, -1, 1, 2, 3], len(pairs))
            graph = rows(
                [(a, b, c) for (a, b), c in zip(pairs, w) if rng.random() < 0.48]
            )
            if len(graph):
                for d in (2, 3):
                    brute(n, graph, d)

    def test_invariant(self):
        # Maximizing out v in v(a+b+c-2) yields abc, a nonquadratic boundary table.
        z = list(itertools.product((0, 1), repeat=3))
        cubic = sum((-1) ** (3 - sum(x)) * max(0, sum(x) - 2) for x in z)
        self.assertEqual(cubic, 1)
        for w in itertools.product((-3, -1, 1, 2), repeat=3):
            vals = [
                max(sum(v * (s != y) for s, v in zip(x, w)) for y in (0, 1)) for x in z
            ]
            self.assertEqual(sum((-1) ** (3 - sum(x)) * v for x, v in zip(z, vals)), 0)

    def test_complete(self):
        n = 301
        ed = rows([(i, i + 1, 1) for i in range(n - 1)])
        for a in ("heat2", "cyclic3"):
            m = e.run(n, ed, 1001, a, 60)
            self.assertEqual(
                (m["stats"]["core_vertices"], m["stats"]["value"]), (0, n - 1)
            )
            with self.assertRaises(ValueError):
                v = copy.deepcopy(m)
                v["stats"]["last_ms"] = 100
                e.check(v, n, ed, a, 60)

    def test_timed_six(self):
        n = 81
        ed = rows(
            sorted(
                set(
                    (min(j, (j + w) % n), max(j, (j + w) % n), 1)
                    for w in (1, 7, 19)
                    for j in range(n)
                )
            )
        )
        vals = [e.run(n, ed, 111, a, 12) for a in e.ARMS]
        self.assertEqual(len({m["stats"]["warm"] for m in vals}), 1)
        self.assertTrue(
            all(m["stats"]["visits"] and m["stats"]["core_vertices"] == n for m in vals)
        )

    def test_deadline(self):
        n = 501
        ed = rows([(i, i + 1, 1) for i in range(n - 1)])
        for a in e.ARMS:
            m = e.run(n, ed, 31, a, 0.000001)
            self.assertEqual(m["stats"]["value"], 0)
