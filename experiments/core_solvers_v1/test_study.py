"""Development fixtures only. Thresholds and methods are fixed in advance."""

import unittest
import itertools
import numpy as np
from . import study as s


class Solver(unittest.TestCase):
    def test_order(self):
        for z in s.SEEDS:
            self.assertEqual(sorted(s.order("toy", z)), sorted(s.METHODS))
            self.assertEqual(s.order("toy", z), s.order("toy", z))

    def test_empty(self):
        e = np.array([[j, j + 1, 1] for j in range(10)], np.int32)
        p = s.start(11, e, 13)
        for m in s.METHODS:
            r = s.check(s.execute(m, 11, e, p, 13), 11, e, p, True)
            self.assertEqual(r["cut"], 10)
            self.assertEqual(r["status"], "EMPTY")

    def test_solver(self):
        s.base.pin(20)
        e = np.array(
            [[i, j, 1] for i, j in itertools.combinations(range(5), 2)]
            + [[0, 5, 1], [5, 6, 1], [6, 7, 1]],
            np.int32,
        )
        p = s.start(8, e, 912)
        self.assertEqual(len(p[0]), 5)
        for m in s.METHODS:
            with self.subTest(method=m):
                r = s.execute(m, 8, e, p, 912)
                s.check(r, 8, e, p, True)
                self.assertLessEqual(r["cut"], 9)
                if r["certified"]:
                    self.assertEqual(r["cut"], 9)
                with self.assertRaises(ValueError):
                    s.check(dict(r, ms=501), 8, e, p)
                with self.assertRaises(ValueError):
                    s.check(dict(r, cut=10), 8, e, p)

    def test_all_expansions(self):
        e = np.array(
            [[i, j, 1] for i, j in itertools.combinations(range(6), 2)]
            + [[0, 6, 1], [1, 6, 1], [3, 6, 1], [1, 7, 1], [4, 7, 1]],
            np.int32,
        )
        p = s.start(8, e, 93)
        self.assertEqual(len(p[0]), 6)
        for a in itertools.product((0, 1), repeat=6):
            b = np.asarray(a, np.uint8)
            x = s.restore_core(8, e, p, b)
            self.assertEqual(
                s.objective(x, e),
                max(
                    s.objective(np.array(a + q, np.uint8), e)
                    for q in itertools.product((0, 1), repeat=2)
                ),
            )
