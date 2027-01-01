"""Small checks of coupled lane conflicts and class maxima."""

import math
import unittest

import numpy as np
from . import allocations as a


class Allocations(unittest.TestCase):
    def test_sizes(self):
        self.assertEqual((len(a.A), len(a.CLASSES), a.HALVES.sum()), (6561, 45, 9))
        for v, n in zip(a.CLASSES, a.SIZES, strict=True):
            self.assertEqual(
                math.factorial(8) // math.prod(math.factorial(j) for j in v), n
            )

    def test_constant(self):
        x = np.zeros((3, 2, 8), np.int64)
        x[:, 0] = 7
        x[:, 1] = 9
        self.assertEqual(set(a.policy(x).values()), {32 * a.SCALE})

    def test_conflicting_lane(self):
        x = np.zeros((3, 2, 8), np.int64)
        x[0, 0, 3] = 12
        x[1, 1, 3] = 11
        x[1, 1, 2] = 5
        r = a.policy(x)
        self.assertEqual(r["known"], 46 * a.SCALE)
        self.assertEqual(r["any"], 34 * a.SCALE)
        self.assertEqual(r["groups"], 24 * a.SCALE)
        x[2, 1, 7] = 11
        r = a.policy(x)
        self.assertEqual(r["any"], r["known"])
        self.assertEqual(r["groups"], r["known"])
        self.assertLess(r["random"], r["known"])

    def test_counts(self):
        rng = np.random.default_rng(156)
        for n in (1, 2, 7, 10, 500000):
            for i in range(10):
                x = rng.integers(n, size=(3, 2, 8))
                r = a.policy(x)
                y = x[:, :, rng.permutation(8)]
                self.assertEqual(a.policy(y)["random"], r["random"])

    def test_fallback(self):
        x = np.zeros((3, 3, 2, 2, 8), np.int32)
        self.assertTrue((a.lane_max(x, 4, 10)[:, 1] == 4).all())
        x[1, 1, 0, 0, 2] = 2
        with self.assertRaises(ValueError):
            a.lane_max(x, 4, 10)

    def test_table(self):
        base = dict(
            m=15,
            known=50,
            early=49,
            late=43,
            fixed=44,
            halves=45,
            groups=46,
            random=47,
            any=48,
        )
        z = a.summarize([base] * 1728)
        self.assertEqual(z["differences"]["early-any"]["strict_all"], 576)
        self.assertEqual(z["differences"]["known-groups"]["trials"], [1728, 0, 0])


if __name__ == "__main__":
    unittest.main()
