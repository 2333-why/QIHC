import unittest
import numpy as np
from .study import endpoints, savings, success_cost, draws


class TokenTest(unittest.TestCase):
    def test_tight(self):
        for x in (np.array([2, 8]), np.array([11, 2])):
            y = np.array([4, 6, 8])
            ratios = [
                (x[0] * a + x[1] * b) / ((y[0] + d * y[1]) * a + y[2] * b)
                for a, b in ((0, 1), (1, 0), (2, 7), (1, 1))
                for d in (0, 0.5, 1)
            ]
            self.assertEqual(max(ratios), endpoints(x, y))

    def test_savings(self):
        r = savings(np.array([3, 2, 5]), np.array([6, 2, 4]), draws(3))
        self.assertAlmostEqual(1 / 6, r["saved"])
        self.assertEqual((r["fewer"], r["same"], r["more"]), (1, 1, 1))

    def test_zero(self):
        x = np.ones((3, 2))
        y = np.ones((3, 3))
        self.assertIsNone(
            success_cost(x, y, np.ones(3), np.zeros(3), draws(3))["per_hit"]
        )
        z = success_cost(x, y, np.ones(3), np.array([0, 1, 0]), draws(3))
        self.assertAlmostEqual(z["per_hit"]["max_ratio"], 1 / 3)
        self.assertAlmostEqual(z["per_hit"]["equal_ratio"], 2 / 9)

    def test_bad_length(self):
        with self.assertRaises(ValueError):
            savings(np.array([-1]), np.array([1]), draws(1))
        with self.assertRaises(ValueError):
            savings(np.array([1]), np.array([0]), draws(1))
