"""Paired filters require both sizes and every seed, even on divergent graphs."""

import unittest
import numpy as np
from .scale_effect import interaction


class TimingTest(unittest.TestCase):
    def test_pairs(self):
        low = np.array([[2, 3], [0, 1], [5, 6]])
        high = np.array([[3, 4], [4, 11], [2, 3]])
        active = np.array([[1, 1], [1, 1], [1, 0]], dtype=bool)
        timely = np.array([[1, 1], [0, 1], [1, 1]], dtype=bool)
        got = interaction(low, high, timely, active)
        self.assertEqual(got["all"]["n"], 3)
        self.assertEqual(got["timely"]["n"], 2)
        self.assertEqual(got["active"]["n"], 2)
        self.assertAlmostEqual(got["all"]["change"], 5 / 3)
        self.assertEqual(got["timely"]["change"], -1)
        self.assertEqual(got["active"]["change"], 4)

    def test_empty(self):
        z = np.zeros((4, 3))
        out = interaction(z, z, z > 0, z > 0)
        self.assertIsNone(out["timely"]["change"])
        self.assertIsNone(out["active"]["small"])
        self.assertEqual(out["all"]["change"], 0)
