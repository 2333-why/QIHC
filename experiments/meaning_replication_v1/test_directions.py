"""Enumerate all possible returns for two rules and two trajectories."""

from itertools import product
import unittest
from .directions import gap


class Contrast(unittest.TestCase):
    def test_all(self):
        for a, b, x, u, y, v in product((0, 1), repeat=6):
            left = [x, u][:: 1 - 2 * a]
            right = [y, v][:: 1 - 2 * b]
            best = max(sum(q) for q in zip(left, right, strict=True))
            diff = gap(a, b, x - u, y - v)
            self.assertEqual(diff, x + y - best)
            self.assertEqual(diff > 0, a != b and x > u and y > v)
