"""Compare a hub elimination certificate to all raw maximizers of a small graph."""

import unittest

from .example import forest
from .test_certificate import values


class Example(unittest.TestCase):
    def test_decomposition(self):
        fields = [2, 2, 2, 2, 4, 0, 4]
        edges = [(0, i, 2) for i in range(1, 7)] + [(4, 5, 2), (5, 6, 2)]
        row = forest((fields, edges))
        scores = list(values((fields, edges)))
        high = max(scores)[0]
        self.assertEqual(high, row["raw"])
        self.assertEqual({b for a, b in scores if a == high}, {row["cut"]})
        with self.assertRaisesRegex(ValueError, "tree"):
            forest((fields, edges + [(4, 6, 2)]))
        with self.assertRaisesRegex(ValueError, "hub"):
            forest(([6] + fields[1:], edges))


if __name__ == "__main__":
    unittest.main()
