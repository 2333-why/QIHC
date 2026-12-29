import unittest
from .paired_cost import compare, event, ROUTES


class TestPairs(unittest.TestCase):
    def test_strict_and_symmetric(self):
        self.assertEqual(event(20, 21, 2, 0, 3), (2, 0, 1))
        self.assertEqual(event(21, 20, 1, 1, 3), (0, 2, 1))
        self.assertEqual(event(20, 20, 3, 0, 3), (0, 0, 3))
        self.assertEqual(event(21, 20, 1, 1, 1), (0, 0, 1))

    def test_reused_across_routes(self):
        rows = [(r, "a", 19, 20, 2, 1, 0) for r in ROUTES]
        self.assertEqual(compare(rows, n=1)["direct"]["guided"]["trials"], 3)
        for bad in (rows[:-1], rows+rows, rows[1:]+[("direct", "a", 18, 20, 2, 1, 0)]):
            with self.assertRaises(ValueError):
                compare(bad, n=1)

    def test_counts(self):
        with self.assertRaises(ValueError):
            event(19, 10, 3, 1, 1)
