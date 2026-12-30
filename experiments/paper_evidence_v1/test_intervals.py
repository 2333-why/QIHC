import unittest

from .intervals import cluster, estimates, get_effect, holm, ratio


class Intervals(unittest.TestCase):
    def test_group_dependence(self):
        cells = [{"cluster": k, "d": v} for k, v in zip("baba", [0, 1, 0, 0])]
        self.assertEqual(
            cluster(cells, "cluster", lambda r: r["d"], 2, sort=True), [0.5, 0]
        )
        with self.assertRaisesRegex(ValueError, "balance"):
            cluster(cells[:-1], "cluster", lambda r: r["d"], 2)

    def test_same_and_opposite(self):
        self.assertEqual(estimates([0] * 12), (0, 0, 0, 1))
        a, b, c, p = estimates([0.5] * 12)
        self.assertEqual((a, b, c), (50, 50, 50))
        self.assertGreater(p, 0)
        self.assertLess(p, 0.02)
        self.assertEqual(
            holm({"a": 0.02, "b": 0.01, "c": 0.01}), dict.fromkeys("abc", 0.03)
        )

    def test_totals_not_mean_of_ratios(self):
        rows = [dict(x=1, y=1), dict(x=1, y=3)]
        estimate, lo, hi = ratio(rows, "x", "y")
        self.assertEqual(estimate, 50)
        self.assertAlmostEqual(lo, 0)
        self.assertAlmostEqual(hi, 100 * 2 / 3)
        with self.assertRaisesRegex(ValueError, "denominator"):
            ratio([dict(x=1, y=0)], "x", "y")

    def test_direction(self):
        # Both changes yield one extra hit. Only the local archive lacks the point.
        row = dict(
            full=1, full_seen=1, raw=0, raw_seen=1, local=0, local_seen=0, late=1
        )
        self.assertEqual(
            [get_effect(row, k) for k in ("feedback", "guidance", "upper", "late")],
            [1, 1, 1, 0],
        )


if __name__ == "__main__":
    unittest.main()
