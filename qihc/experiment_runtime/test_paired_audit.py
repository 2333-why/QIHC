import unittest
import numpy as np
from .paired_audit import check_equal, recalculate, draw_rows


class TestPaired(unittest.TestCase):
    def test_constant_and_tied(self):
        a = np.array([[1, 0], [0, 1], [1, 0], [1, 0]])
        v = recalculate({"x": a, "zero": a - a}, {0: [0, 1], 1: [2, 3]}, 134, 113)
        check_equal(v["x"]["ci"], [0.5, 0.5], "constant")
        self.assertEqual(v["zero"]["p"], 1)
        self.assertEqual(v["x"]["graphs_won"], 4)
        self.assertEqual(v["x"]["trials"], 8)
        self.assertAlmostEqual(v["x"]["holm"], min(1, 2 * v["x"]["p"]))

    def test_paired_resampling(self):
        from experiments.chain_scale_v1.report import paired

        labels = [(j % 4,) for j in range(24)]
        groups = {k: [i for i, y in enumerate(labels) if y == k] for k in set(labels)}
        rng = np.random.default_rng(41)
        x = {f"t{i}": rng.normal(size=(24, 3)) for i in range(6)}
        expected = paired(labels, list(x.values()), names=list(x), seed=89, draws=361)
        check_equal(recalculate(x, groups, 89, 361), expected, "random")

    def test_bad_data(self):
        with self.assertRaises(ValueError):
            list(draw_rows({0: [0, 0]}, np.random.default_rng(1), 2))
        with self.assertRaises(ValueError):
            recalculate({"x": np.array([[np.nan]])}, {0: [0]}, 1)
        with self.assertRaises(ValueError):
            check_equal({"a": 2}, {"a": 1}, "bad")
        with self.assertRaises(ValueError):
            check_equal([0], [0, 0], "shape")
