"""Verify the explanatory identity against enumeration and the native operators."""

from itertools import product
import unittest
import numpy as np

from experiments.scale_pool_v1.test_pool import candidate, choices, value
from .mixing import measure


class TestMixing(unittest.TestCase):
    def compare(self, edges, x, y, brute=False):
        record = measure(edges.T, x, y)
        a = x.astype(np.int32) * 2 - 1
        b = y.astype(np.int32) * 2 - 1
        best = max(value(a, edges), value(b, edges))
        if brute:
            for f, side in (("differ_gain", True), ("agree_gain", False)):
                self.assertEqual(record[f] + best, max(choices(a, b, edges, side)))
        for m, f in enumerate(("differ_gain", "best_side_gain", "total_gain"), 1):
            child, d = candidate(a, b, edges, m)
            self.assertEqual(record[f] + best, value(child, edges))
            self.assertEqual(record[f] + best, value(a, edges) + d)
        return record

    def test_signed_all_parents(self):
        edges = np.asarray(
            [[0, 1, 2], [0, 2, -1], [1, 2, 1], [1, 3, -2], [2, 3, -1]], np.int32
        )
        for bits in product(range(2), repeat=8):
            x, y = np.asarray(bits, np.uint8).reshape((2, 4))
            self.compare(edges, x, y, brute=True)

    def test_six_vertex_example(self):
        edges = np.array([(i, i + 1, 1) for i in range(5)], np.int32)
        x, y = np.asarray([list("011100"), list("001001")], np.uint8)
        r = self.compare(edges, x, y, brute=True)
        self.assertEqual([r["first_cut"], r["second_cut"]], [2, 3])
        self.assertEqual(
            [
                r[k]
                for k in ("differ_gain", "best_side_gain", "extra_gain", "total_gain")
            ],
            [0, 1, 1, 2],
        )

    def test_disconnected_and_ties(self):
        rng = np.random.default_rng(5192)
        for n in [12, 75, 291]:
            for _ in range(12):
                e = np.array(
                    [
                        (i, j, int(rng.choice([-2, -1, 1, 2])))
                        for i in range(n - 3)
                        for j in range(i + 1, n - 3)
                        if rng.random() < 3 / n
                    ],
                    np.int32,
                )
                x, y = rng.integers(2, size=(2, n), dtype=np.uint8)
                self.compare(e, x, y)
                for q in [x, 1 - x]:
                    self.assertEqual(self.compare(e, x, q)["total_gain"], 0)


if __name__ == "__main__":
    unittest.main()
