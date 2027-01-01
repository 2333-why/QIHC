"""Compare the variance formula to complete enumeration on small tables."""

from itertools import product
import unittest
import numpy as np
from .crossed import components, crossed


class CrossTest(unittest.TestCase):
    def test_tiny_exhaustive(self):
        strata = {0: [0, 1], 1: [2, 3]}
        rng = np.random.default_rng(3161)
        for x in (
            np.ones((4, 3)),
            np.arange(12).reshape(4, 3),
            rng.integers(-3, 8, size=(4, 3)),
        ):
            v = components(x, strata)
            a = list(product((0, 1), repeat=2))
            b = list(product((2, 3), repeat=2))
            c = list(product((0, 1, 2), repeat=3))
            results = np.array(
                [
                    [x[list(g + h)][:, list(k)].mean() for k in c]
                    for g, h in product(a, b)
                ]
            )
            self.assertAlmostEqual(v["graph"], results.mean(1).var())
            self.assertAlmostEqual(v["style"], results.mean(0).var())
            self.assertAlmostEqual(sum(v.values()), results.var())

    def test_repeated_ids(self):
        with self.assertRaises(Exception):
            components(np.ones((2, 4)), {0: [0, 0]})

    def test_reweight(self):
        rng = np.random.default_rng(412)
        for s in (24, 32):
            mat = rng.integers(0, 33, size=(10, 4))
            b = rng.integers(0, 2, size=(s * 96, 2))
            rows = np.array([mat[:, 2 * i + j] for i, j in b]).T.reshape(10, s, 96)
            np.testing.assert_allclose(
                crossed(mat, b, s), rows.mean(2) * 100 / 32, rtol=0, atol=1e-12
            )


if __name__ == "__main__":
    unittest.main()
