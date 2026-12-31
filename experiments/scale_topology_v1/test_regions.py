"""Brute-force the region bound and reject edge reuse, missing and even labels."""

import unittest
import numpy as np

from . import regions, squares


class TestRegions(unittest.TestCase):
    def test_paths(self):
        for n in (6, 8, 10, 12, 16):
            h = np.zeros((n, n), np.uint8)
            v = np.zeros_like(h)
            h[1 : n // 2 + 1, 0] = 1
            filled, _, _ = squares.construct(h, v)
            self.assertEqual(filled.sum(), 2)
            value = sum(layer.max() for layer in regions.construct(h, v, filled))
            # Two odd faces at distance n/2. The all-zero cut attains the bound.
            self.assertEqual(2 + value, n // 2)

    def test_random(self):
        bits = np.arange(2**16)[:, None] >> np.arange(16)
        a = (bits % 2).reshape((-1, 4, 4)).astype(np.uint8)
        right = a ^ np.roll(a, -1, axis=2)
        down = a ^ np.roll(a, -1, axis=1)
        rng = np.random.default_rng(851)
        gains = 0
        for _ in range(50):
            h, v = rng.integers(2, size=(2, 4, 4), dtype=np.uint8)
            mask, x, y = squares.construct(h, v)
            bound = squares.verify(h, v, mask, x, y)["satisfied_upper"]
            for labels in regions.construct(h, v, mask):
                bound -= labels.max()
                gains += labels.max()
            true = (right == h).sum((1, 2)) + (down == v).sum((1, 2))
            self.assertLessEqual(int(max(true)), bound)
        self.assertGreater(gains, 0)

    def test_corruption(self):
        h = np.zeros((8, 8), np.uint8)
        v = np.zeros_like(h)
        h[1:5, 0] = 1
        mask, _, _ = squares.construct(h, v)
        used = regions.initial(h, v, mask)
        good = next(regions.construct(h, v, mask))
        count, updated = regions.boundaries(h, v, good, used)
        self.assertEqual(count, 2)
        for bad, message in [
            (good * 2, "missing"),
            (np.ones_like(good), "non-odd"),
            (mask.reshape(h.shape).astype(int), "edge reuse"),
            (np.arange(64).reshape(h.shape), "shared boundary"),
        ]:
            with self.assertRaisesRegex(ValueError, message):
                regions.boundaries(h, v, bad, used)
        with self.assertRaisesRegex(ValueError, "edge reuse"):
            regions.boundaries(h, v, good, updated)


if __name__ == "__main__":
    unittest.main()
