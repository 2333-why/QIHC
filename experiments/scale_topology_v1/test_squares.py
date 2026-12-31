"""Check the square packing proof by brute force on small tori."""

import unittest
import numpy as np

from .squares import construct, verify


class TestSquares(unittest.TestCase):
    def test_exact_tiny_graph(self):
        # Score all 2^16 assignments without using the certificate builder.
        bits = np.arange(2**16)[:, None] >> np.arange(16)
        a = (bits % 2).reshape((-1, 4, 4)).astype(np.uint8)
        right = a ^ np.roll(a, -1, axis=2)
        down = a ^ np.roll(a, -1, axis=1)
        rng = np.random.default_rng(220)
        for _ in range(12):
            h, v = rng.integers(2, size=(2, 4, 4), dtype=np.uint8)
            mask, x, y = construct(h, v)
            bound = verify(h, v, mask, x, y)
            true = (right == h).sum((1, 2)) + (down == v).sum((1, 2))
            self.assertLessEqual(int(max(true)), bound["satisfied_upper"])
            self.assertEqual(bound["frustrated"], bound["matched"] + bound["packed"])

    def test_extremes(self):
        z = np.zeros((6, 6), np.uint8)
        for h, v, expected in [(z, z, 0), (z, np.indices((6, 6))[1] % 2, 18)]:
            rec = verify(h, v, *construct(h, v))
            self.assertEqual(rec["packed"], expected)

    def test_invalid_certificate(self):
        h = np.zeros((6, 6), np.uint8)
        v = np.indices((6, 6))[1] % 2
        take, a, b = construct(h, v)
        with self.assertRaisesRegex(ValueError, "packing shares"):
            verify(h, v, np.ones_like(take), a, b)
        with self.assertRaisesRegex(ValueError, "matching"):
            verify(h, v, take, a, a)
        with self.assertRaisesRegex(ValueError, "packing bound"):
            verify(h, v, take, a[1:], b[1:])
        with self.assertRaisesRegex(ValueError, "even face"):
            verify(h, h, take, a, b)


if __name__ == "__main__":
    unittest.main()
