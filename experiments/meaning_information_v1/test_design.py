from itertools import product
import unittest
import numpy as np
from . import design as d


class Design(unittest.TestCase):
    def test_groups_and_cycles(self):
        for i in range(30):
            a = d.wiring(i, 64, 16)
            self.assertEqual(a.shape, (128, 2))
            self.assertTrue(np.all(a[:, 0] < a[:, 1]))
            self.assertEqual(len(set(map(tuple, a))), 128)
            for edges in a.reshape(4, 32, 2):
                np.testing.assert_array_equal(np.sort(edges.ravel()), np.arange(64))
            for group in a.reshape(16, 8, 2):
                self.assertEqual(len(np.unique(group)), 16)
            np.testing.assert_array_equal(a, d.wiring(i, 64, 16))

    def test_little_endian(self):
        bits = d.orientations(b"\x85" + bytes(d.SIZE - 1))
        self.assertEqual(bits[0, :8].tolist(), [1, 0, 1, 0, 0, 0, 0, 1])
        self.assertEqual(int(bits.sum()), 3)

    def test_extremal_block(self):
        # All 16 sign patterns on a properly edge-colored K4,4.
        # Optimize every independent subset against every exterior assignment.
        edge = [(i, 4 + j, (i + j) % 4) for i in range(4) for j in range(4)]
        signs = np.array(list(product((0, 1), repeat=4)))
        x = np.array(list(product((0, 1), repeat=8)))
        scores = sum(x[:, i, None] ^ x[:, j, None] ^ signs[:, k] for i, j, k in edge)
        for size in range(5):
            best = scores.reshape(2**size, -1, 16).max(0)
            np.testing.assert_array_equal(
                best.mean(1), np.full(256 // (2**size), 8 + 0.75 * size)
            )
            for k in range(4):
                self.assertLessEqual(
                    np.abs(best - best[:, np.arange(16) ^ (1 << k)]).max(), 4
                )
        self.assertEqual(float(best.mean() / 16), 11 / 16)

    def test_bound(self):
        self.assertEqual(d.LIMIT, 67108873)
        v = d.known_bits(0.5)
        self.assertAlmostEqual(v["upper"], 0.7538314410034413)
        self.assertAlmostEqual(v["deduction"], 0.050994725639183676)
        self.assertFalse(v["passed"])
        self.assertEqual(v["minimum"], 0)
        v = d.known_bits(0.9)
        self.assertTrue(v["passed"])
        self.assertGreater(v["minimum"], 0)


if __name__ == "__main__":
    unittest.main()
