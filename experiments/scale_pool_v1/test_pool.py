"""Enumerate both orientations and compare every state of short controlled runs."""

import unittest
import numpy as np
from itertools import product
from experiments.scale_cut_v1.engines import common, objective
from .engines import compiled, POOL, run


def value(s, e):
    return objective((s > 0).astype(np.uint8), e)


def candidate(x, y, e, mode):
    z = np.empty_like(x)
    gain = compiled().try_pair(
        len(x), len(e), e.ctypes.data, x.ctypes.data, y.ctypes.data, mode, z.ctypes.data
    )
    return z, gain


def choices(x, y, e, side):
    # Brute force all orientations preserving agreed edges and the other side.
    i, j, _ = e.T
    fixed = x[i] * x[j] == y[i] * y[j]
    for a in product((-1, 1), repeat=len(x)):
        z = np.asarray(a, np.int32)
        if np.all(((x != y) == side) | (x == z)) and np.all(
            ((x[i] * x[j]) == (z[i] * z[j]))[fixed]
        ):
            yield value(z, e)


def fixture():
    g = np.random.default_rng(736)
    n = 57
    e = np.array(
        [
            (i, j, g.choice([-1, 1, 2]))
            for i in range(n)
            for j in range(i + 1, n)
            if g.random() < 0.085
        ],
        np.int32,
    )
    warm, t = common(n, e, 76)
    return n, e, warm, t


class TestPool(unittest.TestCase):
    def test_symmetric(self):
        e = np.array(
            [[0, 1, 2], [0, 2, -1], [1, 2, 1], [1, 3, -2], [2, 3, -1]], dtype=np.int32
        )
        for a in product((-1, 1), repeat=8):
            x, y = np.asarray(a[:4], np.int32), np.asarray(a[4:], np.int32)
            ans = [max(choices(x, y, e, s)) for s in [True, False]]
            prev = max(value(x, e), value(y, e))
            for m in [1, 2, 3]:
                z, gain = candidate(x, y, e, m)
                score = value(z, e)
                self.assertEqual(score - value(x, e), gain)
                self.assertGreaterEqual(score, prev)
                if m != 3:
                    self.assertEqual(score, ans[0] if m == 1 else max(ans))
                prev = score
                for i, j, _ in e:
                    if x[i] * x[j] == y[i] * y[j]:
                        self.assertEqual(x[i] * x[j], z[i] * z[j])

    def test_six_vertex_path(self):
        e = np.asarray([(i, i + 1, 1) for i in range(5)], np.int32)
        x = np.array([-1, 1, 1, 1, -1, -1], dtype=np.int32)
        y = np.array([-1, -1, 1, -1, -1, 1], dtype=np.int32)
        variants = [candidate(x, y, e, k)[0] for k in (1, 2, 3)]
        self.assertEqual([value(z, e) for z in (x, y, *variants)], [2, 3, 3, 4, 5])

    def test_trajectory(self):
        n, e, initial, _ = fixture()
        x = 2 * initial.astype(np.int32) - 1
        for arm in POOL.values():

            def path(mode):
                data = np.empty((260, n, 1 if arm == 7 else 8), np.int32)
                ret = compiled().trajectory(
                    n,
                    len(e),
                    e.ctypes.data,
                    x.ctypes.data,
                    8691,
                    mode,
                    len(data),
                    data.ctypes.data,
                )
                self.assertEqual(ret, 0)
                self.assertTrue(np.all(np.abs(data) == 1))
                return data

            np.testing.assert_equal(path(arm), path(-arm))

    def test_times(self):
        n, e, warm, t = fixture()
        for a in POOL:
            r = run(a, e, warm, 8691, [10, 50], t)
            self.assertGreater(r["merges"], 0)
            self.assertEqual(r["checkpoints"] <= r["merges"], True)
            self.assertEqual(len(r["total"]), 2)


if __name__ == "__main__":
    unittest.main()
