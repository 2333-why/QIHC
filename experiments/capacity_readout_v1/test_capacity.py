"""Brute-force pair and matched-trajectory checks without using the evaluation inputs."""

from itertools import product
import unittest
import numpy as np
from experiments.feedback_blocks_v1.kernel import factors, heat, after
from .capacity import applies, combined, join, paths, solve, coeff
from .dataset import optimum, as_model


def toy(n):
    r = np.random.default_rng(n)
    return dict(
        n=n,
        capacity=n * 4,
        weight=r.integers(1, 15, n).tolist(),
        profit=r.integers(1, 12, n).tolist(),
    )


class Test(unittest.TestCase):
    def test_all_pairs(self):
        rng = np.random.default_rng(17)
        w, p, c = coeff(as_model(toy(13)))
        for _ in range(30):
            a = rng.integers(0, 2, (32, 13), dtype=np.int8)
            left = rng.permutation(13)[:6]
            score, z = join(a, w, p, c, left, a @ w, a @ p)
            rows = np.tile(a, (len(a), 1))
            rows[:, left] = np.repeat(a[:, left], len(a), axis=0)
            true = np.where(rows @ w <= c, rows @ p, -1)
            self.assertEqual(score, int(true.max()))
            self.assertTrue(z is None or (z @ w <= c and z @ p == score))

    def test_invalid_pair_and_tie(self):
        x = np.ones((7, 5), dtype=np.int8)
        p = np.ones(5, dtype=np.int64)
        w = p.copy()
        self.assertEqual(join(x, w, p, 0, np.array([2]), x @ w, x @ p), (-1, None))
        y = [1, 1, 1, 0, 0]
        out, one = combined(x, y, w, p, 3, [np.array([0, 3])])
        self.assertEqual(out, y)
        self.assertEqual(one, y)

    def test_reference_with_zero(self):
        c = toy(10)
        c["weight"][3] = 0
        c["profit"][1] = 0
        m = as_model(c)
        self.assertFalse(applies(m))
        w, p, cap = coeff(m)
        x = np.array(list(product([0, 1], repeat=10)))
        self.assertEqual(optimum(c), int((x @ p)[x @ w <= cap].max()))

    def test_path(self):
        for n in (15, 21, 27):
            m = as_model(toy(n))
            x, proposed, visited = paths(m, "test", 17)
            z = heat(m, factors(m), "test", 17, False, True)
            self.assertEqual(x, z)
            self.assertEqual(proposed.shape, (1792, n))
            self.assertTrue(
                {v.tobytes() for v in visited} <= {v.tobytes() for v in proposed}
            )
            res = after(m, factors(m), "test", 17, z, False)["program"]
            self.assertTrue(solve(m, "test", 17, res)["selected"])

    def test_wide(self):
        for n in (50, 100):
            m = as_model(toy(n))
            w, p, c = coeff(m)
            q = solve(m, "example", 29, external=True)["solutions"]

            def key(x):
                v = np.array(x)
                return (max(0, v @ w - c), -v @ p)

            self.assertLessEqual(key(q["proposals"]), key(q["one"]))
            for tag in ["one", "proposals", "visited", "uniform"]:
                self.assertLessEqual(key(q[tag]), key(q["baseline"]))

    def test_original_scores(self):
        from .run import original_score

        r = dict(gold=as_model(toy(10)), optimum=0)
        self.assertEqual(original_score(r, None), (0, 0, 0))
        self.assertEqual(original_score(r, [0] * 10), (1, 1, 1))
        r["optimum"] = 1
        self.assertEqual(original_score(r, [0] * 10), (0, 0, 1))
