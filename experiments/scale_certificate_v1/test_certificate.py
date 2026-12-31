"""Exhaust the base and its nontrivial covers. No published returns are inputs."""

import random
import unittest
from .certificate import TYPES, D, bound, value, thresholds
from .build import fit, witness


def values(data):
    linear, edges = data
    for m in range(1 << len(linear)):
        x = [(m >> j) & 1 for j in range(len(linear))]
        yield (
            sum(p * z for p, z in zip(x, linear))
            - sum(r * x[i] * x[j] for i, j, r in edges),
            sum(x[i] != x[j] for i, j, r in edges),
        )


def lift(data, k, rng):
    linear, edges = data
    new = []
    for i, j, r in edges:
        cols = list(range(k))
        rng.shuffle(cols)
        new.extend((k * i + u, k * j + v, r) for u, v in enumerate(cols))
    return ([z for z in linear for _ in range(k)], new)


class TestCertificate(unittest.TestCase):
    def test_all_raw_optima(self):
        rng = random.Random(7862)
        for t in range(14):
            n = 3 + t % 3
            edges = [
                (i, j, rng.choice([2, 2, 4]))
                for i in range(n)
                for j in range(i + 1, n)
                if rng.random() < 0.62 or j == 1
            ]
            row = ([rng.randint(-2, 12) for _ in range(n)], edges)
            b = witness(row)
            self.assertEqual(value(row, b), max(values(row))[0])
            for mode in TYPES:
                coef, cap = fit(row, b, mode)
                self.assertEqual(bound(row, b, coef, mode), cap)
                for k in (1, 2, 3 if n <= 4 else 2):
                    enlarged = lift(row, k, rng)
                    raw, truth = max(values(enlarged))
                    self.assertGreaterEqual(raw, k * value(row, b))
                    self.assertLessEqual(D * truth, k * cap)
                    if mode == "score":
                        for score, cut in values(enlarged):
                            if score >= k * value(row, b):
                                self.assertLessEqual(D * cut, k * cap)

    def test_arbitrary_certificates_and_rounding(self):
        rng = random.Random(74993)
        data = ([-3, 3, 7, 0], [(0, 1, 2), (1, 2, 4)])
        self.assertEqual(thresholds(data), ([-2, 4, 8, 0], [-4, 2, 4, 0]))
        b = witness(data)
        self.assertEqual(value(data, b), max(values(data))[0])
        for _ in range(8):
            p = [rng.randrange(1000000) for z in range(9)] + [
                rng.randrange(-D, D) for z in range(4)
            ]
            _, score = max(values(lift(data, 2, rng)))
            self.assertLessEqual(D * score, 2 * bound(data, b, p, "stationary"))

    def test_wrong_field(self):
        # Forced neighbors on the same side. An optimum cannot cut this edge.
        data = ([5, 5], [(0, 1, 2)])
        j = witness(data)
        self.assertEqual(j, 3)
        for mode in TYPES:
            _, cap = fit(data, j, mode)
            self.assertLess(cap, D)
        with self.assertRaisesRegex(ValueError, "mask"):
            value(data, 4)
        for wrong in (-1, 1.0, True):
            with self.assertRaises(ValueError):
                bound(data, j, [wrong] + [0] * 6, "stationary")
        with self.assertRaisesRegex(ValueError, "multipliers"):
            bound(data, j, [1, 1, 0, 0, 0, 0, 0], "score")

    def test_exact_cut_not_excluded(self):
        # A triangle has base optimum two and its double cover can attain six.
        data = ([2, 2, 2], [(0, 1, 2), (0, 2, 2), (1, 2, 2)])
        for mode in TYPES:
            _, cap = fit(data, witness(data), mode)
            self.assertEqual(cap, 3 * D)


if __name__ == "__main__":
    unittest.main()
