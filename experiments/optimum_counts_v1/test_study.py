import itertools
import random
import tempfile
import unittest

from qihc.generic.bounded import VERSION
from .study import build, enumerate_cube, score, pack


def model(linear, pairs=None, rows=(), sense="min"):
    return dict(
        schema=VERSION,
        variables=[dict(name=f"x{i}", lower=0, upper=1) for i in range(len(linear))],
        objective=dict(linear=linear, quadratic=pairs or [], sense=sense),
        constraints=[
            dict(id=f"c{i}", a=a, op=k, rhs=b) for i, (a, k, b) in enumerate(rows)
        ],
        logic=[],
    )


def simple(m):
    def dot(a, x):
        return sum(k * b for k, b in zip(a, x, strict=True))

    def good(row, x):
        y = dot(row["a"], x) - row["rhs"]
        return {"eq": y == 0, "ge": y >= 0, "le": y <= 0}[row["op"]]

    costs = {}
    line = m["objective"]
    for x in itertools.product((0, 1), repeat=len(m["variables"])):
        if all(good(r, x) for r in m["constraints"]):
            costs[x] = dot(line["linear"], x) + sum(
                w * x[i] * x[j] for i, j, w in line["quadratic"]
            )
    if not costs:
        return None, set()
    best = (max if line["sense"] == "max" else min)(costs.values())
    return best, {p for p, v in costs.items() if v == best}


class TestCube(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.exe = build(cls.folder.name)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_path(self):
        pairs = [[0, 1, -2], [1, 2, -2], [2, 3, -2]]
        ref = model([1, 2, 2, 1], pairs, sense="max")
        raw = model([1, 1, 1, 1], pairs, sense="max")
        q = enumerate_cube(self.exe, ref, raw, ref)
        self.assertEqual(q, [(3, 2, 2, "all"), (2, 3, 2, "mixed"), (3, 2, 2, "all")])

    def test_subset(self):
        ref = model([0, 0])
        r = enumerate_cube(self.exe, ref, model([1, 1]), model([0, 1]))
        self.assertEqual([a[1:3] for a in r], [(4, 4), (1, 1), (2, 2)])

    def test_infeasible_missing(self):
        q = enumerate_cube(
            self.exe, model([1]), model([1], rows=[([1], "ge", 2)]), None
        )
        self.assertEqual([r[-1] for r in q], ["all", "infeasible", "invalid"])

    def test_changing_optima(self):
        q = enumerate_cube(
            self.exe, model([-1, -2, -3]), model([1, 2, 3]), model([1, 0, -1])
        )
        self.assertEqual(q, [(-6, 1, 1, "all"), (0, 1, 0, "none"), (-1, 2, 0, "none")])

    def test_random_small(self):
        rng = random.Random(17)
        for z in range(48):
            n = rng.randrange(1, 9)

            def create(nr):
                vec = lambda: [rng.randint(-2, 2) for _ in range(n)]
                edges = [
                    [i, j, rng.randint(-4, 4)]
                    for i in range(n)
                    for j in range(i, n)
                    if rng.random() < 0.35
                ]
                rows = [
                    (vec(), rng.choice(("ge", "le", "eq")), rng.randint(-2, 2))
                    for _ in range(nr)
                ]
                return model(vec(), edges, rows, rng.choice(("max", "min")))

            ms = [create(0), create(z % 5), create(z % 3)]
            vals = [simple(m) for m in ms]
            self.assertEqual(
                [r[:3] for r in enumerate_cube(self.exe, *ms)],
                [(v, len(s), len(s & vals[0][1])) for v, s in vals],
            )


class TestScores(unittest.TestCase):
    def test_ratios(self):
        z = score(dict(gold=3, t=dict(count=4, both=2)), "t")
        self.assertEqual(
            z, dict(same=0, uniform=0.5, coverage=2 / 3, subset=0, some=1, missing=0)
        )

    def test_zero(self):
        z = score(dict(gold=3, t=dict(count=0, both=0)), "t")
        self.assertEqual(
            (z["same"], z["uniform"], z["subset"], z["missing"]), (0, 0.0, 0, 1)
        )

    def test_shape(self):
        with self.assertRaisesRegex(ValueError, "size"):
            pack(model([1]), 2)


if __name__ == "__main__":
    unittest.main()
