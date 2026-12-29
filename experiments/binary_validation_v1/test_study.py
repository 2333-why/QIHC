import unittest
from collections import Counter
from .study import partition, analyze


def cases():
    return [
        dict(id=f"{f}-{n}-{v}-{i}", family=f, variable_names=["x"] * n, variant=v)
        for f in range(6)
        for n in (15, 21, 27)
        for v in (0, 1)
        for i in range(12)
    ]


class Panel(unittest.TestCase):
    def test_balance(self):
        cs = cases()
        a, b = partition(cs), partition(cs[::-1])
        self.assertEqual(len({r["id"] for s in a.values() for r in s}), 432)
        for k, rows in a.items():
            self.assertEqual(len(rows), 144)
            self.assertEqual({v["id"] for v in rows}, {v["id"] for v in b[k]})
            self.assertEqual(
                set(
                    Counter(
                        (x["family"], len(x["variable_names"]), x["variant"])
                        for x in rows
                    ).values()
                ),
                {4},
            )

    def test_missing(self):
        cs = cases()
        with self.assertRaises(ValueError):
            partition(cs[:-1])
        cs[-1]["id"] = cs[0]["id"]
        with self.assertRaises(ValueError):
            partition(cs)

    def test_paired(self):
        def draft(i, n):
            return dict(
                id=str(i),
                prompt=5 * n,
                tokens=2 * n,
                hits=dict(full=[n - 1] * 3, highs=[n - 1]),
            )

        a, b = ([draft(i, n) for i in range(30)] for n in (1, 2))
        z = analyze(a, b)
        self.assertEqual(z["cost"]["total"]["saved"], 0.5)
        self.assertEqual(z["tests"]["full"]["delta"], -1.0)
        self.assertAlmostEqual(z["tests"]["highs"]["holm"], 2 / 5001)
        with self.assertRaises(ValueError):
            analyze(a, b[::-1])
