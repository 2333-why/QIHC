import unittest
from unittest.mock import patch
from collections import Counter

from . import design as d, decode as g


class TestPolicy(unittest.TestCase):
    def test_grid_and_ngrams(self):
        cs = d.cases()
        self.assertEqual(len(list(d.grid())), 12288)
        seen = set()
        for x, y in zip(cs[::2], cs[1::2], strict=True):
            self.assertEqual(x["settings"][:-2], y["settings"][:-2])
            self.assertEqual(x["tables"], y["tables"])
            self.assertNotEqual(x["notice"], y["notice"])
            for k in d.MODES:
                a, u = d.ask(x, k)
                b, v = d.ask(y, k)
                self.assertEqual(u, v)
                if k.endswith("no"):
                    self.assertIn("should the operator not use", a)
                self.assertNotEqual(a, b)
                d.matched(a.split(), b.split())
                seen.update((a, b))
        self.assertEqual(len(seen), 12800)
        with self.assertRaises(Exception):
            d.matched([0, 1, 2, 3], [0, 2, 1, 3])

    def test_table_and_order_shortcuts(self):
        table = {tuple(c["settings"]): c for c in d.cases()}
        pairs = Counter()
        first = Counter()
        for p, q in d.grid():
            a, b = table[p], table[q]

            def valid(r):
                f, w, k, o, x, g = r["settings"]
                parts = r["tables"].split(". ")
                self.assertEqual(
                    parts[x].rstrip(".").split()[-1], d.old.NAMES[w][k ^ x]
                )
                self.assertIn(
                    "Plan "
                    + d.PLANS[x]
                    + " has the following note on file. "
                    + d.wording.NOTES[f][g * 2],
                    r["notice"],
                )
                return k ^ x

            t = valid(a) ^ valid(b)
            pairs[p, q[:4], t] += 1
            first[p[0], int((p[2] ^ q[2]) == t)] += 1
        self.assertEqual(len(pairs), 12288)
        self.assertEqual(set(first.values()), {192})
        self.assertEqual(len(d.TESTS), 11)

    def test_sealing(self):
        spec = {"tag": "base"}
        tab = {"a" * 64: [56, 0.0, 1.0]}
        part = dict(table=tab, spec=spec, sha=d.value_digest(tab), index=6)
        with patch.object(d, "CHUNK", 1):
            self.assertEqual(g.check(part, spec, 6), tab)
            with self.assertRaises(Exception):
                g.check(part, spec, 5)
            tab["a" * 64][1] = 2
            with self.assertRaises(Exception):
                g.check(part, spec, 6)


if __name__ == "__main__":
    unittest.main()
