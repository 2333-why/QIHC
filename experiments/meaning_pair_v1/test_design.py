import unittest
import itertools
import random
from collections import Counter
import json
from . import design as d, decode


class Paired(unittest.TestCase):
    def test_flip_identity(self):
        rng = random.Random(147)
        for n in range(3, 10):
            for _ in range(6):
                e = list(itertools.combinations(range(n), 2))
                g = dict(n=n, edges=rng.sample(e, rng.randint(1, len(e))))
                if not any(sum(i in p for p in g["edges"]) % 2 for i in range(n)):
                    continue
                h = d.group("toy", g)
                scores = [d.cut(x, g["edges"]) for x in range(1 << n)]
                self.assertEqual(d.cut(h, g["edges"]) % 2, 1)
                opt = max(scores)
                for x, v in enumerate(scores):
                    z = scores[x ^ h]
                    self.assertEqual((v - z) % 2, 1)
                    self.assertFalse(v == z == opt)

    def test_design(self):
        graphs = d.source()
        cs = d.examples(graphs)
        self.assertEqual(len(cs), 1152)
        byid = {c["id"]: c for c in cs}
        for name, g in graphs.items():
            lo, hi = [byid[d.label(name, t)] for t in (0, 1)]
            self.assertEqual(lo["shard"], hi["shard"])
            self.assertEqual(lo["order"], hi["order"])
            self.assertEqual(Counter(d.short(lo).split()), Counter(d.short(hi).split()))
            a, b = [v["question"].splitlines() for v in (lo, hi)]
            self.assertEqual(sum(p != q for p, q in zip(a, b)), 1)
            self.assertEqual(a[1], b[1])
            payload = json.loads(a[1])
            self.assertEqual(payload["undirected edges"], g["edges"])
            h = sum(1 << i for i in payload["type Q"])
            self.assertEqual(d.cut(h, g["edges"]) % 2, 1)
            self.assertEqual(h, d.group(name, g))

    def test_choices(self):
        row = dict(prompt=9, output=1, logits=[0, 0], option=0)
        decode.validate_choice(row, 9)
        for k, v in (
            ("prompt", 8),
            ("output", 2),
            ("logits", [0, float("nan")]),
            ("option", 1),
        ):
            with self.assertRaises(Exception):
                decode.validate_choice({**row, k: v}, 9)

    def test_ambiguous(self):
        with self.assertRaises(ValueError):
            d.group("cycle", dict(n=4, edges=[[0, 1], [1, 2], [2, 3], [0, 3]]))
