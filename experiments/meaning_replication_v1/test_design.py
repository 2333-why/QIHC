"""Dry runs require no model, server, or production outputs."""

from collections import Counter
import unittest

from experiments.confirm_v1.cohort import Seen
from . import design as d
from . import decode


class Replication(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gs = d.select(d.original.sparse_screen(Seen()))

    def test_independent_cells(self):
        self.assertFalse(set(d.SEEDS) & set(d.original.SEEDS))
        self.assertEqual(len(d.config()["writers"]), 2)
        self.assertEqual(len(d.TESTS), 6)
        self.assertEqual(len(self.gs), 1152)
        self.assertNotEqual(
            self.gs["p0000"]["edges"], d.original.draw(15, 0, 0, 0)["edges"]
        )
        self.assertIs(decode.frozen, d.original.prev.frozen)
        self.assertIs(d.panel.b, decode.frozen.base)

    def test_shards(self):
        cs = d.cases(self.gs)
        for j in (0, 1):
            counts = Counter()
            for c in cs[j::2]:
                g = self.gs[c["graph"]]
                self.assertTrue(c["id"].startswith("np"))
                counts[g["n"], g["density"], g["wording"]] += 1
            self.assertEqual(counts, Counter(dict.fromkeys(d.CELLS, 24)))

    def test_odd_cycle(self):
        for g in self.gs.values():
            deg = Counter(v for j in g["cycle"] for v in g["edges"][j])
            self.assertEqual(set(deg.values()), {2})
            self.assertEqual(len(set(g["mixed"]) & set(g["cycle"])) % 2, 1)
            self.assertEqual(len(g["mixed"]), 2 * (len(g["edges"]) // 4) + 1)

    def test_tampering(self):
        copy = dict(self.gs)
        copy["p0001"] = dict(copy["p0001"], cycle=[])
        with self.assertRaises(Exception):
            d.cases(copy)
        with self.assertRaises(Exception):
            decode.setup("wrong")
