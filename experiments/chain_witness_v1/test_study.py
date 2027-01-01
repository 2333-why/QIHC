"""Check assignment deduplication, routing, and non-equivalent signs."""

import unittest
from . import study as s


class Routing(unittest.TestCase):
    def test_disjoint(self):
        g = dict(n=4, edges=[[0, 1], [1, 2], [2, 3]])
        true = [[i, j, 1] for i, j in g["edges"]]
        neg = [[i, j, -1] for i, j in g["edges"]]
        add = [[0, 1, 1], [0, 3, 1], [1, 2, 1], [2, 3, 1]]
        self.assertEqual(s.route(None, true), "invalid")
        self.assertEqual(s.route([], true), "constant")
        self.assertEqual(s.route(true, true), "original")
        self.assertNotEqual(s.route(neg, true), s.route(add, true))
        p = {t: dict(weights=x) for t, x in zip(s.WRITERS, [neg, neg, add, true])}
        flow = s.routes(g, p)
        self.assertEqual(len(flow["unique"]), 2)
        self.assertEqual(flow["labels"]["equal"], "original")
        self.assertEqual(
            flow["unique"][s.route(neg, true)]["methods"], list(s.timed.ARMS)
        )
        self.assertEqual(flow["unique"][s.route(add, true)]["methods"], ["heat3"])

    def test_missing(self):
        g = dict(n=4, edges=[[0, 1], [1, 2], [2, 3]])
        p = {t: dict(raw=None, fixed=None, weights=None) for t in s.WRITERS}
        flow = s.routes(g, p)
        self.assertFalse(flow["unique"])
        result = s.check_witness(g, p)
        self.assertTrue(all(a["upper"] == 3000000 for a in result["bounds"].values()))

    def test_stationarity(self):
        g = dict(n=4, edges=[[0, 1], [0, 2], [0, 3]])
        e = [(i, j, -2) for i, j in g["edges"]]
        a = ([2, 1, 1, 1], e)
        b = ([3, 1, 1, 1], e)
        p = {t: dict(raw=a, fixed=b, weights=s.cc.normalized(b)) for t in s.WRITERS}
        witness = s.check_witness(g, p)
        self.assertEqual(
            witness["changes"]["fresh"], {"before": {"0": -2}, "after": {"0": 0}}
        )
        self.assertEqual(witness["bounds"]["sft"]["upper"], s.cc.D * 3)
        self.assertEqual(len(s.TAGS), 9)
