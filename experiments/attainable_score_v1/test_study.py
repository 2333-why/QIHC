"""Exhaustive tests of the post-hoc certificate and its mask enumeration."""

import json
from itertools import combinations
import unittest
import numpy as np
from . import study as s, enumerate_sets as e
from experiments.semantic_check_v1.test_study import setup, chain


class Check(unittest.TestCase):
    def test_graphs(self):
        num = 0
        for n in range(1, 6):
            edges = list(combinations(range(n), 2))
            for mask in range(1 << len(edges)):
                chosen = [edges[i] for i in range(len(edges)) if mask >> i & 1]
                ans = {k: {} for k in ("MIS", "MVC", "MDS", "MAXCUT")}
                for x in range(1 << n):
                    on = {i for i in range(n) if x >> i & 1}
                    if all(a not in on or b not in on for a, b in chosen):
                        ans["MIS"][x] = len(on)
                    if all(a in on or b in on for a, b in chosen):
                        ans["MVC"][x] = len(on)
                    if all(
                        i in on
                        or any(i in pair and on.intersection(pair) for pair in chosen)
                        for i in range(n)
                    ):
                        ans["MDS"][x] = len(on)
                    ans["MAXCUT"][x] = sum((a in on) != (b in on) for a, b in chosen)
                for k, table in ans.items():
                    optimum = (max if k in ("MIS", "MAXCUT") else min)(table.values())
                    gold = sorted(i for i, v in table.items() if v == optimum)
                    self.assertEqual(sorted(e.cases(n, k, chosen, optimum)), gold)
                    if k == "MIS":
                        self.assertEqual(
                            sorted(e.cases(n, "MCP", chosen, optimum)), gold
                        )
                num += 1
        self.assertEqual(num, 1099)

    def test_subset_sums(self):
        k = dict(values=[4, 2, 2, 4], weights=[2, 1, 1, 2], capacity=2)
        self.assertEqual(sorted(e.knapsack(k, 4)), [1, 6, 8])
        with self.assertRaises(ValueError):
            list(e.knapsack(k, 3))
        with self.assertRaises(ValueError):
            list(e.cases(3, "MIS", [(0, 1), (0, 1)], 2))

    def test_all_scores(self):
        for i, point in enumerate(([0, 0], [0, 1], [1, -1], [1, 0])):
            for j, best in enumerate(([0, 0], [0, 1], [1, -1], [1, 0])):
                self.assertEqual(
                    s.category(False, point, best),
                    "strict" if i < j else "equal" if i == j else "open",
                )
                if i >= j:
                    self.assertEqual(s.category(True, point, best), "hit")
                else:
                    with self.assertRaises(ValueError):
                        s.category(True, point, best)

    def test_known_obstruction(self):
        g = np.asarray(sorted(e.cases(15, "MDS", chain(), 5)), np.uint32)
        wrong = setup("MVC")
        target = s.lowest(s.ranks(wrong, s.trace.decode(g, 15)))
        answer = sum(1 << i for i in range(1, 15, 2))
        pool = np.asarray([answer, int(g[0])], np.uint32)
        z = s.measure(wrong, pool, answer, g, target, True)
        self.assertEqual((z["state"], z["seen"], z["hit"]), ("strict", 1, 0))
        self.assertLess(z["rank"], target)
        self.assertEqual(
            s.measure(wrong, pool[:1], answer, g, target, True)["state"], "strict"
        )
        right = setup("MDS")
        self.assertEqual(
            s.measure(right, pool, int(g[0]), g, [0, 5], True)["state"], "hit"
        )
        with self.assertRaises(ValueError):
            s.measure(right, pool, answer, g, [0, 5], True)
        self.assertEqual(
            s.measure(right, pool, answer, g, [0, 5], False)["state"], "open"
        )
        with self.assertRaises(ValueError):
            s.measure(wrong, pool, 0, g, target, True)

    def test_complete_pool(self):
        c = dict(
            id="q",
            family="MDS",
            question="Choose a set\n" + json.dumps({"undirected edges": chain()}),
        )
        ref = dict(gold=setup("MDS"), optimum=5, x=[int(i % 3 == 1) for i in range(15)])
        ids = s.reference_set(c, ref, "New", {"q": 1})
        self.assertEqual(len(ids), 1)
        with self.assertRaises(ValueError):
            s.reference_set(c, ref, "New", {"q": 2})


if __name__ == "__main__":
    unittest.main()
