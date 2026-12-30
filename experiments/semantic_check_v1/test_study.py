"""Exhaustive small-graph test and regression checks of the paired protocol."""

from copy import deepcopy
import unittest
from itertools import combinations
from experiments.contract_feedback_v1.report import canonical
from . import design as d, query, study


def chain(n=15):
    return [[j, j + 1] for j in range(n - 1)]


def setup(t, edges=None):
    if edges is None:
        edges = chain()
    return d.prev.cohort.graph_model(t, 15, dict(pairs=edges))


class Test(unittest.TestCase):
    def test_small_graphs(self):
        count = 0
        for n in range(1, 6):
            E = list(combinations(range(n), 2))
            for flags in range(1 << len(E)):
                edges = [e for j, e in enumerate(E) if flags & (1 << j)]
                off = query.distinguish(n, edges)
                feasible = []
                for mask in range(1 << n):
                    deleted = {j for j in range(n) if mask & (1 << j)}
                    cov = all(i not in deleted or j not in deleted for i, j in edges)
                    dom = all(
                        any(i in e and any(x not in deleted for x in e) for e in edges)
                        for i in deleted
                    )
                    if cov != dom:
                        feasible.append(deleted)
                if feasible:
                    self.assertIn(set(off), feasible)
                    self.assertEqual(len(off), min(map(len, feasible)))
                else:
                    self.assertEqual(off, [])
                count += 1
        self.assertEqual(count, 1099)

    def test_extremes(self):
        self.assertEqual(query.distinguish(3, [[0, 1]]), [2])
        self.assertEqual(query.distinguish(4, chain(4)), [1, 2])
        self.assertEqual(query.distinguish(4, [[0, 1], [0, 2], [0, 3]]), [])
        with self.assertRaises(ValueError):
            query.distinguish(2, [[0, 1], [0, 1]])

    def test_query(self):
        for E in (chain(), chain()[:-1]):
            text = d.prev.question("u", dict(n=15, edges=E), "MVC")["question"]
            for t in d.TYPES:
                a = setup(t, E)
                old = deepcopy(a)
                z = query.conditional(text, a)
                self.assertEqual(z["accepts"], "star" if E == chain() else "pair")
                for key, task in [("pair", "MVC"), ("star", "MDS")]:
                    m = query.change(a, z, key)
                    self.assertEqual(canonical(m), canonical(setup(task, E)))
                    self.assertEqual(a, old)
                    self.assertEqual(
                        query.choose(
                            "witness", "Yes" if z["accepts"] == key else "No", z, False
                        ),
                        key,
                    )
                    for swap in (True, False):
                        letter = "B" if (key == "star") != swap else "A"
                        self.assertEqual(query.choose("direct", letter, z, swap), key)
                        self.assertEqual(
                            set(query.ask("Select.", z, swap)), set(d.LABELS)
                        )

    def test_skip(self):
        text = d.prev.question("u", dict(n=15, edges=chain()), "MVC")["question"]
        self.assertIsNone(query.conditional(text, None))
        self.assertIsNone(query.conditional(text, setup("MIS")))
        a = setup("MVC")
        a["constraints"].pop()
        self.assertIsNone(query.conditional(text, a))
        self.assertIsNone(
            query.conditional(text.replace("membership", "labels"), setup("MVC"))
        )
        self.assertIsNone(query.conditional(text, setup("MAXCUT")))

    def test_cohort(self):
        gs = {
            f"u{j:03d}": dict(
                n=15 if (j // 12) % 2 == 0 else 20,
                group=d.prev.GROUPS[j // 24],
                lo=15 if (j // 12) % 2 == 0 else 20,
                edges=chain(15 if (j // 12) % 2 == 0 else 20),
            )
            for j in range(72)
        }
        cs = d.questions(gs)
        d.check(cs, gs)
        cs[0]["swap"] = not cs[0]["swap"]
        with self.assertRaises(ValueError):
            d.check(cs, gs)

    def test_replay(self):
        a, b = setup("MVC"), setup("MDS")
        data = study.evaluate(dict(structural=a, witness=b, direct=b), "u003")
        self.assertEqual(len(data["pools"]), 6)
        for z in data["seeds"]:
            self.assertEqual(z["witness"], z["direct"])
            self.assertEqual(z["structural"]["pool"], z["late"]["pool"])
            self.assertIn(
                z["late"]["answer"],
                study.timing.unpack(data["pools"][z["late"]["pool"]]),
            )
        self.assertEqual(study.evaluate(dict.fromkeys(study.ARMS), "u003")["seeds"], [])

    def test_analysis(self):
        rows = []
        for i in range(6):
            for t in d.TYPES:
                arms = {
                    k: dict(hits=[x] * 3, match=x)
                    for k, x in (
                        ("structural", 0),
                        ("witness", 1),
                        ("direct", 1),
                        ("late", 0),
                    )
                }
                rows.append(dict(graph=str(i), template=i % 2, arms=arms))
        for k in ("graph", "template"):
            z = study.compare(rows, k)
            self.assertEqual(z["hit"]["total"], 36)
            self.assertEqual(z["match"]["total"], 12)
            self.assertEqual(z["direct"]["holm"], 1.0)
            self.assertEqual(z["late"]["delta"], 1.0)


if __name__ == "__main__":
    unittest.main()
