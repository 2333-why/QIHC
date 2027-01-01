from collections import Counter
from itertools import combinations
import json
import unittest

from . import design as d


class TestPlan(unittest.TestCase):
    def test_certificate(self):
        for n in (3, 4, 5):
            edges = list(combinations(range(n), 2))
            g = {"n": n, "edges": edges}
            possible = {
                tuple(i for i, (u, v) in enumerate(edges) if ((s >> u) ^ (s >> v)) & 1)
                for s in range(1 << n)
            }
            for z in range(1 << len(edges)):
                marks = {i for i in range(len(edges)) if z >> i & 1}
                proof = d.obstruction(g, marks)
                self.assertEqual(not proof, tuple(sorted(marks)) in possible)
                if proof:
                    self.assertTrue(len(marks & set(proof)) % 2)

    def test_every_graph(self):
        gs = d.graphs()
        ports, cases = d.cases(gs)
        self.assertEqual(len(ports), 576)
        self.assertEqual(len(cases), 1152)
        for name, p in ports.items():
            edges = gs[name]["edges"]
            self.assertEqual(len(p["changed"]), 2 * (len(edges) // 4) + 1)
            odd = len(set(p["cycle"]) & set(p["changed"]))
            self.assertEqual(odd * d.K % 2, 1)
            c = Counter(i for e in p["cycle"] for i in edges[e])
            self.assertEqual(set(c.values()), {2})

    def test_words(self):
        gs = d.graphs()
        for name, slot in d.prior.slots(gs):
            g = gs[name]
            marks = d.attach(name, g)["changed"]
            a, b = [d.example(name, g, slot, t, marks) for t in (0, 1)]
            for mode in d.QUERY:
                p, x = d.query(a, mode)
                q, y = d.query(b, mode)
                self.assertEqual(Counter(p), Counter(q))
                self.assertEqual(x, y)
                self.assertTrue(p.startswith(a["question"] + "\n"))
                self.assertNotIn("site", p)
            links = json.loads(a["question"].splitlines()[1])["links"]
            self.assertEqual([r[:2] for r in links], g["edges"])
            self.assertEqual([j for j, r in enumerate(links) if r[2] == "Q"], marks)

    def test_score(self):
        e = [(0, 1), (1, 2), (0, 2)]
        for z in range(8):
            field = lambda i: z >> i & 1
            for t in range(2):
                score = sum(
                    field(u) ^ field(v) ^ int(j == 0 and t)
                    for j, (u, v) in enumerate(e)
                )
                display = sum(
                    field(u) != (field(v) ^ int(j == 0 and t))
                    for j, (u, v) in enumerate(e)
                )
                self.assertEqual(score, display)
