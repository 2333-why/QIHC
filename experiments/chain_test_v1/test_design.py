import unittest
from experiments.confirm_v1.cohort import Seen
from . import design as d


class Design(unittest.TestCase):
    def test_cells(self):
        graphs = d.select(Seen())
        cs = [d.question(k, v) for k, v in sorted(graphs.items())]
        d.verify(graphs, cs)
        self.assertEqual(len(cs), 576)
        self.assertEqual(len({c["question"] for c in cs}), 576)
        for g in graphs.values():
            n = g["n"]
            self.assertEqual(len(g["edges"]), n if not g["density"] else 5 * n // 3)
            self.assertTrue(all(0 <= i < j < n for i, j in g["edges"]))
            self.assertEqual(len(set(map(tuple, g["edges"]))), len(g["edges"]))
        cs[30]["question"] += " "
        with self.assertRaises(Exception):
            d.verify(graphs, cs)

    def test_identities(self):
        self.assertEqual(len(set(d.WRITERS.values())), 4)
        self.assertEqual(len(d.TEXT), 4)
        self.assertEqual(len(set(d.TESTS)), 8)
        self.assertFalse(set(d.SEEDS) & set(d.prev.SEEDS))
        self.assertEqual(d.constants()["n"], 576)

    def test_history(self):
        self.assertEqual(len(set(d.PRIOR.values())), 4)
        self.assertEqual(d.draw(21, 1, 3, 0), d.draw(21, 1, 3, 0))
        self.assertNotEqual(d.draw(21, 1, 3, 0)["edges"], d.draw(21, 1, 2, 0)["edges"])

    def test_optima(self):
        g = dict(n=15, wording=3, edges=[[j, j + 1] for j in range(14)])
        c = d.question("fixture", g)
        masks = d.study.optima(
            c,
            dict(
                gold=d.panel.cohort.graph_model("MAXCUT", 15, dict(pairs=g["edges"])),
                optimum=14,
                x=[i % 2 for i in range(15)],
            ),
            g,
        )
        self.assertEqual(len(masks), 2)
        self.assertEqual(masks[0] ^ masks[1], (1 << 15) - 1)

    def test_complements(self):
        seen = Seen()
        path = [(i, i + 1) for i in range(14)]
        other = [(i, j) for i in range(15) for j in range(i + 2, 15)]
        seen.insert(15, dict(pairs=other))
        admit = d.sparse_screen(seen)
        self.assertFalse(admit(15, path))
        cycle = path + [(0, 14)]
        self.assertTrue(admit(15, cycle))
        self.assertFalse(
            admit(15, [(3 * i % 15 + i // 5, 3 * j % 15 + j // 5) for i, j in cycle])
        )
        self.assertTrue(
            admit(15, [(i, 5 * (i // 5) + ((i + 1) % 5)) for i in range(15)])
        )
