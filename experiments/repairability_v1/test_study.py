import unittest, json
from copy import deepcopy
from experiments.blind_transfer_v1.cohort import graph_model
from .study import cut_fields, analyze, state, PANEL


class Audit(unittest.TestCase):
    def setUp(self):
        edges = [[i, i + 1] for i in range(14)]
        self.c = dict(
            question=json.dumps({"undirected edges": edges}),
            variable_names=list(range(15)),
        )
        self.g = graph_model("MAXCUT", 15, dict(pairs=edges))

    def test_degree(self):
        m = deepcopy(self.g)
        m["objective"]["linear"][2] -= 1
        v = cut_fields(self.c, m, self.g)
        self.assertEqual(
            (v["degree"], v["pairs"], v["linear_only"], v["bad_degrees"]), (0, 1, 1, 1)
        )
        m["objective"]["sense"] = "min"
        self.assertEqual(cut_fields(self.c, m, self.g)["linear_only"], 0)

    def test_weight(self):
        m = deepcopy(self.g)
        m["objective"]["quadratic"][0][2] = -1
        v = cut_fields(self.c, m, self.g)
        self.assertEqual((v["edges"], v["pairs"], v["missing"]), (1, 0, 0))
        m["objective"]["quadratic"].pop()
        self.assertEqual(cut_fields(self.c, m, self.g)["missing"], 1)

    def test_gold(self):
        self.assertEqual(cut_fields(self.c, None, self.g)["linear_only"], 0)
        self.g["objective"]["linear"][0] = 0
        with self.assertRaises(ValueError):
            cut_fields(self.c, None, self.g)

    def test_contrast(self):
        cs = [dict(id=str(k), family="MAXCUT") for k in range(5)]
        rows = {
            f"{p}.{s}.{a}": [
                dict(
                    **c,
                    valid=1,
                    before=0,
                    after=int(a == "guided"),
                    recovery=int(a == "guided"),
                )
                for c in cs
            ]
            for p, seeds in PANEL.items()
            for s in seeds
            for a in ("sft", "guided")
        }
        x = analyze(cs, rows)
        self.assertEqual(x["q4"]["tests"]["recovery"]["change"], 15)
        self.assertEqual(x["q4"]["tests"]["recovery"]["improved"], 5)
        self.assertEqual(x["q32"]["tests"]["before"]["holm"], 1)
        rows["q32.17.sft"].reverse()
        with self.assertRaises(ValueError):
            analyze(cs, rows)
