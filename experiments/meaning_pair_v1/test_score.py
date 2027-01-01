"""Test the semantic scorer and its independent audit on fabricated returns."""

import copy
import json
import random
import unittest
import numpy as np
from . import report as r, study as s, design as d, audit


class Recount(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graphs = d.source()
        cls.pairs = {k: {} for k in cls.graphs}
        for c in d.examples(cls.graphs):
            name = c["graph"]
            t = int(c["id"] == d.label(name, 1))
            cls.pairs[name][t] = c

    def test_semantics(self):
        for name, pair in self.pairs.items():
            g = self.graphs[name]
            h = r.check_pair(g, [pair[0], pair[1]])
            for t, c in pair.items():
                self.assertEqual(audit.meaning(c["question"]), (h, t, g["edges"]))
                self.assertIn(["same", "different"][t], d.short(c))

    def test_no_parse(self):
        pair = self.pairs["z000"]
        c = pair[1]
        model = d.prev.infer.parse(c, "not a model")
        predictions = dict(
            program=dict(value=model),
            choices={m: dict(option=1 - c["order"]) for m in d.TAGS},
        )
        raw = [1] * 16
        result = s.decision(c, predictions, raw)["answers"]
        self.assertEqual(
            result["fresh"], [1 ^ d.group("z000", self.graphs["z000"])] * 16
        )
        self.assertEqual(result["blind"], raw)
        self.assertEqual(result["reverse"], raw)
        self.assertEqual(result["program"], [None] * 16)

    def test_program_change(self):
        g = self.graphs["z000"]
        h = d.group("z000", g)
        m = s.core.compiler(self.pairs["z000"][0])
        self.assertTrue(r.check_program(g, h, 0, m))
        self.assertFalse(r.check_program(g, h, 1, m))
        row = dict(program=json.dumps(m), usable=1)
        self.assertEqual(audit.expected_weights(row, g, h, 0), 1)
        self.assertEqual(audit.expected_weights(row, g, h, 1), 0)

    def test_statistics(self):
        graphs = copy.deepcopy(self.graphs)
        pairs = copy.deepcopy(self.pairs)
        prompts = []
        decisions = []
        rng = random.Random(95)
        counts = {m: np.zeros((576, 2, 16), int) for m in audit.QUALITIES}
        for i, (name, pair) in enumerate(sorted(pairs.items())):
            g = graphs[name]
            g["cell"] = (g["n"], g["density"], g["wording"])
            for t, c in pair.items():
                c.update(
                    opposite=t,
                    parsed=1,
                    usable=1,
                    equivalent=int(t == 0),
                    full_prompt=440,
                    full_output=rng.randrange(100, 200),
                    compact_prompt=341,
                    compact_output=1,
                )
                for m in d.TAGS:
                    v = rng.randrange(2)
                    c[m + "_choice"] = v
                    c[m + "_meaning"] = v ^ c["order"]
                    c[m + "_correct"] = int(c[m + "_meaning"] == t)
                prompts.append(c)
                for j, z in enumerate(d.SEEDS):
                    x = dict(graph=name, seed=z, opposite=t)
                    for m in audit.QUALITIES:
                        v = rng.randrange(2) if m != "blind" else int(not t)
                        x[m + "_hit"] = v
                        counts[m][i, t, j] = v
                    decisions.append(x)
        q = r.summarize(self.graphs, prompts, decisions)
        audit.statistics(graphs, pairs, counts, q)
        q["counts"]["saving"] += 0.01
        with self.assertRaises(ValueError):
            audit.statistics(graphs, pairs, counts, q)
