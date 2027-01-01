"""Independent checks for rule parsing, aggregation and token counting."""

import itertools
import unittest
from collections import defaultdict

import numpy as np

from experiments.meaning_factor_v1.test_design import panel
from qihc.experiment_runtime.paired_audit import check_equal
from . import audit, design as d, report as r


class Grading(unittest.TestCase):
    def test_parse(self):
        gs = panel()
        data = {c["id"]: c for c in d.old.examples(gs)}
        cs = d.cases(gs, data)
        texts = {c["id"]: c["question"].splitlines() for c in cs}
        labels = {c["id"]: c["style"] for c in cs}
        truth = {k: audit.interpret(c["question"]) for k, c in data.items()}
        records = {
            k: dict(gs[c["graph"]], question=c["question"]) for k, c in data.items()
        }
        audit.check_design(texts, labels, truth, records)
        name = next(k for k in texts if k.startswith("new-"))
        texts[name] = texts[name][:1] * 2
        with self.assertRaises(ValueError):
            audit.check_design(texts, labels, truth, records)

    def test_decoders(self):
        rng = np.random.default_rng(157)
        for _ in range(500):
            row = {
                k: dict(logits=rng.integers(-2, 3, 2).tolist(), tokens=71)
                for k in d.QUERY
            }
            gaps = {k: x["logits"][1] - x["logits"][0] for k, x in row.items()}
            predicted = {k: audit.predict(gaps, k) for k in d.OUTS}
            self.assertEqual(r.decisions(row), predicted)
            for k in d.OUTS:
                n = int(k[-1])
                self.assertEqual(r.budget(row, k), (71 * n, n))

    def test_statistics(self):
        g, p = defaultdict(list), defaultdict(dict)
        rng = np.random.default_rng(432)
        for tag, k, q in itertools.product(d.TAGS, d.OUTS, range(1152)):
            f = q // 48
            v = rng.integers(0, 2, 16).tolist()
            g["new", tag, k].append(dict(id=q, style=f, hit_bits="".join(map(str, v))))
            p["new." + tag + "." + k][f, q] = v
        check_equal(audit.compare(p), r.contrasts(g), "tests")
        g["new", "fresh", "factor4"].pop()
        with self.assertRaises(ValueError):
            r.contrasts(g)

    def test_cost(self):
        row = dict(truth=0, pred=0, hit_bits="01" * 8, input=421, output=4)
        result = r.totals([row] * 48)
        self.assertEqual(result["tokens"], 425)
        self.assertEqual(result["hit_rate"], 50)
        self.assertEqual(result["hits"], 384)


if __name__ == "__main__":
    unittest.main()
