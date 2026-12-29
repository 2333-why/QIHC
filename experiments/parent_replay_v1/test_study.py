import unittest
from unittest.mock import patch
from collections import Counter
from . import data as d, analysis
from .data import order, student, budget, parent_map


def make_rows():
    return [dict(id=str(i), prefix=1, ids=[1, 2]) for i in range(90)] + [
        dict(id=str(i) + "__" + s, prefix=2, ids=[3, 4])
        for i in range(90)
        for s in ("clamp_1_0", "clamp_1_1", "cost_2_1")
    ]


class Test(unittest.TestCase):
    def test_pairing(self):
        r = make_rows()
        for s in student.RUNS:
            a = student.schedule("equal", s)
            b = order(r, s)
            self.assertEqual(len(b), 450)
            self.assertEqual(a[:180], b[:180])
            self.assertEqual(Counter(b), Counter({i: 5 for i in range(90)}))
            for i, j in zip(a, b, strict=True):
                self.assertEqual(r[i]["id"].split("__")[0], r[j]["id"])

    def test_schedules(self):
        r = make_rows()
        seq = order(r, 17, True)
        self.assertEqual(seq[:180], seq[180:360])
        self.assertEqual(seq[:90], seq[360:])
        with self.assertRaises(ValueError):
            order(r, 43, True)
        self.assertEqual((d.batch("q32"), d.batch("s17")), (16, 64))

    def test_budget(self):
        r = make_rows()
        self.assertEqual(budget(r, order(r, 17))["student"], 1800)
        self.assertEqual(budget(r, student.schedule("equal", 17))["reference"], 2070)

    def test_drift(self):
        r = make_rows()
        r[-1]["id"] = "0__cost_2_0"
        with self.assertRaises(ValueError):
            parent_map(r)
        r[-1] = r[0]
        with self.assertRaises(ValueError):
            parent_map(r)

    def test_collapse(self):
        tags = d.TAGS[1:]
        cs = [dict(id=str(j), dataset="novel", family="generic") for j in range(10)]

        def item(c, b):
            return dict(
                **c,
                prompt=12,
                tokens=15,
                valid=True,
                raw_match=False,
                post_match=True,
                feasible={"full": [1] * 3},
                hits={k: [b] * 3 for k in ("full", "raw", "highs", "local")},
            )

        rows = {
            t: {
                v: [item(c, int(v == "augmented" and t == "s17")) for c in cs]
                for v in ("repeat", "sft", "augmented")
            }
            for t in tags
        }
        with patch.dict(d.blind.COUNT, novel=10):
            x = analysis.merge(rows, tags, "novel", cs)
            self.assertEqual(x["stats"]["repeat"]["trials"], 90)
            self.assertAlmostEqual(x["tests"]["augmented_vs_repeat"]["delta"], 1 / 3)
            rows["s17"]["repeat"][0]["prompt"] = 15
            with self.assertRaises(ValueError):
                analysis.merge(rows, tags, "novel", cs)
            rows["s17"]["repeat"].reverse()
            with self.assertRaises(ValueError):
                analysis.merge(rows, tags, "novel", cs)
