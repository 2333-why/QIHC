import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.charged_replay_v1.test_study import fixture
from . import study as s


class SameChain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m, cls.gold, _ = fixture("cut")
        cls.g = dict(n=15, edges=[[i, i + 1] for i in range(14)])
        cls.c = s.d.panel.question("v000", cls.g, "MAXCUT")
        cls.ref = dict(optimum=14, gold=cls.gold, x=[i % 2 for i in range(15)])

    def test_balance(self):
        graphs = {}
        for k in s.d.panel.GROUPS:
            for lo, hi in s.d.panel.SIZES:
                for _ in range(12):
                    graphs[f"v{len(graphs):03d}"] = dict(
                        n=hi, lo=lo, group=k, edges=self.g["edges"]
                    )
        cs = [
            dict(s.d.panel.question(i, g, "MAXCUT"), dataset="cuts")
            for i, g in graphs.items()
        ]
        s.d.verify(graphs, cs)
        cs[0]["question"] += " extra"
        with self.assertRaisesRegex(ValueError, "request"):
            s.d.verify(graphs, cs)
        self.assertEqual(len(s.d.version()), 64)

    def test_contract(self):
        self.assertEqual(s.contract(self.c, self.m)[1:], (self.gold, "sym"))
        self.assertEqual(s.contract(self.c, self.gold)[-1], "none")
        self.assertEqual(s.contract(self.c, None)[-1], "parse")
        p = copy.deepcopy(self.m)
        p["variables"][0]["upper"] = 2
        self.assertEqual(s.contract(self.c, p)[-1], "variables")
        self.assertEqual(s.contract(self.c, fixture("dense")[0])[-1], "constraints")

    def test_ground_truth(self):
        masks = s.optima(self.c, self.ref, self.g)
        self.assertEqual(len(masks), 2)
        self.assertEqual(masks[0] ^ masks[1], 32767)
        self.assertRaisesRegex(
            ValueError, "masks", s.optima, self.c, dict(self.ref, x=[1] * 15), self.g
        )

    def test_blind_replay_and_seal(self):
        with tempfile.TemporaryDirectory() as dirname:
            trace = Path(dirname) / "t.json"
            q = self.c["id"]
            job = ("fresh", self.c, dict(id=q))
            goals = s.optima(self.c, self.ref, self.g)
            info = dict(prompt=143, completion=263, parsed=1, kind="sym")
            with (
                patch.object(s, "filename", return_value=trace),
                patch.object(s, "SEEDS", (198201, 198202)),
                patch.object(s, "read_model", return_value=(self.m, self.gold, info)),
            ):
                h = s.replay_one(job)
                self.assertEqual(h, s.replay_one(job))
                z = s.score_one((job, h, self.g, self.ref, goals))
                self.assertEqual(z["exact"], 1)
                self.assertEqual(z["draft"], 0)
                for row in z["trials"]:
                    self.assertEqual(row["faces"], row["native"])
                    self.assertLessEqual(row["orders"], row["native"])
                r = s.load(trace)
                r["data"]["trials"] = []
                s.save(trace, r)
                with self.assertRaisesRegex(ValueError, "frozen track"):
                    s.score_one((job, h, self.g, self.ref, goals))
                with self.assertRaisesRegex(ValueError, "old row"):
                    s.replay_one(job)

    def test_statistics(self):
        docs = {}
        for tag in s.WRITERS:
            docs[tag] = []
            for j in range(72):
                exact = int(tag == "fresh")
                row = dict.fromkeys(s.MEASURES, 0)
                row.update(valid=1, exact=exact, native=exact, faces=1)
                docs[tag].append(
                    dict(
                        writer=tag,
                        graph=str(j),
                        exact=exact,
                        draft=0,
                        info=dict(parsed=1, prompt=50, completion=40),
                        trials=[dict(row, seed=v) for v in s.SEEDS],
                    )
                )
        result = s.summarize(docs)
        self.assertEqual(list(result["tests"]), list(s.TESTS))
        self.assertEqual(
            [q["wins"] for q in result["tests"].values()], [1152, 72, 1152]
        )
        self.assertEqual(result["totals"]["fresh"]["hits"]["native"], 1152)
        docs["sft"].reverse()
        with self.assertRaisesRegex(ValueError, "matched writers"):
            s.summarize(docs)


if __name__ == "__main__":
    unittest.main()
