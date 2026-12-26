import unittest
import numpy as np
from experiments.feedback_study_v1.data import make_case, FAMILIES
from experiments.sampler_transfer_v1.search import endpoints
from .sampler import simulate, portfolio, ARMS
from .controller import preference, pick, orders
from .study import cpu_one, aggregate, TESTS, SEEDS


class Tests(unittest.TestCase):
    def test_replay(self):
        for family in FAMILIES:
            c = make_case(family, 11, 301, "test")
            m = c["gold"]
            for s in (17, 29):
                ref = endpoints(m, "pbit", c["id"], s)
                a = simulate(m, c["id"], s)
                self.assertEqual((a["x"], a["pre"]), (ref["repaired"], ref["prefix"]))

    def test_portfolio(self):
        c = make_case("MDS", 12, 555, "test")
        m = c.pop("gold")
        p = [portfolio(m, c["id"], s) for s in SEEDS]
        self.assertEqual(p[0], portfolio(m, c["id"], 17))
        self.assertEqual(p[0]["x"][0], simulate(m, c["id"], 17)["x"])
        self.assertEqual(
            preference([dict(case=c, model=m, split="test")], {c["id"]: p}), ([], 0)
        )
        self.assertEqual(len(p[0]["x"]), 4)

    def test_modes(self):
        c = make_case("KP", 10, 716, "test")
        m = c.pop("gold")
        for n in [50, 51, 52]:
            for v in cpu_one(n, dict(case=c, model=m)).values():
                self.assertEqual(len(v), 3)
                self.assertTrue(all(len(x) == 10 for x in v))
        for k in [
            "sweep",
            "independent",
            "soft",
            "cold",
            "adaptive",
            "ladder",
            "exchange",
        ]:
            self.assertEqual(simulate(m, "trial", 17, k)["budget"], 2048)

    def test_rank(self):
        c = {"id": "x", "question": "Q"}

        class Fake:
            i = 0

            def rank(self, t, k):
                order = orders(c, 17)[self.i]
                self.i += 1
                return [float(i == 2) for i in order]

        self.assertEqual(pick(c, 17, {}, Fake()), 2)

    def test_reports(self):
        for n in TESTS:
            r = {k: [[0, 1, 0]] * 3 for k in TESTS[n]}
            r["real"] = [[1, 1, 0]] * 3
            g = aggregate(n, dict(test=[(dict(id="a"), r)]))["test"]
            for k in TESTS[n]:
                self.assertEqual(g["contrasts"][k]["wins"], 3)
                self.assertIn("holm", g["contrasts"][k])
