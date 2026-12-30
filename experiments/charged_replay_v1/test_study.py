import unittest
import numpy as np
from . import study as s


def fixture(kind):
    pairs = [[j, j + 1] for j in range(14)]
    z = dict(n=15, edges=pairs)
    c = s.graph.panel.question("a", z, "MAXCUT" if kind == "cut" else "MDS")
    c["id"] = "a"
    m = s.graph.panel.cohort.graph_model(c["family"], 15, dict(pairs=pairs))
    if kind == "cut":
        m["objective"]["linear"][0] += 1
    if kind == "dense":
        m["constraints"][0]["a"] = [1] * 15
        m["constraints"] = m["constraints"][:1]
    y, _ = s.project(c["question"], m)
    old = s.engine.choose(c, m)
    trace = s.t.capture(c, m, old)
    return m, y, trace


class Test(unittest.TestCase):
    def compare(self, kind):
        m, y, data = fixture(kind)
        z = s.run_one(m, y, data, "a")
        self.assertEqual(z["block"], kind != "dense")
        self.assertEqual(len(z["results"]), 3)
        for j, v in enumerate(z["results"]):
            for arm, p in v["pools"].items():
                a = s.t.unpack(p)
                self.assertEqual(len(a), 2048)
                self.assertIn(v["ends"][arm], a)
                if arm in ("local", "raw", "full"):
                    self.assertEqual(data["choices"][arm][j]["online"], v["ends"][arm])
            if kind == "dense":
                self.assertEqual(v["pools"]["full"], v["pools"]["coin"])
                self.assertEqual(v["pools"]["full"], v["pools"]["greedy"])

    def test_exchange(self):
        self.compare("cut")

    def test_unchanged(self):
        self.compare("same")

    def test_fallback(self):
        self.compare("dense")

    def test_reject_wrong_charge(self):
        with self.assertRaises(ValueError):
            s.select_paid(np.arange(2600))
        a = s.select_paid(np.arange(2640))
        self.assertEqual(len(a), 2048)
        self.assertFalse(64 in a)
        self.assertIn(63, a)
        self.assertIn(80, a)
        self.assertIn(2639, a)

    def test_missing(self):
        self.assertEqual(
            s.run_one(None, None, dict(choices={"raw": [None] * 3}), "a")["results"], []
        )

    def test_grouping(self):
        z = {
            k: dict(online=[int(k == "full")] * 3, oracle=[1] * 3, feasible=[1] * 3)
            for k in s.ARMS
        }
        z["raw"]["corrected"] = [1] * 3
        groups = {
            k: [dict(graph=str(j // m), block=True, arms=z) for j in range(n)]
            for k, n, m in [("new", 432, 1), ("paired", 288, 4)]
        }
        result = s.summarize(groups)
        self.assertEqual(result["paired"]["tests"]["coin"]["change"], 864)
        self.assertEqual(result["new"]["tests"]["greedy"]["change"], 1296)
        self.assertEqual(result["paired"]["sensitivity"]["upper"]["total"], 0)


if __name__ == "__main__":
    unittest.main()
