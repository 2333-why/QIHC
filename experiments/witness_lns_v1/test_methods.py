import unittest, copy
import numpy as np
from experiments.structure_ablation_v1.test_study import C, M
from .methods import (
    blocks,
    repair,
    verify_drafts,
    witness_pool,
    control,
    violations,
    objective,
)
from .study import fingerprint


class MethodsTest(unittest.TestCase):
    def test_counterexample(self):
        b = copy.deepcopy(M)
        b["constraints"][0]["rhs"] = 2
        qs = witness_pool(
            M, b, "toy", dict(prefix=[1, 0, 0, 0], raw=[1] * 4, repaired=[1, 0, 0, 0])
        )
        self.assertTrue(qs)
        for q in qs:
            self.assertNotEqual(q["left"], q["right"])
            self.assertEqual(int(violations(M, q["x"]).sum() == 0), q["left"])
            self.assertEqual(int(violations(b, q["x"]).sum() == 0), q["right"])

    def test_counterbalance(self):
        seen = []

        def rank(t, k):
            seen.append(t)
            return [1.0, 0.0]

        q = dict(x=[1, 0, 0, 0], y=None, left=1, right=0)
        r = verify_drafts(dict(a=M, b=M, case=C, questions=[q]), rank)
        self.assertEqual(r["actions"]["witness"], 0)
        for p, order in zip(seen[2:6], ("[1,0]", "[0,1]", "[0,1]", "[1,0]")):
            self.assertIn('"answers":' + order, p)
        self.assertNotIn("Diagnostics", seen[-1])

    def test_empty(self):
        row = dict(case=C, a=None, b=None, questions=[])
        self.assertFalse(any(verify_drafts(row, None)["actions"].values()))
        row.update(a=M, b=M)
        r = verify_drafts(row, lambda t, k: [1.0, 0.0])
        self.assertEqual(r["actions"]["text"], r["actions"]["witness"])
        b = copy.deepcopy(M)
        b["constraints"][0]["id"] = "renamed"
        self.assertEqual(fingerprint(M), fingerprint(b))

    def test_freeze_and_optimum(self):
        x = [0, 1, 1, 1]
        r = repair(M, x, [1, 2], "toy", 17)
        self.assertEqual(r["x"], [0, 0, 0, 1])
        self.assertEqual(r["charged"], 256)
        self.assertEqual(r["distinct"], 4)
        self.assertTrue(r["exhaustive"])
        self.assertLess(objective(M, r["x"]), objective(M, x))

    def test_large_grid(self):
        m = copy.deepcopy(M)
        for v in m["variables"]:
            v["upper"] = 100
        z = repair(m, [3] * 4, [0, 1, 2], "toy", 17)
        self.assertEqual(z["x"][3], 3)
        self.assertEqual(z, repair(m, [3] * 4, [0, 1, 2], "toy", 17))
        self.assertLessEqual(z["distinct"], 256)
        self.assertFalse(z["exhaustive"])

    def test_control(self):
        x = [1] * 4
        p = control(C, M, x, 17, lambda t, k: [0] * k)
        self.assertEqual(p["choices"]["rule"], p["choices"]["llm"])
        self.assertNotEqual(p["choices"]["shuffled"], p["choices"]["llm"])
        self.assertEqual(control(C, M, x, 17, lambda t, k: None)["status"], "overflow")
        b = copy.deepcopy(M)
        for v in b["variables"][:2]:
            v["lower"] = 1
        self.assertFalse(blocks(b, x, "toy", 17))


if __name__ == "__main__":
    unittest.main()
