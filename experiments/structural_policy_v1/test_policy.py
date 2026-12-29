import unittest
from experiments.classical_comparison_v1.test_study import sample
from .evaluate import policy, summarize, METHODS
from .cohort import sampled, SIZES, COUNT
from experiments.confirm_v1.cohort import Seen
from experiments.blind_transfer_v1.cohort import checked


class Test(unittest.TestCase):
    def test_no_program(self):
        r = policy(None, "nothing")
        self.assertFalse(r["selected"])
        self.assertTrue(all(u == [None] * 3 for u in r["answers"].values()))

    def test_gate(self):
        for dense in (False, True):
            m = sample(dense)
            m["objective"]["quadratic"] = []
            r = policy(m, "foo")
            self.assertEqual(dense, r["selected"])
            a = r["answers"]
            for k in ("ga", "tabu"):
                self.assertEqual(a[k + "_same"], a["structural"] if dense else a[k])
            if not dense:
                self.assertEqual(a["structural"], a["guided"])

    def test_panel(self):
        cs = list(sampled(Seen()))
        self.assertEqual(len(cs), COUNT)
        self.assertEqual(len(set(c["id"] for c, _ in cs)), COUNT)
        self.assertEqual({len(c["variable_names"]) for c, _ in cs}, set(SIZES))

    def test_pairing(self):
        a = {k: [0] * 9 for k in METHODS}
        a["structural"] = [1] + [0] * 8
        v = summarize(
            [dict(id="q", hits=a, feasible=a, selected=[0] * 3, valid=[1] * 3)], True
        )
        self.assertEqual((v["n"], v["trials"]), (1, 9))
        self.assertAlmostEqual(v["tests"]["ga"]["delta"], 1 / 9)
