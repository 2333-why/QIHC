import unittest
import copy
import numpy as np
from experiments.classical_comparison_v1.test_study import sample
from experiments.blind_transfer_v1.replay import choose
from qihc.generic.bounded import violations
from .observe import trace, encode, decode, rank, outcomes, OBSERVED
from .study import pack, unpack, capture, contrast, summarize, PINS, ARMS


class Study(unittest.TestCase):
    def test_roundtrip(self):
        z = np.random.default_rng(17).integers(2, size=(2640, 27))
        np.testing.assert_array_equal(decode(unpack(pack(encode(z))), 27), z)
        with self.assertRaises(ValueError):
            encode([[1, 2]])
        with self.assertRaises(ValueError):
            unpack(pack(encode(z[:2])))

    def test_sparse_and_dense(self):
        for dense in [True, False]:
            m = sample(dense)
            c = dict(id="audit", question="test")
            old = choose(c, m)
            for arm in ("full", "local"):
                x = old["out"][arm][0]
                v = trace(m, c["id"], 17, arm == "full", x)
                self.assertEqual(len(v), 2640 if arm == "full" and not dense else 2048)
                self.assertIn(encode([x])[0], v)

    def test_observer_removed(self):
        with self.assertRaises(ValueError):
            trace(sample(), "x", 17, True, None)
        self.assertTrue(all(mod.violations is violations for mod in OBSERVED))

    def test_counterfactual(self):
        m = sample()
        m["constraints"] = []
        m["objective"]["quadratic"] = [[0, 1, -2]]
        y = copy.deepcopy(m)
        m["objective"]["linear"] = [-1] * 9
        z = np.eye(9, dtype=int)
        pool = np.vstack([np.zeros((1, 9), int), z])
        returned = pool[0]
        a, b = rank(m, pool, returned), rank(y, pool, returned)
        self.assertEqual((a, b), (0, 1))
        # Under a separate one-hot reference, all nine unit vectors are valid optima.
        y["constraints"] = [dict(id="one", a=[1] * 9, op="eq", rhs=1)]
        obs = outcomes(dict(gold=y, optimum=1), encode(pool), dict(first=a, last=b))
        self.assertEqual((obs["first"], obs["last"], obs["oracle"]), (0, 1, 1))
        self.assertEqual(rank(y, pool, pool[3]), 4)
        with self.assertRaises(ValueError):
            outcomes(dict(gold=y, optimum=1), encode(pool), dict(bad=7))
        self.assertEqual(
            outcomes(dict(gold=y, optimum=1), encode(pool[:1]), dict(first=0))[
                "oracle"
            ],
            0,
        )

    def test_capture_changed(self):
        m = sample()
        m["constraints"] = []
        c = dict(
            id="complement",
            question="for side labels.",
            family="cut",
            variable_names=list(range(9)),
        )
        o = capture(c, m, choose(c, m))
        self.assertEqual(o["kind"], "sym")
        self.assertEqual(len(o["pools"]), 12)
        self.assertEqual(len(capture(c, None, choose(c, None))["pools"]), 0)

    def test_clusters(self):
        cs = [dict(id=str(i)) for i in range(4)]
        a = np.array([[0] * 3, [1] * 3, [1] * 3, [1, 1, 0]])
        r = contrast(cs, a, 1 - a)
        self.assertEqual(
            (r["wins"], r["losses"], r["improved"], r["worse"]), (8, 4, 3, 1)
        )
        with self.assertRaises(ValueError):
            contrast(cs, 2 * a, a)
        with self.assertRaises(ValueError):
            contrast(cs, a, a[:3])

    def test_multiplicity(self):
        cs = [dict(id=str(i)) for i in range(5)]
        rows = {
            t: [
                dict(
                    **v,
                    family="u",
                    kind="sym",
                    n=15,
                    arms={
                        k: {
                            f: [int(k == "full")] * 3
                            for f in ("online", "corrected", "oracle")
                        }
                        for k in ARMS
                    },
                )
                for v in cs
            ]
            for t in PINS
        }
        z = summarize(cs, rows)
        self.assertEqual(z["q4"]["n"], 45)
        self.assertEqual(z["q32"]["tests"]["without_continuation"]["delta"], 0)
        self.assertTrue(
            all(r["holm"] >= r["p"] for p in z.values() for r in p["tests"].values())
        )
        rows["q32"].pop()
        with self.assertRaises(ValueError):
            summarize(cs, rows)
