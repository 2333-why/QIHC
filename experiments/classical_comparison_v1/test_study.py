import unittest
from importlib.util import find_spec
from qihc.generic.bounded import validate, objective, violations
from experiments.blind_transfer_v1.replay import choose
from .algorithms import HEURISTICS, EXACT, run
from .study import trials, BackendPools


def sample(dense=False):
    return dict(
        schema="bounded-integer-v2",
        logic=[],
        variables=[dict(name="x" + str(i), lower=0, upper=1) for i in range(9)],
        objective=dict(sense="max", linear=[1] * 9, quadratic=[[0, 1, -3]]),
        constraints=[
            dict(
                id="a",
                a=[1] * 9 if dense else [0] * 7 + [1, 1],
                op="le",
                rhs=4 if dense else 1,
            )
        ],
    )


class Test(unittest.TestCase):
    def test_randomized(self):
        for dense in [True, False]:
            m = sample(dense)
            validate(m)
            for k in HEURISTICS:
                x = run(m, "smoke", 17, k)
                self.assertEqual(x["count"], 2048)
                self.assertEqual(x["x"], run(m, "smoke", 17, k)["x"])
                self.assertTrue(len(x["x"]) == 9 and set(x["x"]) <= {0, 1})
                self.assertEqual(len(trials(k)), 3)

    def test_predicted(self):
        for dense in [False, True]:
            m = sample(dense)
            row = choose(dict(id="smoke", question="pick items"), m)
            self.assertEqual(
                row["out"]["full"],
                [run(m, "smoke", s, "guided")["x"] for s in trials("guided")],
            )

    def test_missing(self):
        for k in (*EXACT, *HEURISTICS):
            self.assertIsNone(run(None, "missing", 17, k)["x"])

    @unittest.skipUnless(
        all(find_spec(p) for p in ["highspy", "pyscipopt", "ortools"]),
        "run in shared environment",
    )
    def test_exact(self):
        with BackendPools(EXACT, 3) as pools:
            self.exact_checks(pools)

    def exact_checks(self, pools):
        for dense in (False, True):
            for k in EXACT:
                m = sample(dense)
                z = pools.submit(k, run, m, "smoke", 17, k).result(timeout=120)
                self.assertTrue(z["proof"])
                self.assertEqual(violations(m, z["x"]).sum(), 0)
                self.assertEqual(objective(m, z["x"]), 4 if dense else 7)
                self.assertEqual(len(trials(k)), 1)
