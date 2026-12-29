from importlib.util import find_spec
import unittest
from copy import deepcopy
from .study import certificate, indicator, overview, check
from experiments.classical_comparison_v1.test_study import sample
from qihc.generic.bounded import objective, violations
from itertools import product


def example():
    gold = sample(False)
    domain = list(product((0, 1), repeat=9))
    xs = [x for x in domain if not violations(gold, x).sum()]
    return dict(gold=gold, optimum=max(objective(gold, x) for x in xs))


class TestSummary(unittest.TestCase):
    def test_interval(self):
        rows = [
            dict(id=i, before=b, after=a)
            for i, (b, a) in enumerate(
                [
                    ("mixed", "all"),
                    ("invalid", "invalid"),
                    ("none", "all"),
                    ("all", "mixed"),
                ]
            )
        ]
        r = overview(rows, True)
        self.assertEqual(r["worst"], 0)
        self.assertEqual(r["best"], 2)
        self.assertEqual(r["tests"]["all"]["gains"], 2)
        self.assertEqual(r["tests"]["all"]["losses"], 1)

    def test_empty(self):
        self.assertEqual(indicator(certificate(None, example())["state"]), (0, 0))


@unittest.skipUnless(find_spec("ortools"), "requires server CP-SAT")
class TestCertificates(unittest.TestCase):
    def test_all(self):
        ref = example()
        z = certificate(ref["gold"], ref)
        self.assertEqual(z["state"], "all")
        check(ref["gold"], ref, z, z["yes"])

    def test_mixed(self):
        ref = example()
        m = deepcopy(ref["gold"])
        m["objective"]["linear"] = [0] * 9
        m["objective"]["quadratic"] = []
        z = certificate(m, ref)
        self.assertEqual(z["state"], "mixed")
        for v in ("yes", "no"):
            check(m, ref, z, z[v])

    def test_none(self):
        ref = example()
        m = deepcopy(ref["gold"])
        m["objective"]["sense"] = "min"
        self.assertEqual(certificate(m, ref)["state"], "none")

    def test_infeasible(self):
        ref = example()
        m = deepcopy(ref["gold"])
        m["constraints"][0]["rhs"] = -1
        self.assertEqual(certificate(m, ref)["state"], "infeasible")

    def test_cover_row(self):
        ref = example()
        m = deepcopy(ref["gold"])
        m["constraints"][0]["op"] = "ge"
        m["constraints"][0]["rhs"] = 2
        self.assertEqual(certificate(m, ref)["state"], "none")

    def test_equation(self):
        ref = example()
        m = deepcopy(ref["gold"])
        m["constraints"][0]["op"] = "eq"
        self.assertEqual(certificate(m, ref)["state"], "all")

    def test_free_extrema(self):
        from .study import query
        from itertools import product

        g = sample(False)
        g["constraints"] = []
        for direction in ("max", "min"):
            g["objective"]["sense"] = direction
            opt = (max if direction == "max" else min)(
                objective(g, x) for x in product((0, 1), repeat=9)
            )
            ref = dict(gold=g, optimum=opt)
            for i in range(4):
                m = deepcopy(g)
                if i == 1:
                    m["objective"]["sense"] = "min" if direction == "max" else "max"
                elif i == 2:
                    m["objective"].update(linear=[0] * 9, quadratic=[])
                elif i == 3:
                    m["objective"]["linear"][1] = -3
                v = certificate(m, ref)
                for a, pos in [("yes", True), ("no", False)]:
                    self.assertEqual(
                        query(m, v["value"], ref, pos) is None, v[a] is None
                    )
