import unittest
from . import report as r, audit as check
from experiments.meaning_factor_v1.test_design import panel
from experiments.meaning_factor_v1 import design as d


class TestReport(unittest.TestCase):
    def test_stats(self):
        gs = panel()
        data = []
        table = {}
        for i, g in enumerate(sorted(gs)):
            for t in range(2):
                for j, arm in enumerate(r.TESTS):
                    v = dict(
                        graph=g,
                        opposite=t,
                        n=gs[g]["n"],
                        m=48,
                        method=arm,
                        ceiling=500,
                        prompt=150,
                        output=200,
                        at_limit=0,
                        solver_tokens=500 if j % 2 else 234,
                        solver_edges=470,
                        cut=23,
                        optimum=35,
                        hit=int((i + j + t) % 4 == 2),
                        solver_hits=(i + j + t) % 17,
                    )
                    table[arm, g, t] = v
                    data.append(v)
        report = r.statistics(gs, data)
        check.verify(table, gs, report)
        report["totals"]["reason"]["output"] -= 8
        with self.assertRaises(ValueError):
            check.verify(table, gs, report)

    def test_score(self):
        g = d.draw(15, 0, 0, 22)
        h = d.prev.group("u034", g)
        c = d.make("u034", g, h, 0, 1)
        k = c["id"]
        n = g["n"]
        v = dict(
            c, request=k, opposite=1, optimum=15, factor4_prompt=300, factor4_output=4
        )
        r = dict(
            graph="u034",
            request=k,
            method="reason",
            solver="factor4",
            n=n,
            ceiling=304,
            m=15,
            mask=h,
            hit=0,
            opposite=1,
            cut=0,
            optimum=15,
            solver_hits=0,
            solver_edges=0,
            solver_tokens=304,
            prefix=120,
            output=153,
            prompt=150,
            at_limit=0,
        )
        old = {
            (k, z): dict(factor4_mask=h, factor4_score=0, factor4_hit=0)
            for z in d.SEEDS
        }
        check.check_trial(r, v, g, set(), old)
        for change in (
            dict(mask=0),
            dict(output=155),
            dict(ceiling=305),
            dict(solver_hits=1),
        ):
            with self.assertRaises(ValueError):
                check.check_trial({**r, **change}, v, g, set(), old)
