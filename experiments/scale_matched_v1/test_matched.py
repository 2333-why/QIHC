"""Check the prefix ledger, both clocks, rewiring and the statistical unit."""

from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

import numpy as np
from experiments.scale_cut_v1 import engines as b, study as base
from . import study as s, engines as e, report


class Matched(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.n = 29
        r = np.random.default_rng(11)
        u, v = np.where(np.triu(r.random((cls.n, cls.n)) < 0.15, 1))
        cls.edges = np.column_stack((u, v, r.choice([-2, -1, 1, 2], len(u)))).astype(
            np.int32
        )
        cls.warm, cls.ms = b.common(cls.n, cls.edges, 17)

    def test_interval_boundary(self):
        self.assertEqual(e.compiled().test_intervals(), 0)

    def test_every_prefix(self):
        for method in e.SINGLE.values():
            for seed in (19, 97):
                init = np.ones(self.n, np.int32)
                self.assertEqual(
                    e.compiled().test_sites(
                        self.n,
                        len(self.edges),
                        self.edges.ctypes.data,
                        init.ctypes.data,
                        seed,
                        method,
                        260 * self.n,
                    ),
                    0,
                )

    def test_endpoints(self):
        for a in e.ARMS:
            r = e.run(a, self.edges, self.warm, 17, (10, 50), self.ms)
            self.assertGreaterEqual(r["solve_ms"], 50)
            self.assertEqual("sample" in r, a in e.BLOCK)
            r["total"][0]["ms"] = 11
            with self.assertRaisesRegex(ValueError, "late record"):
                e.checked(r, self.edges, self.warm, (10, 50), self.ms, a in e.BLOCK)

    def test_relabel(self):
        d = dict(n=4, edges=[[0, 1, 1], [1, 2, 2], [2, 3, 1]])
        n, x = s.inputs("toy", d, 13)
        self.assertEqual(n, 52)
        self.assertEqual(len(x), 39)
        self.assertEqual(
            sorted(np.bincount(x[:, :2].ravel()).tolist()), [1] * 26 + [2] * 26
        )
        self.assertTrue(np.array_equal(x, s.inputs("toy", d, 13)[1]))
        self.assertFalse(np.array_equal(x, s.inputs("other", d, 13)[1]))

    def test_ledger(self):
        with TemporaryDirectory() as tmp:
            g = "small"
            d = Path(tmp)
            args = (d, "trial", g, 7, self.n, self.edges, e.ARMS, (10, 50), 0)
            y = base.instance(*args, runner=e.run, quiet=True)
            y2 = base.instance(*args, runner=e.run, quiet=True)
            self.assertEqual(y, y2)
            f = d / "raw" / g / "7" / "site_metro.json"
            row = base.load(f)
            row["row"]["total"][0]["v"] += 1
            base.save(f, row)
            with self.assertRaisesRegex(ValueError, "corrupt"):
                base.instance(*args, runner=e.run, quiet=True)

    def test_grouping(self):
        table = {**dict.fromkeys(e.ARMS, 70), "heat_sample": 74, "metro_sample": 70}
        table.update(heat=76, site_heat=72, cyclic_metro=77)
        self.assertEqual(report.absolute(table)["augmented_best"], 77)
        rows = [
            dict(
                template=str(i),
                seed=seed,
                clock=clock,
                cap_ms=t,
                initial=55,
                m=100,
                method=a,
                cut=v,
            )
            for i in range(72)
            for seed in s.SEEDS
            for clock in ("solver", "inclusive")
            for t in s.BUDGETS
            for a, v in table.items()
        ]
        out = report.aggregate(rows)["tests"]
        self.assertEqual(tuple(out), s.TESTS)
        self.assertEqual(out["augmented25"]["mean"], -1)
        self.assertEqual(out["special25"]["mean"], 6)
        self.assertEqual(out["completion25"]["positive"], 72)
        self.assertEqual(out["short_minus_long"]["holm"], 1.0)
        with self.assertRaisesRegex(ValueError, "all controls"):
            report.aggregate(rows[:-1])


if __name__ == "__main__":
    unittest.main()
