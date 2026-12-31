"""Graph invariants, fixed-chain identity and paired evaluation."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
import numpy as np
from experiments.scale_cut_v1 import study as base
from experiments.scale_cut_v1.engines import common
from . import engines as method, graphs as gen, study, report


def count_squares(e, n):
    adj = [set() for _ in range(n)]
    for i, j, _ in e:
        adj[i].add(j)
        adj[j].add(i)
    total = 0
    for u in range(n):
        for v in range(u):
            c = len(adj[u] & adj[v])
            total += c * (c - 1) // 2
    return total // 2


class Tests(unittest.TestCase):
    def test_square_count(self):
        for L in (6, 8, 12, 14):
            for n in ("check", "demo"):
                data, c = gen.pair(n, L)
                self.assertLess(c["shuffle"], L * L)
                for k in gen.KINDS:
                    self.assertEqual(count_squares(data[k], L * L), c[k])
                    self.assertEqual(len(data[k]), 2 * L * L)

    def test_signed_degrees(self):
        ids, sign, v = gen.descriptor("check", 16)
        gen.check_descriptor(ids, sign, v)
        grid = gen.construct(ids, sign, v, "grid")
        shuffle = gen.construct(ids, sign, v, "shuffle")
        self.assertTrue(
            np.array_equal(gen.degrees(grid, 256), gen.degrees(shuffle, 256))
        )
        v[1, 0], v[1, 1] = v[1, 1], v[1, 0]
        with self.assertRaisesRegex(ValueError, "matching"):
            gen.check_descriptor(ids, sign, v)

    def test_fixed_trajectories(self):
        n = 64
        x, _ = gen.pair("check", 8)
        h = method.compiled()
        count = 523
        for e in x.values():
            w, _ = common(n, e, 17)
            init = 2 * w.astype(np.int32) - 1
            for code in method.OBS.values():
                mode = {3: 6, 4: 7}.get(code, 4)
                a = np.zeros(n * count * (1 if code == 4 else 8), np.int32)
                b = np.zeros_like(a)
                args = [n, len(e), e.ctypes.data, init.ctypes.data, 12345]
                self.assertEqual(h.trajectory(*args, -mode, count, a.ctypes.data), 0)
                self.assertEqual(h.audit_chain(*args, code, count, b.ctypes.data), 0)
                self.assertTrue(np.array_equal(a, b))

    def test_receipt(self):
        x, _ = gen.pair("smoke", 8)
        e = x["grid"]
        with (
            TemporaryDirectory() as temp,
            patch.object(study, "ROOT", Path(temp)),
            patch.object(study, "N", 64),
            patch.object(study, "M", 128),
            patch.object(study, "BUDGETS", (15, 40)),
        ):
            args = (
                study.ROOT / "grid",
                "test",
                "a",
                55,
                64,
                e,
                method.ARMS,
                study.BUDGETS,
                0,
            )
            y = base.instance(*args, runner=method.run, quiet=True)
            z = base.instance(*args, runner=method.run, quiet=True)
            self.assertEqual(y, z)
            first, arms = study.verify("test", "a", "grid", 55, 0, e, y)
            self.assertEqual(len(arms), 14)
            for a in method.OBS:
                self.assertGreater(arms[a]["checkpoints"], 0)
                self.assertGreaterEqual(arms[a]["merges"], arms[a]["checkpoints"])
            with self.assertRaisesRegex(ValueError, "all arms"):
                altered = dict(y)
                altered["hashes"] = {}
                study.verify("test", "a", "grid", 55, 0, e, altered)

    def test_contrasts(self):
        rows = []
        for t in gen.PAIRS:
            for s in study.SEEDS:
                for k in gen.KINDS:
                    for c, _, _ in report.CLOCKS:
                        for d in study.BUDGETS:
                            for arm in method.ARMS:
                                v = {
                                    "joined": 12 if k == "grid" else 9,
                                    "heat": 10,
                                    "site_heat": 14,
                                }.get(arm, 8)
                                rows.append(
                                    dict(
                                        pair=t,
                                        seed=s,
                                        topology=k,
                                        clock=c,
                                        cap_ms=d,
                                        method=arm,
                                        cut=v,
                                        negative=24,
                                        satisfied=v + 24,
                                        initial=3,
                                        same_chain=7,
                                        extra=v,
                                    )
                                )
        a = report.aggregate(rows)
        self.assertEqual(a["tests"]["interaction"]["positive"], 32)
        self.assertEqual(a["tests"]["grid_best9"]["negative"], 32)
        self.assertAlmostEqual(a["tests"]["grid_heat"]["mean"], 200.0 / gen.M)
        self.assertAlmostEqual(a["tests"]["interaction"]["mean"], 300.0 / gen.M)
        with self.assertRaisesRegex(ValueError, "coverage"):
            report.aggregate(rows[1:])


if __name__ == "__main__":
    unittest.main()
