"""Known counts and negative controls, with no access to timed returns."""

import unittest
import random
from collections import defaultdict
import numpy as np

from . import report as r
from . import audit as a


class TestAudit(unittest.TestCase):
    def test_order(self):
        for z in r.SEEDS:
            v = list(a.PAID)
            random.Random(a.key("E005-1.148", "order", "example", z)).shuffle(v)
            self.assertEqual(r.s.order("example", z), v)

    def test_oracle(self):
        rows = {n: np.array([[4, 5, 7]]) for n in a.PAID + ("cyclic3",)}
        rows["cp"][0, 1] = 9
        rows["tabu"][0, 0] = 6
        rows["cyclic3"][0, 2] = 8
        peak, upper = r.pool_scores(
            rows, np.full((1, 3), 10), np.array([[True, False, False]])
        )
        self.assertEqual(peak["general"].tolist(), [[4, 9, 7]])
        self.assertEqual(peak["specialized"].tolist(), [[6, 5, 7]])
        self.assertEqual(peak["portfolio"].tolist(), [[6, 9, 8]])
        self.assertEqual(upper["portfolio"].tolist(), [[10, 9, 8]])
        self.assertEqual(upper["specialized"].tolist(), [[6, 5, 7]])

    def test_reject_tampering(self):
        x = np.array([0, 1, 2])
        y = np.array([1, 2, 3])
        b = bytes([0b00001010])
        row = dict(
            n=8,
            m=3,
            cut=3,
            start=2,
            offset=0,
            scale=2,
            core=3,
            ms=400,
            assembly=20,
            elapsed=500,
            budget=500,
            proof=0,
            vertices=4,
            status="LIMIT",
            arm="scip",
        )
        self.assertEqual(a.scored(row, b, x, y), 3)
        for bad in (
            dict(cut=2),
            dict(offset=1),
            dict(assembly=-1),
            dict(ms=501, elapsed=510),
            dict(status="EXTERNAL_STOP"),
            dict(elapsed=499),
            dict(vertices=0),
            dict(proof=2),
        ):
            with self.assertRaises(ValueError):
                a.scored(dict(row, **bad), b, x, y)
        with self.assertRaises(ValueError):
            a.scored(row, bytes([0]), x, y)

    def test_full_size_accounting(self):
        gs = {}
        values = {
            k: np.empty((576, 3), np.int64)
            for k in a.PAID + ("heat3", "cyclic3", "start")
        }
        m = np.full((576, 3), 100)
        active = np.full((576, 3), True)
        stopped = np.zeros((576, 3), bool)
        cells = defaultdict(list)
        density = np.zeros(576, int)
        logs = []
        for i in range(576):
            name = f"example{i:03d}"
            g = gs[name] = dict(
                n=15 + 6 * (i // 192), density=i // 96 % 2, wording=i // 24 % 4
            )
            density[i] = g["density"]
            cells[g["n"], g["density"], g["wording"]].append(i)
            for j, z in enumerate(a.SEEDS):
                active[i, j] = (i % 13) != 0
                row = dict(
                    graph=name,
                    seed=z,
                    vertices=10 if active[i, j] else 0,
                    m=100,
                    start=77,
                    heat3=77 if i % 13 == 0 else 80 + i % 9,
                    cyclic3=77 if i % 13 == 0 else 82 + j,
                )
                for k in ("start", "heat3", "cyclic3"):
                    values[k][i, j] = row[k]
                for idx, arm in enumerate(a.PAID):
                    v = 77 + (i + j + idx) % 8 if active[i, j] else 77
                    values[arm][i, j] = v
                    flag = "LIMIT" if active[i, j] else "EMPTY"
                    if (i, j, arm) == (19, 2, "scip"):
                        stopped[i, j] = True
                        flag = "EXTERNAL_STOP"
                    logs.append(
                        dict(
                            **row,
                            arm=arm,
                            cut=v,
                            status=flag,
                            proof=int(not active[i, j]),
                            assembly=float(active[i, j]),
                            ms=0.0,
                            elapsed=1600.0 if stopped[i, j] else 500.0,
                        )
                    )
        stats = r.summary(gs, logs)
        self.assertEqual(stats["stopped"], 1)
        self.assertEqual(stats["empty"], 45)
        self.assertLess(
            stats["sensitivity"]["portfolio"]["lower"],
            stats["tests"]["portfolio"]["delta"],
        )
        a.verify(stats, values, m, active, stopped, cells, density, logs)
        stats["totals"]["general"]["percent"] += 0.1
        with self.assertRaises(ValueError):
            a.verify(stats, values, m, active, stopped, cells, density, logs)
        with self.assertRaises(ValueError):
            r.summary(gs, logs[:-1])
