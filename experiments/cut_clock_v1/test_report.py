"""Construct the full analysis design without inspecting any live cut."""

import unittest
import numpy as np
from . import report as r, audit
from qihc.experiment_runtime.paired_audit import check_equal


class Report(unittest.TestCase):
    def test_grid(self):
        rng = np.random.default_rng(12)
        gs = {
            f"g{i:03d}": dict(
                n=(15, 21, 27)[i // 192],
                density=i // 96 % 2,
                wording=i // 24 % 4,
                edges=[(0, 1)] * 15,
            )
            for i in range(576)
        }
        routes = {}
        table = {}
        rows = []
        for i, (g, desc) in enumerate(gs.items()):
            status = "x" * 64 if i < 14 else "invalid" if i < 36 else "original"
            routes[g] = (status, None)
            for k in r.SCALES:
                for z in r.SEEDS:
                    for t in ("gold", "new") if i < 14 else ("gold",):
                        for a in r.ARMS:
                            v = int(rng.integers(0, 15 * k))
                            n = 300 if i % 8 else 0
                            visits = 8 * n * int(rng.integers(1, 100))
                            elapsed = 501.0 if rng.random() < 0.01 else 499.0
                            late = int(elapsed > 500)
                            table[g, k, z, t, a] = (v, n, visits, late, elapsed, 1.0)
                            rows.append(
                                dict(
                                    graph=g,
                                    k=k,
                                    tag=t,
                                    seed=z,
                                    arm=a,
                                    original_cut=v,
                                    m=15 * k,
                                    elapsed_ms=elapsed,
                                    ready_ms=1.0,
                                    late=late,
                                    visits=visits,
                                    core_vertices=n,
                                )
                            )
        self.assertEqual(len(rows), r.EXPECTED)
        m = rng.integers(0, 61440, (576, 3))
        prior = {"heat3": m, "portfolio": m + 10}
        ref_over = rng.random(m.shape) > 0.99
        stopped = rng.random(m.shape) > 0.98
        main = r.analyze(
            gs, {g: v[0] for g, v in routes.items()}, rows, prior, ref_over, stopped
        )
        check = audit.summary(gs, routes, table, prior, ref_over, stopped)
        check_equal(main, check, "reconstruction")
        self.assertLess(
            main["sensitivity"]["portfolio"]["perfect"],
            main["tests"]["portfolio"]["delta"],
        )
        with self.assertRaises(ValueError):
            r.analyze(gs, {}, rows[:-1], prior, ref_over, stopped)

    def test_changed_answer(self):
        row = dict(
            n=8,
            m=2,
            budget=500,
            original_cut=1,
            value=1,
            decoded_warm=0,
            warm=0,
            warm_ms=0.5,
            eliminated_ms=2,
            ready_ms=3,
            search_stop_ms=406,
            elapsed_ms=508,
            last_ms=409,
            visits=64,
            late=1,
            core_vertices=8,
            core_edges=2,
            n0=0,
            n1=0,
            n2=0,
            n3=0,
            offset=0,
        )
        x, y = np.array([0, 1]), np.array([1, 2])
        self.assertEqual(audit.decode(row, 8, x, y, None, b"\x01"), 1)
        with self.assertRaises(ValueError):
            audit.decode(row, 8, x, y, None, b"\x02")
        with self.assertRaises(ValueError):
            audit.decode(dict(row, last_ms=501), 8, x, y, None, b"\x01")
        w = np.array([-1, 1])
        with self.assertRaises(ValueError):
            audit.decode(row, 8, x, y, (x, y, w), b"\x01")

    def test_shared(self):
        same = dict(
            warm_ms=1,
            ready_ms=3,
            eliminated_ms=2,
            warm=5,
            decoded_warm=6,
            core_vertices=2,
            core_edges=1,
            offset=3,
            scale=2,
            n0=0,
            n1=1,
            n2=2,
            n3=3,
            odd_created=0,
        )
        seen = {}
        r.consistent(same, seen)
        r.consistent(dict(same, warm_ms=0.5), seen)
        with self.assertRaises(ValueError):
            r.consistent(dict(same, warm=4), seen)
