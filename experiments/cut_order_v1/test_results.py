"""Exercise the complete family on non-study data, including ties and slow exits."""

import unittest

import numpy as np
from qihc.experiment_runtime.paired_audit import check_equal
from . import audit as a
from . import results as r


class TestCalculations(unittest.TestCase):
    @staticmethod
    def fixture():
        gs = {}
        raw = {}
        values = {}
        rng = np.random.default_rng(331)
        for i in range(96):
            g = "q%03d" % i
            gs[g] = dict(
                n=15 + 6 * (i % 3),
                density=i // 3 % 2,
                wording=i // 6 % 4,
                edges=[[0, 1]] * (15 + i % 3),
            )
            for k in a.SCALES:
                for s in a.SEEDS:
                    for j, arm in enumerate(a.ARMS):
                        pos = (g, k, s, arm)
                        core = i * 8
                        visits = (i % 7) * core * 8
                        value = 10 * k + (rng.integers(-3, 4) if j != 1 else 0)
                        slow = int(i in (0, 41 + j))
                        elapsed = 499 + 2 * slow
                        v = 0 if i == 0 else 45
                        raw[pos] = dict(
                            value=value,
                            core_vertices=core,
                            visits=visits,
                            late=slow,
                            ready_ms=11,
                            elapsed_ms=elapsed,
                            last_ms=v,
                        )
                        values[pos] = (value, core, visits, slow, 11, elapsed, v)
        return gs, raw, values

    def test_match(self):
        gs, raw, t = self.fixture()
        left = r.finish(gs, raw, draws=501)
        right = a.count(gs, t, draws=501)
        check_equal(left, right, "synthetic")
        self.assertEqual(len(left["tests"]), 18)
        self.assertEqual(left["sensitivity"]["8192_order"]["retained"], 93)
        self.assertEqual(left["totals"]["16384"]["site_metro"]["fallback"], 3)
        wrong = next(iter(t))
        t[wrong] = (1000000, *t[wrong][1:])
        with self.assertRaises(ValueError):
            check_equal(a.count(gs, t, draws=501), left, "tamper")

    def test_coverage(self):
        gs, raw, _ = self.fixture()
        raw.popitem()
        with self.assertRaises(Exception):
            r.finish(gs, raw, draws=10)

    def test_pairs(self):
        self.assertEqual(list(a.ARMS), r.METHODS)
        self.assertEqual(
            {x: [a.ARMS[i], a.ARMS[j]] for x, i, j in a.PAIRS}, r.l.CONTRASTS
        )
        self.assertEqual((a.SCALES, a.SEEDS, a.SHA), (r.SIZES, r.SEEDS, r.l.GRAPH))


if __name__ == "__main__":
    unittest.main()
