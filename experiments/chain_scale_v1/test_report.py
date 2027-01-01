import unittest
from collections import defaultdict

import numpy as np
from . import report, audit, study as s


class Checks(unittest.TestCase):
    def test_comparisons(self):
        rng = np.random.default_rng(910)
        groups = [(i // 4,) for i in range(24)]
        cells = defaultdict(list)
        for i, c in enumerate(groups):
            cells[c].append(i)

        def example():
            return {m: rng.integers(1, 1000, (24, 3)) / 8 for m in s.ARMS}

        small, large = example(), example()
        a = report.paired(groups, report.pairings(large, small), draws=1001)
        b = audit.contrasts(small, large, cells, draws=1001)
        for test in a:
            for key in a[test]:
                self.assertTrue(
                    np.allclose(a[test][key], b[test][key], atol=1e-10, rtol=0)
                )

    def test_inputs(self):
        g = dict(n=5, edges=[[0, 1], [0, 2], [1, 3], [2, 4]])
        n, e = s.make("dry", g, 32)
        u, v = audit.rebuild("dry", g, 32)
        self.assertEqual(
            set(zip(e[:, 0], e[:, 1])), {tuple(sorted(w)) for w in zip(u, v)}
        )
        x = np.random.default_rng(4).integers(0, 2, n, dtype=np.uint8)
        buf = np.packbits(x, bitorder="little").tobytes()
        r = dict(
            arm="heat0",
            warm=0,
            stream=s.seed_for("dry", 32, 3203),
            seed=3203,
            decoded_warm=0,
            value=int(s.objective(x, e)),
            n=n,
            m=len(e),
            core_vertices=n,
            core_edges=len(e),
            n0=0,
            n1=0,
            n2=0,
            n3=0,
            odd_created=0,
            last_ms=440.0,
            warm_ms=1.0,
            budget=500,
        )
        self.assertEqual(audit.validate(r, u, v, n, "dry", 32, buf), r["value"])
        with self.assertRaises(ValueError):
            audit.validate(dict(r, last_ms=500.001), u, v, n, "dry", 32, buf)
        with self.assertRaises(ValueError):
            audit.validate(dict(r, value=r["value"] + 1), u, v, n, "dry", 32, buf)
