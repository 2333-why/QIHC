"""Small fixtures cover objective signs, deadline accounting, and persisted results."""

import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from itertools import product
import numpy as np
from . import study as st, engines as b


class TestScale(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = np.array(
            [[0, 1, 1], [0, 2, -2], [1, 2, 1], [3, 4, 2], [0, 4, -1]], dtype=np.int32
        )
        cls.x, cls.t = b.common(6, cls.e, 9)
        cls.opt = max(
            b.objective(np.array(a), cls.e) for a in product((0, 1), repeat=6)
        )

    def test_warm(self):
        self.assertEqual(self.opt, 4)
        self.assertEqual(self.x[0], 0)
        self.assertTrue(np.array_equal(b.common(6, self.e, 9)[0], self.x))
        with self.assertRaises(ValueError):
            b.common(6, np.r_[self.e, self.e[:1]], 17)

    def test_native(self):
        for name in b.NATIVE:
            with self.subTest(arm=name):
                r = b.run(name, self.e, self.x, 17, [15, 30], self.t)
                self.assertEqual(r["search"][-1]["v"], self.opt)
                self.assertLessEqual(r["search"][-1]["ms"], 30)

    def test_exact(self):
        for name in ["cp", "cp_fast", "scip"]:
            with self.subTest(arm=name):
                r = b.run(name, self.e, self.x, 19, [10, 1500], self.t)
                self.assertTrue(r["certified"])
                self.assertEqual(r["search"][-1]["v"], self.opt)

    def test_deadlines(self):
        a = b.Trace(np.zeros(6, dtype=np.uint8), self.e)
        a.record(27, 4, lambda: self.x)
        row = a.finish(80, 120, [25, 100, 200], 1)
        self.assertEqual([v["v"] for v in row["search"]], [0, 4, 4])
        self.assertEqual([v["v"] for v in row["total"]], [0, 0, 4])

    def test_random(self):
        r = np.random.default_rng(3963)
        n = 73
        i, j = np.where(np.triu(r.random((n, n)) < 0.12, 1))
        e = np.ascontiguousarray(
            np.column_stack((i, j, r.choice([-2, -1, 1, 2], len(i)))), dtype=np.int32
        )
        warm, t = b.common(n, e, 17)
        for a in ("tabu", "burer", "sa", "heat", "metro", "restart"):
            z = b.run(a, e, warm, 19, [10, 40], t)
            if "sample" in z:
                self.assertGreaterEqual(z["search"][-1]["v"], z["sample"][-1]["v"])

    def test_reuse(self):
        with TemporaryDirectory() as tmp:
            args = (Path(tmp), "fixture", "one", 17, 6, self.e, ["heat"], [20, 40], 0)
            z = st.instance(*args)
            self.assertEqual(z, st.instance(*args))
            p = Path(tmp) / "raw/one/17/heat.json"
            v = st.load(p)
            v["row"]["search"][0]["v"] += 2
            st.save(p, v)
            with self.assertRaisesRegex(ValueError, "corrupt"):
                st.instance(*args)


if __name__ == "__main__":
    unittest.main()
