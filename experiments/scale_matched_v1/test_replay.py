"""Exhaust small ordering sets independently and reproduce timed incumbents."""

import itertools, unittest
import numpy as np
from experiments.scale_cut_v1.engines import common, objective, restore
from . import engines, replay, audit


class TestReplay(unittest.TestCase):
    def test_through_restarts(self):
        rng = np.random.default_rng(47)
        n = 113
        i, j = np.where(np.triu(rng.random((n, n)) < 0.1, 1))
        for weights in (
            np.ones(len(i), int),
            np.full(len(i), 2),
            rng.integers(1, 3, len(i)),
        ):
            e = np.ascontiguousarray(np.column_stack((i, j, weights)), np.int32)
            warm, t = common(n, e, 17)
            for s in (13, 31):
                out = engines.run("heat", e, warm, s, (10, 20, 50), t)
                for v in out["total"]:
                    y = restore(v["x"], n)
                    z = replay.replay(e, s, out["visits"], warm, y)
                    true = int((y[i] != y[j]).sum())
                    audit.local_witness(z, n, e.T, y, true, v["v"])
                    if z["kind"] == "block":
                        z["order_cut"] += 1
                        with self.assertRaisesRegex(ValueError, "all prefix"):
                            audit.local_witness(z, n, e.T, y, true, v["v"])

    def test_exact_prefix_trap(self):
        e = np.array([[0, 1, 1], [0, 2, 1], [0, 3, 1], [0, 4, 1]], np.int32)
        n = 5
        warm = np.zeros(n, np.uint8)
        goal = warm.copy()
        goal[0] = 1
        # The supplied fallback can already be optimal.
        z = replay.replay(e, 11, 8 * n, goal, goal)
        audit.local_witness(z, n, e.T, goal, 4, 4)
        self.assertEqual(z["upper"], 4)

    def test_exhaustive(self):
        n = 11
        e = np.array(
            [[i, 5 + j, 1] for i in range(5) for j in (i, (i + 1) % 6)], np.int32
        )
        start = np.zeros(n, np.uint8)
        for s in range(13, 19):
            r = engines.run("heat", e, start, s, (5, 10), 0.0)
            v = r["total"][0]
            x = restore(v["x"], n)
            z = replay.replay(e, s, r["visits"], start, x)
            a, b = restore(z["before"], n), restore(z["draw"], n)
            top = max(
                objective(np.array(y), e)
                for y in itertools.product(*(set(pair) for pair in zip(a, b)))
            )
            self.assertEqual(z["order_cut"], top)
            audit.local_witness(z, n, e.T, x, objective(x, e), v["v"])


if __name__ == "__main__":
    unittest.main()
