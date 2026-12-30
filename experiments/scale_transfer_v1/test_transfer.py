"""Problem and timing invariants. No timed pilot uses a lifted evaluation graph."""

import os, unittest, csv
from pathlib import Path
import itertools
import numpy as np
from experiments.scale_cut_v1.engines import common, objective, restore
from experiments.scale_cut_v1.study import pin, freeze
from .timed import ARMS, run
from .graphs import lift, collection, make
from .report import exact_unweighted, paired, adjust

TINY = dict(
    n=5, edges=[[0, 1, 1], [0, 3, 1], [1, 3, 2], [1, 4, 1], [2, 3, 1], [3, 4, 1]]
)


class TransferTest(unittest.TestCase):
    def test_wiring(self):
        for k in (1, 3, 16):
            n, e = lift("toy", TINY, k)
            self.assertEqual(n, TINY["n"] * k)
            self.assertTrue(np.array_equal(e, lift("toy", TINY, k)[1]))
            for (i, j, w), a in zip(TINY["edges"], e.reshape(-1, k, 3)):
                np.testing.assert_array_equal(a[:, 0], i * k + np.arange(k))
                np.testing.assert_array_equal(np.sort(a[:, 1]), j * k + np.arange(k))
                self.assertTrue(np.all(a[:, 2] == w))
            for x in itertools.product((0, 1), repeat=TINY["n"]):
                self.assertEqual(
                    objective(np.repeat(x, k), e),
                    k * objective(np.array(x), np.asarray(TINY["edges"])),
                )

    def test_optimum(self):
        g = np.asarray(TINY["edges"])
        g[:, 2] = 1
        self.assertEqual(
            exact_unweighted(TINY),
            max(objective(np.array(x), g) for x in itertools.product((0, 1), repeat=5)),
        )

    def test_graphs(self):
        c = collection("lift")
        self.assertEqual(len(c), 72)
        self.assertEqual(sum(len(v["edges"]) for v in c.values()), 2971)
        self.assertEqual(sum(w == 2 for v in c.values() for i, j, w in v["edges"]), 16)
        for name, row in c.items():
            self.assertTrue(np.array_equal(make("lift", c, name, 1)[1], row["edges"]))

    def test_holm(self):
        t = {"a": paired([0] * 72), "b": paired([1] * 72), "c": paired([-1] * 72)}
        adjust(t)
        self.assertEqual(t["a"]["holm"], 1.0)
        self.assertAlmostEqual(t["b"]["holm"], 3 / 5001)
        self.assertAlmostEqual(t["c"]["holm"], 3 / 5001)

    def test_signed_and_unsigned(self):
        pin(8 if os.name == "nt" else min(os.sched_getaffinity(0)))
        freeze(ARMS)
        for sign in (1, -1):
            e = np.array(TINY["edges"], np.int32)
            e[1::2, 2] *= sign
            # Force every solver to report an improvement over a known suboptimal start.
            start = np.zeros(5, dtype=np.uint8)
            score = max(
                objective(np.array(x), e) for x in itertools.product((0, 1), repeat=5)
            )
            for a in ARMS:
                r = run(a, e, start, 42, (25, 100, 300), 0.2)
                self.assertEqual(len(r["search"]), 3)
                self.assertLessEqual(r["search"][-1]["ms"], 300)
                self.assertEqual(r["search"][-1]["v"], score, a)
                self.assertEqual(r["certified"], a in ("cp", "scip", "highs"))


if __name__ == "__main__":
    unittest.main()
