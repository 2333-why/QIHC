import unittest
import numpy as np
from . import engine as E
from experiments.scale_cut_v1.study import pin
from experiments.cut_orientation_v1.test_engine import random_graph


class Order(unittest.TestCase):
    def test_same_path(self):
        h = E.lib()
        rng = np.random.default_rng(160)
        for n in (2, 4, 7, 32, 61):
            for seed in range(12):
                e = random_graph(n, rng, 0.30)
                for law in range(3):
                    self.assertEqual(
                        h.compare_paths(n, len(e), e.ctypes.data, seed + 1, law),
                        0,
                        (n, seed, law),
                    )

    def test_separate(self):
        self.assertEqual(len(set(x[0] for x in E.build.MODES.values())), 12)
        self.assertTrue(E.build.prev.MODES.items() <= E.build.MODES.items())

    def test_timing(self):
        pin(8)
        e = random_graph(63, np.random.default_rng(160), 0.42)
        starts = set()
        for method in E.METHODS:
            r = E.run(63, e, 37, method, 25)
            s = r["stats"]
            self.assertGreater(s["visits"], 0)
            starts.add((s["warm"], s["core_vertices"], s["offset"]))
            with self.assertRaises(ValueError):
                E.check(dict(r, stats=dict(s, last_ms=26)), 63, e, method, 25)
        self.assertEqual(len(starts), 1)
