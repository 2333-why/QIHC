"""Small exactness, decoding, cache and deadline checks. No benchmark inputs."""

import unittest
import itertools
import numpy as np

from . import engine as e
from experiments.scale_cut_v1 import study as base


def random_graph(n, r, level=0.45):
    links = []
    for i, j in itertools.combinations(range(n), 2):
        if r.random() < level:
            links.append([i, j, int(r.choice([-4, -2, -1, 1, 2, 3]))])
    return np.array(links or [[0, 1, 1]], np.int32)


class TestGroup(unittest.TestCase):
    def test_exact(self):
        r = np.random.default_rng(149)
        for n in range(2, 13):
            for trial in range(12):
                a = random_graph(n, r, 0.13 + 0.07 * trial)
                code = e.library().check_pairs(n, len(a), a.ctypes.data, 71 + trial, 7)
                self.assertEqual(code, 0, (n, trial))

    def test_coupled(self):
        for w in [-7, -1, 1, 6]:
            a = np.array(
                [[0, 1, w], [1, 2, -2], [0, 2, 2], [2, 3, -1], [4, 5, -3]], np.int32
            )
            self.assertEqual(e.library().check_pairs(7, 5, a.ctypes.data, 38, 9), 0)

    def test_empty(self):
        edges = np.array([[i, i + 1, 1] for i in range(9)], np.int32)
        for arm in e.CODES:
            out = e.run(10, edges, 300, arm, 100)
            self.assertEqual(out["stats"]["value"], 9)
            self.assertEqual(out["stats"]["core_vertices"], 0)

    def test_matched(self):
        base.pin(8)
        r = np.random.default_rng(551)
        g = random_graph(25, r, 0.67)
        warm = set()
        for arm in e.CODES:
            row = e.run(25, g, 149, arm, 30)
            s = row["stats"]
            self.assertGreater(s["visits"], 0)
            self.assertLessEqual(s["last_ms"], 30)
            warm.add(
                tuple(s[k] for k in ("warm", "decoded_warm", "core_vertices", "offset"))
            )
            for change in (dict(last_ms=31), dict(value=s["value"] + 1)):
                with self.assertRaises(ValueError):
                    e.check(dict(row, stats=dict(s, **change)), 25, g, arm, 30)
        self.assertEqual(len(warm), 1)

    def test_old_initialization(self):
        r = np.random.default_rng(24)
        g = random_graph(50, r, 0.31)
        for arm in ("heat", "cyclic"):
            row = e.run(50, g, 73, arm, 20)
            original = e.old.run(50, g, 73, arm + "3", 20)
            for k in (
                "warm",
                "decoded_warm",
                "core_vertices",
                "core_edges",
                "offset",
                "scale",
            ):
                self.assertEqual(row["stats"][k], original["stats"][k])
