"""Synthetic scheduling, representation, saturation and resume tests."""

from pathlib import Path
from tempfile import TemporaryDirectory
import itertools
import unittest

import numpy as np
from . import study as s


class Clock(unittest.TestCase):
    def test_design(self):
        g = {f"id{k:02d}": {} for k in range(30)}
        other = {"id17": [[0, 1, -1]], "id23": [[0, 1, 1]]}
        jobs = s.plan_jobs(g, other)
        self.assertEqual(len(jobs), 64)
        self.assertEqual(jobs, s.plan_jobs(g, other))
        for k in g:
            self.assertEqual(len({j for j, name, _, _ in jobs if name == k}), 1)
        entries = set()
        for j, name, k, t in jobs:
            order = list(s.sequence(name, k, t))
            for z, pos, arm in order:
                entries.add(s.key(name, k, t, z, arm))
                self.assertEqual(order.index((z, pos, arm)) % 6, pos)
        self.assertEqual(len(entries), 64 * 18)

    def test_width(self):
        a = np.asarray(
            [[i, j, 1] for i, j in itertools.combinations(range(5), 2)], np.int32
        )
        self.assertEqual(s.core_limit(5, a), 4)
        a[:, 2] *= 32
        with self.assertRaises(ValueError):
            s.core_limit(5, a)
        d = np.array([[0, 1, 2], [1, 2, 1]], np.int32)
        self.assertEqual(s.core_limit(3, d), 0)

    def test_resume(self):
        a = np.array([[0, 1, 2], [1, 2, 1]], np.int32)
        with TemporaryDirectory() as d:
            f = Path(d) / "test.json"
            with self.assertRaises(ValueError):
                s.measurement(f, "test", 3, a, 14, "neutral", False)
            r = s.measurement(f, "test", 3, a, 14, "neutral", True)
            self.assertEqual(r, s.measurement(f, "test", 3, a, 14, "neutral", False))
            with self.assertRaises(ValueError):
                s.measurement(f, "test", 3, a, 19, "neutral", True)
            with self.assertRaises(ValueError):
                s.measurement(f, "bad", 3, a, 14, "neutral", True)
            with self.assertRaises(ValueError):
                s.measurement(f, "test", 3, a, 14, "heat", True)

    def test_wiring(self):
        t = dict(n=3, edges=[[0, 1], [0, 2]])
        n, a = s.generate("dev", t, 4096, "gold", {})
        n2, b = s.generate("dev", t, 4096, "new", {"dev": [[0, 1, -2], [0, 2, 4]]})
        self.assertEqual(n, n2)
        self.assertTrue(np.array_equal(a[:, :2], b[:, :2]))
        self.assertEqual(int(b[:, 2].sum()), 8192)
