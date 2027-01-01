import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np

from . import study as s


class Scale(unittest.TestCase):
    def test_fidelity(self):
        first = s.instantiate("sample", 4, [(0, 2, 1), (1, 2, 1)], 17)
        another = s.instantiate("sample", 4, [(0, 2, -3), (1, 2, 3), (0, 3, 1)], 17)
        self.assertEqual(
            set(map(tuple, first[:, :2])),
            set(map(tuple, another[another[:, 2] != 1, :2])),
        )
        self.assertEqual(
            np.bincount(first[:, :2].ravel(), minlength=68).tolist().count(2), 17
        )
        s.verify_edges(68, first)
        self.assertFalse(
            np.array_equal(s.instantiate("other", 4, [(0, 2, 1), (1, 2, 1)], 17), first)
        )

    def test_dispatch(self):
        dataset = {str(i): {} for i in range(576)}
        config = {"dispatch": s.layout(dataset, 4)}
        jobs = [s.items(config, j) for j in range(4)]
        self.assertEqual([len(j) for j in jobs], [288] * 4)
        self.assertEqual(len({w for j in jobs for w in j}), 1152)
        self.assertEqual(len(set(s.tasks("trial", 128))), 18)
        self.assertEqual(sum(len(j) * 18 for j in jobs), 20736)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as d, patch.object(s, "CAP", 35):
            path = Path(d) / "unit.json"
            n, e = s.make("unit", dict(n=4, edges=[[0, 1], [0, 2], [1, 2]]), 24)
            args = ({}, path, "bound", n, e, 121, "heat3")
            with self.assertRaises(ValueError):
                s.record(*args, False)
            h = s.record(*args, True)
            self.assertEqual(s.record(*args, True), h)
            self.assertEqual(s.record(*args, False), h)
            with self.assertRaises(ValueError):
                s.record({}, path, "other", n, e, 121, "heat3", True)
            with self.assertRaises(ValueError):
                s.record({}, path, "bound", n, e, 121, "heat2", True)
