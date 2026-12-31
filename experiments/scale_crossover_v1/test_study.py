"""Check cyclic site trajectories, both records, receipts and paired units."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
import numpy as np

from experiments.scale_cut_v1.engines import common
from experiments.scale_topology_v1 import graphs
from . import engines, study, report


class Tests(unittest.TestCase):
    def test_fixed_trajectories(self):
        steps = 523
        for size in (6, 10):
            n = size**2
            for e in graphs.pair("test-142", size)[0].values():
                warm, _ = common(n, e, 71)
                spin = 2 * warm.astype(np.int32) - 1
                for code in engines.CYCLIC.values():
                    log = np.zeros((steps, 9 * n + 9), np.int32)
                    rc = engines.library().fixed_length(
                        n,
                        len(e),
                        e.ctypes.data,
                        spin.ctypes.data,
                        17,
                        code,
                        steps,
                        log.ctypes.data,
                    )
                    self.assertEqual(rc, 0)
                    self.assertTrue(np.all(abs(log[:, : 8 * n]) == 1))
                    self.assertTrue(np.all(np.diff(log[:, -1]) >= 0))

    def test_records(self):
        e = graphs.pair("test-142", 8)[0]["grid"]
        warm, t = common(64, e, 71)
        for a in engines.CYCLIC:
            row = engines.run(a, e, warm, 17, (15, 45), t)
            self.assertGreater(row["merges"], 0)
            row["base_total"][0]["v"] += 1
            with self.assertRaisesRegex(ValueError, "score|eligible"):
                engines.checked(a, row, e, warm, (15, 45), t)

    def test_inputs(self):
        p = {"cores": [8, 10]}
        first, second = [study.jobs(p, j) for j in range(2)]
        self.assertEqual(len(first), 48)
        self.assertEqual(len(second), 48)
        self.assertEqual(len(set(first + second)), 96)
        self.assertFalse(set(study.GRAPHS) & set(graphs.PAIRS))

    def test_small_resume(self):
        e = graphs.pair("test-142", 8)[0]["grid"]
        with (
            TemporaryDirectory() as root,
            patch.multiple(
                study,
                ROOT=Path(root),
                GRAPHS=("x",),
                SEEDS=(2,),
                CAPS=(40,),
                N=64,
                M=128,
                grid=lambda t: e,
                setup=lambda core: {},
            ),
        ):
            study.prepare([0])
            study.execute(0)
            before = study.digest(Path(root) / "done-0.json")
            with patch.object(study, "run", side_effect=AssertionError("ran twice")):
                study.execute(0)
            self.assertEqual(before, study.digest(Path(root) / "done-0.json"))
            study.seal()
            self.assertEqual(len(list(study.trials())), 1)
            path = Path(root) / "raw/x/2/cyclic_metro_joined.json"
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "integrity"):
                list(study.trials())

    def test_paired_units(self):
        data = [
            dict(graph=t, seed=s, method=a, satisfied=100 + i, base=100)
            for t in study.GRAPHS
            for s in study.SEEDS
            for i, a in enumerate(engines.ARMS)
        ]
        t = report.aggregate(data)
        self.assertEqual(t["rows"], 768)
        self.assertEqual(t["tests"]["transfer"]["positive"], 32)
        self.assertEqual(t["counts"]["equal_readout"]["losses"], 96)
        with self.assertRaisesRegex(ValueError, "coverage"):
            report.aggregate(data[:-1])
        with self.assertRaisesRegex(ValueError, "coverage"):
            report.aggregate(data + [data[0]])


if __name__ == "__main__":
    unittest.main()
