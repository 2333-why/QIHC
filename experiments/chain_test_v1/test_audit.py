import unittest
import numpy as np
from . import audit
from . import study


class Check(unittest.TestCase):
    def test_two_implementations(self):
        names = [f"g{i:03d}" for i in range(576)]
        cells = [(i // 24,) for i in range(576)]
        graphs = {g: dict(cell=c) for g, c in zip(names, cells, strict=True)}
        programs, series, arrays = {}, {}, {}
        rng = np.random.default_rng(42)
        cols = set(study.END) | {"pre_native", "orders"}
        for t in study.TAGS:
            for key in cols | {"exact"}:
                width = 1 if key == "exact" else 16
                arrays[t, key] = rng.integers(0, 2, (576, width))
            for i, g in enumerate(names):
                programs[g, t] = (True, int(arrays[t, "exact"][i, 0]))
                for j in range(16):
                    series[g, t, 240301 + j] = {k: arrays[t, k][i, j] for k in cols}
        diffs = [arrays[t, k] - arrays[u, f] for _, t, k, u, f in audit.CONTRASTS]
        report = study.tests(cells, diffs)
        for name, row in audit.statistics(graphs, programs, series):
            low, high = report[name].pop("ci")
            self.assertEqual(
                report[name], {k: v for k, v in row.items() if k not in ("low", "high")}
            )
            self.assertEqual((low, high), (row["low"], row["high"]))

    def test_decision(self):
        g = dict(n=2, e=[(0, 1)], opt={1, 2})
        row = dict(raw_mask="2", raw_cut="1")
        self.assertEqual(audit.verify_answer(row, g, "raw", True), 1)
        with self.assertRaises(ValueError):
            audit.verify_answer(dict(row, raw_mask="3"), g, "raw", True)
        with self.assertRaises(ValueError):
            audit.verify_answer(row, g, "raw", False)
