"""Verifier tests for both clocks, the retained prefix, grid identity and statistics."""

import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import ExitStack
import numpy as np

from experiments.scale_cut_v1.engines import blob
from experiments.scale_transfer_v1.export import Tables
from . import audit, study, report


class Audit(unittest.TestCase):
    def test_paired_gains(self):
        scores = {a: np.array([i, -i]) for i, a in enumerate(study.ARMS)}
        scores["metro_joined"] += 10
        change = audit.paired_gains(scores)
        self.assertEqual(change["metro"].tolist(), [14, 6])
        for k in ("heat", "cyclic_heat", "cyclic_metro"):
            self.assertEqual(change[k].tolist(), [4, -4])

    def test_parent(self):
        row = dict(
            clock="inclusive",
            cap_ms="2000",
            decision_key="p",
            found_ms="1950",
            cut="7",
            base_key="b",
            base_ms="900",
            base_cut="5",
            pool_key="p",
            pool_ms="1950",
            pool_cut="7",
        )
        scores = {"p": 7, "b": 5, "i": 2}

        def measured(d, offset=50):
            return audit.validate_record(
                d, "cyclic_heat_joined", scores.get, "i", offset
            )

        self.assertEqual(measured(row), (7, 5))
        with self.assertRaisesRegex(ValueError, "late"):
            measured(row, 51)
        with self.assertRaisesRegex(ValueError, "winning parent"):
            measured(dict(row, decision_key="b", cut="5", found_ms="900"))
        with self.assertRaisesRegex(ValueError, "late"):
            measured(dict(row, found_ms="0"))
        with self.assertRaisesRegex(ValueError, "score"):
            measured(dict(row, pool_cut="6"))

    def test_grid(self):
        with TemporaryDirectory() as folder, patch.object(audit, "NAMES", ["q041"]):
            idx, w, _ = study.descriptor("q041")
            with ExitStack() as files:
                tab = Tables(Path(folder), files, "crossover")
                for i, r in enumerate(idx.reshape(256, 256)):
                    tab.write(
                        "grid",
                        graph="q041",
                        row=i,
                        vertices=r.astype("<u2").tobytes().hex(),
                        right=blob(w[0, i] > 0),
                        down=blob(w[1, i] > 0),
                    )
            ((name, digest, edges),) = audit.graphs(audit.Source(Path(folder)))
            self.assertEqual(digest, study.base.filekey(study.grid(name)))
            self.assertEqual(edges.shape, (3, 131072))

    def test_statistics(self):
        gen = np.random.default_rng(2)
        series = {a: gen.integers(110000, 111000, size=96) for a in study.ARMS}
        base = {a: v - 3 if a in audit.EXTRA else v for a, v in series.items()}
        data = []
        for k, (t, s) in enumerate((t, s) for t in study.GRAPHS for s in study.SEEDS):
            data.extend(
                dict(graph=t, seed=s, method=a, satisfied=series[a][k], base=base[a][k])
                for a in study.ARMS
            )
        r = report.aggregate(data)
        with TemporaryDirectory() as folder:
            with ExitStack() as files:
                tab = Tables(Path(folder), files, "crossover")
                for name, row in r["groups"].items():
                    tab.write("summary", method=name, **row)
                for name, row in r["tests"].items():
                    tab.write("contrasts", contrast=name, **r["counts"][name], **row)
            src = audit.Source(Path(folder))
            audit.statistics(src, series, base)
            series["joined"][0] += 2
            with self.assertRaisesRegex(ValueError, "mismatch"):
                audit.statistics(src, series, base)


if __name__ == "__main__":
    unittest.main()
