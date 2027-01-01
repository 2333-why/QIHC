"""Verify all hypothesis contrasts against a direct product on synthetic data."""

import unittest
import numpy as np

from experiments.meaning_factor_v1.test_design import panel
from qihc.experiment_runtime.paired_audit import check_equal
from . import audit, report as r, reference


class Recount(unittest.TestCase):
    def test_exact(self):
        rng = np.random.default_rng(788)
        for n in range(3, 9):
            edges = [[int(u), int(v)] for u, v in np.ndindex(n, n) if u < v]
            neg = set(int(i) for i in np.flatnonzero(rng.integers(2, size=len(edges))))
            best = audit.best(n, edges, neg)
            g = dict(n=n, edges=edges, mixed=list(neg))
            self.assertEqual(best, max(reference.value(g, i, 1) for i in range(1 << n)))

    def test_full_counts(self):
        gs = {"z" + k[1:]: v for k, v in panel().items()}
        rng = np.random.default_rng(158)
        outcomes = {
            k: rng.integers(2, size=(576, 16, 2, 8), dtype=np.int8) for k in r.TAGS
        }
        hits = {
            t: {k: v[:, :, :, j] for k, j in r.FIELDS.items()}
            for t, v in outcomes.items()
        }
        maps = {m: rng.integers(2, size=(2, 576)) for m in r.READERS}
        counts = {
            m: np.array(
                [
                    np.bincount(z, minlength=4).reshape(2, 2)
                    for z in (2 * x[0] + x[1]).reshape(24, 24)
                ]
            )
            for m, x in maps.items()
        }
        write = {t: 123.5 for t in r.TAGS}
        short = {m: 41.2 for m in r.READERS}
        a = r.summary(gs, outcomes, counts, write, short)
        v = audit.aggregate(hits, maps)
        b = audit.audit_stats(gs, v, maps, write, short)
        check_equal(b, a, "paired")
        self.assertGreaterEqual(a["totals"]["adaptive"], a["totals"]["late"])
        self.assertEqual(a["denominator"], 576 * 576 * 16 * 2)

    def test_max_before_averaging(self):
        # Either reading is wrong on one pair. The stronger comparator can choose a law per pair.
        data = np.zeros((576, 16, 2, 8), np.int8)
        data[:, :, 0, r.FIELDS["early0"]] = 1
        data[:, :, 1, r.FIELDS["early1"]] = 1
        c = np.zeros((24, 2, 2), int)
        c[:, 0, 0] = c[:, 1, 1] = 12
        tables = r.crossed(dict.fromkeys(r.TAGS, data), dict.fromkeys(r.READERS, c))
        self.assertTrue((tables["late"] == 12).all())
        self.assertTrue((tables["adaptive"] == 24).all())
        self.assertTrue((tables["known"] == 48).all())


if __name__ == "__main__":
    unittest.main()
