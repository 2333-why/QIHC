import unittest
import numpy as np
from . import audit, report, study
from .test_study import tiny


class TestResults(unittest.TestCase):
    def test_match(self):
        for i in range(10):
            r = np.random.default_rng(i)
            q = np.random.default_rng(i)
            seq = r.permutation(5).tolist()
            q.permutation(5)
            expected = study.numerical(tiny(), seq, r)
            actual, dense = audit.permute(tiny(), seq, q)
            self.assertEqual(expected, actual)
            self.assertFalse(dense)

    def test_counts(self):
        prev = report.COUNT
        try:
            report.COUNT = 4
            r = dict(choices=[1, 0, 1, None], dense=[False, None])
            cells = [("a", 2), ("a", 2), ("b", 2), ("b", 2)]
            result = report.score(
                cells, [{1}, {1}, {1}, {0}], [[r] * 16 for _ in cells]
            )
            self.assertEqual(result["without"]["a"]["hits"]["guided"], 16)
            self.assertEqual(result["overall"]["hits"]["sft"], 0)
            self.assertEqual(result["tests"]["local"]["delta"], 50)
            self.assertEqual(result["tests"]["samples"]["delta"], 0)
        finally:
            report.COUNT = prev
