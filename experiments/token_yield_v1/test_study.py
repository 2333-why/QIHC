import unittest
import numpy as np

from .study import ARMS, costs, observation, relative, summarize


class CostTests(unittest.TestCase):
    def test_shared_decode(self):
        # One generation, three independent searches.
        t, u = costs(np.array([[90, 30, 1, 2, 2, 3]]))
        self.assertEqual(t.tolist(), [120])
        self.assertEqual(u.tolist(), [[360, 180, 180, 120]])

    def test_failure_remains_in_denominator(self):
        rows = np.array([[10, 20, 0, 0, 0, 0], [10, 50, 1, 2, 1, 3]])
        paired = {"17": rows, "29": rows}
        groups = {"q": {"sft": paired, "guided": paired}}
        v = summarize(groups, np.array([[0, 1], [1, 1]]))["q"]
        r = v["stages"]["guided"]
        self.assertEqual(r["calls"], 4)
        self.assertEqual(r["hits"]["full"], 6)
        self.assertEqual(r["per_hit"]["full"], 90)
        self.assertAlmostEqual(r["reduction"]["local"]["reduction"], 2/3)
        self.assertEqual(v["continued_vs"]["sft"]["per_hit"]["ci95"], [0, 0])

    def test_missing_training_seed(self):
        rows = np.array([[10, 20, 1, 1, 2, 2]])
        groups = {"q": {"sft": {"17": rows}, "guided": {"29": rows}}}
        with self.assertRaises(ValueError):
            summarize(groups, np.array([[0], [0]]))

    def test_missing_search_seed(self):
        row = dict(prompt=20, tokens=3, hits={k: [0, 1] for k in ARMS})
        with self.assertRaises(ValueError):
            observation(row)

    def test_zero_is_undefined(self):
        with self.assertRaises(ValueError):
            costs(np.array([[10, 20, 0, 1, 2, 3]]))
        with self.assertRaises(ValueError):
            relative(np.array([1, 1]), np.array([1, 0]))

    def test_negative_reduction_allowed(self):
        r = relative(np.array([3, 3, 3]), np.array([2, 2, 2]))
        self.assertEqual(r, {"reduction": -.5, "ci95": [-.5, -.5]})
