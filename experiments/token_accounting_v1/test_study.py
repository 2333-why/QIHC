import unittest

import numpy as np

from . import study as s


class TestAccounting(unittest.TestCase):
    def setUp(self):
        self.case = dict(id="x", dataset="novel", family="f", prompt=10, tokens=8)
        self.draw = np.array([[0, 1], [1, 0]])

    def test_ratio_of_sums(self):
        a = s.savings(np.array([2, 4]), np.array([2, 10]), self.draw)
        self.assertEqual(a["ratio_saved"], 0.5)
        self.assertEqual(a["ci95"], [0.5, 0.5])
        self.assertEqual((a["smaller"], a["equal"], a["larger"]), (1, 1, 0))

    def test_missing_or_duplicate(self):
        with self.assertRaises(ValueError):
            s.index([self.case, self.case], 2)
        with self.assertRaises(ValueError):
            s.index([self.case], 2)
        with self.assertRaises(ValueError):
            s.index([{**self.case, "prompt": -1}], 1)

    def test_require_same_question(self):
        d = {"x": self.case}
        with self.assertRaises(ValueError):
            s.aligned(d, {"y": self.case})
        with self.assertRaises(ValueError):
            s.aligned(d, {"x": {**self.case, "family": "g"}})

    def test_no_success(self):
        self.assertIsNone(s.efficiency(26, 0)["tokens_per_hit"])
        self.assertEqual(s.efficiency(30, 2, 3)["tokens_per_hit"], 45)

    def test_cost_includes_invalid_answer(self):
        a = s.summarize("two", [dict(self.case, hit=0, valid=False)])
        self.assertEqual(a["total"], 18)
        self.assertEqual(a["calls"], 2)

    def test_same_output_across_seeds(self):
        hits = {
            "raw_local": [0, 0, 0],
            "local": [0, 1, 0],
            "raw": [1, 0, 0],
            "full": [0, 1, 1],
            "highs_raw": [0],
            "highs": [1],
        }
        a = s.summarize("base", [dict(self.case, hits=hits)])
        self.assertEqual(a["total"], 18)
        self.assertEqual(a["calls"], 1)
        self.assertEqual(a["scores"]["full"]["tokens_per_hit"], 27)

    def test_eos(self):
        row = dict(id="x", ids=[2, 3], prefix=4)
        step = dict(case_id="x", tokens=3, weighted_tokens=1)
        self.assertEqual(s.train_counts([row], [0, 0], [step, step])["total"], 14)
        with self.assertRaises(ValueError):
            s.train_counts([row], [0], [dict(step, tokens=2)])
        with self.assertRaises(ValueError):
            s.train_counts([row], [0, 0], [step])

    def test_paired_wins(self):
        p = {"x": dict(self.case, hits={"highs": [1]})}
        b = {"x": dict(self.case, hit=0, tokens=12)}
        self.assertEqual(s.compare_pair(p, b, ["x"])["cheaper_and_gain"], 1)


if __name__ == "__main__":
    unittest.main()
