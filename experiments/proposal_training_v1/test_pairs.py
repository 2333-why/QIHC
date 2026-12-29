"""Check the training and inference seed axes without using the actual scores."""

import unittest
from unittest.mock import patch
from .analyze import contrasts, SEEDS, CONTROLS, blind
from .data import parent


class PairTest(unittest.TestCase):
    def grid(self):
        d = {}
        for a in ("proposal", *CONTROLS):
            for s in SEEDS:
                d[s, a] = [
                    dict(
                        id=str(i),
                        dataset="novel",
                        hits=dict(full=[int(s == 17 and a == "proposal")] * 3),
                    )
                    for i in range(6)
                ]
        return d

    @patch.dict(blind.COUNT, {"novel": 6})
    def test_nested(self):
        z = contrasts(self.grid(), "novel")
        self.assertEqual(len(z), 4)
        x = z["visited"]
        self.assertEqual(
            (x["n"], x["attempts"], x["left"], x["right"], x["delta_by_seed"]),
            (6, 54, 18, 0, [1.0, 0.0, 0.0]),
        )
        self.assertAlmostEqual(x["delta"], 1 / 3)
        self.assertIn("holm", x)

    @patch.dict(blind.COUNT, {"novel": 6})
    def test_fail_misalignment(self):
        d = self.grid()
        d[29, "equal"].reverse()
        with self.assertRaises((RuntimeError, ValueError, AssertionError)):
            contrasts(d, "novel")

    def test_matched_training(self):
        for s in SEEDS:
            order = parent.schedule("guided", s)
            self.assertEqual(order, parent.schedule("equal", s))
            self.assertEqual(len(order), 450)
            self.assertEqual([order.count(i) for i in range(360)], [2] * 90 + [1] * 270)
            self.assertEqual(
                parent.weights(dict(ids=[3, 4, 6], up=[0, 2]), "guided", s),
                [2.0, 1.0, 2.0, 1.0],
            )
