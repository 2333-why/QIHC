import unittest
from .lineage import label


class Weights(unittest.TestCase):
    def test_weight(self):
        e = [[0, 1], [1, 2]]

        def category(a, b, sense="max"):
            return label(e, dict(sense=sense, quadratic=[[0, 1, a], [1, 2, b]]))

        self.assertEqual(category(-2, -2), "correct")
        self.assertEqual(category(2, 2, "min"), "correct")
        self.assertEqual(category(1, 1), "reversed")
        self.assertEqual(category(-2, -2, "min"), "reversed")
        self.assertEqual(category(1, 2), "nonuniform")
        self.assertEqual(label(e, dict(sense="max", quadratic=[])), "other_support")
        self.assertEqual(label(e, None), "invalid")
