import unittest
import numpy as np

from .study import adjust, contrast, evaluate, METRICS, METHODS


class Tests(unittest.TestCase):
    cs = [{"id": i} for i in range(3)]

    def compare(self, left, right, valid=(1, 0, 1)):
        return contrast(self.cs, np.array(right), np.array(left), np.array(valid))

    def test_three_runs(self):
        v = self.compare([[0, 1, 1], [0, 0, 0], [0, 1, 1]], [0, 1, 1])
        self.assertEqual(v["gain"], 2)
        self.assertEqual(v["loss"], 4)
        self.assertEqual(v["loss_invalid"], 3)
        self.assertEqual(v["loss_valid"], 1)
        self.assertEqual(v["direct"], 2)
        self.assertEqual(v["program"], 4)
        self.assertAlmostEqual(v["delta"], -2 / 9)

    def test_one_call(self):
        v = self.compare([[1], [0], [1]], [0, 0, 1])
        self.assertEqual(v["trials"], 3)
        self.assertAlmostEqual(v["delta"], 1 / 3)

    def test_invalid(self):
        with self.assertRaisesRegex(ValueError, "invalid"):
            self.compare([[1], [1], [1]], [0, 0, 1])

    def test_bad_seeds(self):
        with self.assertRaisesRegex(ValueError, "trials"):
            self.compare([[1, 1], [0, 0], [1, 1]], [0, 0, 1])

    def test_order(self):
        a = [dict(id=i, family="test") for i in (1, 2)]
        with self.assertRaisesRegex(ValueError, "alignment"):
            evaluate(a, a[::-1])

    def test_reserved(self):
        tests = {k + "." + m: dict(p=0.001) for k in METHODS for m in METRICS}
        adjust({"base": {"tests": tests}})
        self.assertAlmostEqual(tests["full.feasible"]["holm"], 0.018)
        self.assertAlmostEqual(tests["highs.hits"]["holm"], 0.018)


if __name__ == "__main__":
    unittest.main()
