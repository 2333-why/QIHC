import unittest
import numpy as np

from .study import adjust, interaction, scores


def row(i):
    return dict(
        id=i, hits={k: [0, 1, 0] for k in ("raw_local", "raw", "local", "full")}
    )


class Tests(unittest.TestCase):
    def test_complementarity(self):
        data = np.zeros((4, 4, 3), dtype=int)
        data[0, 3, :] = 1
        data[1, 2:, :] = 1
        data[2, 1, :] = 1
        data[3, (0, 3), 0] = 1
        np.testing.assert_allclose(interaction(data), [1, 0, -1, 2 / 3])

    def test_duplicates(self):
        with self.assertRaisesRegex(ValueError, "duplicates"):
            scores([row(2), row(2)], 2)

    def test_order(self):
        with self.assertRaisesRegex(ValueError, "order"):
            scores([row(2), row(1)], 2, [1, 2])

    def test_seeds(self):
        invalid = row("a")
        invalid["hits"] = {k: [1] for k in invalid["hits"]}
        with self.assertRaisesRegex(ValueError, "seeds"):
            scores([invalid], 1)

    def test_binary(self):
        invalid = row("a")
        invalid["hits"]["full"][0] = 2
        with self.assertRaisesRegex(ValueError, "outcome"):
            scores([invalid], 1)

    def test_reserved(self):
        tests = {k: {"p": k / 1000} for k in (1, 3, 4)}
        adjust({"q32": {"tests": tests}})
        self.assertAlmostEqual(tests[1]["holm"], 0.012)
        self.assertAlmostEqual(tests[3]["holm"], 0.033)
        self.assertAlmostEqual(tests[4]["holm"], 0.04)


if __name__ == "__main__":
    unittest.main()
