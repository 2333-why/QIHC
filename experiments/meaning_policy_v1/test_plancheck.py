import unittest
import numpy as np
from . import plancheck as pc


class GraphUnits(unittest.TestCase):
    def test_two_strata(self):
        rows = np.array([[1, 2], [2, 1], [1, 2], [2, 1]])
        np.testing.assert_array_equal(
            pc.resample(rows, [[2, 0], [1, 3]], 63),
            [[1.5, 1.5], [1.5, 1.5]],
        )

    def test_weighting_and_stream(self):
        ids = np.array([[1, 2], [3, 0]])
        x = np.arange(8).reshape(4, 2)
        r = np.random.default_rng(np.random.SeedSequence(pc.cx.SEED).spawn(2)[0])
        rows = [np.concatenate([r.choice(a, 2) for a in ids]) for _ in range(117)]
        target = np.quantile(x[rows].mean(1), [0.025, 0.975], axis=0).T
        np.testing.assert_array_equal(pc.resample(x, ids, 117), target)

    def test_duplicate_blocks_rejected(self):
        with self.assertRaisesRegex(Exception, "graph partition"):
            pc.resample(np.ones((4, 2)), [[1, 0], [1, 2]])

    def test_prompt_conflict(self):
        def question(side):
            return dict(
                id="x",
                prompt="header entry Which plan?",
                left="A",
                right="B",
                query="rule_yes",
                **{
                    t + "_" + k: v
                    for t in pc.TAGS
                    for k, v in (("input", "hash"), ("left", "1.25"), ("right", side))
                },
            )

        case = dict(settings=[0] * 6, notice="entry", header="header", tables="mapping")
        with self.assertRaisesRegex(Exception, "different repeated logits"):
            pc.identify([question("1"), question("2")], [], {"x": case})


if __name__ == "__main__":
    unittest.main()
