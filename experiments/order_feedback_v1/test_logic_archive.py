"""The binary-logic observer must follow the existing policy exactly."""

import unittest
from unittest.mock import patch

from experiments.semantic_check_v1.test_study import setup
from . import logic_archive as observer
from . import study


def example():
    m = setup("MVC")
    m["logic"] = [
        dict(
            id="l0",
            expr=dict(
                op="iff",
                args=[{"var": 0}, dict(op="or", args=[{"var": 2}, {"var": 3}])],
            ),
        )
    ]
    return m


class LogicTests(unittest.TestCase):
    def test_mixed_policy_does_not_change(self):
        m = example()
        cases = dict.fromkeys(study.ARMS[:-1], m)
        old = observer.timing.trace
        with self.assertRaisesRegex(ValueError, "unsupported domain"):
            study.replay(cases, "graph")
        data = observer.replay(cases, "graph")
        self.assertIs(observer.timing.trace, old)
        self.assertEqual(len(data["pools"]), 3)
        for path, seed in zip(data["seeds"], study.SEEDS, strict=True):
            answer = study.core.replay.policy(m, "graph", seed, False)[0]
            row = path["structural"]
            self.assertEqual(row["answer"], int(observer.timing.encode([answer])[0]))
            pool = observer.timing.unpack(data["pools"][row["pool"]])
            self.assertEqual(len(pool), 2048)
            self.assertIn(row["answer"], pool)
            self.assertTrue(all(path[arm] == row for arm in cases))
            self.assertEqual(path["late"]["pool"], row["pool"])
        cases["direct"] = setup("MIS")
        with self.assertRaisesRegex(ValueError, "unchanged logic"):
            observer.replay(cases, "graph")

    def test_invalid_domain_and_endpoint(self):
        m = example()
        for change in (dict(logic=[]), dict(variables=[dict(lower=-1, upper=1)] * 15)):
            with self.assertRaisesRegex(ValueError, "fallback only"):
                observer.observe({**m, **change}, "g", 17, True, None)
        with self.assertRaisesRegex(ValueError, "endpoint mismatch"):
            observer.observe(m, "g", 17, True, None)
        self.assertIs(observer.sampling.violations, observer.violations)
        self.assertIs(observer.search.violations, observer.violations)

    def test_unused_sampler_tail_is_excluded(self):
        # Mark the two streams with disjoint bits so a wrong concatenation fails.
        import numpy as np

        m = example()

        def simulated(model, method, graph, seed):
            prefix = np.zeros((2048, 15), dtype=int)
            prefix[1792:, 0] = 1
            polish = np.zeros((256, 15), dtype=int)
            polish[1:, 1] = 1
            observer.sampling.violations(m, prefix)
            observer.search.violations(m, polish)
            return dict(
                repaired=polish[-1].tolist(),
                prefix=polish[0].tolist(),
                evaluations=2048,
                prefix_evaluations=1792,
            )

        with patch.object(observer.search, "endpoints", simulated):
            z = observer.observe(m, "g", 17, True, [0, 1] + [0] * 13)
        self.assertEqual(z.tolist(), [0] * 1793 + [2] * 255)
