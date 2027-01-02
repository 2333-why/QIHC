import unittest
from experiments.anonymous_program_v1.kernel import Program
from .kernel import search
from . import report, audit


class ReportTest(unittest.TestCase):
    def test_clamp(self):
        p = dict(seed=4101, code=["x"], choices=[1], dense=[False])
        r = dict(
            seed=4101,
            signature="x",
            status="coupled",
            choices=[1, 2, 3],
            cost=[11, 1, 280, 33],
        )
        report.validate(r, p)
        for change in [
            dict(choices=[2, 2, 3]),
            dict(signature="y"),
            dict(seed=4102),
            dict(status="dense"),
            dict(cost=[40, 0, 150, 3]),
        ]:
            with self.assertRaises(ValueError):
                report.validate(dict(r, **change), p)

    def test_modes(self):
        for mode in ("free", "single", "dense", "missing"):
            empty = mode == "missing"
            bit = None if empty else 7
            p = dict(seed=4101, code=["x"], choices=[bit], dense=[mode == "dense"])
            r = dict(
                seed=4101,
                signature="x",
                status=mode,
                choices=[bit] * 3,
                cost=None if empty else [0 if mode == "dense" else 37, 0, 112, 0],
            )
            report.validate(r, p)
            with self.assertRaises(ValueError):
                report.validate(dict(r, choices=[bit, bit, 1]), p)

    def test_budget(self):
        p = Program(
            "min",
            (1, 2, -2, 2, 2, 0),
            ((5, 1, 1), (0, 2, 3), (0, 4, -1)),
            (((1, 0, 2, 1, 0, 0), "ge", 3), ((0, 1, 0, 0, 1, 0), "le", 1)),
        )
        for seed in range(7):
            _, cost, mode = search(p, seed)
            self.assertEqual((mode, cost), audit.effort(p, seed, False))
