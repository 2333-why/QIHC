"""The standalone numerical entry point uses neither labels nor a data bank."""

import io
from itertools import product
import json
from unittest import TestCase, mock
from . import solve


def model():
    return {
        "sense": "min",
        "linear": [3, -5, -4, 1, 2, -3],
        "quadratic": [[0, 3, -5], [1, 4, 4], [2, 5, 7]],
        "rows": [
            [[1, 1, 0, 0, 0, 0], "eq", 1],
            [[0, 0, 1, 1, 0, 0], "ge", 1],
            [[0, 0, 0, -1, 1, 1], "le", 0],
        ],
    }


class TestInterface(TestCase):
    def test_mixed_program(self):
        data = model()
        with (
            mock.patch("sys.argv", ["solver", "--seed", "4101"]),
            mock.patch("sys.stdin", io.StringIO(json.dumps(data))),
            mock.patch("sys.stdout", new_callable=io.StringIO) as stream,
        ):
            solve.main()
            got = json.loads(stream.getvalue())

        def score(x):
            a, b, c, d, e, f = x
            feasible = a + b == 1 and c + d >= 1 and -d + e + f <= 0
            return (
                not feasible,
                3 * a
                - 5 * b
                - 4 * c
                + d
                + 2 * e
                - 3 * f
                - 5 * a * d
                + 4 * b * e
                + 7 * c * f,
            )

        self.assertEqual((False, got["objective"]), score(got["x"]))
        self.assertEqual(score(got["x"]), min(map(score, product((0, 1), repeat=6))))
        self.assertEqual(got["violations"], [0] * 3)
        self.assertTrue(got["feasible"])

    def test_infeasible(self):
        p = dict(sense="max", linear=[2], rows=[[[0], "eq", 1]], quadratic=[[0, 0, 1]])
        self.assertEqual(
            solve.result(p, 7), dict(x=[1], objective=3, feasible=False, violations=[1])
        )

    def test_input_contract(self):
        for change in [
            dict(task="name"),
            dict(index=7),
            dict(reference=[0]),
            dict(linear=[]),
            dict(rows=[[[0], "lt", 1]]),
            dict(quadratic=[[0, 6, 1]]),
            dict(quadratic=[[0, 1, True]]),
            dict(sense="maximize"),
            dict(rows=[[[1] * 6, "le", 2**32]]),
            dict(rows=[[[1] * 5, "ge", 2]]),
        ]:
            with self.assertRaises(ValueError):
                solve.result(dict(model(), **change), 1)
        with self.assertRaises(ValueError):
            solve.unique([("rows", []), ("rows", [])])

    def test_single_and_no_rows(self):
        for sense, x in (("min", [0, 1]), ("max", [1, 0])):
            p = dict(sense=sense, linear=[1, -2], rows=[], quadratic=[])
            self.assertEqual(solve.result(p, 1)["x"], x)

    def test_fraction_rejected(self):
        with self.assertRaises(ValueError):
            solve.result(dict(model(), linear=[1.5] * 6), 2)
