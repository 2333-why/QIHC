import unittest
from .direct import parse, prompt, RUNS, LANES
from .evaluate import comparison


class Assignment(unittest.TestCase):
    c = dict(
        question="Put sites into groups. Return the maximization objective.",
        variable_names=["x0", "x1", "x2"],
    )

    def test_valid(self):
        for t in [
            '{"solution":[0,1,0]}',
            '{"solution":"010"}',
            '{"x2":0,"x0":0,"x1":1}',
            "[0,1,0]",
        ]:
            self.assertEqual(parse(self.c, t)["x"], [0, 1, 0])

    def test_invalid(self):
        for t in [
            "{}",
            '{"solution":[1,1]}',
            '{"solution":[1,1,1,1]}',
            '{"solution":[0,2,0]}',
            '{"solution":[true,1,0]}',
            '{"solution":[1,1,0],"solution":[0,1,0]}',
            "[0,1,0",
            "010",
        ]:
            self.assertIsNone(parse(self.c, t)["x"])

    def test_instruction(self):
        p = prompt(self.c)
        self.assertIn("exactly 3", p)
        self.assertNotIn("Return the maximization", p)
        self.assertCountEqual([t for g in RUNS.values() for t in g], LANES)

    def test_unit(self):
        a = [
            dict(id="a", hits=dict(full=[0, 1, 1])),
            dict(id="b", hits=dict(full=[1, 1, 1])),
        ]
        b = [dict(id="a", hit=1), dict(id="b", hit=0)]
        out = comparison(a, b)
        self.assertEqual((out["left_trials"], out["right_trials"]), (6, 2))
        self.assertAlmostEqual(out["delta"], 1 / 3)
        with self.assertRaises(Exception):
            comparison(a, b[::-1])
