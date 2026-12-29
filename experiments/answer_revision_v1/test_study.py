import unittest
from . import run


class Revision(unittest.TestCase):
    def setUp(self):
        self.a = '{"solution":[0,1,1]}'
        self.b = '{"solution":[1,1,0]}'
        self.c = dict(
            question="Three choices. Return the maximization objective.",
            variable_names=["x0", "x1", "x2"],
        )

    def parse(self, s):
        return run.parse(self.c, s)

    def test_last_complete(self):
        z = self.parse("trial " + self.a + " reconsider\n" + self.b)
        self.assertEqual(z["initial"], [0, 1, 1])
        self.assertEqual(z["x"], [1, 1, 0])
        self.assertEqual(z["objects"], 2)

    def test_incomplete(self):
        self.assertEqual(self.parse(self.a + ' {"solution":[1,')["x"], [0, 1, 1])

    def test_bad_last_length(self):
        self.assertIsNone(self.parse(self.a + ' {"solution":[1,0]}')["x"])

    def test_invalid_last_duplicate(self):
        self.assertIsNone(
            self.parse(self.b + ' {"solution":"111","solution":"000"}')["x"]
        )

    def test_no_candidate(self):
        self.assertIsNone(self.parse("unknown")["x"])

    def test_prior_mapping(self):
        self.assertEqual(self.parse('{"x0":1,"x1":0,"x2":0}')["x"], [1, 0, 0])

    def test_budget_and_prompt(self):
        self.assertEqual(run.LIMIT, 1792)
        q = run.prompt(self.c)
        self.assertIn("Three choices.", q)
        self.assertIn("exactly 3 binary", q)
        self.assertNotIn("maximization objective", q)

    def test_mixed(self):
        z = self.parse("unknown {expression}\n" + self.a + ' {"quality": 9} ' + self.b)
        self.assertEqual(z["objects"], 2)
        self.assertEqual(z["x"], [1, 1, 0])


if __name__ == "__main__":
    unittest.main()
