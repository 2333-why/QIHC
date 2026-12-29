import unittest
from .run import messages, PLAN_LIMIT, FINAL_LIMIT, direct


class Transcript(unittest.TestCase):
    case = dict(
        question="Place two objects. Return the maximization objective.",
        variable_names=["x0", "x1"],
        family="SECRET",
    )

    def test_request(self):
        r = messages(self.case)
        self.assertEqual(len(r), 1)
        self.assertNotIn("SECRET", str(r))
        self.assertNotIn("Return the maximization objective", str(r))
        self.assertNotIn('solution":[', str(r))

    def test_turns(self):
        m = messages(self.case, "draft [1,1]")
        self.assertEqual([z["role"] for z in m], ["user", "assistant", "user"])
        self.assertEqual(m[1]["content"], "draft [1,1]")
        self.assertIn("exactly 2", m[2]["content"])
        self.assertTrue(PLAN_LIMIT + FINAL_LIMIT <= 4096)

    def test_final(self):
        self.assertIsNone(direct.parse(self.case, "[1]")["x"])
        self.assertEqual(direct.parse(self.case, '{"solution":[1,0]}')["x"], [1, 0])


class Independent(unittest.TestCase):
    def test_ranking(self):
        from .audit import payload_score

        c = dict(
            question='{"undirected edges":[[0,1],[1,2]]}',
            variable_names=["x0", "x1", "x2"],
            family="MVC",
        )
        self.assertEqual(payload_score(c, [1, 0, 1], 1), (0, 1, 0.5))
        self.assertEqual(payload_score(c, [1, 0, 0], 1), (0, 0, 0.0))
        c["family"] = "MDS"
        self.assertEqual(payload_score(c, [0, 1, 0], 1), (1, 1, 1.0))
        c["family"] = "MAXCUT"
        self.assertEqual(payload_score(c, [1, 0, 1], 2), (1, 1, 1.0))
        c["family"] = "MIS"
        self.assertEqual(payload_score(c, [1, 1, 0], 2), (0, 0, 0.0))
        c.update(family="MCP", question='{"nonedges":[[1,2]]}')
        self.assertEqual(payload_score(c, [1, 0, 1], 2), (1, 1, 1.0))
        c.update(
            family="KP", question='{"capacity":3,"values":[1,2,3],"weights":[2,3,2]}'
        )
        self.assertEqual(payload_score(c, [0, 1, 0], 3), (0, 1, 2 / 3))
