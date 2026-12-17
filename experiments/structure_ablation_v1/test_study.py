import unittest
from .methods import choose, edit, revise, evidence, js, guided

C = dict(
    id="toy",
    question="Select at least two out of four.",
    variable_names=["x0", "x1", "x2", "x3"],
)
M = dict(
    schema="bounded-integer-v2",
    variables=[dict(name=k, lower=0, upper=1) for k in C["variable_names"]],
    constraints=[dict(id="cover", a=[1] * 4, op="ge", rhs=1)],
    objective=dict(sense="min", linear=[1, 2, 3, 4], quadratic=[]),
    logic=[],
)
PATCH = js(
    dict(rows=[dict(id="cover", a={str(i): 1 for i in range(4)}, op="ge", rhs=2)])
)


class TestStructure(unittest.TestCase):
    def test_patch(self):
        self.assertEqual(edit(C, M, PATCH)["constraints"][0]["rhs"], 2)
        self.assertEqual(M["constraints"][0]["rhs"], 1)
        for text in ('{"logic":[]}', '{"drop":["not_a_row"]}', '{"objective":null}'):
            self.assertEqual(
                revise(C, M, [], lambda _: text, None)["action"], "invalid"
            )

    def test_review(self):
        self.assertEqual(
            revise(C, M, [], lambda _: PATCH, lambda *_: [0, 1])["action"], "rejected"
        )
        votes = iter([[0, 1], [1, 0]])
        self.assertEqual(
            revise(C, M, [], lambda _: PATCH, lambda *_: next(votes))["action"],
            "accepted",
        )

    def test_sham(self):
        e = evidence(M, C["id"])
        self.assertEqual([r["x"] for r in e["true"]], [r["x"] for r in e["shuffle"]])
        self.assertEqual(
            sorted(r["cost"] for r in e["true"]),
            sorted(r["cost"] for r in e["shuffle"]),
        )

    def test_search(self):
        x = [1, 1, 1, 1]
        plan = choose(C, M, x, lambda _, n: list(range(n)), 17)
        self.assertEqual(plan["status"], "ranked")
        for kind in ["llm", "rule", "shuffle"]:
            y, b = guided(M, x, plan[kind], C["id"], 17)
            self.assertEqual(b, 256)
            self.assertTrue(1 <= sum(y) <= 4 and set(y) <= {0, 1})
        self.assertEqual(choose(C, M, x, lambda *_: None, 17)["status"], "overflow")

    def test_missing_draft(self):
        from .study import infer

        self.assertEqual(
            infer(dict(case=C, models={"compile": None}), None, None)["branches"], {}
        )


if __name__ == "__main__":
    unittest.main()
